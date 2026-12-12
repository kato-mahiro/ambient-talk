"""Tests for target project working directory selection and external state isolation (#11)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from ambient_talk.agents.workspace import (
    WorkDirError,
    ensure_project_state_dir,
    make_project_key,
    resolve_app_path,
    resolve_work_dir,
)
from ambient_talk.cli import build_parser, main, resolve_cli_work_dir
from ambient_talk.config import Settings
from ambient_talk.runtime.orchestrator import AmbientOrchestrator


def _settings(**overrides: object) -> Settings:
    return Settings(_env_file=None, **overrides)  # type: ignore[arg-type]


def test_resolve_work_dir_validation(tmp_path: Path) -> None:
    proj = tmp_path / "my-proj"
    proj.mkdir()
    assert resolve_work_dir(proj, fallback=tmp_path) == proj.resolve()
    assert resolve_work_dir(None, fallback=proj) == proj
    assert resolve_work_dir("   ", fallback=proj) == proj

    with pytest.raises(WorkDirError) as missing_exc:
        resolve_work_dir(tmp_path / "does-not-exist", fallback=tmp_path)
    assert "見つかりません" in str(missing_exc.value)

    regular_file = tmp_path / "file.txt"
    regular_file.write_text("hi", encoding="utf-8")
    with pytest.raises(WorkDirError) as file_exc:
        resolve_work_dir(regular_file, fallback=tmp_path)
    assert "ディレクトリではありません" in str(file_exc.value)


def test_make_project_key_and_state_dir_isolation(tmp_path: Path) -> None:
    ws = tmp_path / "home-ws"
    ws.mkdir()
    proj_a = tmp_path / "a" / "app"
    proj_b = tmp_path / "b" / "app"
    proj_a.mkdir(parents=True)
    proj_b.mkdir(parents=True)

    # Same folder basename at different paths produces distinct deterministic keys
    key_a = make_project_key(proj_a)
    key_b = make_project_key(proj_b)
    assert key_a != key_b
    assert key_a.startswith("app_")
    assert key_a == make_project_key(proj_a)

    # State dir lives under workspace_dir/projects/<key>, leaving proj_a untouched
    state_a = ensure_project_state_dir(ws, proj_a)
    assert state_a.parent == ws.resolve() / "projects"
    assert state_a.name == key_a
    assert list(proj_a.iterdir()) == []

    meta = json.loads((state_a / "project.json").read_text(encoding="utf-8"))
    assert meta == {"path": str(proj_a.resolve()), "name": "app"}

    # Legacy compatibility: work_dir == workspace_dir reuses workspace_dir directly
    legacy_state = ensure_project_state_dir(ws, ws)
    assert legacy_state == ws.resolve()


def test_resolve_app_path_independent_of_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app_root = tmp_path / "ambient-talk-repo"
    app_root.mkdir()
    other_cwd = tmp_path / "elsewhere"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)

    assert resolve_app_path("models", project_root=app_root) == (app_root / "models").resolve()
    abs_models = tmp_path / "custom-models"
    assert resolve_app_path(abs_models, project_root=app_root) == abs_models


def test_cli_dir_flags_and_missing_dir_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    proj = tmp_path / "target-repo"
    proj.mkdir()
    fallback_cwd = tmp_path / "current-cwd"
    fallback_cwd.mkdir()

    parser = build_parser()
    for flag in ("-C", "--dir", "--project"):
        args = parser.parse_args(["run", flag, str(proj)])
        assert resolve_cli_work_dir(_settings(), args, cwd=fallback_cwd) == proj.resolve()

    # Omitting --dir falls back to cwd (or settings.work_dir if configured)
    args_default = parser.parse_args(["run"])
    assert (
        resolve_cli_work_dir(_settings(), args_default, cwd=fallback_cwd) == fallback_cwd.resolve()
    )
    assert (
        resolve_cli_work_dir(_settings(work_dir=str(proj)), args_default, cwd=fallback_cwd)
        == proj.resolve()
    )

    # Non-existent --dir exits with status 2 and a clear stderr message
    monkeypatch.setattr("ambient_talk.cli.load_settings", _settings)
    monkeypatch.setattr("ambient_talk.agents.presets.shutil.which", lambda name: f"/usr/bin/{name}")
    with pytest.raises(SystemExit) as exc_info:
        main(["run", "--dir", str(tmp_path / "no-such-dir")])
    assert exc_info.value.code == 2
    assert "見つかりません" in capsys.readouterr().err


def test_orchestrator_isolates_sessions_per_project_without_dirtying_repo(tmp_path: Path) -> None:
    ws = tmp_path / "dorothy-home"
    proj_a = tmp_path / "repo-alpha"
    proj_b = tmp_path / "repo-beta"
    proj_a.mkdir()
    proj_b.mkdir()

    orch_a1 = AmbientOrchestrator(
        _settings(),
        use_camera=False,
        use_mic=False,
        workspace_dir=ws,
        work_dir=proj_a,
    )
    orch_b = AmbientOrchestrator(
        _settings(),
        use_camera=False,
        use_mic=False,
        workspace_dir=ws,
        work_dir=proj_b,
    )

    # Target repositories stay completely clean
    assert list(proj_a.iterdir()) == []
    assert list(proj_b.iterdir()) == []

    # Both main session and background task manager run in the target project folder
    assert orch_a1.work_dir == proj_a.resolve()
    assert orch_a1.claude_main.cwd == proj_a.resolve()
    assert orch_a1.opus_manager.cwd == proj_a.resolve()
    assert str(ws.resolve()) in orch_a1.opus_manager.add_dirs

    # Status snapshot exposes project directory name
    snap_a = orch_a1.get_status()
    assert snap_a.work_dir == str(proj_a.resolve())
    assert snap_a.work_dir_name == "repo-alpha"

    # Separate projects get separate session IDs and state dirs
    assert orch_a1.state_dir != orch_b.state_dir
    assert orch_a1.claude_main.session_id != orch_b.claude_main.session_id

    # Re-opening the same project restores the exact same session ID
    orch_a2 = AmbientOrchestrator(
        _settings(),
        use_camera=False,
        use_mic=False,
        workspace_dir=ws,
        work_dir=proj_a,
    )
    assert orch_a2.claude_main.session_id == orch_a1.claude_main.session_id
    assert orch_a2.state_dir == orch_a1.state_dir

    # Legacy call without work_dir keeps state_dir == workspace_dir
    orch_legacy = AmbientOrchestrator(
        _settings(),
        use_camera=False,
        use_mic=False,
        workspace_dir=ws,
    )
    assert orch_legacy.work_dir == ws.resolve()
    assert orch_legacy.state_dir == ws.resolve()


def test_orchestrator_acp_session_uses_external_state_dir(tmp_path: Path) -> None:
    ws = tmp_path / "dorothy-home"
    proj = tmp_path / "acp-repo"
    proj.mkdir()

    old = os.environ.pop("OPENCODE_CONFIG_CONTENT", None)
    try:
        orch = AmbientOrchestrator(
            _settings(main_backend="acp", acp_command="opencode acp"),
            use_camera=False,
            use_mic=False,
            workspace_dir=ws,
            work_dir=proj,
        )
    finally:
        if old is not None:
            os.environ["OPENCODE_CONFIG_CONTENT"] = old

    assert orch.claude_main.cwd == proj.resolve()
    assert orch.claude_main.session_store_path == orch.state_dir / "session-acp.json"
    assert list(proj.iterdir()) == []
