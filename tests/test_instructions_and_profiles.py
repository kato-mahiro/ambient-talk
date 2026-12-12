"""Tests for separated response style (response.md), project policy (project.md), and dynamic agent names."""

from __future__ import annotations

from pathlib import Path

import pytest

from ambient_talk.agents.instructions import (
    ProjectConfigError,
    collect_agent_call_names,
    compose_main_system_prompt,
    compose_subagent_extra_instructions,
    load_project_config,
    load_response_style,
    resolve_layered_settings,
)
from ambient_talk.agents.workspace import detect_project_root
from ambient_talk.cli import build_parser, resolve_cli_runtime
from ambient_talk.config import Settings
from ambient_talk.runtime.orchestrator import AmbientOrchestrator


def _settings(**overrides: object) -> Settings:
    return Settings(_env_file=None, **overrides)  # type: ignore[arg-type]


def test_response_style_falls_back_to_default_and_allows_project_override(tmp_path: Path) -> None:
    ws = tmp_path / "home-ws"
    proj_plain = tmp_path / "proj-plain"
    proj_custom = tmp_path / "proj-custom"
    proj_plain.mkdir()
    (proj_custom / ".ambient-talk").mkdir(parents=True)

    # Project without response.md uses default <workspace>/response.md (seeded automatically)
    r_plain = load_response_style(ws, proj_plain)
    assert not r_plain.is_project_override
    assert (ws / "response.md").is_file()
    assert r_plain.source == str(ws / "response.md")

    # User edits to default response.md are preserved
    (ws / "response.md").write_text("# Default\n落ち着いた敬語で簡潔に話す。\n", encoding="utf-8")
    r_plain2 = load_response_style(ws, proj_plain)
    assert "落ち着いた敬語で簡潔に話す。" in r_plain2.content
    assert not r_plain2.is_project_override

    # Project with .ambient-talk/response.md overrides only response style
    (proj_custom / ".ambient-talk" / "response.md").write_text(
        "# Custom\nフレンドリーなタメ口で1文だけ答える。\n", encoding="utf-8"
    )
    r_custom = load_response_style(ws, proj_custom)
    assert r_custom.is_project_override
    assert "フレンドリーなタメ口" in r_custom.content
    assert r_custom.source == str(proj_custom.resolve() / ".ambient-talk" / "response.md")


def test_project_config_and_security_whitelist(tmp_path: Path) -> None:
    proj = tmp_path / "my-repo"
    cfg_dir = proj / ".ambient-talk"
    cfg_dir.mkdir(parents=True)
    (cfg_dir / "config.toml").write_text(
        """
agent = "opencode"
model = "opencode-go/fast"
test_command = "pytest -q"
lint_command = "ruff check ."

[settings]
agent_name = "ミカ"
wake_word = "ミカ"
subagent_confirm_on_self_modify = true
barge_in_min_chars = 6
""".strip()
        + "\n",
        encoding="utf-8",
    )
    (cfg_dir / "project.md").write_text("必ず型ヒントを守ること。", encoding="utf-8")
    (cfg_dir / "subagent.md").write_text("破壊的変更は事前に相談すること。", encoding="utf-8")
    (proj / "CLAUDE.md").write_text("# My Repo\nPython CLI app.\n", encoding="utf-8")

    cfg = load_project_config(proj)
    assert cfg.agent == "opencode"
    assert cfg.model == "opencode-go/fast"
    assert cfg.test_command == "pytest -q"
    assert cfg.lint_command == "ruff check ."
    assert cfg.settings_overrides == {
        "agent_name": "ミカ",
        "wake_word": "ミカ",
        "subagent_confirm_on_self_modify": True,
        "barge_in_min_chars": 6,
    }
    assert "型ヒント" in cfg.project_policy
    assert "破壊的変更" in cfg.subagent_policy
    assert "Python CLI app." in cfg.repo_doc_summary
    assert ".ambient-talk/config.toml" in cfg.sources
    assert ".ambient-talk/project.md" in cfg.sources
    assert "CLAUDE.md" in cfg.sources

    # Disallowed / sensitive keys in project [settings] must be rejected
    bad_proj = tmp_path / "bad-repo"
    (bad_proj / ".ambient-talk").mkdir(parents=True)
    (bad_proj / ".ambient-talk" / "config.toml").write_text(
        '[settings]\nsoniox_api_key = "stolen"\n', encoding="utf-8"
    )
    with pytest.raises(ProjectConfigError) as exc_bad:
        load_project_config(bad_proj)
    assert "soniox_api_key" in str(exc_bad.value)


def test_precedence_cli_over_project_over_env(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    proj = tmp_path / "proj"
    (proj / ".ambient-talk").mkdir(parents=True)
    (proj / ".ambient-talk" / "config.toml").write_text(
        """
agent = "opencode"
model = "opencode-go/proj-main"
sub_model = "opencode-go/proj-sub"

[settings]
barge_in_min_chars = 8
""".strip()
        + "\n",
        encoding="utf-8",
    )

    base = _settings(
        main_backend="claude",
        sub_backend="claude",
        claude_main_model="sonnet",
        barge_in_min_chars=4,
    )

    # Without CLI overrides: Project beats Base
    eff1, _, _ = resolve_layered_settings(base, workspace_dir=ws, work_dir=proj)
    assert eff1.main_backend == "acp"
    assert eff1.sub_backend == "acp"
    assert eff1.acp_main_model == "opencode-go/proj-main"
    assert eff1.acp_model == "opencode-go/proj-sub"
    assert eff1.barge_in_min_chars == 8

    # With CLI overrides: CLI beats Project
    eff2, _, _ = resolve_layered_settings(
        base,
        workspace_dir=ws,
        work_dir=proj,
        cli_main_agent="claude",
        cli_model="haiku",
    )
    assert eff2.main_backend == "claude"
    assert eff2.claude_main_model == "haiku"
    assert eff2.sub_backend == "acp"


def test_prompt_separates_response_style_and_project_policy_with_custom_agent_name(
    tmp_path: Path,
) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "response.md").write_text("話し方は丁寧語で1文にまとめる。", encoding="utf-8")

    proj = tmp_path / "repo"
    (proj / ".ambient-talk").mkdir(parents=True)
    (proj / ".ambient-talk" / "config.toml").write_text(
        'test_command = "uv run pytest"\nlint_command = "uv run ruff check ."\n',
        encoding="utf-8",
    )
    (proj / ".ambient-talk" / "project.md").write_text("変更時は必ずテストを回す。", encoding="utf-8")
    (proj / ".ambient-talk" / "subagent.md").write_text("影響範囲を先に確認する。", encoding="utf-8")
    (proj / "AGENTS.md").write_text("# Agents Guide\nUse dataclasses.\n", encoding="utf-8")

    s = _settings(agent_name="ミカ", agent_aliases="みか,ミカさん", wake_word="ミカ")
    assert collect_agent_call_names(s) == ["ミカ", "みか", "ミカさん"]

    resp = load_response_style(ws, proj)
    pcfg = load_project_config(proj)

    main_prompt = compose_main_system_prompt(
        settings=s,
        use_jev=False,
        workspace_dir=ws,
        work_dir=proj,
        response_style=resp,
        project=pcfg,
    )
    # Fixed protocol tags preserved, no hardcoded personal name
    assert "<speak>" in main_prompt
    assert "<silent/>" in main_prompt
    assert "<dispatch_task" in main_prompt
    assert "ドロシー" not in main_prompt
    assert "ドリー" not in main_prompt
    # Dynamic user-configured name injected
    assert "ミカ" in main_prompt
    assert "みか" in main_prompt
    # Response style (default) and Project policy (project.md) kept distinct
    assert "応答方針・喋り方（デフォルト" in main_prompt
    assert "話し方は丁寧語で1文にまとめる。" in main_prompt
    assert "プロジェクト方針 (.ambient-talk/project.md)" in main_prompt
    assert "変更時は必ずテストを回す。" in main_prompt
    assert "Use dataclasses." in main_prompt

    sub_extra = compose_subagent_extra_instructions(project=pcfg)
    assert "uv run pytest" in sub_extra
    assert "uv run ruff check ." in sub_extra
    assert "変更時は必ずテストを回す。" in sub_extra
    assert "影響範囲を先に確認する。" in sub_extra


def test_self_repo_config_and_orchestrator_wiring(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    self_repo = detect_project_root()
    self_cfg = load_project_config(self_repo)
    assert self_cfg.settings_overrides.get("subagent_confirm_on_self_modify") is True
    assert ".ambient-talk/project.md" in self_cfg.sources

    orch = AmbientOrchestrator(
        _settings(),
        use_camera=False,
        use_mic=False,
        workspace_dir=ws,
        work_dir=self_repo,
    )
    assert orch.settings.subagent_confirm_on_self_modify is True
    assert not orch.response_style.is_project_override
    assert orch.get_status().response_style_source == str(ws / "response.md")
    assert "uv run pytest" in orch.opus_manager.extra_instructions

    parser = build_parser()
    args = parser.parse_args(["run", "--dir", str(self_repo), "--workspace", str(ws)])
    eff, _, _, resp, pcfg = resolve_cli_runtime(_settings(), args, validate_executables=False)
    assert eff.subagent_confirm_on_self_modify is True
    assert not resp.is_project_override
    assert ".ambient-talk/project.md" in pcfg.sources
