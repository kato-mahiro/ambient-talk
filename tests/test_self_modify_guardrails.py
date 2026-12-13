"""Tests for agent-agnostic AGENTS.md guide and self-modification guardrails (#1)."""

from __future__ import annotations

from pathlib import Path

from ambient_talk.agents.instructions import load_project_config
from ambient_talk.agents.permissions import classify_tool_permission
from ambient_talk.agents.workspace import detect_project_root
from ambient_talk.config import Settings
from ambient_talk.runtime.orchestrator import AmbientOrchestrator


def _settings(**overrides: object) -> Settings:
    return Settings(_env_file=None, **overrides)  # type: ignore[arg-type]


def test_repo_provides_agent_agnostic_agents_md() -> None:
    root = detect_project_root()
    agents_md = root / "AGENTS.md"
    assert agents_md.is_file()
    assert not (root / "CLAUDE.md").exists()

    pcfg = load_project_config(root)
    assert "AGENTS.md" in pcfg.sources
    assert "パッケージ構成" in pcfg.repo_doc_summary
    assert "uv run pytest" in agents_md.read_text(encoding="utf-8")


def test_protected_self_root_guards_direct_edits_but_allows_worktree_and_reads(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.delenv("AMBIENT_AUTO_APPROVE", raising=False)
    live_repo = tmp_path / "live-ambient-talk"
    worktree = tmp_path / "worktree-feat"
    (live_repo / "src" / "ambient_talk").mkdir(parents=True)
    (live_repo / ".ambient-talk").mkdir(parents=True)
    (live_repo / "tests").mkdir(parents=True)
    (worktree / "src" / "ambient_talk").mkdir(parents=True)

    live_src = str(live_repo / "src" / "ambient_talk" / "config.py")
    live_cfg = str(live_repo / ".ambient-talk" / "config.toml")
    live_pyproj = str(live_repo / "pyproject.toml")
    live_agents = str(live_repo / "AGENTS.md")
    live_test = str(live_repo / "tests" / "test_sample.py")
    wt_src = str(worktree / "src" / "ambient_talk" / "config.py")

    # Without protected_self_root: backward-compatible auto-allow
    assert classify_tool_permission("Edit", {"file_path": live_src}).action == "allow"

    # With protected_self_root: direct edits to live app source/config require approval
    for path in (live_src, live_cfg, live_pyproj, live_agents):
        d = classify_tool_permission("Edit", {"file_path": path}, protected_self_root=live_repo)
        assert d.action == "ask", f"expected ask for {path}"
        assert "稼働中" in d.reason

    # Reads on live repo remain auto-allowed
    assert classify_tool_permission("Read", {"file_path": live_src}, protected_self_root=live_repo).action == "allow"
    # Edits to tests or an isolated git worktree remain auto-allowed
    assert classify_tool_permission("Edit", {"file_path": live_test}, protected_self_root=live_repo).action == "allow"
    assert classify_tool_permission("Edit", {"file_path": wt_src}, protected_self_root=live_repo).action == "allow"


def test_orchestrator_wires_protect_self_source_edits(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    other_proj = tmp_path / "other"
    other_proj.mkdir()

    # Default off for an arbitrary project
    orch_off = AmbientOrchestrator(
        _settings(),
        use_camera=False,
        use_mic=False,
        workspace_dir=ws,
        work_dir=other_proj,
    )
    assert orch_off.opus_manager.protected_self_root is None

    # Self repository enables protect_self_source_edits via .ambient-talk/config.toml
    self_repo = detect_project_root()
    orch_self = AmbientOrchestrator(
        _settings(),
        use_camera=False,
        use_mic=False,
        workspace_dir=ws,
        work_dir=self_repo,
    )
    assert orch_self.settings.protect_self_source_edits is True
    assert orch_self.opus_manager.protected_self_root == self_repo.resolve()
