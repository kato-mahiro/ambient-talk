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


def test_response_style_is_global_and_preserves_user_edits(tmp_path: Path) -> None:
    ws = tmp_path / "home-ws"
    proj_with_ignored = tmp_path / "proj-ignored"
    (proj_with_ignored / ".ambient-talk").mkdir(parents=True)
    (proj_with_ignored / ".ambient-talk" / "response.md").write_text(
        "# Ignored\nプロジェクト別の上書きは使われない。\n", encoding="utf-8"
    )

    # Global <workspace>/response.md is seeded automatically with hiragana guidance
    r_default = load_response_style(ws)
    assert (ws / "response.md").is_file()
    assert r_default.source == str(ws / "response.md")
    assert "ひらがな" in r_default.content

    # User edits to global response.md are preserved and never overridden by project files
    (ws / "response.md").write_text("# Global\n落ち着いた敬語でひらがなで話す。\n", encoding="utf-8")
    r_edited = load_response_style(ws)
    assert "落ち着いた敬語でひらがなで話す。" in r_edited.content
    assert r_edited.source == str(ws / "response.md")

    _, r_resolved, _ = resolve_layered_settings(_settings(), workspace_dir=ws, work_dir=proj_with_ignored)
    assert r_resolved.source == str(ws / "response.md")
    assert "プロジェクト別の上書き" not in r_resolved.content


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
protect_self_source_edits = true
barge_in_min_chars = 6
""".strip()
        + "\n",
        encoding="utf-8",
    )
    (cfg_dir / "project.md").write_text("必ず型ヒントを守ること。", encoding="utf-8")
    (cfg_dir / "subagent.md").write_text("旧ファイルは無視される。", encoding="utf-8")
    (proj / "CLAUDE.md").write_text("# My Repo\nPython CLI app.\n", encoding="utf-8")

    cfg = load_project_config(proj)
    assert cfg.agent == "opencode"
    assert cfg.model == "opencode-go/fast"
    assert cfg.test_command == "pytest -q"
    assert cfg.lint_command == "ruff check ."
    assert cfg.settings_overrides == {
        "agent_name": "ミカ",
        "wake_word": "ミカ",
        "protect_self_source_edits": True,
        "barge_in_min_chars": 6,
    }
    assert "型ヒント" in cfg.project_policy
    assert "Python CLI app." in cfg.repo_doc_summary
    assert ".ambient-talk/config.toml" in cfg.sources
    assert ".ambient-talk/project.md" in cfg.sources
    assert ".ambient-talk/subagent.md" not in cfg.sources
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
    (proj / "AGENTS.md").write_text("# Agents Guide\nUse dataclasses.\n", encoding="utf-8")

    s = _settings(agent_name="ミカ", agent_aliases="みか,ミカさん", wake_word="ミカ")
    assert collect_agent_call_names(s) == ["ミカ", "みか", "ミカさん"]

    resp = load_response_style(ws)
    pcfg = load_project_config(proj)

    main_prompt = compose_main_system_prompt(
        settings=s,
        workspace_dir=ws,
        work_dir=proj,
        response_style=resp,
        project=pcfg,
    )
    # Fixed protocol tags preserved, no hardcoded personal name or kanji-only style
    assert "<speak>" in main_prompt
    assert "<silent/>" in main_prompt
    assert "<dispatch_task" in main_prompt
    assert "漢字かな混じり" not in main_prompt
    assert "ドロシー" not in main_prompt
    assert "ドリー" not in main_prompt
    # Dynamic user-configured name injected
    assert "ミカ" in main_prompt
    assert "みか" in main_prompt
    # Global response style and Project policy (project.md) kept distinct
    assert f"応答方針・喋り方（{ws / 'response.md'}）" in main_prompt
    assert "話し方は丁寧語で1文にまとめる。" in main_prompt
    assert "プロジェクト方針 (.ambient-talk/project.md)" in main_prompt
    assert "変更時は必ずテストを回す。" in main_prompt
    assert "Use dataclasses." in main_prompt

    sub_extra = compose_subagent_extra_instructions(project=pcfg)
    assert "uv run pytest" in sub_extra
    assert "uv run ruff check ." in sub_extra
    assert "変更時は必ずテストを回す。" in sub_extra


def test_self_repo_config_and_orchestrator_wiring(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    self_repo = detect_project_root()
    self_cfg = load_project_config(self_repo)
    assert self_cfg.settings_overrides.get("protect_self_source_edits") is True
    assert ".ambient-talk/project.md" in self_cfg.sources

    orch = AmbientOrchestrator(
        _settings(),
        use_camera=False,
        use_mic=False,
        workspace_dir=ws,
        work_dir=self_repo,
    )
    assert orch.settings.protect_self_source_edits is True
    assert orch.get_status().response_style_source == str(ws / "response.md")
    assert "uv run pytest" in orch.opus_manager.extra_instructions

    parser = build_parser()
    args = parser.parse_args(["run", "--dir", str(self_repo), "--workspace", str(ws)])
    eff, _, _, resp, pcfg = resolve_cli_runtime(_settings(), args, validate_executables=False)
    assert eff.protect_self_source_edits is True
    assert resp.source == str(ws / "response.md")
    assert ".ambient-talk/project.md" in pcfg.sources


def test_bundled_markdown_prompts_and_subagent_guard_rendering(tmp_path: Path) -> None:
    from ambient_talk.agents.acp_session import (
        ACP_MAIN_NO_TOOLS_NOTE,
        ACP_MAIN_READONLY_TOOLS_NOTE,
    )
    from ambient_talk.agents.claude_tasks import OpusTaskManager
    from ambient_talk.agents.instructions import DEFAULT_RESPONSE_STYLE
    from ambient_talk.agents.protocol import (
        MAIN_SYSTEM_PROMPT,
        BackgroundTask,
    )
    from ambient_talk.prompts import load_prompt

    for name in (
        "main.md",
        "default_response.md",
        "acp_no_tools.md",
        "acp_readonly_tools.md",
        "subagent.md",
    ):
        assert load_prompt(name).strip(), f"empty bundled prompt: {name}"

    assert MAIN_SYSTEM_PROMPT == load_prompt("main.md")
    assert "<silent/>" in MAIN_SYSTEM_PROMPT
    assert DEFAULT_RESPONSE_STYLE == load_prompt("default_response.md")
    assert load_prompt("acp_no_tools.md").strip() in ACP_MAIN_NO_TOOLS_NOTE
    assert load_prompt("acp_readonly_tools.md").strip() in ACP_MAIN_READONLY_TOOLS_NOTE

    vault = tmp_path / "vault"
    mgr = OpusTaskManager(
        cwd=tmp_path,
        obsidian_vault_dir=str(vault),
        cli_bin="/usr/local/bin/ambient-talk",
        extra_instructions="テストを必ず実行すること。",
    )
    guard = mgr._build_guard(BackgroundTask(task_id="t01", goal="check", proactive=True))
    assert str(tmp_path.resolve()) in guard
    assert str(vault.resolve()) in guard
    assert "/usr/local/bin/ambient-talk db-recent" in guard
    assert "テストを必ず実行すること。" in guard
    assert "先回りの自律調査" in guard
    assert "{cwd_line}" not in guard
    assert "{obsidian_note}" not in guard
    assert "{cli_bin}" not in guard
