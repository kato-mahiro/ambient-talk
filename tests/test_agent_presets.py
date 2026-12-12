"""Tests for agent preset selection, CLI overrides, preflight checks, and status labels."""

from __future__ import annotations

import os
import stat
from pathlib import Path

import pytest

from ambient_talk.agents.presets import (
    AgentSelectionError,
    apply_agent_cli_overrides,
    describe_configured_agents,
    format_agent_label,
    list_agent_presets,
    resolve_agent_preset,
    validate_agent_executables,
)
from ambient_talk.cli import build_parser, main, resolve_cli_settings
from ambient_talk.config import Settings
from ambient_talk.runtime.orchestrator import AmbientOrchestrator


def _settings(**overrides: object) -> Settings:
    return Settings(_env_file=None, **overrides)  # type: ignore[arg-type]


def test_resolve_agent_preset_and_unknown_error() -> None:
    assert "claude" in list_agent_presets()
    assert "opencode" in list_agent_presets()

    assert resolve_agent_preset("claude").backend == "claude"
    assert resolve_agent_preset("  OPENCODE ").backend == "acp"
    assert resolve_agent_preset("opencode").acp_command == "opencode acp"
    assert resolve_agent_preset("acp").backend == "acp"

    with pytest.raises(AgentSelectionError) as exc_info:
        resolve_agent_preset("unknown-agent")
    msg = str(exc_info.value)
    assert "unknown-agent" in msg
    assert "claude" in msg and "opencode" in msg


def test_apply_agent_overrides_all_in_one_and_split() -> None:
    base = _settings(main_backend="claude", sub_backend="claude", acp_command="gemini --acp")

    # --agent opencode switches both main and sub to ACP with opencode command
    oc = apply_agent_cli_overrides(base, agent="opencode")
    assert oc.main_backend == "acp"
    assert oc.sub_backend == "acp"
    assert oc.acp_command == "opencode acp"

    # Existing custom opencode args are preserved
    base_custom_oc = _settings(acp_command="opencode acp --log-level debug")
    oc_custom = apply_agent_cli_overrides(base_custom_oc, agent="opencode")
    assert oc_custom.acp_command == "opencode acp --log-level debug"

    # --main-agent / --sub-agent override --agent individually
    mixed = apply_agent_cli_overrides(base, agent="claude", sub_agent="opencode")
    assert mixed.main_backend == "claude"
    assert mixed.sub_backend == "acp"
    assert mixed.acp_command == "opencode acp"

    mixed2 = apply_agent_cli_overrides(base, agent="opencode", main_agent="claude")
    assert mixed2.main_backend == "claude"
    assert mixed2.sub_backend == "acp"

    # --agent claude overrides ACP defaults from settings
    back_to_claude = apply_agent_cli_overrides(oc, agent="claude")
    assert back_to_claude.main_backend == "claude"
    assert back_to_claude.sub_backend == "claude"


def test_apply_model_overrides_follow_effective_backend() -> None:
    base = _settings(claude_main_model="sonnet", claude_sub_model="opus", acp_main_model="", acp_model="")

    # Claude main + OpenCode sub
    mixed = apply_agent_cli_overrides(
        base,
        main_agent="claude",
        sub_agent="opencode",
        model="haiku",
        sub_model="opencode-go/deepseek-v4.1-flash",
    )
    assert mixed.claude_main_model == "haiku"
    assert mixed.acp_model == "opencode-go/deepseek-v4.1-flash"
    assert mixed.acp_main_model == ""
    assert mixed.claude_sub_model == "opus"

    # Both OpenCode
    both_oc = apply_agent_cli_overrides(
        base,
        agent="opencode",
        model="opencode-go/fast",
        sub_model="opencode-go/deep",
    )
    assert both_oc.acp_main_model == "opencode-go/fast"
    assert both_oc.acp_model == "opencode-go/deep"
    assert both_oc.claude_main_model == "sonnet"
    assert both_oc.claude_sub_model == "opus"


def test_validate_agent_executables_reports_missing_binary(tmp_path: Path) -> None:
    s_claude = _settings(main_backend="claude", sub_backend="claude")
    validate_agent_executables(s_claude, which=lambda name: f"/usr/bin/{name}" if name == "claude" else None)

    with pytest.raises(AgentSelectionError) as exc_claude:
        validate_agent_executables(s_claude, which=lambda _name: None)
    assert "claude" in str(exc_claude.value)

    s_oc = _settings(main_backend="acp", sub_backend="acp", acp_command="opencode acp")
    validate_agent_executables(s_oc, which=lambda name: f"/usr/bin/{name}" if name == "opencode" else None)

    with pytest.raises(AgentSelectionError) as exc_oc:
        validate_agent_executables(s_oc, which=lambda _name: None)
    assert "opencode" in str(exc_oc.value)

    # Explicit executable path works without PATH lookup
    fake_bin = tmp_path / "custom-acp"
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_bin.chmod(fake_bin.stat().st_mode | stat.S_IEXEC)
    s_path = _settings(main_backend="acp", sub_backend="acp", acp_command=f"{fake_bin} --acp")
    validate_agent_executables(s_path, which=lambda _name: None)


def test_format_and_describe_agent_labels() -> None:
    assert format_agent_label(backend="claude", claude_model="sonnet", acp_command="", acp_model="") == "claude:sonnet"
    assert (
        format_agent_label(backend="acp", claude_model="", acp_command="opencode acp", acp_model="")
        == "opencode:default"
    )
    assert (
        format_agent_label(
            backend="acp",
            claude_model="",
            acp_command="opencode acp",
            acp_model="opencode-go/fast",
        )
        == "opencode:opencode-go/fast"
    )
    assert (
        format_agent_label(backend="acp", claude_model="", acp_command="gemini --acp", acp_model="")
        == "acp(gemini):default"
    )

    s = _settings(
        main_backend="claude",
        claude_main_model="haiku",
        sub_backend="acp",
        acp_command="opencode acp",
        acp_model="opencode-go/deep",
    )
    assert describe_configured_agents(s) == ("claude:haiku", "opencode:opencode-go/deep")


def test_cli_parser_and_error_exit(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    parser = build_parser()
    args = parser.parse_args(
        [
            "run",
            "--agent",
            "opencode",
            "--main-agent",
            "claude",
            "--model",
            "haiku",
            "--sub-model",
            "opencode-go/x",
        ]
    )
    resolved = resolve_cli_settings(_settings(), args, validate_executables=False)
    assert resolved.main_backend == "claude"
    assert resolved.claude_main_model == "haiku"
    assert resolved.sub_backend == "acp"
    assert resolved.acp_command == "opencode acp"
    assert resolved.acp_model == "opencode-go/x"

    # Unknown agent prints helpful message to stderr and exits 2
    monkeypatch.setattr("ambient_talk.cli.load_settings", _settings)
    with pytest.raises(SystemExit) as exit_unknown:
        main(["run", "--agent", "does-not-exist"])
    assert exit_unknown.value.code == 2
    assert "does-not-exist" in capsys.readouterr().err

    # Missing executable prints helpful message to stderr and exits 2
    monkeypatch.setattr("ambient_talk.agents.presets.shutil.which", lambda _name: None)
    with pytest.raises(SystemExit) as exit_missing:
        main(["run", "--agent", "opencode"])
    assert exit_missing.value.code == 2
    err = capsys.readouterr().err
    assert "opencode" in err


def test_orchestrator_status_exposes_agent_labels(tmp_path: Path) -> None:
    s_claude = _settings(
        main_backend="claude",
        claude_main_model="sonnet",
        sub_backend="claude",
        claude_sub_model="opus",
    )
    orch_claude = AmbientOrchestrator(
        s_claude,
        use_camera=False,
        use_mic=False,
        workspace_dir=tmp_path / "ws-claude",
    )
    snap_claude = orch_claude.get_status()
    assert snap_claude.main_agent_label == "claude:sonnet"
    assert snap_claude.sub_agent_label == "claude:opus"

    s_mixed = _settings(
        main_backend="acp",
        acp_command="opencode acp",
        acp_main_model="opencode-go/fast",
        sub_backend="claude",
        claude_sub_model="opus",
    )
    # Ensure OPENCODE_CONFIG_CONTENT is not set in env during this test
    old = os.environ.pop("OPENCODE_CONFIG_CONTENT", None)
    try:
        orch_mixed = AmbientOrchestrator(
            s_mixed,
            use_camera=False,
            use_mic=False,
            workspace_dir=tmp_path / "ws-mixed",
        )
    finally:
        if old is not None:
            os.environ["OPENCODE_CONFIG_CONTENT"] = old

    snap_mixed = orch_mixed.get_status()
    assert snap_mixed.main_agent_label == "opencode:opencode-go/fast"
    assert snap_mixed.sub_agent_label == "claude:opus"
