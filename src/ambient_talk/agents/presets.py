"""Agent preset registry, CLI override resolution, and executable preflight checks."""

from __future__ import annotations

import os
import shlex
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from ..config import Settings

BackendKind = Literal["claude", "acp"]


class AgentSelectionError(ValueError):
    """Raised when an unknown agent preset or missing executable is selected."""


@dataclass(frozen=True)
class AgentPreset:
    """Built-in agent preset definition."""

    name: str
    backend: BackendKind
    executable: str = ""
    acp_command: str = ""
    description: str = ""


AGENT_PRESETS: dict[str, AgentPreset] = {
    "claude": AgentPreset(
        name="claude",
        backend="claude",
        executable="claude",
        description="Claude Code CLI (claude)",
    ),
    "opencode": AgentPreset(
        name="opencode",
        backend="acp",
        executable="opencode",
        acp_command="opencode acp",
        description="OpenCode via ACP (opencode acp)",
    ),
    "acp": AgentPreset(
        name="acp",
        backend="acp",
        executable="",
        acp_command="",
        description="Generic ACP agent configured via ACP_COMMAND",
    ),
}


def list_agent_presets() -> tuple[str, ...]:
    """Return supported agent preset names in display order."""
    return tuple(AGENT_PRESETS.keys())


def resolve_agent_preset(name: str) -> AgentPreset:
    """Resolve a preset name (case-insensitive) or raise AgentSelectionError."""
    key = (name or "").strip().lower()
    preset = AGENT_PRESETS.get(key)
    if preset is None:
        choices = ", ".join(list_agent_presets())
        raise AgentSelectionError(
            f"不明なエージェント名です: {name!r}（指定可能: {choices}）"
        )
    return preset


def _extract_executable(command: str) -> str:
    try:
        tokens = shlex.split(command)
    except ValueError as exc:
        raise AgentSelectionError(f"エージェントコマンドの構文が不正です: {command!r} ({exc})") from exc
    if not tokens:
        raise AgentSelectionError("ACP エージェントのコマンド (ACP_COMMAND) が空です。")
    return tokens[0]


def _command_matches_executable(command: str, executable: str) -> bool:
    if not command.strip() or not executable:
        return False
    try:
        tokens = shlex.split(command)
    except ValueError:
        return False
    if not tokens:
        return False
    return Path(tokens[0]).name == executable


def _resolve_acp_command(preset: AgentPreset, current_acp_command: str) -> str:
    if not preset.acp_command:
        return current_acp_command
    if preset.executable and _command_matches_executable(current_acp_command, preset.executable):
        return current_acp_command
    return preset.acp_command


def _is_executable_available(executable: str, which: Callable[[str], str | None]) -> bool:
    if not executable:
        return False
    if "/" in executable or os.sep in executable:
        p = Path(executable).expanduser()
        return p.is_file() and os.access(p, os.X_OK)
    return which(executable) is not None


def format_agent_label(
    *,
    backend: str,
    claude_model: str,
    acp_command: str,
    acp_model: str,
) -> str:
    """Return a compact display label like `claude:sonnet` or `opencode:default`."""
    norm = (backend or "claude").strip().lower()
    if norm == "acp":
        try:
            exe = Path(shlex.split(acp_command)[0]).name if acp_command.strip() else "acp"
        except ValueError:
            exe = "acp"
        agent_name = "opencode" if exe.startswith("opencode") else f"acp({exe})"
        model = acp_model.strip() or "default"
        return f"{agent_name}:{model}"
    model = claude_model.strip() or "default"
    return f"claude:{model}"


def describe_configured_agents(settings: Settings) -> tuple[str, str]:
    """Return `(main_label, sub_label)` for the given settings."""
    main_acp_model = settings.acp_main_model.strip() or settings.acp_model.strip()
    main_label = format_agent_label(
        backend=settings.main_backend,
        claude_model=settings.claude_main_model,
        acp_command=settings.acp_command,
        acp_model=main_acp_model,
    )
    sub_label = format_agent_label(
        backend=settings.sub_backend,
        claude_model=settings.claude_sub_model,
        acp_command=settings.acp_command,
        acp_model=settings.acp_model,
    )
    return main_label, sub_label


def apply_agent_cli_overrides(
    settings: Settings,
    *,
    agent: str | None = None,
    main_agent: str | None = None,
    sub_agent: str | None = None,
    model: str | None = None,
    sub_model: str | None = None,
) -> Settings:
    """Return a copy of `settings` with CLI agent/model overrides applied.

    Precedence:
    - Main agent: `--main-agent` > `--agent` > `settings.main_backend`
    - Sub agent:  `--sub-agent`  > `--agent` > `settings.sub_backend`
    - Main model: `--model` updates `claude_main_model` or `acp_main_model` for the effective backend
    - Sub model:  `--sub-model` updates `claude_sub_model` or `acp_model` for the effective backend
    """
    updates: dict[str, object] = {}

    base_preset = resolve_agent_preset(agent) if agent else None
    main_preset = resolve_agent_preset(main_agent) if main_agent else base_preset
    sub_preset = resolve_agent_preset(sub_agent) if sub_agent else base_preset

    eff_main_backend = main_preset.backend if main_preset is not None else settings.main_backend.strip().lower()
    eff_sub_backend = sub_preset.backend if sub_preset is not None else settings.sub_backend.strip().lower()

    if main_preset is not None:
        updates["main_backend"] = main_preset.backend
    if sub_preset is not None:
        updates["sub_backend"] = sub_preset.backend

    # Resolve ACP command if an explicit ACP preset was chosen.
    acp_presets = [p for p in (main_preset, sub_preset) if p is not None and p.backend == "acp" and p.acp_command]
    if acp_presets:
        distinct = {p.acp_command for p in acp_presets}
        if len(distinct) > 1:
            names = ", ".join(p.name for p in acp_presets)
            raise AgentSelectionError(
                f"メインと裏で異なる ACP エージェント ({names}) の同時指定は現在サポートされていません。"
            )
        updates["acp_command"] = _resolve_acp_command(acp_presets[0], settings.acp_command)

    if model is not None and model.strip():
        cleaned = model.strip()
        if eff_main_backend == "acp":
            updates["acp_main_model"] = cleaned
        else:
            updates["claude_main_model"] = cleaned

    if sub_model is not None and sub_model.strip():
        cleaned = sub_model.strip()
        if eff_sub_backend == "acp":
            updates["acp_model"] = cleaned
        else:
            updates["claude_sub_model"] = cleaned

    return settings.model_copy(update=updates) if updates else settings


def validate_agent_executables(
    settings: Settings,
    *,
    which: Callable[[str], str | None] = shutil.which,
) -> None:
    """Ensure the executables required by the configured main/sub agents exist on PATH."""
    checked: set[tuple[str, str]] = set()
    targets = (
        ("メインエージェント", settings.main_backend),
        ("裏エージェント", settings.sub_backend),
    )
    for role_label, raw_backend in targets:
        backend = (raw_backend or "claude").strip().lower()
        if backend == "claude":
            exe = "claude"
            install_hint = "Claude Code CLI (`claude`) をインストールして PATH に通してください。"
        elif backend == "acp":
            exe = _extract_executable(settings.acp_command)
            install_hint = (
                f"`{exe}` をインストールして PATH に通すか、ACP_COMMAND を見直してください。"
            )
        else:
            choices = ", ".join(list_agent_presets())
            raise AgentSelectionError(
                f"{role_label}のバックエンド設定が不正です: {raw_backend!r}（指定可能: {choices}）"
            )

        key = (backend, exe)
        if key in checked:
            continue
        checked.add(key)

        if not _is_executable_available(exe, which):
            raise AgentSelectionError(
                f"{role_label} ({backend}) の実行ファイル '{exe}' が見つかりません。{install_hint}"
            )
