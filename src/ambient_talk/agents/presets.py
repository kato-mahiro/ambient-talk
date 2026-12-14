"""Agent preset registry, user-defined agents.toml loader, CLI overrides, and preflight checks."""

from __future__ import annotations

import os
import shlex
import shutil
import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from ..config import Settings

BackendKind = Literal["claude", "acp"]


class AgentSelectionError(ValueError):
    """Raised when an unknown agent preset, malformed agents.toml, or missing executable is selected."""


@dataclass(frozen=True)
class AgentPreset:
    """Built-in or user-defined agent preset definition."""

    name: str
    backend: BackendKind
    executable: str = ""
    acp_command: str = ""
    description: str = ""
    default_model: str = ""
    trust_unverified: bool = False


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


def effective_acp_main_command(settings: Settings) -> str:
    """Return the ACP command used for the main conversational session."""
    return settings.acp_main_command.strip() or settings.acp_command.strip()


def effective_acp_sub_command(settings: Settings) -> str:
    """Return the ACP command used for background sub-agent tasks."""
    return settings.acp_sub_command.strip() or settings.acp_command.strip()


def list_agent_presets(custom_presets: dict[str, AgentPreset] | None = None) -> tuple[str, ...]:
    """Return supported agent preset names in display order (built-in + custom)."""
    names = list(AGENT_PRESETS.keys())
    for key in (custom_presets or {}):
        if key not in names:
            names.append(key)
    return tuple(names)


def _parse_agents_toml(path: Path, *, allow_trust: bool) -> dict[str, AgentPreset]:
    """Parse an `agents.toml` file into named `AgentPreset` entries."""
    try:
        if not path.is_file():
            return {}
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise AgentSelectionError(f"エージェント設定 {path} の読み込みに失敗しました: {exc}") from exc

    agents_table = raw.get("agents")
    if agents_table is None:
        return {}
    if not isinstance(agents_table, dict):
        raise AgentSelectionError(f"{path} の [agents] はテーブルである必要があります。")

    presets: dict[str, AgentPreset] = {}
    for raw_name, entry in agents_table.items():
        key = str(raw_name).strip().lower()
        if not key:
            continue
        if isinstance(entry, str):
            # Shorthand: agy = "agy acp"
            cmd = entry.strip()
            exe = _extract_executable(cmd)
            presets[key] = AgentPreset(
                name=key,
                backend="acp",
                executable=exe,
                acp_command=cmd,
                description=f"Custom ACP ({cmd})",
            )
            continue
        if not isinstance(entry, dict):
            raise AgentSelectionError(f"{path} の [agents.{raw_name}] はテーブルまたは文字列で指定してください。")

        raw_backend = str(entry.get("backend") or "acp").strip().lower()
        if raw_backend not in ("claude", "acp"):
            raise AgentSelectionError(
                f"{path} の [agents.{raw_name}].backend が不正です: {raw_backend!r}（claude または acp）"
            )
        backend: BackendKind = "claude" if raw_backend == "claude" else "acp"
        cmd = str(entry.get("command") or "").strip()
        exe = _extract_executable(cmd) if (backend == "acp" and cmd) else ("claude" if backend == "claude" else "")
        model = str(entry.get("model") or "").strip()
        desc = str(entry.get("description") or "").strip() or (f"Custom ACP ({cmd})" if cmd else f"Custom {backend}")
        trust = bool(entry.get("trust_unverified", False)) if allow_trust else False
        presets[key] = AgentPreset(
            name=key,
            backend=backend,
            executable=exe,
            acp_command=cmd,
            description=desc,
            default_model=model,
            trust_unverified=trust,
        )
    return presets


def load_custom_agent_presets(
    workspace_dir: Path | None = None,
    *,
    work_dir: Path | None = None,
) -> dict[str, AgentPreset]:
    """Load user-defined presets from `<workspace_dir>/agents.toml` (and optional project `.ambient-talk/agents.toml`).

    Security note: `trust_unverified = true` is honoured ONLY from the user's own global
    `<workspace_dir>/agents.toml`, never from a cloned repository's `.ambient-talk/agents.toml`.
    """
    merged: dict[str, AgentPreset] = {}
    if workspace_dir is not None:
        merged.update(_parse_agents_toml(workspace_dir / "agents.toml", allow_trust=True))
    if work_dir is not None:
        proj_presets = _parse_agents_toml(work_dir.resolve() / ".ambient-talk" / "agents.toml", allow_trust=False)
        merged.update(proj_presets)
    return merged


def _build_direct_acp_preset(command: str) -> AgentPreset:
    cmd = command.strip()
    exe = _extract_executable(cmd)
    exe_name = Path(exe).name
    return AgentPreset(
        name=exe_name,
        backend="acp",
        executable=exe,
        acp_command=cmd,
        description=f"Direct ACP ({cmd})",
    )


def resolve_agent_preset(
    name: str,
    *,
    custom_presets: dict[str, AgentPreset] | None = None,
) -> AgentPreset:
    """Resolve a preset name or direct ACP command string, or raise AgentSelectionError.

    Resolution order:
    1. Custom presets (`~/.ambient-talk/agents.toml` / `.ambient-talk/agents.toml`)
    2. Built-in presets (`claude`, `opencode`, `acp`)
    3. Explicit `acp:<command>` prefix (e.g. `acp:agy acp`)
    4. Direct command containing whitespace or path separator (e.g. `agy acp`, `gemini --acp`)
    """
    raw = (name or "").strip()
    key = raw.lower()
    if custom_presets and key in custom_presets:
        return custom_presets[key]
    preset = AGENT_PRESETS.get(key)
    if preset is not None:
        return preset

    if key.startswith("acp:"):
        direct_cmd = raw[4:].strip()
        if not direct_cmd:
            raise AgentSelectionError("acp: の後に ACP 起動コマンドを指定してください（例: acp:agy acp）。")
        return _build_direct_acp_preset(direct_cmd)

    if any(ch.isspace() for ch in raw) or "/" in raw or os.sep in raw:
        return _build_direct_acp_preset(raw)

    choices = ", ".join(list_agent_presets(custom_presets))
    raise AgentSelectionError(
        f"不明なエージェント名です: {name!r}（指定可能: {choices}、"
        'または "agy acp" のような ACP コマンド直接指定、~/.ambient-talk/agents.toml での定義）'
    )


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
    return Path(tokens[0]).name == Path(executable).name


def _resolve_acp_command(preset: AgentPreset, current_acp_command: str) -> str:
    if not preset.acp_command:
        return current_acp_command
    if (
        preset.executable
        and _command_matches_executable(current_acp_command, preset.executable)
        and preset.name in AGENT_PRESETS
    ):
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
    """Return a compact display label like `claude:sonnet`, `opencode:default`, or `acp(agy):default`."""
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


def effective_acp_main_model(settings: Settings) -> str:
    """Return the ACP model for main: `acp_main_model`, falling back to `acp_model` only when main & sub share the same ACP executable."""
    if settings.acp_main_model.strip():
        return settings.acp_main_model.strip()
    main_cmd = effective_acp_main_command(settings)
    sub_cmd = effective_acp_sub_command(settings)
    try:
        main_exe = Path(shlex.split(main_cmd)[0]).name if main_cmd else ""
        sub_exe = Path(shlex.split(sub_cmd)[0]).name if sub_cmd else ""
    except ValueError:
        main_exe, sub_exe = main_cmd, sub_cmd
    if main_exe == sub_exe:
        return settings.acp_model.strip()
    return ""


def describe_configured_agents(settings: Settings) -> tuple[str, str]:
    """Return `(main_label, sub_label)` for the given settings."""
    main_acp_model = effective_acp_main_model(settings)
    main_label = format_agent_label(
        backend=settings.main_backend,
        claude_model=settings.claude_main_model,
        acp_command=effective_acp_main_command(settings),
        acp_model=main_acp_model,
    )
    sub_label = format_agent_label(
        backend=settings.sub_backend,
        claude_model=settings.claude_sub_model,
        acp_command=effective_acp_sub_command(settings),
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
    trust_agent: bool = False,
    custom_presets: dict[str, AgentPreset] | None = None,
) -> Settings:
    """Return a copy of `settings` with CLI/config agent & model overrides applied.

    Precedence:
    - Main agent: `--main-agent` > `--agent` > `settings.main_backend`
    - Sub agent:  `--sub-agent`  > `--agent` > `settings.sub_backend`
    - Main model: `--model` > preset default_model > `claude_main_model` / `acp_main_model`
    - Sub model:  `--sub-model` > preset default_model > `claude_sub_model` / `acp_model`
    """
    updates: dict[str, object] = {}

    base_preset = resolve_agent_preset(agent, custom_presets=custom_presets) if agent else None
    main_preset = resolve_agent_preset(main_agent, custom_presets=custom_presets) if main_agent else base_preset
    sub_preset = resolve_agent_preset(sub_agent, custom_presets=custom_presets) if sub_agent else base_preset

    eff_main_backend = main_preset.backend if main_preset is not None else settings.main_backend.strip().lower()
    eff_sub_backend = sub_preset.backend if sub_preset is not None else settings.sub_backend.strip().lower()

    if main_preset is not None:
        updates["main_backend"] = main_preset.backend
    if sub_preset is not None:
        updates["sub_backend"] = sub_preset.backend

    # Resolve main & sub ACP commands independently (different ACP agents can be mixed freely).
    cur_main_cmd = effective_acp_main_command(settings)
    cur_sub_cmd = effective_acp_sub_command(settings)
    resolved_main_cmd: str | None = None
    resolved_sub_cmd: str | None = None
    main_exe_changed = False
    sub_exe_changed = False

    if main_preset is not None and main_preset.backend == "acp" and main_preset.acp_command:
        resolved_main_cmd = _resolve_acp_command(main_preset, cur_main_cmd)
        updates["acp_main_command"] = resolved_main_cmd
        main_exe_changed = not _command_matches_executable(cur_main_cmd, _extract_executable(resolved_main_cmd))
    if sub_preset is not None and sub_preset.backend == "acp" and sub_preset.acp_command:
        resolved_sub_cmd = _resolve_acp_command(sub_preset, cur_sub_cmd)
        updates["acp_sub_command"] = resolved_sub_cmd
        sub_exe_changed = not _command_matches_executable(cur_sub_cmd, _extract_executable(resolved_sub_cmd))

    # Keep `acp_command` aligned when only a single ACP command is active (backward compatibility).
    if resolved_main_cmd and resolved_sub_cmd:
        if resolved_main_cmd == resolved_sub_cmd:
            updates["acp_command"] = resolved_main_cmd
    elif resolved_main_cmd and eff_sub_backend != "acp":
        updates["acp_command"] = resolved_main_cmd
    elif resolved_sub_cmd and eff_main_backend != "acp":
        updates["acp_command"] = resolved_sub_cmd

    if trust_agent or any(
        p is not None and p.trust_unverified for p in (main_preset, sub_preset)
    ):
        updates["acp_trust_unverified_agent"] = True

    if model is not None and model.strip():
        cleaned = model.strip()
        if eff_main_backend == "acp":
            updates["acp_main_model"] = cleaned
        else:
            updates["claude_main_model"] = cleaned
    elif main_preset is not None and main_preset.default_model:
        if eff_main_backend == "acp":
            updates["acp_main_model"] = main_preset.default_model
        else:
            updates["claude_main_model"] = main_preset.default_model
    elif main_exe_changed:
        # Don't leak a different ACP agent's .env model (e.g. opencode-go/...) into agy/gemini.
        updates["acp_main_model"] = ""

    if sub_model is not None and sub_model.strip():
        cleaned = sub_model.strip()
        if eff_sub_backend == "acp":
            updates["acp_model"] = cleaned
        else:
            updates["claude_sub_model"] = cleaned
    elif sub_preset is not None and sub_preset.default_model:
        if eff_sub_backend == "acp":
            updates["acp_model"] = sub_preset.default_model
        else:
            updates["claude_sub_model"] = sub_preset.default_model
    elif sub_exe_changed:
        updates["acp_model"] = ""

    return settings.model_copy(update=updates) if updates else settings


def validate_agent_executables(
    settings: Settings,
    *,
    which: Callable[[str], str | None] = shutil.which,
    check_main: bool = True,
) -> None:
    """Ensure the executables required by the configured main/sub agents exist on PATH."""
    checked: set[tuple[str, str]] = set()
    targets: list[tuple[str, str, str]] = []
    if check_main:
        targets.append(("メインエージェント", settings.main_backend, effective_acp_main_command(settings)))
    targets.append(("裏エージェント", settings.sub_backend, effective_acp_sub_command(settings)))
    for role_label, raw_backend, acp_cmd in targets:
        backend = (raw_backend or "claude").strip().lower()
        if backend == "claude":
            exe = "claude"
            install_hint = "Claude Code CLI (`claude`) をインストールして PATH に通してください。"
        elif backend == "acp":
            exe = _extract_executable(acp_cmd)
            install_hint = (
                f"`{exe}` をインストールして PATH に通すか、ACP コマンド設定を見直してください。"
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
