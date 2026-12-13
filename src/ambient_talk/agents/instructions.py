"""Instruction & project config loader: Protocol + Response Style (response.md) + Project Policy (project.md).

Design:
1. Protocol layer (fixed in code): machine tags (<speak>, <silent/>, <dispatch_task>, etc.)
   that the runtime parser relies on.
2. Response style (`response.md` — how the agent talks & reacts):
   - Project override: `<work_dir>/.ambient-talk/response.md` (used if present)
   - Default fallback: `<workspace_dir>/response.md` (default `~/.ambient-talk/response.md`, seeded on first run)
3. Project policy (`project.md` + `config.toml` — how to work in this project):
   - `<work_dir>/.ambient-talk/project.md` (independent from response style)
   - `<work_dir>/.ambient-talk/subagent.md` (optional extra guidance for background agents)
   - `<work_dir>/.ambient-talk/config.toml` (optional project defaults for agent/model/test/lint/safe settings)
   - Existing `CLAUDE.md` / `AGENTS.md` in `<work_dir>` are also respected automatically.

Settings precedence:
    CLI flags > Project config (.ambient-talk/config.toml) > Global .env / env vars > Defaults
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config import Settings
from .presets import apply_agent_cli_overrides, load_custom_agent_presets
from .protocol import DIRECT_SYSTEM_PROMPT, MAIN_SYSTEM_PROMPT

# Safe runtime setting keys that a project `.ambient-talk/config.toml` is allowed to override.
# Secrets, API keys, DB credentials, and unsafe ACP trust flags are excluded.
ALLOWED_PROJECT_SETTING_KEYS: frozenset[str] = frozenset(
    {
        "agent_name",
        "agent_aliases",
        "wake_word",
        "use_jev",
        "active_timeout_seconds",
        "address_threshold",
        "turn_complete_threshold",
        "barge_in_threshold",
        "proactive_threshold",
        "barge_in_on_owner_mouth",
        "barge_in_min_chars",
        "barge_in_long_chars",
        "barge_in_grace_sec",
        "barge_in_ignore_backchannel",
        "skip_backchannel_tts",
        "stt_endpoint_hold_sec",
        "stt_speak_quiet_sec",
        "subagent_confirm_before_start",
        "subagent_confirm_on_self_modify",
        "subagent_confirm_before_stop",
        "protect_self_source_edits",
        "report_offer_enabled",
        "report_offer_silence_sec",
        "acp_main_readonly_tools_enabled",
    }
)

_MAX_INSTRUCTION_CHARS = 4000
_MAX_REPO_DOC_CHARS = 1800

DEFAULT_RESPONSE_STYLE = """# 応答方針（喋り方・反応スタイル）

このファイルは、エージェントの話し方や反応の仕方を定義します（デフォルト: `~/.ambient-talk/response.md`）。
特定のプロジェクトだけ喋り方を変えたい場合は、そのプロジェクト内に `.ambient-talk/response.md` を置くと上書きされます。

- 自然な日本語の話し言葉で、1〜2 文に簡潔にまとめる。
- 呼びかけ・質問・直前会話の続きには素直に応答し、独り言や周囲の雑談は静かに聞き流す。
- 調査・ファイル操作・実装など手を動かす依頼は裏エージェントへ委譲し、完了したら要点をわかりやすく報告する。
"""


class ProjectConfigError(ValueError):
    """Raised when `.ambient-talk/config.toml` is malformed or contains invalid keys."""


@dataclass(frozen=True)
class ResponseStyle:
    content: str
    source: str  # path or "builtin"
    is_project_override: bool = False


@dataclass(frozen=True)
class ProjectConfig:
    work_dir: Path
    agent: str | None = None
    main_agent: str | None = None
    sub_agent: str | None = None
    model: str | None = None
    sub_model: str | None = None
    test_command: str = ""
    lint_command: str = ""
    settings_overrides: dict[str, Any] = field(default_factory=dict)
    project_policy: str = ""
    subagent_policy: str = ""
    repo_doc_summary: str = ""
    sources: tuple[str, ...] = ()


def _trim_text(text: str, limit: int) -> str:
    cleaned = text.strip()
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: limit - 20].rstrip() + "\n...(以下省略)"


def _read_text_if_exists(path: Path, *, limit: int) -> str:
    try:
        if not path.is_file():
            return ""
        return _trim_text(path.read_text(encoding="utf-8"), limit)
    except OSError:
        return ""


def _parse_safe_settings_table(raw_table: Any, *, source_label: str) -> dict[str, Any]:
    if raw_table is None:
        return {}
    if not isinstance(raw_table, dict):
        raise ProjectConfigError(f"{source_label} の [settings] はテーブルである必要があります。")
    out: dict[str, Any] = {}
    for key, val in raw_table.items():
        if key not in ALLOWED_PROJECT_SETTING_KEYS:
            raise ProjectConfigError(
                f"{source_label} の [settings] で許可されていないキーです: {key!r}"
            )
        out[key] = val
    return out


def ensure_default_response_style(workspace_dir: Path) -> Path:
    """Ensure `<workspace_dir>/response.md` exists (never overwrites user edits)."""
    dest = workspace_dir / "response.md"
    try:
        workspace_dir.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            dest.write_text(DEFAULT_RESPONSE_STYLE.strip() + "\n", encoding="utf-8")
    except OSError:
        pass
    return dest


def load_response_style(workspace_dir: Path, work_dir: Path) -> ResponseStyle:
    """Load response style (`response.md`): project `.ambient-talk/response.md` > default `<workspace>/response.md`."""
    default_path = ensure_default_response_style(workspace_dir)

    project_resp = work_dir.resolve() / ".ambient-talk" / "response.md"
    proj_text = _read_text_if_exists(project_resp, limit=_MAX_INSTRUCTION_CHARS)
    if proj_text:
        return ResponseStyle(
            content=proj_text,
            source=str(project_resp),
            is_project_override=True,
        )

    default_text = _read_text_if_exists(default_path, limit=_MAX_INSTRUCTION_CHARS)
    if default_text:
        return ResponseStyle(
            content=default_text,
            source=str(default_path),
            is_project_override=False,
        )

    return ResponseStyle(
        content=DEFAULT_RESPONSE_STYLE.strip(),
        source="builtin",
        is_project_override=False,
    )


def load_project_config(work_dir: Path) -> ProjectConfig:
    """Load project-local `.ambient-talk/config.toml`, `project.md`, `subagent.md`, and CLAUDE.md/AGENTS.md."""
    root = work_dir.resolve()
    cfg_dir = root / ".ambient-talk"
    toml_path = cfg_dir / "config.toml"
    sources: list[str] = []

    agent: str | None = None
    main_agent: str | None = None
    sub_agent: str | None = None
    model: str | None = None
    sub_model: str | None = None
    test_command = ""
    lint_command = ""
    settings_overrides: dict[str, Any] = {}

    if toml_path.is_file():
        try:
            raw = tomllib.loads(toml_path.read_text(encoding="utf-8"))
        except (OSError, tomllib.TOMLDecodeError) as exc:
            raise ProjectConfigError(
                f"プロジェクト設定 {toml_path} の読み込みに失敗しました: {exc}"
            ) from exc

        def _opt_str(key_name: str) -> str | None:
            val = raw.get(key_name)
            if val is None:
                return None
            if not isinstance(val, str):
                raise ProjectConfigError(
                    f"{toml_path} の '{key_name}' は文字列で指定してください。"
                )
            return val.strip() or None

        agent = _opt_str("agent")
        main_agent = _opt_str("main_agent")
        sub_agent = _opt_str("sub_agent")
        model = _opt_str("model")
        sub_model = _opt_str("sub_model")
        test_command = _opt_str("test_command") or ""
        lint_command = _opt_str("lint_command") or ""
        settings_overrides = _parse_safe_settings_table(
            raw.get("settings"), source_label=str(toml_path)
        )
        sources.append(".ambient-talk/config.toml")

    project_policy_path = cfg_dir / "project.md"
    project_policy = _read_text_if_exists(project_policy_path, limit=_MAX_INSTRUCTION_CHARS)
    if project_policy:
        sources.append(".ambient-talk/project.md")

    subagent_path = cfg_dir / "subagent.md"
    subagent_policy = _read_text_if_exists(subagent_path, limit=_MAX_INSTRUCTION_CHARS)
    if subagent_policy:
        sources.append(".ambient-talk/subagent.md")

    repo_doc_summary = ""
    for doc_name in ("AGENTS.md", "CLAUDE.md"):
        doc_path = root / doc_name
        text = _read_text_if_exists(doc_path, limit=_MAX_REPO_DOC_CHARS)
        if text:
            repo_doc_summary = f"[{doc_name}]\n{text}"
            sources.append(doc_name)
            break

    return ProjectConfig(
        work_dir=root,
        agent=agent,
        main_agent=main_agent,
        sub_agent=sub_agent,
        model=model,
        sub_model=sub_model,
        test_command=test_command,
        lint_command=lint_command,
        settings_overrides=settings_overrides,
        project_policy=project_policy,
        subagent_policy=subagent_policy,
        repo_doc_summary=repo_doc_summary,
        sources=tuple(sources),
    )


def resolve_layered_settings(
    base_settings: Settings,
    *,
    workspace_dir: Path,
    work_dir: Path,
    cli_agent: str | None = None,
    cli_main_agent: str | None = None,
    cli_sub_agent: str | None = None,
    cli_model: str | None = None,
    cli_sub_model: str | None = None,
    cli_trust_agent: bool = False,
) -> tuple[Settings, ResponseStyle, ProjectConfig]:
    """Merge settings with strict precedence: CLI > Project config > .env / defaults."""
    project_cfg = load_project_config(work_dir)
    response_style = load_response_style(workspace_dir, work_dir)
    custom_presets = load_custom_agent_presets(workspace_dir, work_dir=work_dir)

    settings = (
        base_settings.model_copy(update=project_cfg.settings_overrides)
        if project_cfg.settings_overrides
        else base_settings
    )

    if any(
        (
            project_cfg.agent,
            project_cfg.main_agent,
            project_cfg.sub_agent,
            project_cfg.model,
            project_cfg.sub_model,
        )
    ):
        settings = apply_agent_cli_overrides(
            settings,
            agent=project_cfg.agent,
            main_agent=project_cfg.main_agent,
            sub_agent=project_cfg.sub_agent,
            model=project_cfg.model,
            sub_model=project_cfg.sub_model,
            custom_presets=custom_presets,
        )

    if any((cli_agent, cli_main_agent, cli_sub_agent, cli_model, cli_sub_model, cli_trust_agent)):
        settings = apply_agent_cli_overrides(
            settings,
            agent=cli_agent,
            main_agent=cli_main_agent,
            sub_agent=cli_sub_agent,
            model=cli_model,
            sub_model=cli_sub_model,
            trust_agent=cli_trust_agent,
            custom_presets=custom_presets,
        )

    return settings, response_style, project_cfg


def collect_agent_call_names(settings: Settings) -> list[str]:
    """Return deduplicated non-empty agent name / aliases / wake word from settings."""
    raw_items: list[str] = [settings.agent_name]
    raw_items.extend(settings.agent_aliases.split(","))
    raw_items.append(settings.wake_word)
    out: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        cleaned = item.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            out.append(cleaned)
    return out


def compose_main_system_prompt(
    *,
    settings: Settings,
    use_jev: bool,
    workspace_dir: Path,
    work_dir: Path,
    response_style: ResponseStyle,
    project: ProjectConfig,
) -> str:
    """Compose the main-session prompt: Protocol + Identity + Response Style + Project Policy."""
    # Layer 1: fixed runtime protocol
    protocol_block = MAIN_SYSTEM_PROMPT if use_jev else DIRECT_SYSTEM_PROMPT
    parts: list[str] = [protocol_block.rstrip()]

    # Dynamic identity from user settings (no hardcoded personal agent names)
    call_names = collect_agent_call_names(settings)
    aliases_txt = "・".join(f"「{n}」" for n in call_names) if call_names else f"「{settings.agent_name}」"
    wake_note = f"（呼び名: {settings.wake_word}）" if settings.wake_word.strip() else ""
    parts.append(
        "\n【エージェント設定】\n"
        f"- 名前: {settings.agent_name}{wake_note}\n"
        f"- 呼びかけ名: {aliases_txt} で呼ばれたら自分への呼びかけとして応答してください。"
    )

    # Layer 2: response style (how to talk / react)
    if response_style.content:
        scope = "プロジェクト固有" if response_style.is_project_override else "デフォルト"
        parts.append(
            f"\n【応答方針・喋り方（{scope}: {response_style.source}）】\n"
            "以下の喋り方・反応方針に従いつつ、上記のプロトコルタグ規約（<speak> 等）は必ず厳守してください。\n"
            f"{response_style.content}"
        )

    # Layer 3: target project folder & project policy (how to work in this project)
    proj_lines = [
        "\n【現在の作業フォルダ・プロジェクト設定】",
        f"- 作業対象ディレクトリ: {work_dir}",
        f"- 状態・共通メモワークスペース: {workspace_dir}",
    ]
    if project.test_command:
        proj_lines.append(f"- プロジェクトのテストコマンド: `{project.test_command}`")
    if project.lint_command:
        proj_lines.append(f"- プロジェクトの lint コマンド: `{project.lint_command}`")
    proj_lines.append(
        "※コードの確認・調査・編集・コマンド実行は原則としてこの作業対象ディレクトリを基準に行ってください。"
    )
    parts.append("\n".join(proj_lines))

    if project.project_policy:
        parts.append(
            f"\n【プロジェクト方針 (.ambient-talk/project.md)】\n{project.project_policy}"
        )

    if project.repo_doc_summary and work_dir.resolve() != workspace_dir.resolve():
        parts.append(f"\n【プロジェクト概要メモ（抜粋）】\n{project.repo_doc_summary}")

    return "\n".join(parts).strip() + "\n"


def compose_subagent_extra_instructions(*, project: ProjectConfig) -> str:
    """Compose project policy guidance appended to the background sub-agent guard."""
    blocks: list[str] = []

    cmd_lines: list[str] = []
    if project.test_command:
        cmd_lines.append(f"- テストコマンド: {project.test_command}")
    if project.lint_command:
        cmd_lines.append(f"- lint コマンド: {project.lint_command}")
    if cmd_lines:
        blocks.append("【プロジェクト検証コマンド】\n" + "\n".join(cmd_lines))

    if project.project_policy:
        blocks.append(f"【プロジェクト方針 (.ambient-talk/project.md)】\n{project.project_policy}")
    if project.subagent_policy:
        blocks.append(f"【裏エージェント追加指示 (.ambient-talk/subagent.md)】\n{project.subagent_policy}")

    return "\n\n".join(blocks).strip()
