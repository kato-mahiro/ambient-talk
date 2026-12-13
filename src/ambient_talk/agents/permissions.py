"""Tool permission policy and voice approval parsing for Claude background agents."""

from __future__ import annotations

import asyncio
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

PermissionAction = Literal["allow", "ask", "deny"]


@dataclass
class PermissionDecision:
    action: PermissionAction
    reason: str
    spoken_summary: str
    detail: str


@dataclass
class PermissionRequest:
    request_id: str
    task_id: str
    tool_name: str
    tool_input: dict[str, Any]
    reason: str
    spoken_summary: str
    detail: str
    future: asyncio.Future[bool] = field(repr=False)
    task_goal: str = ""


# Hard-blocked catastrophic commands (never allow even with prompt)
_HARD_DENY_BASH_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\brm\s+-[a-zA-Z]*[rf][a-zA-Z]*\s+(/($|\s|/\*)|~($|\s|/)|\$HOME($|\s|/))"), "ルートまたはホーム全体の削除は禁止されています"),
    (re.compile(r"\bmkfs(\.\w+)?\b"), "ディスクフォーマットコマンドは禁止されています"),
    (re.compile(r"\bdd\b.*\bof=/dev/(sd|nvme|vd|hd|mmcblk)"), "ブロックデバイスへの直接書き込みは禁止されています"),
    (re.compile(r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:"), "フォークボムは禁止されています"),
    (re.compile(r"\bchmod\s+(-R\s+)?777\s+/($|\s)"), "ルート権限の破壊的変更は禁止されています"),
    (re.compile(r"/usr/share/omarchy/"), "omarchy システム領域の変更は禁止されています"),
]

# Commands that require voice or TUI approval (deletion, sudo/system, external send)
_ASK_BASH_PATTERNS: list[tuple[re.Pattern[str], str, str]] = [
    (re.compile(r"\b(sudo|su|doas)\b"), "管理者権限コマンド", "管理者権限でコマンドを実行してもいい？"),
    (re.compile(r"\b(reboot|shutdown|poweroff|halt|systemctl)\b"), "システム制御コマンド", "システム設定や電源に関わるコマンドを実行してもいい？"),
    (re.compile(r"\b(pacman|yay|paru|apt|dnf)\b"), "パッケージ管理操作", "パッケージのインストールや更新を実行してもいい？"),
    (re.compile(r"\b(rm|rmdir|unlink|shred)\b"), "ファイル削除コマンド", "ファイルを削除するコマンドを実行してもいい？"),
    (re.compile(r"\bgit\s+(push|reset\s+--hard|clean|branch\s+-D)\b"), "Git の送信または破壊的操作", "Git のプッシュや取り消し操作を実行してもいい？"),
    (re.compile(r"\b(kill|pkill|killall)\b"), "プロセス終了コマンド", "実行中のプロセスを終了してもいい？"),
    (re.compile(r"\b(ssh|scp|rsync)\b"), "リモート接続・転送", "外部ホストへの接続や転送を実行してもいい？"),
    (re.compile(r"\bgh\s+(pr|issue|release)\s+(create|close|delete|merge|comment|edit)\b"), "GitHub への外部投稿・変更", "GitHub 上の操作を実行してもいい？"),
    (re.compile(r"\bcurl\b.*(-X\s*(POST|PUT|PATCH|DELETE)|--request\s+(POST|PUT|PATCH|DELETE)|--data|-d\b|-F\b|--upload-file)"), "外部への HTTP 送信", "外部サーバーへデータを送信してもいい？"),
    (re.compile(r"\b(npm|uv|cargo|gem)\s+publish\b|\btwine\s+upload\b"), "パッケージ公開", "パッケージを外部に公開してもいい？"),
    (re.compile(r"\b(drop\s+table|drop\s+database|truncate\s+table|delete\s+from)\b", re.IGNORECASE), "データベース削除操作", "データベースのデータを削除してもいい？"),
    (re.compile(r"\bdocker\s+(rm|rmi|system\s+prune|compose\s+down)\b"), "Docker コンテナ削除・停止", "Docker コンテナの停止や削除を実行してもいい？"),
    (re.compile(r"\b(chmod|chown)\b"), "権限・所有者の変更", "ファイルの権限を変更してもいい？"),
]

_SENSITIVE_WRITE_PATHS: tuple[str, ...] = (
    "/etc/",
    "/usr/",
    "/boot/",
    "/var/lib/",
    "/.ssh/",
    "/.gnupg/",
    "/.config/systemd/",
)

_HARD_DENY_WRITE_PATHS: tuple[str, ...] = (
    "/usr/share/omarchy/",
)

_AUTO_ALLOW_TOOLS: frozenset[str] = frozenset(
    {
        "Read",
        "Glob",
        "Grep",
        "LS",
        "WebSearch",
        "WebFetch",
        "TodoWrite",
        "TodoRead",
        "Task",
        "Agent",
        "Skill",
        "ToolSearch",
        "ListMcpResourcesTool",
        "ReadMcpResourceTool",
    }
)

_WRITE_TOOLS: frozenset[str] = frozenset({"Edit", "Write", "MultiEdit", "NotebookEdit"})

_READ_ONLY_MCP_HINTS = ("get", "read", "list", "search", "find", "fetch", "query", "view", "show", "status")


def _normalize_path(raw_path: str) -> str:
    if not raw_path:
        return ""
    return os.path.abspath(os.path.expanduser(raw_path))


def _short_label(text: str, limit: int = 80) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


_SELF_PROTECTED_REL_PREFIXES: tuple[str, ...] = (
    "src/ambient_talk/",
    ".ambient-talk/",
)
_SELF_PROTECTED_REL_FILES: frozenset[str] = frozenset(
    {
        "pyproject.toml",
        "AGENTS.md",
    }
)


def _is_protected_self_path(norm_path: str, protected_self_root: str | Path | None) -> bool:
    """Return True when `norm_path` points to a protected file inside the running ambient-talk repo."""
    if not norm_path or protected_self_root is None:
        return False
    try:
        target = Path(norm_path).resolve()
        root = Path(os.path.abspath(os.path.expanduser(str(protected_self_root)))).resolve()
        rel = target.relative_to(root).as_posix()
    except ValueError:
        return False
    if rel in _SELF_PROTECTED_REL_FILES:
        return True
    return any(rel.startswith(prefix) for prefix in _SELF_PROTECTED_REL_PREFIXES)


def classify_tool_permission(
    tool_name: str,
    tool_input: dict[str, Any],
    *,
    protected_self_root: str | Path | None = None,
) -> PermissionDecision:
    """Classify whether a Claude/ACP sub-agent tool call is auto-allowed, asks user, or is hard-denied.

    Policy (per user preference):
    - Auto-allow normal reads, normal edits (Obsidian/projects/home), and normal safe Bash commands.
    - Ask user (voice + TUI) for deletion, sudo/system control, external sending, and sensitive files.
    - When `protected_self_root` is provided, also ask before directly editing running ambient-talk
      source/config files under that root (worktrees outside that root remain unaffected).
    - Hard-deny catastrophic destructive operations (rm -rf /, disk wipe, /usr/share/omarchy/).
    - When AMBIENT_AUTO_APPROVE=true, any "ask" decision is converted to "allow" (hard-deny remains active).
    """
    decision = _classify_tool_permission_inner(
        tool_name, tool_input, protected_self_root=protected_self_root
    )
    if decision.action == "ask" and os.environ.get("AMBIENT_AUTO_APPROVE", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    ):
        return PermissionDecision("allow", f"auto-approved: {decision.reason}", "", decision.detail)
    return decision


def _classify_tool_permission_inner(
    tool_name: str,
    tool_input: dict[str, Any],
    *,
    protected_self_root: str | Path | None = None,
) -> PermissionDecision:
    if tool_name in _AUTO_ALLOW_TOOLS:
        return PermissionDecision("allow", "read-only/internal tool", "", tool_name)

    if tool_name == "Bash":
        cmd = str(tool_input.get("command", "")).strip()
        detail = f"Bash: {_short_label(cmd, 120)}"
        for pat, reason in _HARD_DENY_BASH_PATTERNS:
            if pat.search(cmd):
                return PermissionDecision("deny", reason, reason, detail)
        for pat, reason, spoken in _ASK_BASH_PATTERNS:
            if pat.search(cmd):
                return PermissionDecision("ask", reason, spoken, detail)
        return PermissionDecision("allow", "standard bash command", "", detail)

    if tool_name in _WRITE_TOOLS:
        raw_path = str(tool_input.get("file_path") or tool_input.get("notebook_path") or "")
        norm = _normalize_path(raw_path)
        fname = Path(norm).name if norm else raw_path
        detail = f"{tool_name}: {raw_path}"

        for blocked in _HARD_DENY_WRITE_PATHS:
            if blocked in norm:
                return PermissionDecision("deny", f"{blocked} 配下の変更は禁止されています", "", detail)

        # Protect .env secrets (but allow .env.example / .env.sample)
        if fname == ".env" or (fname.startswith(".env.") and fname not in (".env.example", ".env.sample")):
            return PermissionDecision(
                "ask",
                "機密設定ファイル(.env)の編集",
                f"{fname} ファイルを書き換えてもいい？",
                detail,
            )

        for sens in _SENSITIVE_WRITE_PATHS:
            if sens in norm:
                return PermissionDecision(
                    "ask",
                    "システムまたは重要設定ファイルの編集",
                    f"重要な設定ファイル {fname} を書き換えてもいい？",
                    detail,
                )

        if _is_protected_self_path(norm, protected_self_root):
            return PermissionDecision(
                "ask",
                "稼働中の ambient-talk 本体ファイルの直接編集",
                f"稼働中の本体ファイル {fname} を直接書き換えてもいい？",
                detail,
            )

        return PermissionDecision("allow", "standard file edit", "", detail)

    # Unknown / MCP tool: auto-allow obvious read-only verbs, ask otherwise
    lower_name = tool_name.lower()
    if any(hint in lower_name for hint in _READ_ONLY_MCP_HINTS):
        return PermissionDecision("allow", "read-only external tool", "", tool_name)

    if tool_name == "acp:execute":
        spoken = "すくりぷとを じっこう しても いい？"
    elif tool_name.startswith("acp:") or len(tool_name) > 20 or " " in tool_name:
        spoken = "がいぶ つーるを じっこう しても いい？"
    else:
        spoken = f"{tool_name} つーるを じっこう しても いい？"

    return PermissionDecision(
        "ask",
        f"外部ツール実行 ({tool_name})",
        spoken,
        f"{tool_name}: {_short_label(str(tool_input), 100)}",
    )


# Fast-path voice approval parsing (clear short yes/no utterances)
_DENY_RE = re.compile(
    r"(だめ|ダメ|駄目|やめて|やめといて|やめよう|拒否|キャンセル|いいえ|いやだ|いや[、。！]?$|ストップ|中止|しないで|却下|ノー|no\b|cancel\b|deny\b|stop\b)",
    re.IGNORECASE,
)
_ALLOW_RE = re.compile(
    r"(いいよ|いいですよ|いいです|許可|オッケー|おっけー|オーケー|ok\b|okay\b|お願い|やって|実行して|承認|はい[、。！]?$|うん[、。！]?$|オッケ|大丈夫|どうぞ|yes\b|allow\b|approve\b)",
    re.IGNORECASE,
)


def parse_voice_approval(text: str) -> Literal["allow", "deny"] | None:
    """Parse a clear, short spoken approval or denial while a permission prompt is active.

    Returns None for questions or ambiguous utterances so they fall through to Claude.
    """
    cleaned = re.sub(r"\s+", "", text).strip()
    if not cleaned:
        return None
    # Questions should go to Claude instead of triggering fast-path allow
    if cleaned.endswith(("?", "？", "の", "か")) and not _DENY_RE.search(cleaned):
        return None
    # Deny always takes precedence if present
    if _DENY_RE.search(cleaned):
        return "deny"
    # Allow only for concise utterances to avoid accidental triggers inside long sentences
    if len(cleaned) <= 20 and _ALLOW_RE.search(cleaned):
        return "allow"
    return None
