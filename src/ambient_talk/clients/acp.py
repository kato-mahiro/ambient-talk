"""Generic ACP (Agent Client Protocol) backend for background tasks.

Speaks newline-delimited JSON-RPC 2.0 over the agent's stdio:
``initialize`` -> ``session/new`` -> (optional ``session/set_config_option`` for the model)
-> ``session/prompt``. Streaming text arrives as ``session/update`` notifications and
tool approvals as ``session/request_permission`` requests, which are routed through the
same host policy + voice/TUI approval used by the Claude backend.

Safety model (an ACP agent may run tools without ever asking):
1. For OpenCode, a per-process ``OPENCODE_CONFIG_CONTENT`` turns every action into ``ask``
   (the user's global config is never touched). ``opencode acp`` runs a private server
   child that inherits this env; ``--server`` (shared/remote server) is refused.
2. Agents we cannot force into ask-mode are refused unless explicitly trusted.
3. Runtime guard: if a tool call that the host policy would *not* auto-allow starts running
   without an approved permission request, the task is cancelled and killed immediately.
"""

from __future__ import annotations

import asyncio
import fnmatch
import json
import os
import shlex
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from .claude import (
    _STREAM_LIMIT,
    BackgroundTask,
    ClaudeTurnResult,
    OpusTaskManager,
    SpeakStreamParser,
    build_turn_result,
    extract_speak_segments,
    _drain_stderr,
    _kill_process,
    _stderr_tail,
)
from .permissions import PermissionRequest, classify_tool_permission

ACP_PROTOCOL_VERSION = 1

# Model aliases the main session emits for the Claude backend; they mean "use the ACP default".
_CLAUDE_ALIASES = frozenset({"", "opus", "sonnet", "haiku", "default", "fable"})

# Tool kinds (ACP ToolKind) that cannot change anything on their own.
_READ_ONLY_KINDS = frozenset({"read", "search", "think", "fetch", "switch_mode"})


class AcpUnsafeConfigError(RuntimeError):
    """Raised when the configured ACP agent cannot be put into a safe (ask) mode."""


def _is_opencode(argv: list[str]) -> bool:
    return bool(argv) and Path(argv[0]).name.startswith("opencode")


# Secrets that must stay unreadable/unwritable even though everything else becomes "ask"
# (mirrors the usual OpenCode deny list; the host policy would auto-allow plain reads).
_SECRET_GLOBS: tuple[str, ...] = (
    "*.env",
    "*.env.*",
    "*.pem",
    "*.key",
    "*id_rsa*",
    "*id_ed25519*",
    "*/.ssh/*",
    "*/.gnupg/*",
    "*/.claude/*",
    "*/.config/dorothy/*",
)


def opencode_ask_config() -> dict[str, Any]:
    """OpenCode v2 config overlay: every action asks the client, so the host decides.

    OpenCode v2.4.5 uses singular ``permission`` (map of tool -> ``ask``/``allow``/``deny``
    or per-glob map). Setting ``"*": "ask"`` forces ``session/request_permission`` for all
    tools, while secret globs are explicitly denied (``.env.example`` stays readable).
    """
    secret_map: dict[str, str] = {glob: "deny" for glob in _SECRET_GLOBS}
    return {
        "permission": {
            "*": "ask",
            "read": {**secret_map, "*": "ask", "*.env.example": "allow"},
            "edit": {**secret_map, "*": "ask"},
        }
    }


def opencode_no_tools_config() -> dict[str, Any]:
    """Overlay for the conversational main session: it must never run tools at all."""
    return {"permission": {"*": "deny"}}


# Read-only tool names OpenCode may run on its own in the main session (no approval prompt):
# read, grep, glob, list, webfetch (see opencode_readonly_tools_config).
def opencode_readonly_tools_config() -> dict[str, Any]:
    """Overlay for the conversational main session: read-only tools allowed, everything else denied.

    The main window may answer quick look-ups itself (read/list/grep/glob, fetch a URL), but
    writes, edits, bash, deletion, sudo, task spawning and external directories stay denied;
    those still go through ``<dispatch_task>`` (background agent + approval guard).
    Secret globs are denied for the path-based tools (mirrors ``opencode_ask_config``).
    """
    secret_map: dict[str, str] = {glob: "deny" for glob in _SECRET_GLOBS}
    return {
        "permission": {
            "*": "deny",
            "read": {**secret_map, "*": "allow"},
            "grep": {**secret_map, "*": "allow"},
            "glob": {**secret_map, "*": "allow"},
            "list": {**secret_map, "*": "allow"},
            "webfetch": "allow",
        }
    }


def build_agent_launch(
    command: str,
    *,
    force_ask: bool = True,
    trust_unverified: bool = False,
    base_env: dict[str, str] | None = None,
    overlay: dict[str, Any] | None = None,
) -> tuple[list[str], dict[str, str]]:
    """Return (argv, env) for the ACP agent, or raise AcpUnsafeConfigError."""
    argv = shlex.split(command)
    if not argv:
        raise AcpUnsafeConfigError("acp_command が空です")
    env = dict(base_env if base_env is not None else os.environ)

    if _is_opencode(argv):
        if not force_ask:
            if not trust_unverified:
                raise AcpUnsafeConfigError(
                    "OpenCode の既定設定では承認要求が来ないため、acp_force_ask=false では起動しません"
                )
            return argv, env
        # `opencode acp` spawns its own private `serve --stdio` child that inherits our env
        # (checked on v2.4.5), so a per-process config overlay applies. A remote/shared server would not.
        if "--server" in argv:
            raise AcpUnsafeConfigError("--server 指定では承認設定を上書きできないため起動しません")
        overlay = overlay if overlay is not None else opencode_ask_config()
        if env.get("OPENCODE_CONFIG_CONTENT"):
            raise AcpUnsafeConfigError("OPENCODE_CONFIG_CONTENT が既に設定されているため上書きしません")
        env["OPENCODE_CONFIG_CONTENT"] = json.dumps(overlay, ensure_ascii=False)
        return argv, env

    if not trust_unverified:
        raise AcpUnsafeConfigError(
            f"{Path(argv[0]).name} は承認要求を必ず出す設定にできるか未確認のため起動しません"
            "（acp_trust_unverified_agent=true で明示的に許可できます）"
        )
    return argv, env


def acp_tool_to_host(tool_call: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Map an ACP ToolCall(Update) to the (tool_name, tool_input) shape permissions.py expects."""
    kind = str(tool_call.get("kind") or "other")
    raw = tool_call.get("rawInput")
    raw = raw if isinstance(raw, dict) else {}
    title = str(tool_call.get("title") or "")
    locations = tool_call.get("locations") or []
    loc_path = ""
    if isinstance(locations, list) and locations and isinstance(locations[0], dict):
        loc_path = str(locations[0].get("path") or "")

    command = raw.get("command") or raw.get("cmd")
    if isinstance(command, list):
        command = " ".join(str(c) for c in command)
    if kind == "execute" or isinstance(command, str):
        return "Bash", {"command": str(command or title)}

    path = str(raw.get("filePath") or raw.get("file_path") or raw.get("path") or loc_path or "")
    if kind == "delete":
        # Deletion always needs a human: express it as an rm so the policy asks.
        return "Bash", {"command": f"rm {shlex.quote(path or title)}"}
    if kind in ("edit", "move"):
        return "Edit", {"file_path": path or title}
    if kind == "fetch":
        return "WebFetch", {"url": str(raw.get("url") or title)}
    if kind in _READ_ONLY_KINDS:
        return "Read", {"file_path": path}
    name = title.split(":")[0].strip() or "acp_tool"
    return f"acp:{name}", raw or {"title": title}


# Host-side names that only read (acp_tool_to_host maps read/search/think/fetch kinds here).
_READONLY_HOST_TOOLS = frozenset({"Read", "WebFetch"})


def _is_secret_path(path: str) -> bool:
    """True when a path looks like a secret file/dir (mirrors the overlay's deny globs)."""
    if not path:
        return False
    norm = path.replace("\\", "/")
    base = norm.rsplit("/", 1)[-1]
    return any(fnmatch.fnmatch(norm, pat) or fnmatch.fnmatch(base, pat) for pat in _SECRET_GLOBS)


def is_readonly_tool_call(tool_call: dict[str, Any]) -> bool:
    """True when an ACP tool call can only read (read/list/grep/glob/fetch), never write or execute.

    Secret paths are never treated as read-only, even if the overlay fails to deny them.
    """
    if str(tool_call.get("kind") or "") not in _READ_ONLY_KINDS:
        return False
    name, inp = acp_tool_to_host(tool_call)
    if name not in _READONLY_HOST_TOOLS:
        return False
    return not _is_secret_path(str(inp.get("file_path") or ""))


def _pick_option(options: list[dict[str, Any]], allow: bool) -> str | None:
    wanted = ("allow_once",) if allow else ("reject_once", "reject_always")
    for kind in wanted:
        for opt in options:
            if opt.get("kind") == kind and opt.get("optionId"):
                return str(opt["optionId"])
    return None


class AcpTaskManager(OpusTaskManager):
    """Background task manager that drives any ACP agent (e.g. ``opencode acp``)."""

    backend_name = "acp"

    def __init__(
        self,
        command: str = "opencode acp",
        *,
        default_model: str = "",
        force_ask: bool = True,
        trust_unverified: bool = False,
        request_timeout_sec: float = 60.0,
        cwd: Path | str | None = None,
        add_dirs: list[str] | None = None,
        obsidian_vault_dir: str = "",
        cli_bin: str | None = None,
        permission_timeout_sec: float = 90.0,
        on_update: Callable[[BackgroundTask], Awaitable[None]] | None = None,
        on_complete: Callable[[BackgroundTask], Awaitable[None]] | None = None,
        on_permission_request: Callable[[PermissionRequest], Awaitable[bool]] | None = None,
        on_permission_log: Callable[[str], None] | None = None,
    ) -> None:
        super().__init__(
            model=default_model or "acp",
            cwd=cwd,
            add_dirs=add_dirs,
            obsidian_vault_dir=obsidian_vault_dir,
            cli_bin=cli_bin,
            permission_timeout_sec=permission_timeout_sec,
            on_update=on_update,
            on_complete=on_complete,
            on_permission_request=on_permission_request,
            on_permission_log=on_permission_log,
        )
        self.command = command
        self.default_model = default_model
        self.force_ask = force_ask
        self.trust_unverified = trust_unverified
        self.request_timeout_sec = request_timeout_sec
        # Validate eagerly so a misconfiguration is reported at startup, not per task.
        self.argv, self.env = build_agent_launch(
            command,
            force_ask=force_ask,
            trust_unverified=trust_unverified,
        )

    def dispatch(self, goal: str, *, model: str | None = None, proactive: bool = False) -> BackgroundTask:
        eff = (model or "").strip()
        if eff.lower() in _CLAUDE_ALIASES:
            eff = self.default_model or "acp"
        return super().dispatch(goal, model=eff, proactive=proactive)

    def _log(self, msg: str) -> None:
        if self.on_permission_log:
            self.on_permission_log(msg[:500])

    async def _run_task(self, task: BackgroundTask) -> None:
        if self.on_update:
            await self.on_update(task)

        proc: asyncio.subprocess.Process | None = None
        stderr_task: asyncio.Task[str] | None = None
        conn: _AcpConnection | None = None
        try:
            proc = await asyncio.create_subprocess_exec(
                *self.argv,
                cwd=str(self.cwd) if self.cwd is not None else None,
                env=self.env,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                limit=_STREAM_LIMIT,
            )
            self._procs[task.task_id] = proc
            assert proc.stderr is not None
            stderr_task = asyncio.create_task(_drain_stderr(proc.stderr))
            conn = _AcpConnection(self, task, proc)
            text = await conn.run_turn(self._build_prompt(task))

            if task.status == "aborted":
                return
            task.finished_at = time.monotonic()
            if conn.guard_violation:
                task.status = "failed"
                task.current_step = "安全ガードで停止"
                task.result_text = conn.guard_violation
            else:
                task.status = "completed"
                task.current_step = "done"
                task.result_text = text.strip() or "作業を完了しました。"
        except Exception as exc:
            if task.status == "aborted":
                return
            stderr_data = await _stderr_tail(stderr_task) if proc is not None and proc.returncode is not None else ""
            task.status = "failed"
            task.current_step = "exception"
            task.result_text = (conn.guard_violation if conn and conn.guard_violation else "") or str(exc)
            task.finished_at = time.monotonic()
            self._log(f"acp task {task.task_id} failed: {type(exc).__name__}: {exc} {stderr_data[-300:]}")
        finally:
            if conn is not None:
                conn.close_transport()
            if proc is not None:
                await _kill_process(proc)
            if stderr_task is not None and not stderr_task.done():
                stderr_task.cancel()
            self._procs.pop(task.task_id, None)
            fut = self._pending_futures.pop(task.task_id, None)
            if fut is not None and not fut.done():
                fut.set_result(False)
            if self.on_update:
                await self.on_update(task)
            if task.status in ("completed", "failed") and self.on_complete:
                await self.on_complete(task)

    def _build_prompt(self, task: BackgroundTask) -> str:
        # ACP agents may not support systemPrompt (OpenCode v2.4.5 does not advertise it),
        # so the guard instructions are prepended to the first user message instead.
        return f"<instructions>\n{self._build_guard(task)}\n</instructions>\n\n{task.goal}"


async def _set_session_model(
    peer: _AcpTransport, session_id: str, session_res: dict[str, Any], model: str, timeout: float
) -> None:
    opts = session_res.get("configOptions") or []
    config_id = "model"
    for opt in opts if isinstance(opts, list) else []:
        if isinstance(opt, dict) and (opt.get("category") == "model" or opt.get("id") == "model"):
            config_id = str(opt.get("id") or "model")
            break
    try:
        await peer.request(
            "session/set_config_option",
            {"sessionId": session_id, "configId": config_id, "value": model},
            timeout=timeout,
        )
    except Exception as exc:
        # Never fall back silently to an unknown (possibly free/data-collecting) model.
        raise RuntimeError(f"モデル {model} を設定できませんでした: {exc}") from exc


class _AcpTransport:
    """Newline-delimited JSON-RPC 2.0 peer over an ACP agent's stdio."""

    def __init__(self, proc: asyncio.subprocess.Process) -> None:
        self.proc = proc
        self._next_id = 0
        self._pending: dict[int, asyncio.Future[Any]] = {}
        self._reader: asyncio.Task[None] | None = None
        self._handlers: set[asyncio.Task[None]] = set()
        self._write_lock = asyncio.Lock()

    def start_reader(self) -> None:
        if self._reader is None:
            self._reader = asyncio.create_task(self._read_loop())

    async def _write(self, msg: dict[str, Any]) -> None:
        if self.proc.stdin is None or self.proc.returncode is not None:
            return
        async with self._write_lock:
            self.proc.stdin.write((json.dumps(msg, ensure_ascii=False) + "\n").encode("utf-8"))
            await self.proc.stdin.drain()

    async def request(self, method: str, params: dict[str, Any], *, timeout: float | None = None) -> Any:
        self._next_id += 1
        rid = self._next_id
        fut: asyncio.Future[Any] = asyncio.get_running_loop().create_future()
        self._pending[rid] = fut
        await self._write({"jsonrpc": "2.0", "id": rid, "method": method, "params": params})
        try:
            if timeout is None:
                return await fut
            return await asyncio.wait_for(fut, timeout=timeout)
        finally:
            self._pending.pop(rid, None)

    async def notify(self, method: str, params: dict[str, Any]) -> None:
        await self._write({"jsonrpc": "2.0", "method": method, "params": params})

    async def _read_loop(self) -> None:
        assert self.proc.stdout is not None
        try:
            while True:
                raw = await self.proc.stdout.readline()
                if not raw:
                    break
                line = raw.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(msg, dict):
                    continue
                if "method" in msg and "id" in msg:
                    h = asyncio.create_task(self._handle_request(msg))
                    self._handlers.add(h)
                    h.add_done_callback(self._handlers.discard)
                elif "method" in msg:
                    try:
                        await self._handle_notification(msg)
                    except asyncio.CancelledError:
                        raise
                    except Exception:
                        pass
                elif "id" in msg:
                    fut = self._pending.get(msg["id"])
                    if fut is not None and not fut.done():
                        if "error" in msg:
                            fut.set_exception(RuntimeError(f"ACP error: {json.dumps(msg['error'], ensure_ascii=False)[:300]}"))
                        else:
                            fut.set_result(msg.get("result"))
        finally:
            for fut in self._pending.values():
                if not fut.done():
                    fut.set_exception(RuntimeError("ACP agent exited"))

    def close_transport(self) -> None:
        if self._reader is not None and not self._reader.done():
            self._reader.cancel()
        for h in list(self._handlers):
            h.cancel()

    async def _handle_notification(self, msg: dict[str, Any]) -> None:  # pragma: no cover - overridden
        return None

    async def _handle_request(self, msg: dict[str, Any]) -> None:
        await self._write(
            {"jsonrpc": "2.0", "id": msg.get("id"), "error": {"code": -32601, "message": f"method not supported: {msg.get('method')}"}}
        )


class _AcpConnection(_AcpTransport):
    """One ACP agent process = one session = one task."""

    def __init__(self, mgr: AcpTaskManager, task: BackgroundTask, proc: asyncio.subprocess.Process) -> None:
        super().__init__(proc)
        self.mgr = mgr
        self.task = task
        self.session_id: str = ""
        self.chunks: list[str] = []
        self.approved_calls: set[str] = set()
        self.tool_calls: dict[str, dict[str, Any]] = {}
        self.guard_violation: str = ""
        self.agent_info: dict[str, Any] = {}

    # ---- protocol --------------------------------------------------------
    async def run_turn(self, prompt: str) -> str:
        self.start_reader()
        t = self.mgr.request_timeout_sec
        init = await self.request(
            "initialize",
            {
                "protocolVersion": ACP_PROTOCOL_VERSION,
                # No fs/terminal capabilities: the agent uses its own tools, which it must ask for.
                "clientCapabilities": {"fs": {"readTextFile": False, "writeTextFile": False}, "terminal": False},
                "clientInfo": {"name": "ambient-talk", "version": "0"},
            },
            timeout=t,
        )
        self.agent_info = init if isinstance(init, dict) else {}
        cwd = str(self.mgr.cwd) if self.mgr.cwd is not None else os.getcwd()
        res = await self.request("session/new", {"cwd": cwd, "mcpServers": []}, timeout=t)
        self.session_id = str((res or {}).get("sessionId") or "")
        if not self.session_id:
            raise RuntimeError("ACP session/new が sessionId を返しませんでした")

        model = self.task.model
        if model and model != "acp":
            await self._set_model(res or {}, model)

        self.task.current_step = "thinking..."
        if self.mgr.on_update:
            await self.mgr.on_update(self.task)
        result = await self.request(
            "session/prompt",
            {"sessionId": self.session_id, "prompt": [{"type": "text", "text": prompt}]},
        )
        stop = str((result or {}).get("stopReason") or "")
        if (
            stop
            and stop not in ("end_turn", "max_tokens", "max_turn_requests")
            and not self.guard_violation
            and self.task.status != "aborted"
        ):
            raise RuntimeError(f"ACP stopReason={stop}")
        return "".join(self.chunks)

    async def _set_model(self, session_res: dict[str, Any], model: str) -> None:
        await _set_session_model(self, self.session_id, session_res, model, self.mgr.request_timeout_sec)

    async def cancel_for_safety(self, reason: str) -> None:
        if self.guard_violation:
            return
        self.guard_violation = reason
        self.mgr._log(f"[ACP GUARD] [{self.task.task_id}] {reason}")
        try:
            if self.session_id:
                await self.notify("session/cancel", {"sessionId": self.session_id})
        except Exception:
            pass
        if self.proc.returncode is None:
            self.proc.kill()

    async def _handle_notification(self, msg: dict[str, Any]) -> None:
        if msg.get("method") != "session/update":
            return
        params = msg.get("params") or {}
        upd = params.get("update") or {}
        kind = upd.get("sessionUpdate")
        if kind == "agent_message_chunk":
            content = upd.get("content") or {}
            if content.get("type") == "text":
                self.chunks.append(str(content.get("text") or ""))
        elif kind in ("tool_call", "tool_call_update"):
            await self._observe_tool_call(upd)

    async def _observe_tool_call(self, upd: dict[str, Any]) -> None:
        call_id = str(upd.get("toolCallId") or "")
        merged = self.tool_calls.setdefault(call_id, {})
        merged.update({k: v for k, v in upd.items() if v is not None})
        title = str(merged.get("title") or merged.get("kind") or "tool")
        status = merged.get("status")
        if upd.get("sessionUpdate") == "tool_call" or upd.get("title"):
            self.task.current_step = title[:60]
            if self.mgr.on_update:
                await self.mgr.on_update(self.task)
        # Note: OpenCode emits `in_progress` right before `session/request_permission`,
        # so only `completed` without prior approval means a tool bypassed permission.
        if status == "completed" and call_id not in self.approved_calls:
            name, inp = acp_tool_to_host(merged)
            if name in ("Bash", "acp:execute") and not inp.get("command"):
                return
            if classify_tool_permission(name, inp).action != "allow":
                await self.cancel_for_safety(
                    f"承認していない操作が実行されかけたため中断しました: {title[:80]}"
                )

    async def _handle_request(self, msg: dict[str, Any]) -> None:
        rid = msg.get("id")
        method = msg.get("method")
        params = msg.get("params") or {}
        try:
            if method == "session/request_permission":
                result = await self._on_permission(params)
                await self._write({"jsonrpc": "2.0", "id": rid, "result": result})
                return
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.mgr._log(f"[ACP] permission handler error: {exc}")
            await self._write({"jsonrpc": "2.0", "id": rid, "result": {"outcome": {"outcome": "cancelled"}}})
            return
        # We advertise no fs/terminal capabilities: refuse anything else.
        await self._write(
            {"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": f"method not supported: {method}"}}
        )

    async def _on_permission(self, params: dict[str, Any]) -> dict[str, Any]:
        tool_call = params.get("toolCall") or {}
        call_id = str(tool_call.get("toolCallId") or "")
        merged = dict(self.tool_calls.get(call_id, {}))
        merged.update({k: v for k, v in tool_call.items() if v is not None})
        options = [o for o in (params.get("options") or []) if isinstance(o, dict)]
        name, inp = acp_tool_to_host(merged)
        verdict = await self.mgr._resolve_permission(self.task, call_id or "acp", name, inp)
        if verdict is None:
            return {"outcome": {"outcome": "cancelled"}}
        allow, _deny_msg = verdict
        option_id = _pick_option(options, allow)
        if allow and option_id:
            self.approved_calls.add(call_id)
            return {"outcome": {"outcome": "selected", "optionId": option_id}}
        if option_id:
            return {"outcome": {"outcome": "selected", "optionId": option_id}}
        return {"outcome": {"outcome": "cancelled"}}


# ---------------------------------------------------------------------------
# Main (conversational) session over ACP
# ---------------------------------------------------------------------------

# Re-send the system instructions periodically so they survive the agent's own compaction.
_MAIN_INSTRUCTIONS_EVERY = 30

# Non-Claude models tend to invent tool tags when they see tools they may not use.
ACP_MAIN_NO_TOOLS_NOTE = """
【このメイン窓口でのツール利用について】
あなた自身はツール（bash・ファイルの読み書き・検索・Web 取得など）を一切使えません。読み取り専用ツールも持たない前提を崩さず、無理にツールを呼ぼうとしないでください（呼ぼうとすると拒否されます）。
<bash> や <tool> のような独自タグや、コマンドだけを書いた返答は禁止です（実行されません）。

【dispatch を出すかどうかの目安】
- 一瞬で終わる軽い確認は dispatch しない: 一般知識、これまでの会話の文脈、自分の設定知識、単純な計算、用語の確認などは、あなた自身がその場で 1〜2 文で短く答えてください（例: 「今の月星座は？」のような占星術の計算だけは、必要なら「裏で計算するね」と一言添えて dispatch してよい）。
- dispatch は、複数ファイルの横断検索・PC 操作・ファイル書き込み・コマンド実行・削除・sudo・DB/Obsidian の検索など、実際に手を動かす必要がある場合だけにしてください。
- 同じ調査・同じ依頼を繰り返さないでください。入力に含まれる裏タスクの状況（実行中・完了済み・結果報告待ち）を確認し、同種のタスクがすでにあれば dispatch せず、結果を待つか結果を使って <speak> だけで返してください。
- dispatch の前に、何をしようとしているか・なぜ必要か・何を変更/実行するかを一言で添えてください（例: 「設定ファイルを確認するね」）。起動と停止はオーナーの確認後に実行されます。
"""

# Used when acp_main_readonly_tools_enabled=true: the main window may read/fetch by itself.
ACP_MAIN_READONLY_TOOLS_NOTE = """
【このメイン窓口でのツール利用について】
あなたは読み取り専用のツール（read: ファイル読み取り、grep / glob / list: 検索・一覧、webfetch: Web ページ取得）だけを自分で使えます。書き込み・編集（write/edit）・コマンド実行（bash）・削除・sudo・外部への送信・タスク起動は使えません（呼ぼうとすると拒否されます）。
一瞬で終わる確認・調査（設定やメモの読み取り、ファイル一覧、grep 検索、Web ページの取得）は dispatch せず、自分でツールを使って短く答えてください。ツールの結果は <speak> で簡潔に伝えてください。
PC の操作・ファイルの書き込み・コマンド実行・削除・sudo・重い横断調査・DB/Obsidian の検索など、実際に手を動かす必要があるときは、必ず <dispatch_task model="sonnet">具体的な作業指示</dispatch_task> で裏エージェントに依頼してください。
<bash> や <tool> のような独自タグや、コマンドだけを書いた返答は禁止です（実行されません）。

【dispatch を出すかどうかの目安】
- 軽い読み取りだけの質問は dispatch しない: 一般知識、これまでの会話の範囲、自分の設定知識、手元のファイルや Web のちょっとした確認は、あなた自身がその場で短く答えてください。
- dispatch は、重い調査・複数ファイルの横断検索・PC 操作・ファイル書き込み・コマンド実行・削除・sudo・DB/Obsidian の検索など、実際に手を動かす必要がある場合だけにしてください。
- 同じ調査・同じ依頼を繰り返さないでください。入力に含まれる裏タスクの状況（実行中・完了済み・結果報告待ち）を確認し、同種のタスクがすでにあれば dispatch せず、結果を待つか結果を使って <speak> だけで返してください。
- dispatch の前に、何をしようとしているか・なぜ必要か・何を変更/実行するかを一言で添えてください（例: 「設定ファイルを確認するね」）。起動と停止はオーナーの確認後に実行されます。
"""


class AcpMainSession(_AcpTransport):
    """Drop-in replacement for ``ClaudeMainSession`` that talks to a persistent ACP agent.

    One long-lived agent process + one ACP session across turns. Spoken ``<speak>`` clauses are
    streamed from ``agent_message_chunk`` updates. By default OpenCode gets a deny-everything
    overlay: every permission request is rejected, a tool that starts running anyway kills the
    agent process, and quick questions are answered by the prompt alone while hands-on work goes
    through ``<dispatch_task>``. With ``readonly_tools=True`` the main window may run read-only
    tools (read/grep/glob/list/webfetch); writes, bash, deletion and sudo stay denied.
    """

    def __init__(
        self,
        command: str = "opencode acp",
        *,
        model: str = "",
        system_prompt: str = "",
        cwd: Path | str | None = None,
        session_store_path: Path | None = None,
        reset_session: bool = False,
        trust_unverified: bool = False,
        request_timeout_sec: float = 60.0,
        readonly_tools: bool = False,
        on_log: Callable[[str], None] | None = None,
    ) -> None:
        self.command = command
        self.model = model
        self.system_prompt = system_prompt
        self.cwd: Path | None = Path(os.path.abspath(os.path.expanduser(str(cwd)))) if cwd is not None else None
        self.session_store_path = session_store_path
        self.request_timeout_sec = request_timeout_sec
        self.on_log = on_log
        self.readonly_tools = readonly_tools
        overlay = opencode_readonly_tools_config() if readonly_tools else opencode_no_tools_config()
        self.argv, self.env = build_agent_launch(
            command, force_ask=True, trust_unverified=trust_unverified, overlay=overlay
        )
        self.session_id: str | None = None if reset_session else self._load_saved_session()
        self.busy = False
        self._lock = asyncio.Lock()
        self._started = False
        self._stderr_task: asyncio.Task[str] | None = None
        self._turns_since_instructions = 0
        self._need_instructions = True
        self._cancel_requested = False
        # Per-turn streaming state (only active while a session/prompt is in flight).
        self._collecting = False
        self._chunks: list[str] = []
        self._parser: SpeakStreamParser | None = None
        self._spoken: list[str] = []
        self._on_speak: Callable[[str], Awaitable[None]] | None = None
        self._guard_violation = ""
        # Tool calls seen this session (partial tool_call_update notifications are merged here).
        self._tool_calls: dict[str, dict[str, Any]] = {}
        self._approved_calls: set[str] = set()

    # ---- persistence -------------------------------------------------------
    def _load_saved_session(self) -> str | None:
        if self.session_store_path is None or not self.session_store_path.exists():
            return None
        try:
            data = json.loads(self.session_store_path.read_text(encoding="utf-8"))
        except Exception:
            return None
        if data.get("command") != self.command:
            return None
        return str(data.get("session_id") or "").strip() or None

    def _save_session(self) -> None:
        if self.session_store_path is None or not self.session_id:
            return
        try:
            self.session_store_path.parent.mkdir(parents=True, exist_ok=True)
            self.session_store_path.write_text(
                json.dumps({"session_id": self.session_id, "command": self.command}, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass

    def _log(self, msg: str) -> None:
        if self.on_log:
            self.on_log(msg[:500])

    # ---- lifecycle ---------------------------------------------------------
    def _alive(self) -> bool:
        return self._started and self.proc is not None and self.proc.returncode is None

    async def _ensure_started(self) -> None:
        if self._alive():
            return
        await self._shutdown()
        proc = await asyncio.create_subprocess_exec(
            *self.argv,
            cwd=str(self.cwd) if self.cwd is not None else None,
            env=self.env,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            limit=_STREAM_LIMIT,
        )
        _AcpTransport.__init__(self, proc)
        assert proc.stderr is not None
        self._stderr_task = asyncio.create_task(_drain_stderr(proc.stderr))
        self._started = True
        self.start_reader()
        try:
            await self._open_session()
        except Exception:
            await self._shutdown()
            raise

    async def _open_session(self) -> None:
        t = self.request_timeout_sec
        init = await self.request(
            "initialize",
            {
                "protocolVersion": ACP_PROTOCOL_VERSION,
                "clientCapabilities": {"fs": {"readTextFile": False, "writeTextFile": False}, "terminal": False},
                "clientInfo": {"name": "ambient-talk", "version": "0"},
            },
            timeout=t,
        )
        caps = (init or {}).get("agentCapabilities") or {} if isinstance(init, dict) else {}
        cwd = str(self.cwd) if self.cwd is not None else os.getcwd()
        res: dict[str, Any] | None = None
        if self.session_id and caps.get("loadSession"):
            try:
                # History is replayed as session/update notifications; they are ignored (not collecting).
                loaded = await self.request(
                    "session/load", {"sessionId": self.session_id, "cwd": cwd, "mcpServers": []}, timeout=t
                )
                res = loaded if isinstance(loaded, dict) else {}
                self._need_instructions = False
                self._log(f"[ACP MAIN] セッションを再開しました: {self.session_id[:16]}")
            except Exception as exc:
                self._log(f"[ACP MAIN] セッション再開に失敗したので新規作成します: {exc}")
                res = None
        if res is None:
            created = await self.request("session/new", {"cwd": cwd, "mcpServers": []}, timeout=t)
            sid = str((created or {}).get("sessionId") or "")
            if not sid:
                raise RuntimeError("ACP session/new が sessionId を返しませんでした")
            self.session_id = sid
            res = created
            self._need_instructions = True
            self._save_session()
        if self.model:
            assert self.session_id is not None
            await _set_session_model(self, self.session_id, res or {}, self.model, t)

    async def _shutdown(self) -> None:
        if not self._started:
            return
        self._started = False
        self.close_transport()
        await _kill_process(self.proc)
        if self._stderr_task is not None and not self._stderr_task.done():
            self._stderr_task.cancel()
        self._stderr_task = None

    async def start(self) -> None:
        async with self._lock:
            await self._ensure_started()

    async def close(self) -> None:
        async with self._lock:
            await self._shutdown()

    async def cancel_current(self) -> bool:
        """Barge-in: stop the current turn (the process and session stay alive)."""
        if not (self.busy and self._alive() and self._collecting):
            return False
        self._cancel_requested = True
        self._collecting = False  # drop any further text immediately
        try:
            if self.session_id:
                await self.notify("session/cancel", {"sessionId": self.session_id})
        except Exception:
            pass
        return True

    # ---- notifications / requests -----------------------------------------
    async def _handle_notification(self, msg: dict[str, Any]) -> None:
        if msg.get("method") != "session/update" or not self._collecting:
            return
        upd = (msg.get("params") or {}).get("update") or {}
        kind = upd.get("sessionUpdate")
        if kind == "agent_message_chunk":
            content = upd.get("content") or {}
            if content.get("type") != "text":
                return
            txt = str(content.get("text") or "")
            if not txt:
                return
            self._chunks.append(txt)
            if self._parser is not None and self._on_speak is not None:
                for phrase in self._parser.feed(txt):
                    if not self._collecting:
                        break
                    self._spoken.append(phrase)
                    await self._on_speak(phrase)
        elif kind in ("tool_call", "tool_call_update"):
            call_id = str(upd.get("toolCallId") or "")
            merged = self._tool_calls.setdefault(call_id, {})
            merged.update({k: v for k, v in upd.items() if v is not None})
            status = merged.get("status")
            if status not in ("in_progress", "completed"):
                return
            # Read-only tools (read/grep/glob/list/webfetch) are allowed to run unattended;
            # a read that was explicitly approved is fine too.
            if call_id in self._approved_calls or is_readonly_tool_call(merged):
                return
            if not self._guard_violation:
                name, _inp = acp_tool_to_host(merged)
                self._guard_violation = (
                    f"メイン窓口で許可されていないツールが実行されかけたため停止しました: {merged.get('title') or name}"
                )
                self._log(f"[ACP GUARD] {self._guard_violation}")
                self._collecting = False
                if self.proc.returncode is None:
                    self.proc.kill()

    async def _handle_request(self, msg: dict[str, Any]) -> None:
        rid = msg.get("id")
        if msg.get("method") == "session/request_permission":
            params = msg.get("params") or {}
            options = [o for o in (params.get("options") or []) if isinstance(o, dict)]
            tool_call = params.get("toolCall") or {}
            call_id = str(tool_call.get("toolCallId") or "")
            merged = dict(self._tool_calls.get(call_id, {}))
            merged.update({k: v for k, v in tool_call.items() if v is not None})
            title = str(merged.get("title") or "tool")
            if self.readonly_tools and is_readonly_tool_call(merged):
                # The overlay normally allows these without asking; approve if the agent asks anyway.
                option_id = _pick_option(options, allow=True)
                if option_id:
                    self._approved_calls.add(call_id)
                    self._log(f"[ACP MAIN] 読み取り専用ツールを許可: {title[:80]}")
                    await self._write(
                        {"jsonrpc": "2.0", "id": rid, "result": {"outcome": {"outcome": "selected", "optionId": option_id}}}
                    )
                    return
            self._log(f"[ACP MAIN] メイン窓口のツール要求を拒否: {title[:80]}")
            option_id = _pick_option(options, allow=False)
            outcome = {"outcome": "selected", "optionId": option_id} if option_id else {"outcome": "cancelled"}
            await self._write({"jsonrpc": "2.0", "id": rid, "result": {"outcome": outcome}})
            return
        await super()._handle_request(msg)

    # ---- turn --------------------------------------------------------------
    def _wrap_prompt(self, prompt: str) -> str:
        if self.system_prompt and (
            self._need_instructions or self._turns_since_instructions >= _MAIN_INSTRUCTIONS_EVERY
        ):
            self._need_instructions = False
            self._turns_since_instructions = 0
            note = ACP_MAIN_READONLY_TOOLS_NOTE if self.readonly_tools else ACP_MAIN_NO_TOOLS_NOTE
            return f"<instructions>\n{self.system_prompt}{note}</instructions>\n\n{prompt}"
        return prompt

    async def send(
        self,
        prompt: str,
        *,
        silent_mode: bool = False,
        on_speak: Callable[[str], Awaitable[None]] | None = None,
    ) -> ClaudeTurnResult:
        async with self._lock:
            self.busy = True
            self._cancel_requested = False
            self._guard_violation = ""
            self._chunks = []
            self._spoken = []
            self._tool_calls.clear()
            self._approved_calls.clear()
            self._parser = SpeakStreamParser() if (on_speak and not silent_mode) else None
            self._on_speak = on_speak if not silent_mode else None
            try:
                await self._ensure_started()
                assert self.session_id is not None
                text = self._wrap_prompt(prompt)
                self._turns_since_instructions += 1
                self._collecting = True
                try:
                    result = await self.request(
                        "session/prompt",
                        {"sessionId": self.session_id, "prompt": [{"type": "text", "text": text}]},
                    )
                except Exception as exc:
                    self._collecting = False
                    stderr = await _stderr_tail(self._stderr_task) if self.proc.returncode is not None else ""
                    await self._shutdown()
                    if self._cancel_requested:
                        return self._result("".join(self._chunks), cancelled=True)
                    if self._guard_violation:
                        raise RuntimeError(self._guard_violation) from exc
                    self._log(f"acp main failed: {exc} {stderr[-300:]}")
                    raise
                self._collecting = False
                stop = str((result or {}).get("stopReason") or "")
                full_text = "".join(self._chunks).strip()
                if self._cancel_requested or stop == "cancelled":
                    return self._result(full_text, cancelled=True)
                if self._parser is not None and self._on_speak is not None:
                    for phrase in self._parser.flush():
                        self._spoken.append(phrase)
                        await self._on_speak(phrase)
                    spoken = self._spoken
                else:
                    spoken = [] if silent_mode else extract_speak_segments(full_text)
                return build_turn_result(self.session_id, full_text, spoken)
            finally:
                self._collecting = False
                self._on_speak = None
                self.busy = False

    def _result(self, full_text: str, *, cancelled: bool = False) -> ClaudeTurnResult:
        return ClaudeTurnResult(session_id=self.session_id, full_text=full_text, spoken_segments=[], cancelled=cancelled)
