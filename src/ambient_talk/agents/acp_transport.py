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
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .permissions import classify_tool_permission
from .protocol import BackgroundTask

if TYPE_CHECKING:
    from .acp_tasks import AcpTaskManager

ACP_PROTOCOL_VERSION = 1

# Model aliases the main session emits for the Claude backend; they mean "use the ACP default".
_CLAUDE_ALIASES = frozenset({"", "opus", "sonnet", "haiku", "default", "fable"})

# Tool kinds (ACP ToolKind) that cannot change anything on their own.
_READ_ONLY_KINDS = frozenset({"read", "search", "think", "fetch", "switch_mode"})

# Strict allowlist of read-only search arguments (used when ACP agents emit web search as kind="other").
_READ_ONLY_SEARCH_KEYS = frozenset(
    {
        "query",
        "q",
        "numResults",
        "num_results",
        "limit",
        "max_results",
        "maxResults",
        "type",
        "livecrawl",
        "contextMaxCharacters",
        "topic",
        "domains",
        "include_domains",
        "exclude_domains",
        "language",
        "lang",
        "region",
        "recency",
        "days",
    }
)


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
            "（--trust-agent、~/.ambient-talk/agents.toml の trust_unverified = true、"
            "または ACP_TRUST_UNVERIFIED_AGENT=true で明示的に許可できます）"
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
    if kind == "search" and isinstance(raw.get("query"), str) and raw["query"].strip():
        return "WebSearch", {"query": str(raw["query"])}
    if kind in _READ_ONLY_KINDS:
        return "Read", {"file_path": path}
    if (
        raw
        and isinstance(raw.get("query"), str)
        and raw["query"].strip()
        and set(raw.keys()).issubset(_READ_ONLY_SEARCH_KEYS)
    ):
        return "WebSearch", {"query": str(raw["query"])}
    raw_name = title.split(":")[0].strip()
    name = raw_name if (raw_name and len(raw_name) <= 24 and " " not in raw_name) else "tool"
    return f"acp:{name}", raw or {"title": title}


# Host-side names that only read (acp_tool_to_host maps read/search/think/fetch kinds here).
_READONLY_HOST_TOOLS = frozenset({"Read", "WebFetch", "WebSearch"})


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
        self._collecting: bool = False
        self.resumed: bool = False

    # ---- protocol --------------------------------------------------------
    async def run_turn(
        self,
        prompt: str,
        *,
        resume_session_id: str | None = None,
        resume_prompt: str | None = None,
    ) -> str:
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
        caps = self.agent_info.get("agentCapabilities") or {}
        cwd = str(self.mgr.cwd) if self.mgr.cwd is not None else os.getcwd()
        res: dict[str, Any] | None = None
        self.resumed = False
        if resume_session_id and isinstance(caps, dict) and caps.get("loadSession"):
            try:
                # Replayed history notifications during session/load are ignored while _collecting is False.
                loaded = await self.request(
                    "session/load",
                    {"sessionId": resume_session_id, "cwd": cwd, "mcpServers": []},
                    timeout=t,
                )
                self.session_id = resume_session_id
                res = loaded if isinstance(loaded, dict) else {}
                self.resumed = True
                self.mgr._log(
                    f"[ACP TASK] [{self.task.task_id}] セッションを再開しました: {resume_session_id[:16]}"
                )
            except (RuntimeError, TimeoutError, OSError) as exc:
                self.mgr._log(
                    f"[ACP TASK] [{self.task.task_id}] セッション再開に失敗したため新規作成します: {exc}"
                )
                res = None
        if res is None:
            res = await self.request("session/new", {"cwd": cwd, "mcpServers": []}, timeout=t)
            self.session_id = str((res or {}).get("sessionId") or "")
            if not self.session_id:
                raise RuntimeError("ACP session/new が sessionId を返しませんでした")
        self.task.session_id = self.session_id

        model = self.task.model
        if model and model != "acp":
            await self._set_model(res or {}, model)

        self.task.current_step = "thinking..."
        if self.mgr.on_update:
            await self.mgr.on_update(self.task)
        effective_prompt = resume_prompt if (self.resumed and resume_prompt) else prompt
        self.chunks.clear()
        self.tool_calls.clear()
        self.approved_calls.clear()
        self._collecting = True
        try:
            result = await self.request(
                "session/prompt",
                {"sessionId": self.session_id, "prompt": [{"type": "text", "text": effective_prompt}]},
            )
        finally:
            self._collecting = False
        res_dict = result if isinstance(result, dict) else {}
        stop = str(res_dict.get("stopReason") or "")
        if res_dict.get("isError") or res_dict.get("error"):
            err_detail = str(res_dict.get("error") or "".join(self.chunks).strip() or "ACP session/prompt error")
            raise RuntimeError(f"ACP error: {err_detail}")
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
        if not self._collecting or msg.get("method") != "session/update":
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
        # Same toolCallId already approved by the user (e.g. multi-step execute/fetch script):
        # auto-allow subsequent sub-requests without prompting again, unless hard-denied.
        if (
            call_id
            and call_id in self.approved_calls
            and classify_tool_permission(
                name, inp, protected_self_root=self.mgr.protected_self_root
            ).action
            != "deny"
        ):
            option_id = _pick_option(options, True)
            if option_id:
                return {"outcome": {"outcome": "selected", "optionId": option_id}}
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

