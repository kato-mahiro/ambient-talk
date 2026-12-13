"""Persistent conversational main session over ACP."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from ..prompts import load_prompt
from .acp_transport import (
    ACP_PROTOCOL_VERSION,
    _AcpTransport,
    _pick_option,
    _set_session_model,
    acp_tool_to_host,
    build_agent_launch,
    is_readonly_tool_call,
    opencode_no_tools_config,
    opencode_readonly_tools_config,
)
from .protocol import (
    _STREAM_LIMIT,
    ClaudeTurnResult,
    SpeakStreamParser,
    _drain_stderr,
    _kill_process,
    _stderr_tail,
    build_turn_result,
    extract_speak_segments,
)

# ---------------------------------------------------------------------------
# Main (conversational) session over ACP
# ---------------------------------------------------------------------------

# Re-send the system instructions periodically so they survive the agent's own compaction.
_MAIN_INSTRUCTIONS_EVERY = 30

# Non-Claude models tend to invent tool tags when they see tools they may not use.
ACP_MAIN_NO_TOOLS_NOTE = "\n" + load_prompt("acp_no_tools.md")

# Used when acp_main_readonly_tools_enabled=true: the main window may read/fetch by itself.
ACP_MAIN_READONLY_TOOLS_NOTE = "\n" + load_prompt("acp_readonly_tools.md")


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
        saved_sid, saved_hash = (None, "") if reset_session else self._load_saved_session()
        self.session_id: str | None = saved_sid
        self._saved_instructions_hash: str = saved_hash
        self.busy = False
        self._lock = asyncio.Lock()
        self._started = False
        self._stderr_task: asyncio.Task[str] | None = None
        self._turns_since_instructions = 0
        self._need_instructions = True
        self._instructions_updated = False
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
    def _effective_instructions(self) -> str:
        if not self.system_prompt:
            return ""
        note = ACP_MAIN_READONLY_TOOLS_NOTE if self.readonly_tools else ACP_MAIN_NO_TOOLS_NOTE
        return f"{self.system_prompt}{note}"

    def _instructions_hash(self) -> str:
        body = self._effective_instructions()
        if not body:
            return ""
        return hashlib.sha256(body.encode("utf-8")).hexdigest()[:16]

    def _load_saved_session(self) -> tuple[str | None, str]:
        if self.session_store_path is None or not self.session_store_path.exists():
            return None, ""
        try:
            data = json.loads(self.session_store_path.read_text(encoding="utf-8"))
        except Exception:
            return None, ""
        if data.get("command") != self.command:
            return None, ""
        sid = str(data.get("session_id") or "").strip() or None
        saved_hash = str(data.get("instructions_hash") or "").strip()
        return sid, saved_hash

    def _save_session(self) -> None:
        if self.session_store_path is None or not self.session_id:
            return
        try:
            self.session_store_path.parent.mkdir(parents=True, exist_ok=True)
            payload: dict[str, str] = {"session_id": self.session_id, "command": self.command}
            if self._saved_instructions_hash:
                payload["instructions_hash"] = self._saved_instructions_hash
            self.session_store_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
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
                cur_hash = self._instructions_hash()
                changed = bool(cur_hash) and self._saved_instructions_hash != cur_hash
                self._need_instructions = changed
                self._instructions_updated = changed
                if changed:
                    self._log(
                        f"[ACP MAIN] セッションを再開しました（プロンプト更新を検知したため最新指示を再送します）: {self.session_id[:16]}"
                    )
                else:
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
            self._saved_instructions_hash = ""
            self._need_instructions = True
            self._instructions_updated = False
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
    def _wrap_prompt(self, prompt: str) -> tuple[str, bool]:
        if self.system_prompt and (
            self._need_instructions or self._turns_since_instructions >= _MAIN_INSTRUCTIONS_EVERY
        ):
            self._need_instructions = False
            self._turns_since_instructions = 0
            body = self._effective_instructions()
            if self._instructions_updated:
                self._instructions_updated = False
                update_note = (
                    "※システム指示・応答方針が更新されました。"
                    "過去の会話履歴にある旧ルールや過去の出力スタイルより、以下の最新指示を最優先で厳守してください。\n\n"
                )
                return f"<instructions>\n{update_note}{body}</instructions>\n\n{prompt}", True
            return f"<instructions>\n{body}</instructions>\n\n{prompt}", True
        return prompt, False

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
                was_updated = self._instructions_updated
                text, sent_instructions = self._wrap_prompt(prompt)
                self._turns_since_instructions += 1
                self._collecting = True
                try:
                    result = await self.request(
                        "session/prompt",
                        {"sessionId": self.session_id, "prompt": [{"type": "text", "text": text}]},
                    )
                except Exception as exc:
                    self._collecting = False
                    if sent_instructions:
                        self._need_instructions = True
                        self._instructions_updated = was_updated
                    stderr = await _stderr_tail(self._stderr_task) if self.proc.returncode is not None else ""
                    await self._shutdown()
                    if self._cancel_requested:
                        return self._result("".join(self._chunks), cancelled=True)
                    if self._guard_violation:
                        raise RuntimeError(self._guard_violation) from exc
                    self._log(f"acp main failed: {exc} {stderr[-300:]}")
                    raise
                self._collecting = False
                res_dict = result if isinstance(result, dict) else {}
                stop = str(res_dict.get("stopReason") or "")
                full_text = "".join(self._chunks).strip()
                if self._cancel_requested or stop == "cancelled":
                    if sent_instructions:
                        self._need_instructions = True
                        self._instructions_updated = was_updated
                    return self._result(full_text, cancelled=True)
                if res_dict.get("isError") or res_dict.get("error"):
                    if sent_instructions:
                        self._need_instructions = True
                        self._instructions_updated = was_updated
                    err_detail = str(res_dict.get("error") or full_text or "ACP session/prompt error")
                    self._log(f"[ACP API ERR] {err_detail[:500]}")
                    raise RuntimeError(f"ACP error: {err_detail}")
                if stop and stop not in ("end_turn", "max_tokens", "max_turn_requests"):
                    if sent_instructions:
                        self._need_instructions = True
                        self._instructions_updated = was_updated
                    err_detail = f"ACP stopReason={stop}" + (f": {full_text[:300]}" if full_text else "")
                    self._log(f"[ACP ERR] {err_detail[:500]}")
                    raise RuntimeError(err_detail)
                if not full_text:
                    if sent_instructions:
                        self._need_instructions = True
                        self._instructions_updated = was_updated
                    raise RuntimeError("ACP agent returned an empty response")
                if sent_instructions:
                    cur_hash = self._instructions_hash()
                    if cur_hash and cur_hash != self._saved_instructions_hash:
                        self._saved_instructions_hash = cur_hash
                        self._save_session()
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
