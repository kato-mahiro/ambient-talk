"""Persistent conversational main session over ACP."""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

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
                res_dict = result if isinstance(result, dict) else {}
                stop = str(res_dict.get("stopReason") or "")
                full_text = "".join(self._chunks).strip()
                if self._cancel_requested or stop == "cancelled":
                    return self._result(full_text, cancelled=True)
                if res_dict.get("isError") or res_dict.get("error"):
                    err_detail = str(res_dict.get("error") or full_text or "ACP session/prompt error")
                    self._log(f"[ACP API ERR] {err_detail[:500]}")
                    raise RuntimeError(f"ACP error: {err_detail}")
                if stop and stop not in ("end_turn", "max_tokens", "max_turn_requests"):
                    err_detail = f"ACP stopReason={stop}" + (f": {full_text[:300]}" if full_text else "")
                    self._log(f"[ACP ERR] {err_detail[:500]}")
                    raise RuntimeError(err_detail)
                if not full_text:
                    raise RuntimeError("ACP agent returned an empty response")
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
