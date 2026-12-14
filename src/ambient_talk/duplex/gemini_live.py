"""Gemini Live API asynchronous bidirectional audio + non-blocking tool session."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from google import genai
from google.genai import types


@dataclass(frozen=True)
class ToolCallEvent:
    """Single function call emitted by the Gemini Live model."""

    call_id: str
    name: str
    args: dict[str, Any]


def build_duplex_tools(*, non_blocking: bool = True) -> list[types.Tool]:
    """Build FunctionDeclarations connecting the voice front-end to background sub-agents."""
    behavior = types.Behavior.NON_BLOCKING if non_blocking else None

    def _decl(
        name: str,
        description: str,
        properties: dict[str, types.Schema],
        required: list[str] | None = None,
    ) -> types.FunctionDeclaration:
        kwargs: dict[str, Any] = {
            "name": name,
            "description": description,
        }
        if properties:
            kwargs["parameters"] = types.Schema(
                type=types.Type.OBJECT,
                properties=properties,
                required=required or [],
            )
        if behavior is not None:
            kwargs["behavior"] = behavior
        return types.FunctionDeclaration(**kwargs)

    declarations = [
        _decl(
            "dispatch_task",
            (
                "PC上の調査・コード確認・ファイル編集・コマンド実行・メモ読み書きなどの実作業を"
                "裏のコーディングエージェントに非同期で依頼します。即座にタスクIDを返すため会話は止まりません。"
            ),
            {
                "goal": types.Schema(
                    type=types.Type.STRING,
                    description="裏エージェントに渡す具体的な作業指示（目的・対象・期待する結果）。",
                ),
                "model": types.Schema(
                    type=types.Type.STRING,
                    description="任意。軽い調査は 'sonnet'、本格的な実装や深い調査は 'opus'。未指定なら既定モデル。",
                ),
                "resume_task_id": types.Schema(
                    type=types.Type.STRING,
                    description="任意。直近で完了・失敗・中断した裏タスク（例: 't01'）を引き継いで続行する場合のID。",
                ),
            },
            required=["goal"],
        ),
        _decl(
            "list_tasks",
            "現在実行中および直近で完了・失敗した裏エージェントのタスク一覧と進捗を取得します。",
            {},
        ),
        _decl(
            "abort_task",
            "実行中の裏エージェントタスクを停止します。",
            {
                "target": types.Schema(
                    type=types.Type.STRING,
                    description="停止するタスクID（例: 't01'）または全て止める場合は 'all'。",
                ),
            },
            required=["target"],
        ),
        _decl(
            "resolve_permission",
            (
                "現在承認待ちになっている裏エージェントの危険操作・変更操作について、"
                "ユーザーが明確に許可または拒否したときに呼び出します。"
            ),
            {
                "allowed": types.Schema(
                    type=types.Type.BOOLEAN,
                    description="ユーザーが実行を許可したら true、拒否・中止したら false。",
                ),
                "note": types.Schema(
                    type=types.Type.STRING,
                    description="ユーザーの返答の簡単なメモ（任意）。",
                ),
            },
            required=["allowed"],
        ),
    ]
    return [types.Tool(function_declarations=declarations)]


class GeminiLiveClient:
    """Manages a reconnecting Gemini Live API session with audio streaming and tool calls."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        voice_name: str = "Aoede",
        api_version: str = "v1beta",
        thinking_level: str = "MINIMAL",
        thinking_budget: int = 0,
        proactive_audio: bool = True,
        vad_start_sensitivity: str = "LOW",
        vad_end_sensitivity: str = "HIGH",
        vad_silence_ms: int = 400,
        vad_prefix_padding_ms: int = 100,
        context_compression: bool = False,
        system_instruction: str = "",
        tools: list[types.Tool] | None = None,
        client_factory: Callable[[], Any] | None = None,
        on_audio: Callable[[bytes], None] | None = None,
        on_interrupted: Callable[[], None] | None = None,
        on_input_transcript: Callable[[str, bool], None] | None = None,
        on_output_transcript: Callable[[str, bool], None] | None = None,
        on_turn_complete: Callable[[], None] | None = None,
        on_tool_call: Callable[[ToolCallEvent], Awaitable[tuple[dict[str, Any], str | None]]] | None = None,
        on_connection_change: Callable[[bool], None] | None = None,
        on_error: Callable[[str], None] | None = None,
        on_log: Callable[[str], None] | None = None,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.voice_name = voice_name
        self._is_legacy_25 = "2.5" in model or "2.0" in model
        self.api_version = (
            "v1alpha" if (self._is_legacy_25 and proactive_audio and api_version == "v1beta") else api_version
        )
        self.thinking_level = thinking_level.strip().upper()
        self.thinking_budget = thinking_budget
        self.proactive_audio = proactive_audio
        self.vad_start_sensitivity = vad_start_sensitivity
        self.vad_end_sensitivity = vad_end_sensitivity
        self.vad_silence_ms = vad_silence_ms
        self.vad_prefix_padding_ms = vad_prefix_padding_ms
        self.context_compression = context_compression
        self.system_instruction = system_instruction
        self.tools = tools if tools is not None else build_duplex_tools(non_blocking=True)
        self._client_factory = client_factory

        self._on_audio = on_audio
        self._on_interrupted = on_interrupted
        self._on_input_transcript = on_input_transcript
        self._on_output_transcript = on_output_transcript
        self._on_turn_complete = on_turn_complete
        self._on_tool_call = on_tool_call
        self._on_connection_change = on_connection_change
        self._on_error = on_error
        self._on_log = on_log

        self._client: Any | None = None
        self._session: Any | None = None
        self._connected: bool = False
        self._stopped: bool = False
        self._resume_handle: str | None = None
        self._use_non_blocking: bool = True
        # Gemini 4 Live enables proactive audio by default; explicit toggle is only needed on 2.5.
        self._use_proactivity: bool = bool(proactive_audio) and self._is_legacy_25
        self._use_thinking_level: bool = bool(self.thinking_level) and not self._is_legacy_25
        self._use_thinking_budget: bool = (thinking_budget >= 0) and self._is_legacy_25

        self._audio_queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=40)
        self._text_queue: asyncio.Queue[tuple[str, bool]] = asyncio.Queue(maxsize=64)
        self._runner_task: asyncio.Task[None] | None = None
        self._tool_tasks: set[asyncio.Task[None]] = set()
        self._cancelled_tool_ids: set[str] = set()
        self._send_lock = asyncio.Lock()

    @property
    def connected(self) -> bool:
        return self._connected

    def _log(self, msg: str) -> None:
        if self._on_log:
            self._on_log(msg)

    def _set_connected(self, value: bool) -> None:
        if self._connected != value:
            self._connected = value
            if self._on_connection_change:
                self._on_connection_change(value)

    def _build_vad_config(self) -> types.RealtimeInputConfig | None:
        start_map = {
            "LOW": types.StartSensitivity.START_SENSITIVITY_LOW,
            "HIGH": types.StartSensitivity.START_SENSITIVITY_HIGH,
        }
        end_map = {
            "LOW": types.EndSensitivity.END_SENSITIVITY_LOW,
            "HIGH": types.EndSensitivity.END_SENSITIVITY_HIGH,
        }
        aad_kwargs: dict[str, Any] = {}
        start_val = start_map.get(self.vad_start_sensitivity.strip().upper())
        if start_val is not None:
            aad_kwargs["start_of_speech_sensitivity"] = start_val
        end_val = end_map.get(self.vad_end_sensitivity.strip().upper())
        if end_val is not None:
            aad_kwargs["end_of_speech_sensitivity"] = end_val
        if self.vad_prefix_padding_ms > 0:
            aad_kwargs["prefix_padding_ms"] = int(self.vad_prefix_padding_ms)
        if self.vad_silence_ms > 0:
            aad_kwargs["silence_duration_ms"] = int(self.vad_silence_ms)
        if not aad_kwargs:
            return None
        return types.RealtimeInputConfig(
            automatic_activity_detection=types.AutomaticActivityDetection(**aad_kwargs),
            activity_handling=types.ActivityHandling.START_OF_ACTIVITY_INTERRUPTS,
        )

    def _build_config(self) -> types.LiveConnectConfig:
        tools = self.tools if self._use_non_blocking else build_duplex_tools(non_blocking=False)
        speech_cfg = (
            types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=self.voice_name)
                )
            )
            if self.voice_name.strip()
            else None
        )
        resumption_cfg = types.SessionResumptionConfig(handle=self._resume_handle)
        compression_cfg = (
            types.ContextWindowCompressionConfig(sliding_window=types.SlidingWindow())
            if self.context_compression
            else None
        )
        thinking_cfg: types.ThinkingConfig | None = None
        if self._use_thinking_level:
            lvl = getattr(types.ThinkingLevel, self.thinking_level, None)
            thinking_cfg = types.ThinkingConfig(
                thinking_level=lvl if lvl is not None else self.thinking_level
            )
        elif self._use_thinking_budget:
            thinking_cfg = types.ThinkingConfig(thinking_budget=int(self.thinking_budget))
        proactivity_cfg = (
            types.ProactivityConfig(proactive_audio=True)
            if self._use_proactivity
            else None
        )
        sys_inst = (
            types.Content(parts=[types.Part(text=self.system_instruction)])
            if self.system_instruction.strip()
            else None
        )
        return types.LiveConnectConfig(
            response_modalities=[types.Modality.AUDIO],
            speech_config=speech_cfg,
            thinking_config=thinking_cfg,
            proactivity=proactivity_cfg,
            realtime_input_config=self._build_vad_config(),
            system_instruction=sys_inst,
            tools=tools,
            input_audio_transcription=types.AudioTranscriptionConfig(),
            output_audio_transcription=types.AudioTranscriptionConfig(),
            session_resumption=resumption_cfg,
            context_window_compression=compression_cfg,
        )

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if self._client_factory is not None:
            self._client = self._client_factory()
        else:
            self._client = genai.Client(
                api_key=self.api_key,
                http_options={"api_version": self.api_version},
            )
        return self._client

    async def start(self) -> None:
        if self._runner_task is not None and not self._runner_task.done():
            return
        self._stopped = False
        self._runner_task = asyncio.create_task(self._connection_loop(), name="gemini-live-loop")

    async def stop(self) -> None:
        self._stopped = True
        self._set_connected(False)
        for task in list(self._tool_tasks):
            task.cancel()
        if self._runner_task is not None:
            self._runner_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._runner_task
            self._runner_task = None
        self._session = None

    def push_audio_pcm16(self, pcm_bytes: bytes) -> None:
        """Enqueue a 16 kHz mono int16 PCM chunk; drops oldest chunk if backed up."""
        if not pcm_bytes or self._stopped or not self._connected:
            return
        try:
            self._audio_queue.put_nowait(pcm_bytes)
        except asyncio.QueueFull:
            with contextlib.suppress(asyncio.QueueEmpty):
                self._audio_queue.get_nowait()
            with contextlib.suppress(asyncio.QueueFull):
                self._audio_queue.put_nowait(pcm_bytes)

    async def send_text_turn(self, text: str, *, end_of_turn: bool = True) -> None:
        """Queue a text turn (manual input, sub-agent report, or permission prompt)."""
        cleaned = (text or "").strip()
        if not cleaned or self._stopped:
            return
        await self._text_queue.put((cleaned, end_of_turn))

    async def _connection_loop(self) -> None:
        backoff = 1.0
        while not self._stopped:
            try:
                client = self._get_client()
                config = self._build_config()
                resumed_note = " (resuming)" if self._resume_handle else ""
                think_lbl = (
                    f"level={self.thinking_level}"
                    if self._use_thinking_level
                    else (
                        f"budget={self.thinking_budget}"
                        if self._use_thinking_budget
                        else "default"
                    )
                )
                self._log(
                    f"[GEMINI LIVE] 接続中: model={self.model} voice={self.voice_name} "
                    f"api={self.api_version} thinking={think_lbl} "
                    f"proactive={self._use_proactivity or not self._is_legacy_25}{resumed_note}"
                )
                async with client.aio.live.connect(model=self.model, config=config) as session:
                    self._session = session
                    self._set_connected(True)
                    backoff = 1.0
                    self._log("[GEMINI LIVE] 接続完了（Full-Duplex 音声セッション開始）")
                    await self._run_session_tasks(session)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                msg = str(exc)
                low = msg.lower()
                if self._use_proactivity and ("proactiv" in low or "unknown name \"proactivity\"" in low):
                    self._use_proactivity = False
                    self._log(
                        f"[GEMINI LIVE] proactive_audio 非対応のため無効化して再接続します: {msg[:180]}"
                    )
                    continue
                if self._use_thinking_level and ("thinking" in low):
                    self._use_thinking_level = False
                    self._log(
                        f"[GEMINI LIVE] thinking_level 非対応のため既定設定で再接続します: {msg[:180]}"
                    )
                    continue
                if self._use_thinking_budget and ("thinking" in low):
                    self._use_thinking_budget = False
                    self._log(
                        f"[GEMINI LIVE] thinking_budget 非対応のため既定設定で再接続します: {msg[:180]}"
                    )
                    continue
                if self._use_non_blocking and ("non_blocking" in low or "behavior" in low):
                    self._use_non_blocking = False
                    self._log(
                        f"[GEMINI LIVE] NON_BLOCKING 非対応のため通常ツール宣言で再接続します: {msg[:180]}"
                    )
                    continue
                if "1007" in msg and self._resume_handle:
                    self._resume_handle = None
                    self._log("[GEMINI LIVE] 1007 エラーのためセッション再開ハンドルをリセットしました")
                self._log(f"[GEMINI LIVE ERROR] 接続エラー: {msg[:260]}")
                if "not found" in msg.lower() or "404" in msg:
                    self._log(
                        "[HINT] モデル ID を確認してください。"
                        "`.env` の GEMINI_LIVE_MODEL または `--duplex-model` で変更できます。"
                    )
                if self._on_error:
                    self._on_error(msg[:260])
            finally:
                self._session = None
                self._set_connected(False)
                # Drop stale mic chunks captured during disconnect.
                while not self._audio_queue.empty():
                    with contextlib.suppress(asyncio.QueueEmpty):
                        self._audio_queue.get_nowait()

            if self._stopped:
                break
            self._log(f"[GEMINI LIVE] {backoff:.1f} 秒後に再接続します…")
            await asyncio.sleep(backoff)
            backoff = min(backoff * 1.8, 15.0)

    async def _run_session_tasks(self, session: Any) -> None:
        audio_task = asyncio.create_task(self._audio_sender_loop(session), name="gemini-audio-tx")
        text_task = asyncio.create_task(self._text_sender_loop(session), name="gemini-text-tx")
        recv_task = asyncio.create_task(self._receive_loop(session), name="gemini-rx")
        tasks = [audio_task, text_task, recv_task]
        try:
            done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for t in pending:
                t.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.gather(*pending, return_exceptions=True)
            for t in done:
                exc = t.exception()
                if exc is not None and not isinstance(exc, asyncio.CancelledError):
                    raise exc
        finally:
            for t in tasks:
                if not t.done():
                    t.cancel()

    async def _audio_sender_loop(self, session: Any) -> None:
        while not self._stopped:
            chunk = await self._audio_queue.get()
            async with self._send_lock:
                await session.send_realtime_input(
                    audio=types.Blob(data=chunk, mime_type="audio/pcm;rate=16000")
                )

    async def _text_sender_loop(self, session: Any) -> None:
        while not self._stopped:
            text, end_of_turn = await self._text_queue.get()
            async with self._send_lock:
                await session.send_client_content(
                    turns=types.Content(role="user", parts=[types.Part(text=text)]),
                    turn_complete=end_of_turn,
                )

    async def _receive_loop(self, session: Any) -> None:
        while not self._stopped:
            got_any = False
            async for message in session.receive():
                got_any = True
                await self._handle_server_message(session, message)
                if self._stopped:
                    return
            if not got_any:
                return

    async def _handle_server_message(self, session: Any, message: Any) -> None:
        resumption = getattr(message, "session_resumption_update", None)
        if resumption is not None:
            new_handle = getattr(resumption, "new_handle", None)
            if getattr(resumption, "resumable", False) and new_handle:
                self._resume_handle = str(new_handle)

        go_away = getattr(message, "go_away", None)
        if go_away is not None:
            time_left = getattr(go_away, "time_left", None)
            self._log(f"[GEMINI LIVE] サーバー再接続予告 (go_away, time_left={time_left})")

        cancel = getattr(message, "tool_call_cancellation", None)
        if cancel is not None:
            for cid in getattr(cancel, "ids", None) or []:
                self._cancelled_tool_ids.add(str(cid))

        tool_call = getattr(message, "tool_call", None)
        if tool_call is not None:
            for fc in getattr(tool_call, "function_calls", None) or []:
                call_id = str(getattr(fc, "id", "") or "")
                name = str(getattr(fc, "name", "") or "")
                args = dict(getattr(fc, "args", None) or {})
                if name:
                    task = asyncio.create_task(
                        self._dispatch_tool_call(
                            session, ToolCallEvent(call_id=call_id, name=name, args=args)
                        )
                    )
                    self._tool_tasks.add(task)
                    task.add_done_callback(self._tool_tasks.discard)

        sc = getattr(message, "server_content", None)
        if sc is None:
            return

        if getattr(sc, "interrupted", False) and self._on_interrupted:
            self._on_interrupted()

        interim_in = getattr(sc, "interim_input_transcription", None)
        if interim_in is not None and getattr(interim_in, "text", None) and self._on_input_transcript:
            self._on_input_transcript(str(interim_in.text), False)

        in_tr = getattr(sc, "input_transcription", None)
        if in_tr is not None and getattr(in_tr, "text", None) and self._on_input_transcript:
            self._on_input_transcript(
                str(in_tr.text), bool(getattr(in_tr, "finished", False))
            )

        out_tr = getattr(sc, "output_transcription", None)
        if out_tr is not None and getattr(out_tr, "text", None) and self._on_output_transcript:
            self._on_output_transcript(
                str(out_tr.text), bool(getattr(out_tr, "finished", False))
            )

        model_turn = getattr(sc, "model_turn", None)
        if model_turn is not None:
            for part in getattr(model_turn, "parts", None) or []:
                inline = getattr(part, "inline_data", None)
                if inline is not None:
                    data = getattr(inline, "data", None)
                    if data and self._on_audio:
                        self._on_audio(bytes(data))

        if getattr(sc, "turn_complete", False) and self._on_turn_complete:
            self._on_turn_complete()

    async def _dispatch_tool_call(self, session: Any, event: ToolCallEvent) -> None:
        if self._on_tool_call is None:
            result: dict[str, Any] = {"error": "tool handler not configured"}
            scheduling_name: str | None = None
        else:
            try:
                result, scheduling_name = await self._on_tool_call(event)
            except Exception as exc:
                self._log(f"[GEMINI LIVE TOOL ERROR] {event.name}: {exc}")
                result = {"status": "error", "error": str(exc)}
                scheduling_name = None

        if event.call_id and event.call_id in self._cancelled_tool_ids:
            self._cancelled_tool_ids.discard(event.call_id)
            return

        fr_kwargs: dict[str, Any] = {
            "id": event.call_id or None,
            "name": event.name,
            "response": result,
        }
        if self._use_non_blocking and scheduling_name:
            sched = getattr(types.FunctionResponseScheduling, scheduling_name, None)
            if sched is not None:
                fr_kwargs["scheduling"] = sched

        fr = types.FunctionResponse(**fr_kwargs)
        err_msg: str | None = None
        try:
            async with self._send_lock:
                await session.send_tool_response(function_responses=[fr])
            return
        except Exception as exc:  # noqa: BLE001
            err_msg = str(exc)

        # Retry once without `scheduling` in case the selected model rejects it.
        if "scheduling" in fr_kwargs:
            fr_kwargs.pop("scheduling", None)
            try:
                async with self._send_lock:
                    await session.send_tool_response(
                        function_responses=[types.FunctionResponse(**fr_kwargs)]
                    )
                return
            except Exception as retry_exc:  # noqa: BLE001
                err_msg = str(retry_exc)
        self._log(f"[GEMINI LIVE TOOL RESP ERROR] {event.name}: {err_msg}")
