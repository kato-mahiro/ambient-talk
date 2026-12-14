"""Two-tier Full-Duplex orchestrator: Gemini Live API front-end + background coding sub-agents.

Implements the same status/callback/action contract as ``AmbientOrchestrator`` so both
``AmbientDebugApp`` and ``AmbientFaceApp`` (``--face``) work out of the box.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import time
import uuid
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ..agents.acp_tasks import AcpTaskManager
from ..agents.acp_transport import AcpUnsafeConfigError
from ..agents.claude_tasks import OpusTaskManager
from ..agents.instructions import (
    ProjectConfig,
    ResponseStyle,
    compose_duplex_system_prompt,
    compose_subagent_extra_instructions,
    resolve_layered_settings,
)
from ..agents.permissions import PermissionRequest
from ..agents.presets import effective_acp_sub_command, format_agent_label
from ..agents.protocol import BackgroundTask
from ..agents.workspace import (
    detect_cli_executable,
    detect_project_root,
    ensure_project_state_dir,
    ensure_workspace_dir,
    resolve_app_path,
    resolve_work_dir,
)
from ..config import Settings
from ..runtime.orchestrator import Mode, StatusSnapshot
from ..tts.sound_cues import SoundCuePlayer
from .audio_io import DuplexAudioBridge
from .gemini_live import GeminiLiveClient, ToolCallEvent


class DuplexOrchestrator:
    """Connects Gemini Live API audio/tools to existing background sub-agent task managers."""

    is_duplex: bool = True

    def __init__(
        self,
        settings: Settings,
        *,
        use_mic: bool = True,
        workspace_dir: str | Path | None = None,
        work_dir: str | Path | None = None,
        response_style: ResponseStyle | None = None,
        project_config: ProjectConfig | None = None,
        mic_device: int | None = None,
        gemini_model: str | None = None,
        gemini_voice: str | None = None,
        audio_bridge: DuplexAudioBridge | None = None,
        live_client: GeminiLiveClient | None = None,
        task_manager: OpusTaskManager | None = None,
        on_log: Callable[[str], None] | None = None,
        on_live_stt: Callable[[str], None] | None = None,
        on_chat: Callable[[str, str, str], None] | None = None,
    ) -> None:
        self.settings = settings
        self.use_mic = use_mic
        self.mic_device = mic_device
        self._on_log = on_log
        self._on_live_stt = on_live_stt
        self._on_chat = on_chat

        self.mode: Mode = "ACTIVE"
        self.session_id: str = f"duplex-{uuid.uuid4().hex[:8]}"
        self.asd_threshold: float = settings.asd_threshold
        self._last_activity_ts: float = time.monotonic()

        project_root = detect_project_root()
        self._project_root = project_root
        self.workspace_dir = ensure_workspace_dir(
            workspace_dir if workspace_dir is not None else settings.claude_workspace_dir
        )
        raw_work_dir = work_dir if work_dir is not None else (settings.work_dir.strip() or None)
        self.work_dir: Path = resolve_work_dir(raw_work_dir, fallback=self.workspace_dir)
        self.state_dir: Path = ensure_project_state_dir(self.workspace_dir, self.work_dir)
        self.work_dir_name: str = self.work_dir.name or str(self.work_dir)

        if response_style is not None and project_config is not None:
            eff_settings = settings
            self.response_style = response_style
            self.project_config = project_config
        else:
            eff_settings, self.response_style, self.project_config = resolve_layered_settings(
                settings,
                workspace_dir=self.workspace_dir,
                work_dir=self.work_dir,
            )
        self.settings = eff_settings

        self.gemini_model = (gemini_model or self.settings.gemini_live_model).strip()
        self.gemini_voice = (gemini_voice or self.settings.gemini_live_voice).strip()
        self.main_model_label = self.gemini_model
        self.main_agent_label = f"gemini:{self.gemini_model}"
        self.aec_backend = "none"

        self.cues = SoundCuePlayer(
            enabled=self.settings.sound_cues,
            volume=self.settings.sound_cues_volume,
        )

        # Compatibility attributes inspected by AmbientDebugApp (Ctrl+Y / Ctrl+N).
        self._pending_permissions: deque[PermissionRequest] = deque()
        self._pending_subagent_confirm: Any | None = None
        self._pending_reports: deque[BackgroundTask] = deque()
        self._seen_task_ids: set[str] = set()
        self._done_task_ids: set[str] = set()
        self._tool_busy_count: int = 0
        self._stopped: bool = False
        self._loop: asyncio.AbstractEventLoop | None = None

        # Transcript accumulators for chat display.
        self._in_transcript_buf: str = ""
        self._out_transcript_buf: str = ""
        self._last_rms_hint_ts: float = 0.0
        self._last_error_notice: str = ""
        self._log_file_path: Path = resolve_app_path("logs/duplex.log", project_root=project_root)

        # Background sub-agent manager (reuses Claude / ACP task managers unchanged).
        subagent_extra = compose_subagent_extra_instructions(project=self.project_config)
        acp_sub_cmd = effective_acp_sub_command(self.settings)
        add_dirs = [d.strip() for d in self.settings.claude_add_dirs.split(",") if d.strip()]
        add_dirs.append(str(self.workspace_dir))
        add_dirs.append(str(project_root))
        task_kwargs: dict[str, Any] = {
            "cwd": self.work_dir,
            "add_dirs": add_dirs,
            "obsidian_vault_dir": self.settings.obsidian_vault_dir,
            "cli_bin": detect_cli_executable(project_root),
            "extra_instructions": subagent_extra,
            "protected_self_root": project_root if self.settings.protect_self_source_edits else None,
            "permission_timeout_sec": self.settings.permission_timeout_sec,
            "on_update": self._on_task_update,
            "on_complete": self._on_task_complete,
            "on_permission_request": self._on_permission_request,
            "on_permission_log": self._log,
        }
        self._backend_notice = ""
        self.sub_agent_label = format_agent_label(
            backend="claude",
            claude_model=self.settings.claude_sub_model,
            acp_command=acp_sub_cmd,
            acp_model="",
        )
        if task_manager is not None:
            self.opus_manager = task_manager
        else:
            mgr: OpusTaskManager | None = None
            if self.settings.sub_backend.strip().lower() == "acp":
                try:
                    mgr = AcpTaskManager(
                        acp_sub_cmd,
                        default_model=self.settings.acp_model,
                        force_ask=self.settings.acp_force_ask,
                        trust_unverified=self.settings.acp_trust_unverified_agent,
                        request_timeout_sec=self.settings.acp_request_timeout_sec,
                        **task_kwargs,
                    )
                    self.sub_agent_label = format_agent_label(
                        backend="acp",
                        claude_model="",
                        acp_command=acp_sub_cmd,
                        acp_model=self.settings.acp_model,
                    )
                    self._backend_notice = (
                        f"[ACP] 裏エージェントは ACP バックエンドを使います: {' '.join(mgr.argv)}"
                    )
                except AcpUnsafeConfigError as exc:
                    self._backend_notice = (
                        f"[WARN] 裏エージェントの ACP を無効化し Claude に戻しました: {exc}"
                    )
            if mgr is None:
                mgr = OpusTaskManager(model=self.settings.claude_sub_model, **task_kwargs)
            self.opus_manager = mgr

        self._system_prompt = compose_duplex_system_prompt(
            settings=self.settings,
            workspace_dir=self.workspace_dir,
            work_dir=self.work_dir,
            response_style=self.response_style,
            project=self.project_config,
        )

        api_key = (
            self.settings.gemini_api_key.strip()
            or os.environ.get("GEMINI_API_KEY", "").strip()
            or os.environ.get("GOOGLE_API_KEY", "").strip()
        )
        self._api_key = api_key

        self.audio = audio_bridge or DuplexAudioBridge(
            use_mic=use_mic,
            mic_device=mic_device,
            macos_aec_enabled=self.settings.macos_aec_enabled,
            cache_dir=resolve_app_path(self.settings.data_dir, project_root=project_root),
            on_mic_pcm=self._on_mic_pcm_from_thread,
            on_log=self._log,
        )
        self.live = live_client or GeminiLiveClient(
            api_key=api_key,
            model=self.gemini_model,
            voice_name=self.gemini_voice,
            api_version=self.settings.gemini_live_api_version,
            thinking_level=self.settings.gemini_live_thinking_level,
            thinking_budget=self.settings.gemini_live_thinking_budget,
            proactive_audio=self.settings.gemini_live_proactive_audio,
            vad_start_sensitivity=self.settings.gemini_live_vad_start_sensitivity,
            vad_end_sensitivity=self.settings.gemini_live_vad_end_sensitivity,
            vad_silence_ms=self.settings.gemini_live_vad_silence_ms,
            vad_prefix_padding_ms=self.settings.gemini_live_vad_prefix_padding_ms,
            context_compression=self.settings.gemini_live_context_compression,
            system_instruction=self._system_prompt,
            on_audio=self._on_model_audio,
            on_interrupted=self._on_model_interrupted,
            on_input_transcript=self._on_input_transcript,
            on_output_transcript=self._on_output_transcript,
            on_turn_complete=self._on_turn_complete,
            on_tool_call=self._handle_tool_call,
            on_connection_change=self._on_connection_change,
            on_error=self._on_live_error,
            on_log=self._log,
        )

    # ---- UI callback attachment & logging ---------------------------------------------------
    def attach_ui_callbacks(
        self,
        *,
        on_log: Callable[[str], None] | None = None,
        on_live_stt: Callable[[str], None] | None = None,
        on_chat: Callable[[str, str, str], None] | None = None,
    ) -> None:
        if on_log is not None:
            self._on_log = on_log
        if on_live_stt is not None:
            self._on_live_stt = on_live_stt
        if on_chat is not None:
            self._on_chat = on_chat

    def _log(self, text: str) -> None:
        if self._on_log:
            self._on_log(text)
        with contextlib.suppress(OSError):
            self._log_file_path.parent.mkdir(parents=True, exist_ok=True)
            ts = time.strftime("%H:%M:%S")
            with self._log_file_path.open("a", encoding="utf-8") as fp:
                fp.write(f"[{ts}] {text}\n")

    def _emit_live_stt(self, text: str) -> None:
        if self._on_live_stt:
            self._on_live_stt(text)

    def _emit_chat(self, role: str, speaker: str, text: str) -> None:
        cleaned = (text or "").strip()
        if cleaned and self._on_chat:
            self._on_chat(role, speaker, cleaned)

    # ---- Lifecycle --------------------------------------------------------------------------
    async def start(self) -> None:
        self._stopped = False
        self._loop = asyncio.get_running_loop()
        self._log(
            f"[DUPLEX] 2層 Full-Duplex モード起動: front={self.gemini_model} "
            f"(voice={self.gemini_voice}), sub={self.sub_agent_label}, dir={self.work_dir}"
        )
        if self._backend_notice:
            self._log(self._backend_notice)
        if not self._api_key:
            self._log(
                "[ERROR] GEMINI_API_KEY が設定されていません。.env または環境変数に設定してください。"
            )
            return

        await self.audio.start()
        self.aec_backend = self.audio.aec_backend
        self.audio.set_mic_muted(self.mode == "SLEEP")
        await self.live.start()

    async def stop(self) -> None:
        self._stopped = True
        for req in list(self._pending_permissions):
            if not req.future.done():
                req.future.set_result(False)
        self._pending_permissions.clear()
        await self.live.stop()
        await self.audio.stop()
        await self.opus_manager.abort("all")

    # ---- Status & TUI actions ---------------------------------------------------------------
    @property
    def active_permission(self) -> PermissionRequest | None:
        while self._pending_permissions and self._pending_permissions[0].future.done():
            self._pending_permissions.popleft()
        return self._pending_permissions[0] if self._pending_permissions else None

    def get_status(self) -> StatusSnapshot:
        remaining = max(
            0,
            int(self.settings.active_timeout_seconds - (time.monotonic() - self._last_activity_ts)),
        )
        return StatusSnapshot(
            mode=self.mode,
            session_id=self.session_id,
            claude_session_id=self.session_id,
            main_agent_label=self.main_agent_label,
            sub_agent_label=self.sub_agent_label,
            work_dir=str(self.work_dir),
            work_dir_name=self.work_dir_name,
            response_style_source=self.response_style.source,
            aec_backend=self.aec_backend,
            active_remaining_sec=remaining if self.mode == "ACTIVE" else 0,
            soniox_connected=self.live.connected,
            camera_connected=False,
            mysql_connected=False,
            tts_connected=self.live.connected,
            tts_speaking=self.audio.is_speaking,
            claude_main_busy=self._tool_busy_count > 0,
            asd_threshold=self.asd_threshold,
            faces=[],
            tasks=list(self.opus_manager.tasks.values()),
            pending_reports=len(self._pending_reports),
            pending_permission=self.active_permission,
        )

    async def submit_manual_text(self, text: str) -> None:
        cleaned = (text or "").strip()
        if not cleaned:
            return
        self._last_activity_ts = time.monotonic()
        if self.mode == "SLEEP":
            self.mode = "ACTIVE"
            self.audio.set_mic_muted(False)
        self._emit_chat("user", "MANUAL", cleaned)
        self._log(f"[MANUAL] {cleaned}")
        await self.live.send_text_turn(cleaned, end_of_turn=True)

    async def toggle_mode(self) -> None:
        if self.mode == "ACTIVE":
            self.mode = "SLEEP"
            self.audio.set_mic_muted(True)
            self.audio.clear_output()
            self._emit_live_stt("")
            self._log("[MODE] SLEEP に切り替えました（マイク送信ミュート）")
        else:
            self.mode = "ACTIVE"
            self._last_activity_ts = time.monotonic()
            self.audio.set_mic_muted(False)
            self._log("[MODE] ACTIVE に復帰しました")
            await self._flush_pending_reports()

    async def barge_in_stop(self) -> None:
        self.audio.clear_output()
        self._log("[BARGE-IN] 再生バッファを即時停止しました")

    async def _resolve_subagent_confirm(self, allowed: bool, *, source: str = "tui") -> bool:
        del allowed, source
        return False

    async def resolve_permission(
        self,
        allowed: bool,
        *,
        source: str = "tui",
        speak_ack: bool = True,
    ) -> bool:
        req = self.active_permission
        if req is None or req.future.done():
            return False
        req.future.set_result(bool(allowed))
        verdict = "許可" if allowed else "拒否"
        self._log(f"[PERMISSION {verdict}] [{req.task_id}] ({source}) {req.detail}")
        if speak_ack and not source.startswith("voice:"):
            await self.live.send_text_turn(
                f"[PERMISSION_RESOLVED]\nタスク {req.task_id} の操作（{req.detail}）は"
                f"オーナーが画面操作で「{verdict}」しました。短く一言だけ伝えてください。",
                end_of_turn=True,
            )
        return True

    def adjust_asd_threshold(self, delta: float) -> None:
        self.asd_threshold = round(self.asd_threshold + delta, 2)
        self._log(f"[DUPLEX] カメラ無効のため ASD 閾値 ({self.asd_threshold:+.1f}) は未使用です")

    # ---- Audio & Gemini Live callbacks ------------------------------------------------------
    def _on_mic_pcm_from_thread(self, pcm_bytes: bytes, rms: float) -> None:
        if self._stopped or self.mode != "ACTIVE":
            return
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        loop.call_soon_threadsafe(self._handle_mic_pcm_on_loop, pcm_bytes, rms)

    def _handle_mic_pcm_on_loop(self, pcm_bytes: bytes, rms: float) -> None:
        if self._stopped or self.mode != "ACTIVE" or not self.live.connected:
            return
        self.live.push_audio_pcm16(pcm_bytes)
        if rms >= self.settings.gemini_live_input_rms_threshold and not self.audio.is_speaking:
            self._last_activity_ts = time.monotonic()
            now = time.monotonic()
            if not self._in_transcript_buf and (now - self._last_rms_hint_ts) >= 0.35:
                self._last_rms_hint_ts = now
                self._emit_live_stt("…")

    def _on_model_audio(self, pcm24k_bytes: bytes) -> None:
        if self._stopped or self.mode != "ACTIVE":
            return
        self._flush_user_transcript_to_chat()
        self._last_activity_ts = time.monotonic()
        self.audio.enqueue_output_pcm24k(pcm24k_bytes)

    def _on_model_interrupted(self) -> None:
        self.audio.clear_output()
        self._flush_ai_transcript_to_chat()
        self._log("[GEMINI LIVE] 割り込みを検知（出力音声を即時クリア）")

    def _on_input_transcript(self, text: str, finished: bool) -> None:
        if not text:
            return
        self._last_activity_ts = time.monotonic()
        if finished:
            merged = (self._in_transcript_buf + text).strip() if text not in self._in_transcript_buf else text.strip()
            self._in_transcript_buf = ""
            self._emit_live_stt("")
            if merged:
                self._log(f"[YOU] {merged}")
                self._emit_chat("user", "OWNER", merged)
        else:
            # Handle both cumulative interim text and incremental deltas cleanly.
            if self._in_transcript_buf and text.startswith(self._in_transcript_buf):
                self._in_transcript_buf = text
            else:
                self._in_transcript_buf += text
            self._emit_live_stt(self._in_transcript_buf.strip())

    def _on_output_transcript(self, text: str, finished: bool) -> None:
        if not text:
            return
        self._last_activity_ts = time.monotonic()
        self._flush_user_transcript_to_chat()
        if self._out_transcript_buf and text.startswith(self._out_transcript_buf):
            self._out_transcript_buf = text
        else:
            self._out_transcript_buf += text
        if finished:
            self._flush_ai_transcript_to_chat()

    def _on_turn_complete(self) -> None:
        self._flush_user_transcript_to_chat()
        self._flush_ai_transcript_to_chat()

    def _flush_user_transcript_to_chat(self) -> None:
        text = self._in_transcript_buf.strip()
        if text:
            self._in_transcript_buf = ""
            self._emit_live_stt("")
            self._log(f"[YOU] {text}")
            self._emit_chat("user", "OWNER", text)

    def _flush_ai_transcript_to_chat(self) -> None:
        text = self._out_transcript_buf.strip()
        if text:
            self._out_transcript_buf = ""
            self._log(f"  🤖 {text}")
            self._emit_chat("ai", self.settings.agent_name, text)

    def _on_connection_change(self, connected: bool) -> None:
        if connected:
            self._last_error_notice = ""
            if self.mode == "ACTIVE" and self._pending_reports:
                asyncio.create_task(self._flush_pending_reports())
        else:
            self._emit_live_stt("")

    def _on_live_error(self, message: str) -> None:
        short = (message or "").strip()
        if short and short != self._last_error_notice:
            self._last_error_notice = short
            self._emit_chat("ai", "SYSTEM", f"[接続エラー] {short}")

    # ---- Gemini tool execution -> Background sub-agents -------------------------------------
    async def _handle_tool_call(self, event: ToolCallEvent) -> tuple[dict[str, Any], str | None]:
        self._tool_busy_count += 1
        self._last_activity_ts = time.monotonic()
        self._log(f"[TOOL CALL] {event.name}({json.dumps(event.args, ensure_ascii=False)[:180]})")
        try:
            if event.name == "dispatch_task":
                return self._tool_dispatch_task(event.args), "WHEN_IDLE"
            if event.name == "list_tasks":
                return self._tool_list_tasks(), "WHEN_IDLE"
            if event.name == "abort_task":
                return await self._tool_abort_task(event.args), "WHEN_IDLE"
            if event.name == "resolve_permission":
                return await self._tool_resolve_permission(event.args), "WHEN_IDLE"
            return {"status": "error", "error": f"unknown tool: {event.name}"}, "WHEN_IDLE"
        finally:
            self._tool_busy_count = max(0, self._tool_busy_count - 1)

    @staticmethod
    def _goal_bigrams(text: str) -> set[str]:
        norm = "".join(ch for ch in (text or "").lower() if ch.isalnum())
        return {norm[i : i + 2] for i in range(len(norm) - 1)} if len(norm) >= 2 else ({norm} if norm else set())

    def _find_duplicate_task(self, goal: str, *, resume_task_id: str | None = None) -> BackgroundTask | None:
        threshold = float(getattr(self.settings, "dispatch_dedup_threshold", 0.6))
        if threshold <= 0:
            return None
        window = float(getattr(self.settings, "dispatch_dedup_window_sec", 900.0))
        now = time.monotonic()
        new_grams = self._goal_bigrams(goal)
        if not new_grams:
            return None
        for t in list(self.opus_manager.tasks.values()):
            if resume_task_id and t.task_id == resume_task_id and t.status != "running":
                continue
            if t.status != "running" and not (t.status in ("completed", "failed") and not t.reported):
                continue
            if now - t.started_at > window:
                continue
            old_grams = self._goal_bigrams(t.goal)
            if not old_grams:
                continue
            sim = len(new_grams & old_grams) / len(new_grams | old_grams)
            if sim >= threshold:
                return t
        return None

    def _tool_dispatch_task(self, args: dict[str, Any]) -> dict[str, Any]:
        goal = str(args.get("goal") or "").strip()
        if not goal:
            return {"status": "error", "error": "goal が空です"}
        model = str(args.get("model") or "").strip() or None
        resume_id = str(args.get("resume_task_id") or "").strip() or None

        if resume_id:
            parent = self.opus_manager.tasks.get(resume_id)
            if parent is not None and parent.status == "running":
                self._log(f"  ⏭️ [DISPATCH SKIP] {resume_id} はまだ実行中のため新規起動しません")
                return {
                    "status": "already_running",
                    "task_id": parent.task_id,
                    "current_step": parent.current_step,
                    "message": "指定されたタスクはまだ実行中です。完了を待ってください。",
                }

        dup = self._find_duplicate_task(goal, resume_task_id=resume_id)
        if dup is not None:
            self._log(f"  ⏭️ [DISPATCH SKIP] {dup.task_id} と重複のため起動しません: {goal[:60]}")
            return {
                "status": "duplicate_skipped",
                "existing_task_id": dup.task_id,
                "existing_status": dup.status,
                "current_step": dup.current_step,
                "message": "同種のタスクがすでに実行中または報告待ちです。",
            }

        task = self.opus_manager.dispatch(goal, model=model, resume_task_id=resume_id)
        self._log(f"  🚀 [SUBAGENT {task.task_id} 起動 ({task.model})] {goal[:80]}")
        return {
            "status": "dispatched",
            "task_id": task.task_id,
            "model": task.model,
            "goal": task.goal,
            "parent_task_id": task.parent_task_id or "",
            "message": "裏エージェントを起動しました。完了したら自動で結果が届きます。",
        }

    def _tool_list_tasks(self) -> dict[str, Any]:
        now = time.monotonic()
        window = float(getattr(self.settings, "recent_tasks_window_sec", 900.0))
        items: list[dict[str, Any]] = []
        for t in list(self.opus_manager.tasks.values()):
            if t.status != "running" and t.finished_at and (now - t.finished_at) > window:
                continue
            items.append(
                {
                    "task_id": t.task_id,
                    "status": t.status,
                    "model": t.model,
                    "goal": t.goal[:120],
                    "current_step": t.current_step[:100],
                    "elapsed_sec": int((t.finished_at or now) - t.started_at),
                    "reported": t.reported,
                    "result_preview": (t.result_text or "")[:300] if t.status != "running" else "",
                }
            )
        return {"tasks": items, "count": len(items)}

    async def _tool_abort_task(self, args: dict[str, Any]) -> dict[str, Any]:
        target = str(args.get("target") or "").strip() or "all"
        stopped = await self.opus_manager.abort(target)
        self._log(f"  ⏹ [SUBAGENT ABORT] target={target} -> stopped={stopped}")
        return {"status": "ok", "stopped_task_ids": stopped}

    async def _tool_resolve_permission(self, args: dict[str, Any]) -> dict[str, Any]:
        allowed = bool(args.get("allowed", False))
        note = str(args.get("note") or "").strip()
        req = self.active_permission
        if req is None:
            return {"status": "no_pending_permission", "message": "現在承認待ちの操作はありません。"}
        ok = await self.resolve_permission(
            allowed,
            source=f"voice:gemini({note})" if note else "voice:gemini",
            speak_ack=False,
        )
        return {
            "status": "resolved" if ok else "already_resolved",
            "task_id": req.task_id,
            "allowed": allowed,
            "detail": req.detail,
        }

    # ---- Background sub-agent callbacks -----------------------------------------------------
    async def _on_task_update(self, task: BackgroundTask) -> None:
        if task.task_id not in self._seen_task_ids:
            self._seen_task_ids.add(task.task_id)
            self.cues.play("task_start")
        if task.status in ("completed", "failed") and task.task_id not in self._done_task_ids:
            self._done_task_ids.add(task.task_id)
            self.cues.play("task_done")
            self._log(f"  📦 [SUBAGENT {task.task_id} {task.status}] {task.goal[:60]}")

    async def _on_task_complete(self, task: BackgroundTask) -> None:
        if self._stopped or task.reported or task.status == "aborted":
            return
        if self.mode != "ACTIVE" or not self.live.connected:
            if task not in self._pending_reports:
                self._pending_reports.append(task)
            self._log(f"[REPORT QUEUED] {task.task_id} を報告待ちキューに追加しました")
            return
        await self._send_task_report(task)

    async def _flush_pending_reports(self) -> None:
        if self.mode != "ACTIVE" or not self.live.connected:
            return
        while self._pending_reports:
            task = self._pending_reports.popleft()
            if task.reported or task.status == "aborted":
                continue
            await self._send_task_report(task)

    async def _send_task_report(self, task: BackgroundTask) -> None:
        task.reported = True
        body = (task.result_text or "").strip()
        if len(body) > 1800:
            body = body[:1800].rstrip() + "\n...(省略)"
        payload = (
            "[TASK_COMPLETED]\n"
            f"タスクID: {task.task_id}\n"
            f"ステータス: {task.status}\n"
            f"依頼内容: {task.goal}\n"
            f"実行結果:\n{body or '(出力なし)'}\n\n"
            "上記の裏エージェントの作業完了を、自然な話し言葉で簡潔（1〜3文）にユーザーへ報告してください。"
        )
        self._log(f"[REPORT -> GEMINI] {task.task_id} ({task.status})")
        await self.live.send_text_turn(payload, end_of_turn=True)

    async def _on_permission_request(self, req: PermissionRequest) -> bool:
        self._pending_permissions.append(req)
        self.cues.play("approval")
        self._log(f"[⚠️ 承認待ち] [{req.task_id}] {req.detail} ({req.reason})")
        self._log("  -> 声で「いいよ / だめ」 または Ctrl+Y(許可) / Ctrl+N(拒否)")

        task_obj = self.opus_manager.tasks.get(req.task_id)
        task_goal = (req.task_goal or (task_obj.goal if task_obj is not None else "")).strip()
        raw_input_preview = ""
        if req.tool_input:
            try:
                raw_input_preview = json.dumps(req.tool_input, ensure_ascii=False)[:350]
            except Exception:
                raw_input_preview = str(req.tool_input)[:350]
        prompt = (
            "[PERMISSION_REQUEST]\n"
            f"タスクID: {req.task_id}\n"
            f"タスク目的: {task_goal or '(不明)'}\n"
            f"承認が必要な理由: {req.reason}\n"
            f"ツール名: {req.tool_name}\n"
            f"実行内容: {req.detail}\n"
            f"{f'引数抜粋: {raw_input_preview}' if raw_input_preview else ''}\n\n"
            "裏エージェントが上記の操作を実行する前にオーナーの承認を待っています。\n"
            "何のための作業かと実行内容を短く分かりやすく口頭で伝え、「実行してもいい？」と確認してください。\n"
            "ユーザーから明確な許可または拒否の返答を受けたら `resolve_permission` ツールを呼んでください。"
        )
        if self.live.connected:
            await self.live.send_text_turn(prompt, end_of_turn=True)

        try:
            return await req.future
        finally:
            with contextlib.suppress(ValueError):
                self._pending_permissions.remove(req)
