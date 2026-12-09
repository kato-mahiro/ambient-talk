"""Core Ambient Talk orchestrator: SLEEP/ACTIVE lifecycle, Soniox, Camera, Jev, Claude, TTS, MySQL."""

from __future__ import annotations

import asyncio
import random
import time
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from ..audio.echo_guard import EchoGuard
from ..audio.local_stt import LocalSttShadow
from ..audio.sound_cues import SoundCuePlayer
from ..audio.tts_player import SpeechInterruption, TtsPlayer
from ..audio.wake_monitor import WakeMonitor
from ..clients.acp import AcpMainSession, AcpTaskManager, AcpUnsafeConfigError
from ..clients.claude import (
    DIRECT_SYSTEM_PROMPT,
    MAIN_SYSTEM_PROMPT,
    BackgroundTask,
    ClaudeMainSession,
    OpusTaskManager,
)
from ..clients.gateway_tts import GatewayTtsClient
from ..clients.jev import JevClient, JevScores
from ..clients.kokoro_tts import KokoroTtsClient
from ..clients.permissions import PermissionRequest, parse_voice_approval
from ..clients.elevenlabs_stt import stream_mic_to_elevenlabs
from ..clients.soniox import SpeakerSegment, stream_mic_to_soniox
from ..clients.supertonic_tts import SupertonicTtsClient
from ..clients.voicevox import VoicevoxClient
from ..clients.workspace import detect_cli_executable, detect_project_root, ensure_claude_workspace
from ..config import Settings
from ..perception.camera_worker import CameraWorker
from ..pipeline.decision import ActionKind, decide_action
from ..reading import to_hiragana_reading
from ..storage.mysql_store import MySQLStore
from .report_arbiter import ReportQueue, build_report_offer, parse_report_reply

Mode = Literal["ACTIVE", "SLEEP"]


@dataclass
class StatusSnapshot:
    mode: Mode = "ACTIVE"
    use_jev: bool = False
    session_id: str = ""
    claude_session_id: str = ""
    active_remaining_sec: int = 600
    soniox_connected: bool = False
    camera_connected: bool = False
    mysql_connected: bool = False
    tts_connected: bool = False
    tts_speaking: bool = False
    jev_busy: bool = False
    claude_main_busy: bool = False
    address_threshold: float = 0.65
    proactive_threshold: float = 0.70
    asd_threshold: float = 0.0
    faces: list[dict[str, Any]] = field(default_factory=list)
    tasks: list[BackgroundTask] = field(default_factory=list)
    pending_reports: int = 0
    pending_permission: PermissionRequest | None = None


class AmbientOrchestrator:
    """Drives the end-to-end ambient dialogue loop and notifies any UI via callbacks."""

    def __init__(
        self,
        settings: Settings,
        *,
        use_camera: bool = True,
        use_mic: bool = True,
        use_jev: bool | None = None,
        workspace_dir: str | Path | None = None,
        claude_session_id: str | None = None,
        reset_session: bool = False,
        mic_device: int | None = None,
        camera_index: int | None = None,
        on_log: Callable[[str], None] | None = None,
        on_live_stt: Callable[[str], None] | None = None,
        on_chat: Callable[[str, str, str], None] | None = None,
    ) -> None:
        self.settings = settings
        self.use_camera = use_camera
        self.use_mic = use_mic
        self.use_jev: bool = settings.use_jev if use_jev is None else use_jev
        self.mic_device = mic_device
        self.camera_index = settings.camera_index if camera_index is None else camera_index
        self._on_log = on_log
        self._on_live_stt = on_live_stt
        # Structured transcript feed for chat-style UIs: (role, speaker, text), role in {"user", "ai"}
        self._on_chat = on_chat

        self.mode: Mode = "ACTIVE"
        self.session_id: str = self._new_session_id()
        self.address_threshold: float = settings.address_threshold
        self.proactive_threshold: float = settings.proactive_threshold
        self.asd_threshold: float = settings.asd_threshold
        self._last_activity_ts: float = time.monotonic()

        self.mysql = MySQLStore(settings)
        self.echo_guard = EchoGuard()
        backend = settings.tts_backend.lower()
        if backend == "gateway" and settings.ai_gateway_api_key:
            tts_client: Any = GatewayTtsClient(
                settings.ai_gateway_api_key,
                endpoint=settings.gateway_tts_url,
                model=settings.gateway_tts_model,
                voice=settings.gateway_tts_voice,
                output_format=settings.gateway_tts_format,
            )
            self._effective_tts_backend = "gateway"
        elif backend == "voicevox":
            tts_client = VoicevoxClient(
                settings.voicevox_url,
                settings.voicevox_speaker_id,
                speed_scale=settings.voicevox_speed_scale,
            )
            self._effective_tts_backend = "voicevox"
        elif backend == "kokoro":
            tts_client = KokoroTtsClient(
                models_dir=Path(settings.models_dir),
                voice=settings.kokoro_voice,
                speed_scale=settings.kokoro_speed_scale,
            )
            self._effective_tts_backend = "kokoro"
        else:
            tts_client = SupertonicTtsClient(
                models_dir=Path(settings.models_dir),
                voice=settings.supertonic_voice,
                speed_scale=settings.supertonic_speed_scale,
                total_steps=settings.supertonic_steps,
            )
            self._effective_tts_backend = "supertonic"
        self.tts = TtsPlayer(
            tts_client,
            on_play_start=self.echo_guard.record_ai_speech,
            on_synth_done=self._on_tts_synth_done,
            normalize=settings.tts_normalize_enabled,
            track_progress=bool(getattr(settings, "tts_progress_tracking_enabled", True)),
        )
        self.jev = JevClient(settings.ai_gateway_api_key, settings.jev_endpoint, settings.jev_model)
        project_root = detect_project_root()
        self.workspace_dir = ensure_claude_workspace(
            workspace_dir if workspace_dir is not None else settings.claude_workspace_dir,
            project_root=project_root,
            obsidian_vault_dir=settings.obsidian_vault_dir,
            agent_name=settings.agent_name,
            wake_word=settings.wake_word,
        )
        eff_session = (claude_session_id if claude_session_id is not None else settings.claude_session_id).strip() or None
        main_prompt = MAIN_SYSTEM_PROMPT if self.use_jev else DIRECT_SYSTEM_PROMPT
        self._main_notice = ""
        main: ClaudeMainSession | AcpMainSession | None = None
        self.main_model_label = settings.claude_main_model
        if settings.main_backend.strip().lower() == "acp":
            acp_main_model = settings.acp_main_model.strip() or settings.acp_model.strip()
            try:
                main = AcpMainSession(
                    settings.acp_command,
                    model=acp_main_model,
                    system_prompt=main_prompt,
                    cwd=self.workspace_dir,
                    session_store_path=self.workspace_dir / "session-acp.json",
                    reset_session=reset_session,
                    trust_unverified=settings.acp_trust_unverified_agent,
                    request_timeout_sec=settings.acp_request_timeout_sec,
                    readonly_tools=settings.acp_main_readonly_tools_enabled,
                    on_log=self._log,
                )
                self.main_model_label = f"acp:{acp_main_model or 'default'}"
                readonly_note = "read-only tools" if settings.acp_main_readonly_tools_enabled else "no tools"
                self._main_notice = (
                    f"[ACP] メイン窓口は ACP バックエンドを使います: {' '.join(main.argv)}"
                    f" (model={acp_main_model or 'agent default'}, {readonly_note})"
                )
            except AcpUnsafeConfigError as exc:
                self._main_notice = f"[WARN] メイン窓口の ACP を無効化し Claude に戻しました: {exc}"
        if main is None:
            main = ClaudeMainSession(
                model=settings.claude_main_model,
                system_prompt=main_prompt,
                cwd=self.workspace_dir,
                session_id=eff_session,
                session_store_path=self.workspace_dir / "session.json",
                session_name=settings.claude_session_name,
                reset_session=reset_session,
                autocompact_pct=settings.claude_autocompact_pct,
                on_log=self._log,
            )
        self.claude_main: ClaudeMainSession | AcpMainSession = main
        add_dirs = [d.strip() for d in settings.claude_add_dirs.split(",") if d.strip()]
        add_dirs.append(str(project_root))
        task_kwargs: dict[str, Any] = {
            "cwd": self.workspace_dir,
            "add_dirs": add_dirs,
            "obsidian_vault_dir": settings.obsidian_vault_dir,
            "cli_bin": detect_cli_executable(project_root),
            "permission_timeout_sec": settings.permission_timeout_sec,
            "on_update": self._on_task_update,
            "on_complete": self._on_task_complete,
            "on_permission_request": self._on_permission_request,
            "on_permission_log": self._log,
        }
        task_mgr: OpusTaskManager | None = None
        self._backend_notice = ""
        if settings.sub_backend.strip().lower() == "acp":
            try:
                task_mgr = AcpTaskManager(
                    settings.acp_command,
                    default_model=settings.acp_model,
                    force_ask=settings.acp_force_ask,
                    trust_unverified=settings.acp_trust_unverified_agent,
                    request_timeout_sec=settings.acp_request_timeout_sec,
                    **task_kwargs,
                )
                self._backend_notice = f"[ACP] 裏タスクは ACP バックエンドを使います: {' '.join(task_mgr.argv)}"
            except AcpUnsafeConfigError as exc:
                self._backend_notice = f"[WARN] ACP バックエンドを無効化し Claude に戻しました: {exc}"
        if task_mgr is None:
            task_mgr = OpusTaskManager(model=settings.claude_sub_model, **task_kwargs)
        self.opus_manager: OpusTaskManager = task_mgr
        self._pending_permissions: deque[PermissionRequest] = deque()
        self.cues = SoundCuePlayer(enabled=settings.sound_cues, volume=settings.sound_cues_volume)
        self._seen_task_ids: set[str] = set()
        self._done_task_ids: set[str] = set()
        self.camera: CameraWorker | None = None

        self.soniox_connected: bool = False
        self.jev_busy: bool = False

        # Two separate context lanes for Jev (20 items each) so background TV/chatter
        # never pushes out direct AI dialogue history.
        self._ai_dialogue_history: deque[dict[str, Any]] = deque(maxlen=20)
        self._ambient_background_log: deque[dict[str, Any]] = deque(maxlen=20)
        self._last_ambient_sent_to_claude_ts: float = 0.0
        self._last_ai_reply_ts: float = 0.0
        self._last_partial_ts: float = 0.0
        self._partial_barge_task: asyncio.Task[None] | None = None
        # Endpoint debounce: Soniox <end> fires on short pauses, so keep endpoint text until the
        # speaker has actually stopped (no new partial for stt_endpoint_hold_sec).
        self._endpoint_hold_task: asyncio.Task[None] | None = None
        self._endpoint_hold_segs: list[tuple[str, str]] = []
        self._endpoint_hold_started_ts: float = 0.0
        # One-shot note of an utterance cut off by barge-in / <stop_tts/> (consumed by next prompt).
        self._pending_interruption: SpeechInterruption | None = None
        # Monotonic time the owner last approved a report offer (skip re-asking for a while).
        self._report_approved_at: float = 0.0
        # speaker -> (buffered_text, merge_count, updated_at, target_action, last_scores)
        self._pending_by_speaker: dict[str, tuple[str, int, float, ActionKind, JevScores | None]] = {}
        self._wait_more_timer: asyncio.Task[None] | None = None
        self._wait_more_speaker: str | None = None
        # (speaker, text, is_manual, forced_action, forced_scores)
        self._utterance_queue: asyncio.Queue[
            tuple[str, str, bool, ActionKind | None, JevScores | None]
        ] = asyncio.Queue()
        self._stt_enqueue_times: deque[float] = deque()
        self._inflight_utterance_tasks: set[asyncio.Task[None]] = set()

        # Speech arbitration: background reports are offered one at a time, only after silence.
        self._reports = ReportQueue(
            max_attempts=int(getattr(settings, "report_offer_max_attempts", 3)),
            retry_delay_sec=float(getattr(settings, "report_offer_retry_delay_sec", 60.0)),
            answer_timeout_sec=float(getattr(settings, "report_offer_answer_timeout_sec", 10.0)),
        )
        self._report_offer_note: str = ""  # one-shot prompt note after an ambiguous answer
        self._report_in_progress: bool = False
        self._turn_active: bool = False
        self._last_user_utterance_ts: float = 0.0
        self._spoken_permission_ids: set[str] = set()
        # (kind, label, future) while a sub-agent start/stop awaits the owner's spoken yes/no.
        self._pending_subagent_confirm: tuple[str, str, asyncio.Future[bool]] | None = None
        # Serialises confirmation batches so two turns never ask at the same time.
        self._subagent_action_lock = asyncio.Lock()
        self._subagent_action_tasks: set[asyncio.Task[None]] = set()
        self._arbiter_task: asyncio.Task[None] | None = None

        # Local wake-word monitor used only while in SLEEP (Silero VAD + SenseVoice).
        self.wake_monitor: WakeMonitor | None = None
        self._wake_warm_task: asyncio.Task[bool] | None = None
        # Shadow local STT that runs alongside Soniox in ACTIVE and only logs its text.
        self.local_stt: LocalSttShadow | None = None
        self._loop: asyncio.AbstractEventLoop | None = None

        self._soniox_task: asyncio.Task[None] | None = None
        self._processor_task: asyncio.Task[None] | None = None
        self._timer_task: asyncio.Task[None] | None = None
        self._stopped = False
        self._log_file = Path("logs") / "ambient-talk.log"
        self._log_file.parent.mkdir(parents=True, exist_ok=True)

    def _new_session_id(self) -> str:
        return f"sess_{time.strftime('%H%M%S')}_{uuid.uuid4().hex[:4]}"

    def _log(self, msg: str) -> None:
        try:
            with self._log_file.open("a", encoding="utf-8") as fh:
                fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}\n")
        except OSError:
            pass
        if self._on_log:
            self._on_log(msg)

    def _on_tts_synth_done(self, sentence: str, synth_ms: float, dur_sec: float) -> None:
        try:
            with self._log_file.open("a", encoding="utf-8") as fh:
                fh.write(
                    f"{time.strftime('%Y-%m-%d %H:%M:%S')} [TTS] synth={synth_ms:.0f}ms audio={dur_sec:.2f}s {sentence}\n"
                )
        except OSError:
            pass

    def _emit_chat(self, role: str, speaker: str, text: str) -> None:
        if self._on_chat and text.strip():
            try:
                self._on_chat(role, speaker, text.strip())
            except Exception:
                pass

    def _set_live_stt(self, text: str) -> None:
        if self._on_live_stt:
            self._on_live_stt(text)

    def get_status(self) -> StatusSnapshot:
        faces = (
            self.camera.get_recent_faces_snapshot(window_sec=1.5, live_speaking=True)
            if self.camera
            else []
        )
        rem = max(0, int(self.settings.active_timeout_seconds - (time.monotonic() - self._last_activity_ts)))
        return StatusSnapshot(
            mode=self.mode,
            use_jev=self.use_jev,
            session_id=self.session_id,
            claude_session_id=self.claude_main.session_id or "",
            active_remaining_sec=rem if self.mode == "ACTIVE" else 0,
            soniox_connected=self.soniox_connected,
            camera_connected=self.camera is not None,
            mysql_connected=self.mysql.connected,
            tts_connected=self.tts.available,
            tts_speaking=self.tts.is_speaking,
            jev_busy=self.jev_busy,
            claude_main_busy=self.claude_main.busy,
            address_threshold=self.address_threshold,
            proactive_threshold=self.proactive_threshold,
            asd_threshold=self.asd_threshold,
            faces=faces,
            tasks=list(self.opus_manager.tasks.values()),
            pending_reports=len(self.opus_manager.pending_reports),
            pending_permission=self.active_permission,
        )

    @property
    def active_permission(self) -> PermissionRequest | None:
        while self._pending_permissions and self._pending_permissions[0].future.done():
            self._pending_permissions.popleft()
        return self._pending_permissions[0] if self._pending_permissions else None

    async def _on_permission_request(self, req: PermissionRequest) -> bool:
        self._pending_permissions.append(req)
        self.cues.play("approval")
        self._log(f"[⚠️ 承認待ち] [{req.task_id}] {req.detail} ({req.reason})")
        self._log("  -> 声で「いいよ / だめ」 または Ctrl+Y(許可) / Ctrl+N(拒否)")
        try:
            await self._speak_permission_prompt_when_free(req)
            return await req.future
        finally:
            self._spoken_permission_ids.discard(req.request_id)
            try:
                self._pending_permissions.remove(req)
            except ValueError:
                pass

    async def _speak_permission_prompt_when_free(self, req: PermissionRequest) -> None:
        """Voice the permission prompt without talking over a reply, the owner or a report.

        Highest-priority speech: it only waits for a short silence (and for earlier prompts),
        and is spoken anyway after ``permission_prompt_max_wait_sec``.
        """
        silence = float(getattr(self.settings, "permission_prompt_silence_sec", 1.0))
        max_wait = float(getattr(self.settings, "permission_prompt_max_wait_sec", 20.0))
        deadline = time.monotonic() + max(0.0, max_wait)
        forced = False
        while not req.future.done():
            if self.active_permission is req:
                if self._floor_is_quiet(silence):
                    break
                if time.monotonic() >= deadline:
                    forced = True
                    break
            await asyncio.sleep(0.2)
        if req.future.done():
            return  # resolved from the TUI (or timed out) before it had to be spoken
        # An unanswered report offer would steal the "いいよ" -> put it back (not counted).
        if self._reports.current is not None:
            self._reports.defer(time.monotonic(), count_attempt=False)
            self._log("[ARBITER] 権限確認を優先するため、報告の確認を保留に戻しました")
        if forced:
            self._log("[ARBITER] 沈黙待ちが上限に達したため権限確認を発話します")
        prompt_spoken = f"ちょっと確認していい？{req.spoken_summary} いいよか、だめで教えてね。"
        self._spoken_permission_ids.add(req.request_id)
        await self._say(prompt_spoken)

    async def resolve_permission(
        self,
        allow: bool,
        *,
        source: str = "tui",
        speak_ack: bool = True,
    ) -> bool:
        req = self.active_permission
        if req is None or req.future.done():
            return False
        req.future.set_result(allow)
        label = "✅ 許可" if allow else "🛑 拒否"
        self._log(f"[PERM {label}] ({source}) [{req.task_id}] {req.detail}")
        if speak_ack:
            ack = "了解、実行するね。" if allow else "わかった、やめておくね。"
            self.echo_guard.record_ai_speech(ack)
            self._log(f"  🤖 <speak> {ack}")
            self._emit_chat("ai", "ドロシー", ack)
            await self.tts.enqueue(ack)
        return True

    # A dispatch goal that touches these paths/words edits ambient-talk itself.
    _SELF_MODIFY_PATH_MARKERS = (
        "src/ambient_talk/",
        ".env",
        "config.py",
        "orchestrator.py",
        "clients/",
        "audio/",
        "runtime/",
    )
    _SELF_MODIFY_WORDS = ("設定", "実装", "コード")

    @classmethod
    def _is_self_modification_goal(cls, goal: str) -> bool:
        """True when the task looks like it rewrites ambient-talk's own config/code."""
        text = (goal or "").lower()
        if any(marker in text for marker in cls._SELF_MODIFY_PATH_MARKERS):
            return True
        return any(word in text for word in cls._SELF_MODIFY_WORDS)

    async def _confirm_subagent_action(
        self, kind: str, label: str, *, self_modification: bool = False
    ) -> bool:
        """Voice intent check before starting/stopping a sub-agent.

        ``kind`` is "start" or "stop". Speaks one short line ("○○を裏で動かすね。いい？")
        and waits for a spoken yes/no. Timeout counts as "no": nothing starts or stops
        without the owner's confirmation.

        ``subagent_confirm_before_start`` is the blanket switch for every start, while
        ``subagent_confirm_on_self_modify`` keeps self-modification tasks confirmed even when
        ordinary starts run without asking.
        """
        if kind == "start":
            enabled = self.settings.subagent_confirm_before_start or (
                self_modification and self.settings.subagent_confirm_on_self_modify
            )
        else:
            enabled = self.settings.subagent_confirm_before_stop
        if not enabled:
            return True
        short = " ".join((label or "この作業").split())
        if len(short) > 20:
            short = short[:20] + "…"
        if kind == "stop":
            spoken = f"「{short}」を止めていい？"
        elif self_modification:
            spoken = (
                "これは わたし じしんの せっていや つくりを かえる しごと だから、"
                "さきに かくにん させてね。"
                f"「{short}」を かえる ために うらで うごかすよ。いい？"
            )
        else:
            spoken = f"「{short}」について調べていい？"
        if self_modification and kind == "start":
            self._log(f"[SUBAGENT SELF-MOD] 自己改変タスクのため起動前に確認: {short}")
        fut: asyncio.Future[bool] = asyncio.get_running_loop().create_future()
        self._pending_subagent_confirm = (kind, short, fut)
        action = "起動" if kind == "start" else "停止"
        allowed = False
        try:
            await self._say(spoken, history=False)
            timeout = float(getattr(self.settings, "subagent_confirm_timeout_sec", 20.0))
            allowed = await asyncio.wait_for(asyncio.shield(fut), timeout=max(1.0, timeout))
        except asyncio.TimeoutError:
            self._log(f"[SUBAGENT CONFIRM] 返事が無いため{action}しません: {short}")
            await self._say("確認が取れなかったから、今は止めておくね。", history=False)
        finally:
            if self._pending_subagent_confirm is not None and self._pending_subagent_confirm[2] is fut:
                self._pending_subagent_confirm = None
        if allowed:
            self._log(f"[SUBAGENT CONFIRM] 許可: {action} {short}")
        return allowed

    async def _resolve_subagent_confirm(self, allow: bool, *, source: str = "voice") -> bool:
        """Resolve the pending start/stop confirmation with a spoken yes/no."""
        pending = self._pending_subagent_confirm
        if pending is None or pending[2].done():
            return False
        kind, label, fut = pending
        fut.set_result(allow)
        label_txt = "✅ 許可" if allow else "🛑 拒否"
        action = "起動" if kind == "start" else "停止"
        self._log(f"[SUBAGENT CONFIRM {label_txt}] ({source}) {action}: {label}")
        if not allow:
            ack = "わかった、やめておくね。"
        elif kind == "start":
            ack = "了解、裏で動かすね。"
        else:
            ack = "了解、止めるね。"
        await self._say(ack, history=False)
        return True

    async def _say(self, text: str, *, history: bool = True) -> None:
        """Speak a locally generated line (no Claude turn) and record it like a reply."""
        self.echo_guard.record_ai_speech(text)
        self._log(f"  🤖 <speak> {text}")
        self._emit_chat("ai", "ドロシー", text)
        now = time.monotonic()
        self._last_ai_reply_ts = now
        if history:
            self._ai_dialogue_history.append({"role": "ai", "speaker_label": "AI", "text": text, "ts": now})
        await self.tts.enqueue(text)

    # ------------------------------------------------------------------ speech arbitration
    def _floor_is_quiet(self, silence_sec: float, now: float | None = None) -> bool:
        """True when nobody (owner or AI) holds the floor and it has been quiet for `silence_sec`.

        Busy if: Claude is generating, TTS is playing/queued, an utterance is queued or being
        processed, a WAIT_MORE buffer/timer is pending (owner may continue), or a report is
        being narrated. Quiet time counts from the latest of: user endpoint, STT partial,
        TTS end, AI reply.
        """
        now = time.monotonic() if now is None else now
        if self.claude_main.busy or self._turn_active or self._report_in_progress:
            return False
        tts_busy = getattr(self.tts, "has_pending", None)
        if self.tts.is_speaking or (tts_busy is True):
            return False
        if not self._utterance_queue.empty() or self._pending_by_speaker:
            return False
        if self._wait_more_timer is not None and not self._wait_more_timer.done():
            return False
        last_activity = max(
            self._last_partial_ts,
            self._last_user_utterance_ts,
            self.tts.last_ended_at,
            self._last_ai_reply_ts,
        )
        return (now - last_activity) >= silence_sec

    def _report_offer_prompt_block(self) -> str:
        """One-shot context for Claude after the owner gave an unrelated answer to an offer."""
        note = self._report_offer_note
        self._report_offer_note = ""
        return note

    async def _arbiter_loop(self) -> None:
        """Offer queued background reports one at a time, only after a quiet stretch."""
        while not self._stopped:
            await asyncio.sleep(0.25)
            try:
                await self._arbiter_tick()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._log(f"[ARBITER ERR] {exc}")

    async def _arbiter_tick(self, now: float | None = None) -> None:
        now = time.monotonic() if now is None else now
        if self.mode != "ACTIVE":
            return
        cur = self._reports.current
        if cur is not None:
            if self._reports.offer_expired(now) and self._floor_is_quiet(0.0, now):
                tid = cur.entry.task.task_id
                outcome = self._reports.defer(now)
                self._log(f"[ARBITER] {tid} の報告確認に返事がないため{'破棄' if outcome == 'dropped' else '後で再確認'}します")
            return
        if self.active_permission is not None:
            return  # permission prompts outrank reports
        silence = float(getattr(self.settings, "report_offer_silence_sec", 4.0))
        entry = self._reports.next_ready(now)
        if entry is None or not self._floor_is_quiet(silence, now):
            return
        task = entry.task
        grace = float(getattr(self.settings, "report_offer_approval_grace_sec", 0.0))
        in_grace = grace > 0 and getattr(self, "_report_approved_at", 0.0) > 0 and (now - getattr(self, "_report_approved_at", 0.0)) < grace
        if in_grace:
            self._log(f"[ARBITER] {task.task_id} は直前に報告を了承済み（{int(now - getattr(self, '_report_approved_at', 0.0))}秒前）のため確認を省略して話します")
            self._reports.start_offer(entry, now, "")
            self._reports.accept()
            await self._report_task(task, approved=True)
            return
        if not bool(getattr(self.settings, "report_offer_enabled", True)):
            self._reports.start_offer(entry, now, "")
            self._reports.accept()
            await self._report_task(task, approved=False)
            return
        # If the owner is in front of the screen and the floor has been quiet, start reporting automatically.
        faces = self.camera.get_recent_faces_snapshot(window_sec=5.0) if self.camera else []
        owner_present = (self.camera is None) or self._has_owner_face(faces)
        if owner_present:
            self._log(f"[ARBITER] オーナーが画面前にいて静かなため {task.task_id} の報告を自動で開始します")
            self._reports.start_offer(entry, now, "")
            self._reports.accept()
            await self._report_task(task, approved=True)
            return
        text = build_report_offer(
            task,
            max_chars=int(getattr(self.settings, "report_offer_label_max_chars", 24)),
            retry=entry.attempts > 0,
        )
        self._reports.start_offer(entry, now, text)
        self._log(f"[ARBITER] {task.task_id} の報告を確認します (残り {len(self._reports) - 1} 件)")
        await self._say(text)
        # Restart the answer timer from when the offer was voiced (approx. now).
        if self._reports.current is not None:
            self._reports.current.asked_at = time.monotonic()

    async def _handle_report_offer_reply(
        self,
        spk: str,
        raw_seg: str,
        faces: list[dict[str, Any]],
        *,
        is_manual: bool,
    ) -> bool:
        """Apply the owner's answer to the pending report offer. True = utterance consumed."""
        cur = self._reports.current
        if cur is None:
            return False
        task = cur.entry.task
        verdict = parse_report_reply(raw_seg.strip())
        now = time.monotonic()
        if verdict == "allow":
            ok_auth, auth_reason = self._is_owner_voice_authorized(faces, is_manual=is_manual)
            if not ok_auth:
                # Camera mouth detection is only auxiliary here: a clear spoken "いいよ" to our own
                # offer is enough (narrating a report is harmless, unlike tool approvals).
                if bool(getattr(self.settings, "report_offer_trust_voice_allow", True)):
                    self._log(f"[ARBITER] カメラ判定は否定的 ({auth_reason}) だが音声で明確に了承されたので許可: [{spk}] {raw_seg.strip()}")
                else:
                    self._log(f"[ARBITER] 報告の許可を保留 ({auth_reason}): [{spk}] {raw_seg.strip()}")
                    return False
            self._reports.accept()
            self._report_approved_at = now
            self._log(f"[ARBITER] {task.task_id} の報告を了承されたので詳細を話します")
            self.tts.stop()
            await self._report_task(task, approved=True)
            return True
        if verdict == "discard":
            self._reports.discard()
            self._log(f"[ARBITER] {task.task_id} の報告は不要とのことなので破棄します")
            await self._say("わかった、そのほうこくはやめておくね。")
            return True
        if verdict == "later":
            outcome = self._reports.defer(now)
            self._log(f"[ARBITER] {task.task_id} の報告を{'破棄' if outcome == 'dropped' else '保留（次の沈黙で再確認）'}")
            await self._say("わかった、またあとでね。" if outcome != "dropped" else "わかった、このほうこくはやめておくね。")
            return True
        # Unrelated / ambiguous: let the utterance go through normally and ask again at the
        # next quiet stretch (counts as an attempt so it can never loop forever).
        outcome = self._reports.defer(now, delay_sec=0.0)
        self._report_offer_note = (
            "【報告の確認について】\n"
            f"  直前にドロシーは「{cur.text}」と聞いたが、返事は報告への許可ではなかったので報告は保留中。\n"
            "  いまの発話には普通に応じること（報告内容は話さない）。\n"
        )
        self._log(
            f"[ARBITER] 報告確認への返事ではないため{'破棄' if outcome == 'dropped' else '保留に戻します'}: "
            f"[{spk}] {raw_seg.strip()}"
        )
        return False

    @staticmethod
    def _is_owner_face(face: dict[str, Any]) -> bool:
        return bool(face.get("is_owner_face")) or face.get("face_id") == "face_owner"

    @classmethod
    def _has_owner_face(cls, faces: list[dict[str, Any]], *, mouth_moving: bool = False) -> bool:
        return any(
            cls._is_owner_face(f) and (not mouth_moving or bool(f.get("mouth_moving")))
            for f in faces
        )

    def _decide_subagent_confirm(
        self, spk: str, text: str, faces: list[dict[str, Any]], *, is_manual: bool
    ) -> bool | None:
        """Evaluate a spoken yes/no for a pending sub-agent confirm. Returns True/False if consumed, else None."""
        pending = self._pending_subagent_confirm
        if pending is None or pending[2].done():
            return None
        verdict = parse_voice_approval(text.strip())
        if verdict == "deny":
            return False
        if verdict != "allow":
            return None
        ok_auth, auth_reason = self._is_owner_voice_authorized(faces, is_manual=is_manual)
        if ok_auth:
            return True
        self._log(f"[SUBAGENT CONFIRM] 音声許可を保留 ({auth_reason}): [{spk}] {text.strip()}")
        return None

    def _is_owner_voice_authorized(self, faces: list[dict[str, Any]], *, is_manual: bool) -> tuple[bool, str]:
        """Prevent TV or non-owner bystanders from voice-approving dangerous commands."""
        if is_manual or not faces:
            return True, "ok"
        owner_visible = self._has_owner_face(faces)
        owner_speaking = self._has_owner_face(faces, mouth_moving=True)
        other_speaking = any(not self._is_owner_face(f) and bool(f.get("mouth_moving")) for f in faces)
        if owner_visible:
            # オーナー以外の誰かが明確に喋っているときだけ拒否。
            # オーナー在席中の短い「いいよ」は LR-ASD で口動きが拾えないため許可する。
            if other_speaking and not owner_speaking:
                return False, "オーナー本人の発話ではないため"
            return True, "ok"
        if not other_speaking:
            return False, "カメラ上でオーナー不在かつ誰も口が動いていない（テレビ/外部音声の可能性）"
        return True, "ok"

    def _permission_prompt_block(self) -> str:
        req = self.active_permission
        if req is None:
            return ""
        return (
            "【現在承認待ちの操作】\n"
            f"  タスク: {req.task_id} / ツール: {req.tool_name} / 理由: {req.reason}\n"
            f"  詳細: {req.detail}\n"
            "  ※ユーザーが明確に許可したら <approve_tool/>、拒否したら <deny_tool/> を出力してください。\n"
        )

    async def start(self) -> None:
        self._loop = asyncio.get_running_loop()
        from .. import __version__
        self._log(f"[SYS] Ambient Talk v{__version__} 起動中...")
        self._emit_chat("system", "SYS", f"Ambient Talk v{__version__} 起動")

        # 1. MySQL 8 (graceful offline fallback)
        if await self.mysql.connect():
            self._log(f"[OK ] MySQL 8 接続済み ({self.settings.mysql_host}:{self.settings.mysql_port}/{self.settings.mysql_database})")
        else:
            self._log("[WARN] MySQL 8 未接続（docker compose up -d で有効化。現在はメモリのみで継続）")

        # 2. TTS (Vercel AI Gateway ElevenLabs Flash default, or local Supertonic/Kokoro/VOICEVOX)
        if await self.tts.start():
            asyncio.create_task(self._warm_filler_cache())
            backend = self._effective_tts_backend
            if backend == "gateway":
                tts_label = f"Cloud Gateway ({self.settings.gateway_tts_model})"
            elif backend == "voicevox":
                tts_label = f"VOICEVOX ({self.settings.voicevox_url})"
            elif backend == "kokoro":
                tts_label = f"Kokoro ONNX ({self.settings.kokoro_voice})"
            else:
                tts_label = f"Supertonic-3 ONNX ({self.settings.supertonic_voice}, steps={self.settings.supertonic_steps})"
            self._log(f"[OK ] TTS 準備完了: {tts_label}")
        else:
            self._log(f"[WARN] TTS 初期化失敗 ({self._effective_tts_backend}) — 画面ログのみで継続")

        if self._backend_notice:
            self._log(self._backend_notice)
        if self._main_notice:
            self._log(self._main_notice)

        # 2.5 Pre-warm persistent Claude CLI subprocess (stream-json)
        try:
            await self.claude_main.start()
            route_mode = "Jev -> Claude" if self.use_jev else "Direct Claude (Jev OFF)"
            sid_short = (self.claude_main.session_id or "auto")[:12]
            self._log(
                f"[OK ] Claude メイン窓口常駐起動済み (model={self.main_model_label}, {route_mode}, cwd={self.workspace_dir}, session={sid_short})"
            )
        except Exception as exc:
            self._log(f"[WARN] Claude 常駐事前起動スキップ: {exc}")

        # 3. Camera worker (MediaPipe face/gaze + MobileFaceNet ID + LR-ASD ONNX)
        if self.use_camera:
            try:
                self.camera = CameraWorker(
                    camera_index=self.camera_index,
                    fps=self.settings.camera_fps,
                    data_dir=Path(self.settings.data_dir),
                    models_dir=Path(self.settings.models_dir),
                    match_threshold=self.settings.face_match_threshold,
                    asd_threshold=self.asd_threshold,
                    asd_hold_sec=self.settings.asd_hold_sec,
                    asd_window_sec=self.settings.asd_window_sec,
                    mouth_delta_threshold=self.settings.mouth_delta_threshold,
                    max_unpinned=self.settings.max_unpinned_identities,
                )
                self.camera.start()
                self._log(
                    f"[OK ] カメラ稼働中 (/dev/video{self.camera_index}, owner={self.camera.registry.has_owner}, LR-ASD ONNX)"
                )
            except Exception as exc:
                self.camera = None
                self._log(f"[WARN] カメラ起動失敗（音声のみで継続）: {exc}")

        self._processor_task = asyncio.create_task(self._processor_loop())
        self._timer_task = asyncio.create_task(self._sleep_timer_loop())
        self._arbiter_task = asyncio.create_task(self._arbiter_loop())

        self._init_wake_monitor()

        if self.mode == "ACTIVE":
            self._start_soniox()
            self._start_local_stt()

    async def stop(self) -> None:
        self._stopped = True
        self._cancel_wait_more_timer()
        self._cancel_endpoint_hold()
        self._stop_local_stt()
        self._stop_soniox()
        self._stop_wake_monitor()
        if self.wake_monitor is not None:
            self.wake_monitor.aclose()
        if self.local_stt is not None:
            self.local_stt.aclose()
            self.local_stt = None
        if self._wake_warm_task is not None:
            self._wake_warm_task.cancel()
            self._wake_warm_task = None
        for task in (self._processor_task, self._timer_task, self._arbiter_task):
            if task is not None:
                task.cancel()
        await self.claude_main.close()
        await self.opus_manager.close_all()
        await self.tts.close()
        await self.mysql.close()
        if self.camera is not None:
            self.camera.stop()
            self.camera = None

    def adjust_address_threshold(self, delta: float) -> float:
        self.address_threshold = round(max(0.10, min(0.95, self.address_threshold + delta)), 2)
        self._log(f"[CFG] address_threshold -> {self.address_threshold:.2f}")
        return self.address_threshold

    def adjust_asd_threshold(self, delta: float) -> float:
        new_val = round(max(-2.0, min(3.0, self.asd_threshold + delta)), 2)
        self.asd_threshold = new_val
        if self.camera is not None:
            self.camera.set_asd_threshold(new_val)
        self._log(f"[CFG] asd_threshold -> {new_val:+.1f}")
        return new_val

    def _should_duck_for_live_speech(self, faces_now: list[dict]) -> bool:
        """Duck TTS only for verified owner speech, never for ambient audio (radio, speakers).

        Requires ducking to be enabled in settings AND the owner's face to be visible with the
        camera (LR-ASD) reporting its mouth moving. No camera / no faces -> no ducking.
        """
        if not getattr(self.settings, "tts_ducking_enabled", False):
            return False
        return self._has_owner_face(faces_now, mouth_moving=True)

    _BACKCHANNEL_PARTIALS = frozenset(
        {
            "うん", "うんうん", "ううん", "はい", "はいはい", "ええ", "へー", "へえ", "へぇ", "ほう", "ふーん",
            "ふうん", "なるほど", "なるほどね", "そう", "そうそう", "そうね", "そうだね", "ああ", "あー", "あ",
            "え", "えー", "おお", "おー", "ん", "んー", "うーん",
        }
    )

    _STOP_INTENT_WORDS = (
        "ストップ", "すとっぷ", "止まって", "とまって", "止めて", "やめて", "待って", "まって",
        "ちょっと待", "うるさい", "黙って", "だまって", "静かに",
    )

    def _should_barge_in_on_partial(self, plain: str, faces_now: list[dict]) -> bool:
        """Owner visibly talking over TTS -> stop right away (no endpoint / Claude wait).

        Requires the owner's face with LR-ASD mouth_moving, and ignores bare backchannels
        ("うん", "なるほど") so the partial must grow into real speech first.
        """
        if not getattr(self.settings, "barge_in_on_owner_mouth", True):
            return False
        norm = "".join(ch for ch in plain if ch.isalnum())
        if not norm or norm in self._BACKCHANNEL_PARTIALS:
            return False
        if getattr(self.settings, "barge_in_ignore_backchannel", True) and AmbientOrchestrator._is_backchannel_only(
            self, norm, to_hiragana_reading(plain)
        ):
            return False
        # Own TTS picked up by STT (exact / prefix / contained, raw + kana) -> never stop for it.
        guard = self.echo_guard
        if guard.text_echo_similarity(plain, to_hiragana_reading(plain)) >= guard.similarity_threshold:
            return False
        # Fuzzy match (STT-garbled echo of what we are/were saying) for short partials.
        fuzzy_th = float(getattr(self.settings, "barge_in_echo_fuzzy_threshold", 0.72))
        if fuzzy_th > 0 and len(norm) <= int(getattr(self.settings, "barge_in_echo_fuzzy_max_chars", 24)):
            if guard.fuzzy_echo_similarity(plain, to_hiragana_reading(plain)) >= fuzzy_th:
                return False
        # (b) calling the agent by name stops TTS even without face evidence.
        aliases = [
            a.strip()
            for a in str(getattr(self.settings, "agent_aliases", "")).split(",")
            if a.strip()
        ]
        wake = str(getattr(self.settings, "wake_word", "")).strip()
        if wake:
            aliases.append(wake)
        if any(a in norm for a in aliases):
            return True
        # Grace period right after TTS starts: only the name (above) or a stop word may cut it off.
        grace = float(getattr(self.settings, "barge_in_grace_sec", 1.5))
        since = float(getattr(getattr(self, "tts", None), "speaking_since", 0.0) or 0.0)
        in_grace = grace > 0 and since > 0 and (time.monotonic() - since) < grace
        # (c) a long enough utterance is treated as a real interruption (0 disables).
        long_chars = int(getattr(self.settings, "barge_in_long_chars", 40))
        if long_chars > 0 and len(norm) >= long_chars and not in_grace:
            return True
        # (a) owner's face visibly talking: short / camera-less / other-speaker partials never stop.
        if not self._has_owner_face(faces_now, mouth_moving=True):
            return False
        # Stop words need the owner's mouth too (background TV saying "待って" must not cut us off).
        if any(w in norm for w in self._STOP_INTENT_WORDS):
            return True
        if in_grace:
            return False
        return len(norm) >= int(getattr(self.settings, "barge_in_min_chars", 4))

    _BACKCHANNEL_TOKENS = (
        "うん", "ううん", "はい", "ええ", "へえ", "へー", "へぇ", "ほう", "ほー", "ふーん", "ふうん", "ふむ",
        "なるほど", "そうなんだ", "そうなんですね", "そうなの", "そっか", "そうか", "そう", "たしかに",
        "ほんと", "ほんとに", "まじ", "すごい", "いいね", "わかる", "ああ", "あー", "あ", "おお", "おー",
        "え", "えー", "ん", "んー", "うーん", "ね", "よ", "な", "ー", "っ", "〜",
    )

    _FILLER_PHRASES = {
        "neutral": [
            "なるほど、えーっとね…",
            "ふむふむ、なるほどね…",
            "あー、なるほど、えーっとね、",
            "なるほどね、そういうことか。",
            "うん、なるほどね、えーっと…",
            "ふむふむ、えーっとね、",
            "あー、そうなんですね。",
            "なるほど、えーっと…",
        ],
        "thinking": [
            "えーっとね、ちょっと考えてみるね。",
            "ちょっと待ってね、いま整理するね。",
            "えーっと、ちょっと確認するね。",
            "んーとね、そうだなぁ…",
            "えーーーっとね、ちょっと待ってね。",
            "うーん、えーっとね…",
            "ちょっと待ってね、えーっと…",
            "えーと、それについてはね、",
        ],
        "positive": [
            "うんうん、なるほどね、えーっと…",
            "おお、いいね、ちょっと待ってね。",
            "わかるよ、えーっとね…",
            "うんうん、そうだね、えーっと…",
            "なるほど、いいと思うよ、えーっとね、",
            "おお、なるほどね、ちょっと待ってね。",
            "うんうん、それいいね、えーっと…",
            "そうだね、えーっとね、",
            "いいねいいね、ちょっと待ってね。",
            "うん、わかるわかる、えーっとね…",
        ],
        "negative": [
            "うーん、ちょっとむずかしいね、えーっと…",
            "そうかぁ、なるほどね、えーっと…",
            "うーん、ちょっと待ってね…",
            "あー、そうかぁ、えーっとね…",
            "むずかしいところだね、えーっと…",
            "うーん、どうしようかな、えーっとね…",
            "そうなのかぁ、ちょっと考えてみるね。",
            "あー、なるほどね…えーっと…",
            "うーん、ちょっと整理するね。",
            "そっかぁ、えーっとね、",
        ],
    }

    async def _warm_filler_cache(self) -> None:
        try:
            n = await self.tts.warm_cache(self._FILLER_PHRASES)
            if n:
                self._log(f"[OK ] 相槌キャッシュ生成完了 ({n}件)")
        except Exception as exc:
            self._log(f"[WARN] 相槌キャッシュ生成失敗: {exc}")

    async def _maybe_play_filler(
        self,
        text: str,
        is_spoken_started: Callable[[], bool],
        *,
        directed: bool = False,
        played: dict[str, bool] | None = None,
    ) -> bool:
        if not getattr(self, "jev", None) or not self.tts.available:
            return False
        cat = await self.jev.classify_filler(text)
        if cat == "none":
            if not directed:
                return False
            cat = random.choice(("thinking", "neutral"))
        if is_spoken_started() or self.tts.is_speaking or self.tts.has_pending:
            return False
        phrase = await self.tts.enqueue_cached(cat)
        if phrase:
            if played is not None:
                played["value"] = True
            self.echo_guard.record_ai_speech(phrase)
            self._log(f"  💬 [FILLER:{cat}] {phrase}")
        return bool(phrase)

    _BUSY_NUDGE_HINTS = (
        "聞いてる", "きいてる", "聞こえてる", "きこえてる",
        "どうした", "もしもし", "おーい", "おい", "ねえ", "ねぇ",
        "反応", "大丈夫", "だいじょうぶ", "生きてる", "いきてる",
    )

    @classmethod
    def _is_busy_nudge(cls, text: str) -> bool:
        """True if text is a short 'are you listening?' nudge while the AI is already generating."""
        norm = "".join(ch for ch in text if ch.isalnum())
        if not norm or len(norm) > 18:
            return False
        kana = to_hiragana_reading(text)
        return any(h in norm or h in kana for h in cls._BUSY_NUDGE_HINTS)

    def _is_backchannel_only(self, norm: str, kana: str) -> bool:
        """True if the partial (raw or kana) is just a run of short acknowledgements ("うんうんそうだね")."""
        max_chars = int(getattr(self.settings, "barge_in_backchannel_max_chars", 16))
        tokens = AmbientOrchestrator._BACKCHANNEL_TOKENS + ("だね", "ですね", "です")
        for cand in (norm, "".join(ch for ch in (kana or "") if ch.isalnum() or ch == "ー")):
            if not cand or len(cand) > max_chars:
                continue
            ok = [False] * (len(cand) + 1)
            ok[0] = True
            for i in range(len(cand)):
                if not ok[i]:
                    continue
                for tok in tokens:
                    if cand.startswith(tok, i):
                        ok[i + len(tok)] = True
            if ok[len(cand)]:
                return True
        return False

    def _trigger_partial_barge_in(self, plain: str) -> None:
        if self._partial_barge_task is not None and not self._partial_barge_task.done():
            return
        self._log(f"[BARGE-IN] オーナー発話を検知 (途中結果) -> 即TTS停止: {plain[:30]}")
        self._partial_barge_task = asyncio.create_task(self.barge_in_stop())

    # ---------------------------------------------------------- endpoint debounce / hold
    def _cancel_endpoint_hold(self) -> None:
        """Drop a pending endpoint turn (e.g. on stop / SLEEP)."""
        if self._endpoint_hold_task is not None and not self._endpoint_hold_task.done():
            self._endpoint_hold_task.cancel()
        self._endpoint_hold_task = None
        self._endpoint_hold_segs.clear()
        self._endpoint_hold_started_ts = 0.0

    def _hold_endpoint_segments(self, kept: list[tuple[str, str]]) -> None:
        """Hold endpoint text until the owner has really stopped talking.

        Soniox emits <end> at short pauses, so a long utterance split into sentences used to
        start a reply (and TTS) while the owner was still speaking. Keep the segments and only
        enqueue them after `stt_endpoint_hold_sec` without a new partial (capped by *_max_sec).
        """
        if not kept:
            return
        self._endpoint_hold_segs.extend(kept)
        if self._endpoint_hold_started_ts <= 0.0:
            self._endpoint_hold_started_ts = time.monotonic()
        hold = float(getattr(self.settings, "stt_endpoint_hold_sec", 0.9))
        if hold <= 0:
            segs = self._endpoint_hold_segs
            self._endpoint_hold_segs = []
            self._endpoint_hold_started_ts = 0.0
            self._enqueue_endpoint_segments(segs)
            return
        if self._endpoint_hold_task is not None and not self._endpoint_hold_task.done():
            return  # the running timer will flush the extended buffer
        self._endpoint_hold_task = asyncio.create_task(self._flush_endpoint_after_quiet())

    def _owner_visibly_speaking(self) -> bool:
        """Best-effort camera check: owner's mouth is moving right now (auxiliary signal)."""
        cam = getattr(self, "camera", None)
        if cam is None:
            return False
        try:
            faces = cam.get_recent_faces_snapshot(window_sec=0.8, live_speaking=True)
        except Exception:
            return False
        return self._has_owner_face(faces, mouth_moving=True)

    async def _flush_endpoint_after_quiet(self) -> None:
        hold = max(0.05, float(getattr(self.settings, "stt_endpoint_hold_sec", 0.9)))
        max_hold = max(hold, float(getattr(self.settings, "stt_endpoint_hold_max_sec", 6.0)))
        deadline = self._endpoint_hold_started_ts + max_hold
        try:
            while not self._stopped:
                quiet = time.monotonic() - self._last_partial_ts
                if (quiet >= hold and not self._owner_visibly_speaking()) or time.monotonic() >= deadline:
                    break
                await asyncio.sleep(min(0.1, max(0.02, hold - quiet if quiet < hold else 0.1)))
        except asyncio.CancelledError:
            return
        segs = self._endpoint_hold_segs
        quiet_for = time.monotonic() - self._last_partial_ts
        self._endpoint_hold_segs = []
        self._endpoint_hold_started_ts = 0.0
        self._endpoint_hold_task = None
        if segs:
            self._log(f"[STT HOLD] 発話の続きを待ってから確定 (無音 {quiet_for:.2f}s)")
            self._enqueue_endpoint_segments(segs)

    def _enqueue_endpoint_segments(self, kept: list[tuple[str, str]]) -> None:
        if not kept:
            return
        now_enq = time.monotonic()
        merge = bool(getattr(self.settings, "stt_merge_endpoint_segments", True))
        enqueued = 0
        if merge:
            merged_spk = kept[0][0]
            merged_text = " ".join(txt for _, txt in kept if txt).strip()
            if merged_text:
                self._utterance_queue.put_nowait((merged_spk, merged_text, False, None, None))
                self._stt_enqueue_times.append(now_enq)
                enqueued = 1
        else:
            for spk, txt in kept:
                self._utterance_queue.put_nowait((spk, txt, False, None, None))
                self._stt_enqueue_times.append(now_enq)
                enqueued += 1
        self._log(
            f"[STT METRIC] merge={'on' if merge else 'off'} "
            f"raw_segs={len(kept)} enqueued={enqueued} q_depth={self._utterance_queue.qsize()}"
        )

    async def _wait_for_owner_quiet(self) -> None:
        """Hold the first spoken segment while the owner is still talking (partials arriving)."""
        quiet_sec = float(getattr(self.settings, "stt_speak_quiet_sec", 0.6))
        max_wait = float(getattr(self.settings, "stt_speak_max_wait_sec", 5.0))
        if quiet_sec <= 0 or max_wait <= 0:
            return
        deadline = time.monotonic() + max_wait
        while not self._stopped:
            quiet = time.monotonic() - self._last_partial_ts
            if (quiet >= quiet_sec and not self._owner_visibly_speaking()) or time.monotonic() >= deadline:
                return
            await asyncio.sleep(min(0.1, max(0.02, quiet_sec - quiet if quiet < quiet_sec else 0.1)))

    def _remember_interruption(self, snap: SpeechInterruption | None, *, source: str) -> None:
        """Keep what was actually voiced vs. left unsaid so the next Claude turn knows (once)."""
        # Defensive: ignore anything that is not a real snapshot (e.g. a stubbed/legacy stop()).
        if not isinstance(snap, SpeechInterruption) or not getattr(
            self.settings, "tts_progress_tracking_enabled", True
        ):
            return
        try:
            self._pending_interruption = snap
            spoken = snap.spoken_text.strip()
            remaining = snap.remaining_text.strip()
            self._log(f"[TTS PROGRESS] 中断({source}) 話した: {spoken[:60] or '(なし)'} / 未発話: {remaining[:60]}")
            # The dialogue history stored the full reply as if spoken; rewrite it to what was heard.
            key = "".join(remaining.split())
            for item in reversed(self._ai_dialogue_history):
                if item.get("role") != "ai":
                    continue
                if key and key in "".join(str(item.get("text", "")).split()) and not item.get("interrupted"):
                    item["full_text"] = item["text"]
                    item["text"] = f"{spoken}（ここで割り込まれ中断。未発話: {remaining[:60]}）"
                    item["interrupted"] = True
                break
        except Exception as exc:
            self._log(f"[TTS PROGRESS WARN] {exc}")

    def _take_interruption_note(self) -> tuple[str, SpeechInterruption | None]:
        """Pop the pending interruption note (one-shot); stale notes are discarded."""
        snap = self._pending_interruption
        self._pending_interruption = None
        if not isinstance(snap, SpeechInterruption) or not getattr(
            self.settings, "tts_progress_tracking_enabled", True
        ):
            return "", None
        try:
            max_age = float(getattr(self.settings, "tts_interruption_note_max_age_sec", 180.0))
            if time.monotonic() - snap.created_at > max_age:
                return "", None
            return snap.to_prompt_note(), snap
        except Exception:
            return "", None

    def _restore_interruption(self, snap: SpeechInterruption | None) -> None:
        if snap is not None and self._pending_interruption is None:
            self._pending_interruption = snap

    async def barge_in_stop(self) -> None:
        """Immediately halt TTS playback and cancel any ongoing main Claude generation."""
        self._remember_interruption(self.tts.stop(), source="barge-in")
        cancelled = await self.claude_main.cancel_current()
        self._log(f"[BARGE-IN] 音声停止 (main_cancelled={cancelled})")

    async def set_mode(self, new_mode: Mode) -> None:
        if new_mode == self.mode:
            return
        self.mode = new_mode
        if new_mode == "SLEEP":
            self._cancel_wait_more_timer()
            self._cancel_endpoint_hold()
            self._stop_local_stt()
            soniox_task = self._soniox_task
            self._stop_soniox()
            if soniox_task is not None:
                # Let the Soniox mic stream close before the wake monitor opens the
                # same AEC source (avoids a brief double-open / TTS echo pickup).
                await asyncio.wait({soniox_task}, timeout=3.0)
            self._start_wake_monitor()
            if self._reports.current is not None:
                # Mic is off in SLEEP: nobody can answer the offer -> keep it for later.
                self._reports.defer(time.monotonic(), count_attempt=False)
            self._set_live_stt("(SLEEP: Soniox/Jev 停止中・ローカル呼びかけ監視のみ)")
            self._log("[MODE] -> SLEEP (Soniox/Jev 停止。裏 Opus タスクは稼働継続)")
        else:
            self.session_id = self._new_session_id()
            self._last_activity_ts = time.monotonic()
            self._pending_by_speaker.clear()
            self._log(f"[MODE] -> ACTIVE (session={self.session_id})")
            self._stop_wake_monitor()
            self._start_soniox()
            self._start_local_stt()
            await self._flush_pending_reports()

    async def toggle_mode(self) -> Mode:
        await self.set_mode("SLEEP" if self.mode == "ACTIVE" else "ACTIVE")
        return self.mode

    async def submit_manual_text(self, text: str) -> None:
        """Inject a simulated utterance from the TUI input bar for easy debugging."""
        cleaned = text.strip()
        if not cleaned:
            return
        if self.mode == "SLEEP":
            await self.set_mode("ACTIVE")
        self._last_activity_ts = time.monotonic()
        self._cancel_wait_more_timer()
        await self._utterance_queue.put(("MANUAL", cleaned, True, None, None))

    def _cancel_wait_more_timer(self) -> None:
        if self._wait_more_timer is not None:
            self._wait_more_timer.cancel()
            self._wait_more_timer = None
        self._wait_more_speaker = None

    def _schedule_wait_more_flush(self, spk: str, token_ts: float, *, delay_sec: float = 2.0) -> None:
        """Auto-commit a WAIT_MORE utterance after `delay_sec` of silence so it never stalls."""
        self._cancel_wait_more_timer()
        self._wait_more_speaker = spk

        async def _timer() -> None:
            try:
                await asyncio.sleep(delay_sec)
                # If user is actively speaking partial words right now, wait briefly up to +2.5s
                deadline = time.monotonic() + 2.5
                while (time.monotonic() - self._last_partial_ts) < 1.2 and time.monotonic() < deadline:
                    await asyncio.sleep(0.3)
                entry = self._pending_by_speaker.get(spk)
                if entry is None or entry[2] != token_ts:
                    return
                text, _, _, target_action, last_scores = self._pending_by_speaker.pop(spk)
                self._log(f"[WAIT_MORE -> 自動確定] 無音 {delay_sec:.1f}s 経過のため返答を開始します")
                await self._utterance_queue.put((spk, text, False, target_action, last_scores))
            except asyncio.CancelledError:
                return

        self._wait_more_timer = asyncio.create_task(_timer())

    def _init_wake_monitor(self) -> None:
        """Create the SLEEP-only wake monitor and warm its models in the background."""
        if not self.settings.wake_monitor_enabled:
            self._log("[WAKE] ローカル呼びかけ監視は設定で無効です")
            return
        if not self.use_mic:
            return
        model_dir = self.settings.wake_monitor_model_dir.strip()
        models_root = Path(self.settings.models_dir)
        try:
            def _owner_in_front() -> bool:
                if self.camera is None:
                    return True
                faces = self.camera.get_recent_faces_snapshot(window_sec=3.0)
                return self._has_owner_face(faces)

            vad_only = bool(getattr(self.settings, "wake_on_owner_speech", True))
            self.wake_monitor = WakeMonitor(
                on_wake=self._on_wake_detected,
                on_log=lambda m: (self._log(m), self._emit_chat("system", "WAKE", m) if m.startswith("[WAKE STT]") else None),
                model_dir=Path(model_dir) if model_dir else models_root / "sense-voice",
                vad_model_path=models_root / "silero_vad.onnx",
                aliases=self.settings.wake_monitor_aliases,
                cooldown_seconds=self.settings.wake_monitor_cooldown_seconds,
                device=self.mic_device,
                vad_only=vad_only,
                should_wake=_owner_in_front if vad_only else None,
            )
        except Exception as exc:
            self.wake_monitor = None
            self._log(f"[WARN] 呼びかけ監視の初期化失敗（無効化して継続）: {exc}")
            return
        self._wake_warm_task = asyncio.create_task(self._warm_wake_monitor())
        self._log("[WAKE] ローカル呼びかけ監視を準備中（SLEEP 中のみ稼働）")

    async def _warm_wake_monitor(self) -> bool:
        monitor = self.wake_monitor
        if monitor is None:
            return False
        try:
            ok = await asyncio.to_thread(monitor.prepare)
        except Exception as exc:
            self._log(f"[WARN] 呼びかけ監視モデルの準備失敗（無効化）: {exc}")
            return False
        if ok:
            self._log("[WAKE] 呼びかけ監視モデル準備完了")
        return ok

    def _start_wake_monitor(self) -> None:
        monitor = self.wake_monitor
        if monitor is None:
            return
        try:
            if monitor.start():
                self._log("[WAKE] SLEEP 中のローカル呼びかけ監視を開始")
            else:
                self._log("[WAKE] 呼びかけ監視は利用できません（モデル未準備/失敗）")
        except Exception as exc:
            self._log(f"[WARN] 呼びかけ監視の起動失敗: {exc}")

    def _stop_wake_monitor(self) -> None:
        monitor = self.wake_monitor
        if monitor is None:
            return
        try:
            monitor.stop()
        except Exception as exc:
            self._log(f"[WARN] 呼びかけ監視の停止失敗: {exc}")

    def _on_wake_detected(self) -> None:
        """Called from the WakeMonitor worker thread; hop back onto the asyncio loop."""
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        loop.call_soon_threadsafe(lambda: asyncio.create_task(self._wake_to_active()))

    async def _wake_to_active(self) -> None:
        if self.mode != "SLEEP":
            return
        self._log("[WAKE] 呼びかけを検出 → ACTIVE に復帰します")
        await self.set_mode("ACTIVE")
        # 呼びかけ監視（ローカル wake_monitor）由来の復帰だけ、短い一言を自動発話する。
        # 無音タイマーや TUI からの復帰は set_mode を直接呼ぶのでここを通らない。
        await self._speak_wake_resume_message()

    async def _speak_wake_resume_message(self) -> None:
        """Speak a short 'back to normal mode' line right after a wake-word resume."""
        if not getattr(self.settings, "wake_resume_message_enabled", True):
            return
        text = str(getattr(self.settings, "wake_resume_message", "") or "").strip()
        if not text:
            return
        try:
            # 既存の自動発話経路（_say: EchoGuard/ログ/TUI/TTS enqueue）を再利用する。
            await self._say(text)
        except Exception as exc:
            self._log(f"[WARN] 復帰メッセージの発話に失敗: {exc}")

    def _start_soniox(self) -> None:
        if not self.use_mic:
            return
        if not self.settings.stt_soniox_enabled:
            self._log("[STT] リアルタイム STT は設定で無効です (STT_SONIOX_ENABLED=false)")
            return
        provider = (getattr(self.settings, "stt_provider", "soniox") or "soniox").strip().lower()
        if provider == "elevenlabs":
            if not getattr(self.settings, "elevenlabs_api_key", ""):
                self._log("[WARN] ELEVENLABS_API_KEY 未設定のためマイク認識は無効です")
                return
        elif not self.settings.soniox_api_key:
            self._log("[WARN] SONIOX_API_KEY 未設定のためマイク認識は無効です")
            return
        if self._soniox_task is not None and not self._soniox_task.done():
            return
        self._soniox_task = asyncio.create_task(self._soniox_loop())

    def _stop_soniox(self) -> None:
        self.soniox_connected = False
        if self._soniox_task is not None:
            self._soniox_task.cancel()
            self._soniox_task = None

    def _start_local_stt(self) -> None:
        """Start the shadow SenseVoice STT fed by Soniox's mic chunks (log output only)."""
        if not self.settings.stt_local_enabled:
            self._log("[LOCAL STT] ローカルSTTは設定で無効です (STT_LOCAL_ENABLED=false)")
            return
        if not self.use_mic:
            return
        # 影STTの PCM は Soniox の on_audio_pcm から流用している。Soniox を切ると
        # stream_mic_to_soniox がマイクを開かないため、現状はローカルSTT単独では動かない。
        # Soniox 無効・ローカル単独での主系統運用は stt_local_as_primary 実装時に対応する。
        if not self.settings.stt_soniox_enabled:
            self._log("[LOCAL STT] Soniox 無効のため影認識は起動しません（PCM 供給元なし）")
            return
        if self.local_stt is None:
            model_dir = self.settings.local_stt_model_dir.strip()
            models_root = Path(self.settings.models_dir)
            try:
                self.local_stt = LocalSttShadow(
                    log_fn=self._log,
                    model_dir=Path(model_dir) if model_dir else models_root / "sense-voice",
                    vad_model_path=models_root / "silero_vad.onnx",
                    max_queue=self.settings.local_stt_max_queue,
                )
            except Exception as exc:
                self.local_stt = None
                self._log(f"[WARN] ローカルSTTの初期化失敗（無効化して継続）: {exc}")
                return
        try:
            if self.local_stt.start():
                # stt_local_as_primary は将来用。現状は常に影（ログのみ）で応答判定には使わない。
                role = "主系統" if self.settings.stt_local_as_primary else "影（ログのみ）"
                self._log(f"[LOCAL STT] SenseVoice を{role}で起動")
            else:
                self._log("[LOCAL STT] ローカルSTTは利用できません（モデル未準備/失敗）")
        except Exception as exc:
            self._log(f"[WARN] ローカルSTTの起動失敗: {exc}")

    def _stop_local_stt(self) -> None:
        local = self.local_stt
        if local is None:
            return
        try:
            local.stop()
        except Exception as exc:
            self._log(f"[WARN] ローカルSTTの停止失敗: {exc}")

    async def _soniox_loop(self) -> None:
        while not self._stopped and self.mode == "ACTIVE":
            try:
                provider = (getattr(self.settings, "stt_provider", "soniox") or "soniox").strip().lower()
                if provider == "elevenlabs":
                    self._log(f"[STT] ElevenLabs Scribe v2 接続中 (model={self.settings.elevenlabs_stt_model})...")
                else:
                    self._log(f"[STT] Soniox 接続中 (model={self.settings.soniox_model})...")
                self.echo_guard.reset_session()
                self.soniox_connected = True

                def _fmt(segs: list[SpeakerSegment]) -> str:
                    return " ".join(f"[S{s.speaker or '?'}] {s.text}" for s in segs)

                def _on_partial(final_segs: list[SpeakerSegment], prov_segs: list[SpeakerSegment]) -> None:
                    line = " ".join(p for p in (_fmt(final_segs), _fmt(prov_segs)) if p)
                    self._set_live_stt(line)
                    if line:
                        plain = " ".join(s.text for s in (*final_segs, *prov_segs)).strip()
                        if self.tts.is_speaking:
                            if plain:
                                sim = self.echo_guard.text_echo_similarity(plain)
                                faces_now = (
                                    self.camera.get_recent_faces_snapshot(window_sec=1.0, live_speaking=True)
                                    if self.camera
                                    else []
                                )
                                mouth_ok = (not faces_now) or any(f.get("mouth_moving") for f in faces_now)
                                if sim < self.echo_guard.similarity_threshold and mouth_ok:
                                    self._last_partial_ts = time.monotonic()
                                    # Direct mode never runs the Jev barge-in score, so stop here on
                                    # the partial instead of waiting for endpoint + Claude round-trip.
                                    if self._should_barge_in_on_partial(plain, faces_now):
                                        self._trigger_partial_barge_in(plain)
                                        return
                                    # Ambient audio alone must never lower the volume: duck only
                                    # when enabled AND the owner is visibly speaking on camera.
                                    if self._should_duck_for_live_speech(faces_now):
                                        self.tts.duck(self.settings.tts_duck_gain)
                        else:
                            self._last_partial_ts = time.monotonic()

                def _on_endpoint(final_segs: list[SpeakerSegment]) -> None:
                    self._set_live_stt("")
                    kept: list[tuple[str, str]] = []
                    for seg in final_segs:
                        spk = f"S{seg.speaker}" if seg.speaker else "S?"
                        if self.claude_main.busy and self._is_busy_nudge(seg.text):
                            self._log(f"[BUSY NUDGE DROP] 生成中のため催促をスキップ: [{spk}] {seg.text}")
                            self._emit_chat("system", "判定", f"⏳ 生成中催促スルー: [{spk}] {seg.text}")
                            continue
                        kept.append((spk, seg.text))
                    # Fast-path: _processor_loop may be blocked inside _confirm_subagent awaiting
                    # the user's yes/no, so resolve it here before queuing.
                    if kept:
                        spk0 = kept[0][0]
                        combined = " ".join(txt for _, txt in kept if txt).strip()
                        faces = self.camera.get_recent_faces_snapshot(window_sec=2.5) if self.camera else []
                        decision = self._decide_subagent_confirm(spk0, combined, faces, is_manual=False)
                        if decision is not None:
                            self.tts.stop()
                            asyncio.create_task(self._resolve_subagent_confirm(decision, source=f"voice:{spk0}"))
                            return
                    # Do not answer on a short pause: wait until partials stop arriving.
                    self._hold_endpoint_segments(kept)

                def _on_audio_pcm(pcm: bytes, ts: float) -> None:
                    # Keep the camera (LR-ASD) feed and add the shadow local STT on top.
                    if self.camera is not None:
                        self.camera.feed_audio_pcm(pcm, ts)
                    local = self.local_stt
                    if local is not None:
                        local.feed_pcm(pcm)

                provider = (getattr(self.settings, "stt_provider", "soniox") or "soniox").strip().lower()
                if provider == "elevenlabs":
                    await stream_mic_to_elevenlabs(
                        self.settings.elevenlabs_api_key,
                        ws_url=self.settings.elevenlabs_stt_ws_url,
                        model=self.settings.elevenlabs_stt_model,
                        device=self.mic_device,
                        on_partial=_on_partial,
                        on_endpoint=_on_endpoint,
                        on_audio_pcm=_on_audio_pcm,
                    )
                else:
                    await stream_mic_to_soniox(
                        self.settings.soniox_api_key,
                        ws_url=self.settings.soniox_ws_url,
                        model=self.settings.soniox_model,
                        device=self.mic_device,
                        enable_diarization=True,
                        on_partial=_on_partial,
                        on_endpoint=_on_endpoint,
                        on_audio_pcm=_on_audio_pcm,
                    )
            except asyncio.CancelledError:
                self.soniox_connected = False
                return
            except Exception as exc:
                self.soniox_connected = False
                self._log(f"[STT WARN] Soniox 切断 ({exc}) — 3秒後に再接続します")
                await asyncio.sleep(3.0)

    async def _sleep_timer_loop(self) -> None:
        while not self._stopped:
            await asyncio.sleep(5.0)
            if self.mode == "ACTIVE":
                idle = time.monotonic() - self._last_activity_ts
                if idle >= self.settings.active_timeout_seconds:
                    self._log(f"[SYS] 無音 {self.settings.active_timeout_seconds} 秒経過のため自動スリープします")
                    await self.set_mode("SLEEP")

    async def _run_utterance_task(
        self,
        item: tuple[str, str, bool, ActionKind | None, JevScores | None],
        started_at: float,
        enq_ts: float | None,
        parallel: bool,
    ) -> None:
        self._turn_active = True
        try:
            await self._process_utterance(*item)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._log(f"[PROC ERR] {exc}")
        finally:
            if not self._inflight_utterance_tasks:
                self._turn_active = False
            proc_ms = (time.monotonic() - started_at) * 1000.0
            if enq_ts is not None:
                wait_ms = max(0.0, (started_at - enq_ts) * 1000.0)
                self._log(
                    f"[PROC METRIC] parallel={'on' if parallel else 'off'} "
                    f"queue_wait_ms={wait_ms:.0f} proc_ms={proc_ms:.0f} total_ms={wait_ms + proc_ms:.0f}"
                )

    async def _processor_loop(self) -> None:
        while not self._stopped:
            item = await self._utterance_queue.get()
            started_at = time.monotonic()
            _, _, is_manual, forced_action, _ = item
            enq_ts = (
                self._stt_enqueue_times.popleft()
                if (not is_manual and forced_action is None and self._stt_enqueue_times)
                else None
            )
            parallel = bool(getattr(self.settings, "stt_parallel_processing", True))
            if parallel:
                task = asyncio.create_task(
                    self._run_utterance_task(item, started_at, enq_ts, parallel=True)
                )
                self._inflight_utterance_tasks.add(task)
                task.add_done_callback(self._inflight_utterance_tasks.discard)
            else:
                await self._run_utterance_task(item, started_at, enq_ts, parallel=False)

    async def _process_utterance(
        self,
        spk: str,
        raw_seg: str,
        is_manual: bool,
        forced_action: ActionKind | None,
        forced_scores: JevScores | None,
    ) -> None:
        """Handle one queued utterance (echo guard, approvals, Jev/Direct decision, reply)."""
        if self.mode != "ACTIVE" and not is_manual:
            return

        now_ts = time.monotonic()
        faces = self.camera.get_recent_faces_snapshot(window_sec=2.5) if self.camera else []
        ai_speaking = self.tts.is_speaking

        # Layer 1 echo guard BEFORE touching WAIT_MORE pending buffers or timer!
        if not is_manual and forced_action is None:
            raw_kana = to_hiragana_reading(raw_seg.strip())
            echo = self.echo_guard.check(
                raw_text=raw_seg.strip(),
                kana_text=raw_kana,
                speaker_label=spk,
                ai_speaking=ai_speaking,
                last_tts_ended_at=self.tts.last_ended_at,
                faces=faces,
            )
            if echo.is_echo:
                self._log(f"[ECHO DROP] ({echo.reason}) [{spk}] {raw_seg.strip()}")
                self.tts.unduck()
                return
            self.cues.play("heard")
            self._emit_chat("user", spk, raw_seg)
            # Only cancel the WAIT_MORE timer if the SAME speaker continued talking
            if self._wait_more_speaker == spk:
                self._cancel_wait_more_timer()
        self._last_user_utterance_ts = time.monotonic()

        # Fast-path voice approval while a dangerous background tool call is waiting
        if is_manual and forced_action is None:
            self._emit_chat("user", spk, raw_seg)

        # Only after the permission prompt was actually voiced may a bare "いいよ" approve it.
        if (
            self.active_permission is not None
            and forced_action is None
            and self.active_permission.request_id in self._spoken_permission_ids
        ):
            verdict = parse_voice_approval(raw_seg.strip())
            if verdict == "deny":
                self.tts.stop()
                await self.resolve_permission(False, source=f"voice:{spk}", speak_ack=True)
                return
            if verdict == "allow":
                ok_auth, auth_reason = self._is_owner_voice_authorized(faces, is_manual=is_manual)
                if ok_auth:
                    self.tts.stop()
                    await self.resolve_permission(True, source=f"voice:{spk}", speak_ack=True)
                    return
                self._log(f"[PERM SKIP] 音声承認を保留 ({auth_reason}): [{spk}] {raw_seg.strip()}")

        # Answer to a pending "「◯◯」を裏で動かすね。いい？" (sub-agent start/stop confirmation)
        if forced_action is None:
            decision = self._decide_subagent_confirm(spk, raw_seg, faces, is_manual=is_manual)
            if decision is not None:
                self.tts.stop()
                await self._resolve_subagent_confirm(decision, source=f"voice:{spk}")
                return

        # Answer to a pending "◯◯の件、終わったよ。いま話してもいい？" offer
        if forced_action is None and self._reports.current is not None:
            if await self._handle_report_offer_reply(spk, raw_seg, faces, is_manual=is_manual):
                return

        if not self.use_jev:
            await self._handle_direct_utterance(
                spk=spk,
                raw_seg=raw_seg,
                is_manual=is_manual,
                forced_action=forced_action,
                faces=faces,
                ai_speaking=ai_speaking,
                now_ts=now_ts,
            )
            return

        if forced_action is None:
            # Keep other speakers' WAIT_MORE buffers intact while a neighbor speaks in background
            prev = self._pending_by_speaker.pop(spk, None)
            if prev is not None and (now_ts - prev[2]) <= 8.0 and prev[1] < 2:
                merged_raw = f"{prev[0]} {raw_seg}".strip()
                next_merge_count = prev[1] + 1
            else:
                merged_raw = raw_seg.strip()
                next_merge_count = 0
        else:
            merged_raw = raw_seg.strip()
            next_merge_count = 2

        kana = to_hiragana_reading(merged_raw)

        # Evaluate with Jev (or auto-commit if WAIT_MORE timer already fired)
        scores: JevScores | None = forced_scores
        action: ActionKind
        jev_ms = 0.0

        if forced_action is not None:
            action = forced_action
        elif is_manual and not self.settings.ai_gateway_api_key:
            action = "RESPOND"
        elif not self.settings.ai_gateway_api_key:
            self._log(f"[STT {spk}] {merged_raw} (AI_GATEWAY_API_KEY 未設定のため Jev スキップ)")
            return
        else:
            now_eval = time.monotonic()
            if self.tts.is_speaking:
                sec_since_ai: float | None = 0.0
            else:
                last_ai_ts = max(self._last_ai_reply_ts, self.tts.last_ended_at)
                sec_since_ai = (
                    round(max(0.0, now_eval - last_ai_ts), 1)
                    if last_ai_ts > 0
                    else None
                )
            ai_hist = [
                {
                    "role": item["role"],
                    "speaker_label": item["speaker_label"],
                    "text": item["text"],
                    "sec_ago": max(0, int(now_eval - item["ts"])),
                }
                for item in self._ai_dialogue_history
            ]
            bg_log = [
                {
                    "speaker_label": item["speaker_label"],
                    "text": item["text"],
                    "sec_ago": max(0, int(now_eval - item["ts"])),
                }
                for item in self._ambient_background_log
            ]
            facts: dict[str, Any] = {
                "context": {
                    "agent_name": self.settings.agent_name,
                    "location": "unknown",
                    "seconds_since_last_ai_reply": sec_since_ai,
                },
                "faces": faces,
                "audio": {
                    "speaker_label": spk,
                    "speaker_label_scope": "ephemeral_session_only",
                },
                "ai_dialogue_history": ai_hist,
                "ambient_background_log": bg_log,
                "current_utterance": {"raw": merged_raw, "kana": kana},
            }
            self.jev_busy = True
            t0 = time.perf_counter()
            try:
                scores = await self.jev.evaluate(facts, ai_speaking=ai_speaking)
                jev_ms = (time.perf_counter() - t0) * 1000
            except Exception as exc:
                self._log(f"[JEV ERR] {exc}")
                self.tts.unduck()
                return
            finally:
                self.jev_busy = False

            # Handle barge-in intent while AI is speaking
            if ai_speaking and scores.is_barge_in_intent is not None:
                if scores.is_barge_in_intent >= self.settings.barge_in_threshold:
                    self._log(
                        f"[BARGE-IN] 割り込み検知 (barge={scores.is_barge_in_intent:.2f}) -> TTS停止"
                    )
                    await self.barge_in_stop()
                else:
                    self._log(
                        f"[BACKCHANNEL] 相槌と判定 (barge={scores.is_barge_in_intent:.2f}) -> 音量復帰"
                    )
                    self.tts.unduck()

            action = decide_action(
                scores,
                self.settings,
                address_threshold=self.address_threshold,
                proactive_threshold=self.proactive_threshold,
                force_complete=is_manual or (next_merge_count >= 2),
            )

        self._log_utterance_summary(spk, merged_raw, kana, faces, action, scores, jev_ms)

        if action == "WAIT_MORE":
            target_action: ActionKind = (
                "RESPOND"
                if scores is not None and scores.is_addressed >= self.address_threshold
                else "PROACTIVE"
            )
            self._pending_by_speaker[spk] = (
                merged_raw,
                next_merge_count,
                now_ts,
                target_action,
                scores,
            )
            self._schedule_wait_more_flush(spk, now_ts, delay_sec=2.0)
            return

        if action == "IGNORED":
            return

        self._last_activity_ts = time.monotonic()
        if action == "RESPOND":
            self._ai_dialogue_history.append(
                {"role": "user", "speaker_label": spk, "text": merged_raw, "ts": self._last_activity_ts}
            )
        else:
            self._ambient_background_log.append(
                {"speaker_label": spk, "text": merged_raw, "ts": self._last_activity_ts}
            )

        # Persist to MySQL (best-effort)
        if scores is not None and self.mysql.connected:
            try:
                await self.mysql.log_utterance(
                    session_id=self.session_id,
                    raw_text=merged_raw,
                    reading_kana=kana,
                    speaker_label=spk,
                    faces_snapshot=faces,
                    location="unknown",
                    snr_db=None,
                    jev_decision=action,
                    scores=scores,
                    proactive_triggered=(action == "PROACTIVE"),
                )
            except Exception as exc:
                self._log(f"[MYSQL WARN] 保存失敗: {exc}")

        if action == "RESPOND":
            # Drop any stale unplayed/in-flight TTS and older WAIT_MORE buffers
            self._cancel_wait_more_timer()
            self._pending_by_speaker.clear()
            self.tts.stop()
            await self._handle_claude_turn(spk, merged_raw, kana, faces, silent_mode=False)
        elif action == "PROACTIVE":
            await self._handle_claude_turn(spk, merged_raw, kana, faces, silent_mode=True)

    def _sec_since_last_ai(self, now: float) -> float | None:
        if self.tts.is_speaking:
            return 0.0
        last_ai_ts = max(self._last_ai_reply_ts, self.tts.last_ended_at)
        return round(max(0.0, now - last_ai_ts), 1) if last_ai_ts > 0 else None

    async def _handle_direct_utterance(
        self,
        *,
        spk: str,
        raw_seg: str,
        is_manual: bool,
        forced_action: ActionKind | None,
        faces: list[dict[str, Any]],
        ai_speaking: bool,
        now_ts: float,
    ) -> None:
        """Direct Claude (Sonnet) decision mode: skip Jev and let Claude decide speak/silent/wait."""
        batch: list[tuple[str, str]] = [(spk, raw_seg.strip())]

        # Coalesce any extra utterances already queued while Claude was busy (skip echoes)
        if forced_action is None:
            while not self._utterance_queue.empty():
                try:
                    n_spk, n_raw, n_manual, n_forced, _ = self._utterance_queue.get_nowait()
                    if not n_manual and n_forced is None and self._stt_enqueue_times:
                        self._stt_enqueue_times.popleft()
                except asyncio.QueueEmpty:
                    break
                if n_forced is not None:
                    batch.append((n_spk, n_raw.strip()))
                    continue
                if not n_manual:
                    n_kana = to_hiragana_reading(n_raw.strip())
                    n_echo = self.echo_guard.check(
                        raw_text=n_raw.strip(),
                        kana_text=n_kana,
                        speaker_label=n_spk,
                        ai_speaking=self.tts.is_speaking,
                        last_tts_ended_at=self.tts.last_ended_at,
                        faces=faces,
                    )
                    if n_echo.is_echo:
                        self._log(f"[ECHO DROP] ({n_echo.reason}) [{n_spk}] {n_raw.strip()}")
                        continue
                    if self._wait_more_speaker == n_spk:
                        self._cancel_wait_more_timer()
                batch.append((n_spk, n_raw.strip()))

        # Merge any pending WAIT_MORE text from the same speaker
        merged_lines: list[tuple[str, str]] = []
        primary_spk = batch[-1][0]
        next_merge_count = 0
        for b_spk, b_txt in batch:
            if not b_txt:
                continue
            if forced_action is None:
                prev = self._pending_by_speaker.pop(b_spk, None)
                if prev is not None and (now_ts - prev[2]) <= 8.0 and prev[1] < 2:
                    b_txt = f"{prev[0]} {b_txt}".strip()
                    next_merge_count = max(next_merge_count, prev[1] + 1)
            merged_lines.append((b_spk, b_txt))

        if not merged_lines:
            return

        combined_raw = " / ".join(txt for _, txt in merged_lines)
        combined_kana = to_hiragana_reading(combined_raw)
        sec_since_ai = self._sec_since_last_ai(now_ts)
        face_names = ", ".join(f["face_id"] for f in faces) if faces else "none"
        ts = time.strftime("%H:%M:%S")

        # Zero-cost local pre-filter: if visible faces exist, nobody on camera is speaking (LR-ASD),
        # not right after AI spoke, and no wake/callout keywords -> skip Claude (saves quota on TV).
        # NOTE: looking_at_cam/mouth_moving are unreliable when the owner talks while facing away,
        # so a clearly directed utterance or a recent exchange with this speaker always goes to Claude.
        callout_hints = (
            "ドリー", "ドロシー", "どりー", "どろしー", "もしもし",
            "聞こえ", "きこえ", "聞いて", "きいて", "ねえ", "ねぇ",
            "どう思", "どうおもう", "教えて", "おしえて", "ちょっとまっ",
            "ドットラボ", "どっとらぼ",
            "おはよう", "こんにちは", "こんばんは", "起きてる", "起きてます",
        )
        has_callout = any(h in combined_raw or h in combined_kana for h in callout_hints)
        # 口元は参考情報。必須にしない（2026-12-08）
        anyone_mouth_moving = any(bool(f.get("mouth_moving")) for f in faces)
        engaged_recently = any(
            e.get("role") == "user"
            and e.get("speaker_label") == primary_spk
            and (now_ts - e.get("ts", 0.0)) <= 120.0
            for e in self._ai_dialogue_history
        )
        if (
            not is_manual
            and forced_action is None
            and self.active_permission is None
            and self._pending_subagent_confirm is None
            and faces
            and not has_callout
            and not engaged_recently
            and (sec_since_ai is None or sec_since_ai > 12.0)
        ):
            self._ambient_background_log.append(
                {"speaker_label": primary_spk, "text": combined_raw, "ts": now_ts}
            )
            self._log(f"[{ts}] 📺 カメラ無発話スキップ (Direct) | [{primary_spk}] {combined_raw} (faces={face_names})")
            # スキップしても文脈として履歴に残す（2026-12-08）
            self._ai_dialogue_history.append(
                {"role": "user", "speaker_label": primary_spk, "text": combined_raw, "ts": now_ts}
            )
            self._emit_chat("system", "判定", f"📺 カメラ無発話スルー: {combined_raw}")
            if self.mysql.connected:
                try:
                    dummy = JevScores(0.0, 1.0, None, 0.2, 0.0, {}, 0.2, 0.8, "noise_or_tv")
                    await self.mysql.log_utterance(
                        session_id=self.session_id,
                        raw_text=combined_raw,
                        reading_kana=combined_kana,
                        speaker_label=primary_spk,
                        faces_snapshot=faces,
                        location="unknown",
                        snr_db=None,
                        jev_decision="LOCAL_NO_MOUTH",
                        scores=dummy,
                        proactive_triggered=False,
                    )
                except Exception:
                    pass
            return

        # Zero-cost local fast-path for pure backchannels ("うん", "そっか", "はい") when no offer/permission is active.
        norm_combined = "".join(ch for ch in combined_raw if ch.isalnum())
        skip_setting = bool(getattr(self.settings, "skip_backchannel_tts", True))
        backchannel_input = bool(norm_combined) and (
            norm_combined in self._BACKCHANNEL_PARTIALS
            or AmbientOrchestrator._is_backchannel_only(self, norm_combined, combined_kana)
        )
        # Skip flag for this turn: a pure backchannel must never be spoken back, even if the model
        # emits <speak> (TTS streams during generation, so this has to be decided beforehand).
        turn_skip_tts = bool(
            skip_setting
            and backchannel_input
            and self.active_permission is None
            and self._reports.current is None
            and self._pending_subagent_confirm is None
        )
        if (
            not is_manual
            and forced_action is None
            and self.active_permission is None
            and self._reports.current is None
            and self._pending_subagent_confirm is None
            and not has_callout
            and backchannel_input
        ):
            self._ambient_background_log.append(
                {"speaker_label": primary_spk, "text": combined_raw, "ts": now_ts}
            )
            self._log(f"[{ts}] 🤫 相槌スキップ (Local <1ms) | [{primary_spk}] {combined_raw}")
            self._emit_chat("system", "判定", f"🤫 相槌スルー: {combined_raw}")
            return

        # Attach any locally-skipped ambient lines overheard since last Claude turn
        unseen_ambient = [
            item
            for item in self._ambient_background_log
            if item["ts"] > self._last_ambient_sent_to_claude_ts
            and (now_ts - item["ts"]) <= 180.0
        ][-10:]
        if unseen_ambient:
            self._last_ambient_sent_to_claude_ts = max(
                self._last_ambient_sent_to_claude_ts,
                unseen_ambient[-1]["ts"],
            )
            amb_str = "\n".join(
                f"  ({max(0, int(now_ts - it['ts']))}秒前) [{it['speaker_label']}] {it['text']}"
                for it in unseen_ambient
            )
            ambient_block = f"【直前にカメラ外/背景で聞こえた発話】\n{amb_str}\n"
        else:
            ambient_block = ""

        utterance_lines = "\n".join(
            f"  [{u_spk}] raw={u_txt} / kana={to_hiragana_reading(u_txt)}"
            for u_spk, u_txt in merged_lines
        )
        running_line = self._task_status_lines()
        header = "[AMBIENT_INPUT_COMMIT]" if (forced_action is not None or next_merge_count >= 2) else "[AMBIENT_INPUT]"
        commit_note = (
            "※発話終了として確定してください。<wait/> は使わず <speak> か <silent/> を選んでください。\n"
            if (forced_action is not None or next_merge_count >= 2)
            else ""
        )
        interruption_note, interruption_snap = self._take_interruption_note()
        speaking_note = (
            "※現在AIが返答を発話中です。最新発話が直前の発言の続き・言い換え・催促（聞いてる？等）であれば、"
            "今の返答を最後まで話し切るために <silent/> を選んでください。\n"
            if ai_speaking
            else ""
        )
        prompt = (
            f"{header}\n"
            f"{ambient_block}"
            f"{interruption_note}"
            f"{self._permission_prompt_block()}"
            f"{self._report_offer_prompt_block()}"
            f"AI発話中(ai_speaking): {ai_speaking} / 前回AI発話からの経過秒数: {sec_since_ai}\n"
            f"{speaking_note}"
            f"カメラ顔情報: {faces}\n"
            f"最新発話:\n{utterance_lines}\n"
            f"裏タスクの状況（実行中・最近完了。同じ調査を再依頼しないこと）:\n{running_line}\n"
            f"{commit_note}"
        )

        stopped_old_tts = False
        suppressed_speak: list[str] = []

        filler_task: asyncio.Task[bool] | None = None
        filler_played: dict[str, bool] = {"value": False}

        async def _on_speak(seg: str) -> None:
            nonlocal stopped_old_tts
            if turn_skip_tts:
                # Listen-through turn: drop <speak> before it reaches TTS so no backchannel is voiced.
                suppressed_speak.append(seg)
                self._log(f"  🔇 <speak 破棄> {seg}")
                return
            if not stopped_old_tts:
                # The owner may still be mid-utterance (endpoint on a short pause): hold the
                # first segment until they have been quiet for a moment.
                if not ai_speaking and not is_manual and forced_action is None:
                    await self._wait_for_owner_quiet()
                if filler_task is not None and not filler_task.done():
                    filler_task.cancel()
                self._cancel_wait_more_timer()
                self._pending_by_speaker.clear()
                self.tts.stop()
                stopped_old_tts = True
            self.echo_guard.record_ai_speech(seg)
            self._log(f"  🤖 <speak> {seg}")
            self._emit_chat("ai", "ドロシー", seg)
            await self.tts.enqueue(seg)

        if (
            not turn_skip_tts
            and not ai_speaking
            and not is_manual
            and forced_action is None
            and self.tts.available
        ):
            filler_task = asyncio.create_task(
                self._maybe_play_filler(
                    combined_raw,
                    lambda: stopped_old_tts,
                    directed=(has_callout or engaged_recently),
                    played=filler_played,
                )
            )

        t0 = time.perf_counter()
        try:
            res = await self.claude_main.send(prompt, silent_mode=False, on_speak=_on_speak)
        except Exception as exc:
            if filler_task is not None:
                filler_task.cancel()
            self._log(f"[CLAUDE ERR] {exc}")
            self.tts.unduck()
            self._restore_interruption(interruption_snap)
            return
        claude_ms = (time.perf_counter() - t0) * 1000

        if res.cancelled:
            if filler_task is not None:
                filler_task.cancel()
            self._log("  [CLAUDE] バージインにより生成をキャンセルしました")
            self._restore_interruption(interruption_snap)
            return

        # On a listen-through turn the model's <speak> was already dropped in _on_speak, so treat
        # the turn as if it produced no speech (no TTS, no reply history).
        effective_spoken = [] if turn_skip_tts else res.spoken_segments

        if res.stop_tts:
            self._remember_interruption(self.tts.stop(), source="stop_tts")
            self._log(f"[{ts}] ⏹️ 発話停止 (Direct {claude_ms:.0f}ms) | [{primary_spk}] {combined_raw}")
            decision_label = "DIRECT_STOP"
        elif res.is_wait and forced_action is None and next_merge_count < 2:
            self._restore_interruption(interruption_snap)
            self._pending_by_speaker[primary_spk] = (
                combined_raw,
                next_merge_count,
                now_ts,
                "RESPOND",
                None,
            )
            self._schedule_wait_more_flush(primary_spk, now_ts, delay_sec=2.0)
            self._log(f"[{ts}] ⏳ 続き待ち (Direct {claude_ms:.0f}ms) | [{primary_spk}] {combined_raw} (faces={face_names})")
            return
        elif effective_spoken:
            self._last_activity_ts = time.monotonic()
            self._last_ai_reply_ts = self._last_activity_ts
            self._ai_dialogue_history.append(
                {"role": "user", "speaker_label": primary_spk, "text": combined_raw, "ts": self._last_activity_ts}
            )
            self._ai_dialogue_history.append(
                {"role": "ai", "speaker_label": "AI", "text": " ".join(effective_spoken), "ts": self._last_activity_ts}
            )
            self._log(f"[{ts}] 🗣️ 返事する (Direct {claude_ms:.0f}ms) | [{primary_spk}] {combined_raw} (faces={face_names})")
            decision_label = "DIRECT_RESPOND"
        else:
            if ai_speaking:
                self.tts.unduck()
            if filler_task is not None and not filler_task.done():
                filler_task.cancel()
            if filler_played.get("value"):
                # This turn resolved to "listen through": drop the queued/playing filler ack.
                self.tts.stop()
                self._log(f"[{ts}] 🔇 聞き流しのため相槌TTSを破棄 (filler)")
            self._ambient_background_log.append(
                {"speaker_label": primary_spk, "text": combined_raw, "ts": now_ts}
            )
            self._last_ambient_sent_to_claude_ts = max(self._last_ambient_sent_to_claude_ts, now_ts)
            self._log(f"[{ts}] 🤫 聞き流し (Direct {claude_ms:.0f}ms) | [{primary_spk}] {combined_raw} (faces={face_names})")
            self._emit_chat("system", "判定", f"🤫 聞き流し: {combined_raw}")
            decision_label = "DIRECT_PROACTIVE" if res.dispatched_tasks else "DIRECT_SILENT"

        if res.approve_tool and self.active_permission is not None:
            ok_auth, auth_reason = self._is_owner_voice_authorized(faces, is_manual=is_manual)
            if ok_auth:
                await self.resolve_permission(True, source="claude_direct", speak_ack=not bool(effective_spoken))
            else:
                self._log(f"[PERM SKIP] Claude経由の承認を保留 ({auth_reason})")
        elif res.deny_tool and self.active_permission is not None:
            await self.resolve_permission(False, source="claude_direct", speak_ack=not bool(effective_spoken))

        # Start/stop run after the owner's spoken confirmation. They are scheduled as an
        # independent task so this turn ends immediately and the answer can be processed
        # even when STT parallel processing is off (serial processor loop).
        if res.aborted_tasks or res.dispatched_tasks:
            self._spawn_subagent_actions(
                res.aborted_tasks, res.dispatched_tasks, proactive=not bool(effective_spoken)
            )

        if self.mysql.connected:
            try:
                is_resp = decision_label == "DIRECT_RESPOND"
                dummy = JevScores(
                    is_addressed=1.0 if is_resp else 0.0,
                    is_turn_complete=1.0,
                    is_barge_in_intent=None,
                    is_meaningful_log=1.0,
                    needs_proactive_action=1.0 if (not is_resp and res.dispatched_tasks) else 0.0,
                    raw={},
                    is_other_or_self=0.0 if is_resp else 1.0,
                    is_noise_or_tv=0.0,
                    target_choice="to_ai" if is_resp else "to_other_or_self",
                )
                await self.mysql.log_utterance(
                    session_id=self.session_id,
                    raw_text=combined_raw,
                    reading_kana=combined_kana,
                    speaker_label=primary_spk,
                    faces_snapshot=faces,
                    location="unknown",
                    snr_db=None,
                    jev_decision=decision_label,
                    scores=dummy,
                    proactive_triggered=(decision_label == "DIRECT_PROACTIVE"),
                )
            except Exception as exc:
                self._log(f"[MYSQL WARN] 保存失敗: {exc}")

    def _log_utterance_summary(
        self,
        spk: str,
        raw: str,
        kana: str,
        faces: list[dict[str, Any]],
        action: ActionKind,
        scores: JevScores | None,
        jev_ms: float,
    ) -> None:
        badges = {
            "RESPOND": "🗣️ 返事する",
            "WAIT_MORE": "⏳ 続き待ち",
            "PROACTIVE": "🕵️ 黙って裏タスク",
            "LOG_ONLY": "📝 記録のみ",
            "IGNORED": "🚫 無視",
        }
        ts = time.strftime("%H:%M:%S")
        if scores is not None:
            score_txt = (
                f"AI:{int(scores.is_addressed * 100)}% "
                f"他:{int(scores.is_other_or_self * 100)}% "
                f"雑音:{int(scores.is_noise_or_tv * 100)}% | "
                f"終り:{int(scores.is_turn_complete * 100)}% "
                f"裏:{int(scores.needs_proactive_action * 100)}% ({jev_ms:.0f}ms)"
            )
        else:
            score_txt = "manual"
        face_names = ", ".join(f["face_id"] for f in faces) if faces else "none"
        self._log(f"[{ts}] {badges[action]} | {score_txt}")
        self._log(f"  [{spk}] {raw}  (faces={face_names})")
        if kana != raw:
            self._log(f"  [読み] {kana}")

    async def _handle_claude_turn(
        self,
        spk: str,
        raw: str,
        kana: str,
        faces: list[dict[str, Any]],
        *,
        silent_mode: bool,
    ) -> None:
        now_turn = time.monotonic()
        unseen_ambient = [
            item
            for item in self._ambient_background_log
            if item["ts"] > self._last_ambient_sent_to_claude_ts
            and (now_turn - item["ts"]) <= 180.0
        ]
        # Always retain up to the latest 3 items within 60s so a quick "もしもし" never hides
        # the most recent ambient remark on the very next turn.
        fresh_tail = [
            item
            for item in self._ambient_background_log
            if (now_turn - item["ts"]) <= 60.0
        ][-3:]
        seen_ts: set[float] = set()
        recent_ambient: list[dict[str, Any]] = []
        for item in sorted([*fresh_tail, *unseen_ambient], key=lambda x: x["ts"]):
            if item["ts"] not in seen_ts:
                seen_ts.add(item["ts"])
                recent_ambient.append(item)
        recent_ambient = recent_ambient[-15:]
        if recent_ambient:
            self._last_ambient_sent_to_claude_ts = max(
                self._last_ambient_sent_to_claude_ts,
                recent_ambient[-1]["ts"],
            )
            ambient_lines = "\n".join(
                f"  ({max(0, int(now_turn - it['ts']))}秒前) [{it['speaker_label']}] {it['text']}"
                for it in recent_ambient
            )
            ambient_block = f"【直近の周囲の会話（黙って聞いていた内容）】\n{ambient_lines}\n"
        else:
            ambient_block = ""

        running_line = self._task_status_lines()
        header = "[PROACTIVE_SILENT]" if silent_mode else "[USER_UTTERANCE]"
        interruption_note, interruption_snap = ("", None) if silent_mode else self._take_interruption_note()
        prompt = (
            f"{header}\n"
            f"{ambient_block}"
            f"{interruption_note}"
            f"{self._permission_prompt_block()}"
            f"{self._report_offer_prompt_block()}"
            f"話者ラベル(セッション内一時): {spk}\n"
            f"発言(raw): {raw}\n"
            f"読み(kana): {kana}\n"
            f"カメラ顔情報: {faces}\n"
            f"裏タスクの状況（実行中・最近完了。同じ調査を再依頼しないこと）:\n{running_line}\n"
        )

        # Listen-through guard (Jev path): a pure backchannel must not be spoken back even when
        # the model emits <speak>. Decided before generation because TTS streams live.
        skip_tts = bool(
            not silent_mode
            and getattr(self.settings, "skip_backchannel_tts", True)
            and self.active_permission is None
            and self._reports.current is None
            and self._pending_subagent_confirm is None
            and AmbientOrchestrator._is_backchannel_only(
                self, "".join(ch for ch in raw if ch.isalnum()), kana
            )
        )
        suppressed_speak: list[str] = []

        async def _on_speak(seg: str) -> None:
            if skip_tts:
                suppressed_speak.append(seg)
                self._log(f"  🔇 <speak 破棄> {seg}")
                return
            self.echo_guard.record_ai_speech(seg)
            self._log(f"  🤖 <speak> {seg}")
            self._emit_chat("ai", "ドロシー", seg)
            await self.tts.enqueue(seg)

        try:
            res = await self.claude_main.send(
                prompt,
                silent_mode=silent_mode,
                on_speak=_on_speak,
            )
        except Exception as exc:
            self._log(f"[CLAUDE ERR] {exc}")
            self._restore_interruption(interruption_snap)
            return

        if res.cancelled:
            self._log("  [CLAUDE] バージインにより生成をキャンセルしました")
            self._restore_interruption(interruption_snap)
            return

        effective_spoken = [] if skip_tts else res.spoken_segments

        if effective_spoken:
            now_reply = time.monotonic()
            self._last_ai_reply_ts = now_reply
            self._ai_dialogue_history.append(
                {
                    "role": "ai",
                    "speaker_label": "AI",
                    "text": " ".join(effective_spoken),
                    "ts": now_reply,
                }
            )

        if res.approve_tool and self.active_permission is not None:
            ok_auth, auth_reason = self._is_owner_voice_authorized(faces, is_manual=(spk == "MANUAL"))
            if ok_auth:
                await self.resolve_permission(True, source="claude_jev", speak_ack=not bool(effective_spoken))
            else:
                self._log(f"[PERM SKIP] Claude経由の承認を保留 ({auth_reason})")
        elif res.deny_tool and self.active_permission is not None:
            await self.resolve_permission(False, source="claude_jev", speak_ack=not bool(effective_spoken))

        if res.aborted_tasks or res.dispatched_tasks:
            self._spawn_subagent_actions(res.aborted_tasks, res.dispatched_tasks, proactive=silent_mode)

    def _spawn_subagent_actions(self, aborted: list[str], dispatched: list[Any], *, proactive: bool) -> None:
        """Run start/stop confirmations in the background so the current turn can finish."""
        task = asyncio.create_task(
            self._apply_subagent_actions(aborted, dispatched, proactive=proactive)
        )
        self._subagent_action_tasks.add(task)
        task.add_done_callback(self._subagent_action_tasks.discard)

    async def _apply_subagent_actions(self, aborted: list[str], dispatched: list[Any], *, proactive: bool) -> None:
        """Confirm with the owner, then stop/start background sub-agents (one at a time)."""
        async with self._subagent_action_lock:
            for abort_target in aborted:
                task_obj = self.opus_manager.tasks.get(abort_target)
                stop_label = task_obj.goal if task_obj is not None and task_obj.goal else abort_target
                if not await self._confirm_subagent_action("stop", stop_label):
                    self._log(f"  [OPUS ABORT SKIP] 確認が取れないため停止しません: {abort_target}")
                    continue
                stopped = await self.opus_manager.abort(abort_target)
                self._log(f"  [OPUS ABORT] {abort_target} -> stopped={stopped}")
            for spec in dispatched:
                if self._is_duplicate_dispatch(spec.goal):
                    continue
                self_mod = self._is_self_modification_goal(spec.goal)
                if not await self._confirm_subagent_action(
                    "start", spec.goal, self_modification=self_mod
                ):
                    self._log(f"  [DISPATCH SKIP] 確認が取れないため起動しません: {spec.goal[:60]}")
                    continue
                task = self.opus_manager.dispatch(spec.goal, model=spec.model, proactive=proactive)
                kind_label = "先回り" if proactive else "依頼"
                self._log(f"  🚀 [{task.model.upper()} {task.task_id} 起動({kind_label})] {spec.goal}")

    @staticmethod
    def _goal_bigrams(text: str) -> set[str]:
        norm = "".join(ch for ch in (text or "").lower() if ch.isalnum())
        return {norm[i : i + 2] for i in range(len(norm) - 1)} if len(norm) >= 2 else ({norm} if norm else set())

    def _task_status_lines(self) -> str:
        """Running tasks plus recently finished ones, so the main session does not re-dispatch."""
        now = time.monotonic()
        window = float(getattr(self.settings, "recent_tasks_window_sec", 900.0))
        lines: list[str] = []
        for t in list(self.opus_manager.tasks.values()):
            if t.status == "running":
                lines.append(f"  {t.task_id} [実行中 {int(now - t.started_at)}秒] {t.goal[:60]} ({t.current_step})")
            elif t.status in ("completed", "failed") and t.finished_at and now - t.finished_at <= window:
                state = "報告済み" if t.reported else "結果あり・未報告"
                lines.append(f"  {t.task_id} [{t.status} {int(now - t.finished_at)}秒前, {state}] {t.goal[:60]}")
        return "\n".join(lines) if lines else "なし"

    def _is_duplicate_dispatch(self, goal: str) -> bool:
        """True (and log) when a running / finished-but-unreported recent task has a near-identical goal."""
        threshold = float(getattr(self.settings, "dispatch_dedup_threshold", 0.6))
        if threshold <= 0:
            return False
        window = float(getattr(self.settings, "dispatch_dedup_window_sec", 900.0))
        now = time.monotonic()
        new_grams = self._goal_bigrams(goal)
        if not new_grams:
            return False
        for t in list(self.opus_manager.tasks.values()):
            if t.status == "running":
                pass
            elif t.status in ("completed", "failed") and not t.reported:
                pass
            else:
                continue
            if now - t.started_at > window:
                continue
            old_grams = self._goal_bigrams(t.goal)
            if not old_grams:
                continue
            sim = len(new_grams & old_grams) / len(new_grams | old_grams)
            if sim >= threshold:
                state = "実行中" if t.status == "running" else "結果報告待ち"
                self._log(f"  ⏭️ [DISPATCH SKIP] {t.task_id}（{state}）と重複 (類似度 {sim:.2f}) のため起動しません: {goal[:60]}")
                return True
        return False

    async def _on_task_update(self, task: BackgroundTask) -> None:
        # Status polling by TUI picks up task updates; log notable transitions
        if task.task_id not in self._seen_task_ids:
            self._seen_task_ids.add(task.task_id)
            self.cues.play("task_start")
        if task.status in ("completed", "failed"):
            if task.task_id not in self._done_task_ids:
                self._done_task_ids.add(task.task_id)
                self.cues.play("task_done")
            self._log(f"  📦 [OPUS {task.task_id} {task.status}] {task.goal[:50]}")

    async def _on_task_complete(self, task: BackgroundTask) -> None:
        """Queue the finished task; the arbiter offers it ("いま話してもいい？") once it is quiet."""
        if self._stopped or task.reported or task.status == "aborted":
            return
        if self._reports.add(task):
            where = "ACTIVE: 沈黙を待って確認" if self.mode == "ACTIVE" else "SLEEP: 起床後に確認"
            self._log(f"[ARBITER] {task.task_id} の完了報告を待ち行列に追加 ({where}, 待ち {len(self._reports)} 件)")

    async def _flush_pending_reports(self) -> None:
        pending = self.opus_manager.pending_reports
        added = sum(1 for task in pending if self._reports.add(task))
        if added:
            self._log(f"[SYS] 未報告の完了タスク {added} 件を報告待ち行列に入れました（静かになったら1件ずつ確認します）")

    async def _report_task(self, task: BackgroundTask, *, approved: bool = False) -> None:
        if task.reported or task.status == "aborted":
            return
        task.reported = True
        kind = "先回り裏調査" if task.proactive else "裏タスク"
        if approved:
            instruction = (
                "ドロシーは先に「この話をしていい？」と確認し、ユーザーから了承をもらいました。"
                "結果の要点を自然な話し言葉(2〜3文)で、<speak>...</speak> の中に話してください。"
                "「話していい？」の確認は繰り返さないでください。"
            )
        else:
            instruction = "ユーザーへ自然な短い話し言葉(1〜2文)で、<speak>...</speak> の中に完了報告を書いてください。"
        prompt = (
            f"[TASK_COMPLETED]\n"
            f"タスクID: {task.task_id} ({kind}, status={task.status})\n"
            f"内容: {task.goal}\n"
            f"結果:\n{task.result_text[:1500]}\n\n"
            f"{instruction}"
        )

        async def _on_speak(seg: str) -> None:
            self.echo_guard.record_ai_speech(seg)
            self._log(f"  🤖 <speak> {seg}")
            self._emit_chat("ai", "ドロシー", seg)
            await self.tts.enqueue(seg)

        self._report_in_progress = True
        try:
            res = await self.claude_main.send(prompt, silent_mode=False, on_speak=_on_speak)
            if res.cancelled and not res.spoken_segments:
                # Barge-in before anything was said: keep the report for the next quiet stretch.
                task.reported = False
                self._reports.requeue_front(task)
                self._log(f"[ARBITER] {task.task_id} の報告が中断されたため待ち行列に戻しました")
                return
            if res.spoken_segments:
                now_reply = time.monotonic()
                self._last_ai_reply_ts = now_reply
                self._ai_dialogue_history.append(
                    {
                        "role": "ai",
                        "speaker_label": "AI",
                        "text": " ".join(res.spoken_segments),
                        "ts": now_reply,
                    }
                )
        except Exception as exc:
            self._log(f"[REPORT ERR] {exc}")
        finally:
            self._report_in_progress = False
