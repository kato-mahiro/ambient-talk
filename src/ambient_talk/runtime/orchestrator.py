"""Core Ambient Talk orchestrator: SLEEP/ACTIVE lifecycle, component wiring, and state."""

from __future__ import annotations

import asyncio
import sys
import time
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from ..agents.acp_session import AcpMainSession
from ..agents.acp_tasks import AcpTaskManager
from ..agents.acp_transport import AcpUnsafeConfigError
from ..agents.claude_session import ClaudeMainSession
from ..agents.claude_tasks import OpusTaskManager
from ..agents.instructions import (
    ProjectConfig,
    ResponseStyle,
    compose_main_system_prompt,
    compose_subagent_extra_instructions,
    resolve_layered_settings,
)
from ..agents.jev import JevClient
from ..agents.permissions import PermissionRequest
from ..agents.presets import (
    effective_acp_main_command,
    effective_acp_main_model,
    effective_acp_sub_command,
    format_agent_label,
)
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
from ..perception.camera_worker import CameraWorker
from ..perception.scene import VisualScene
from ..storage.mysql_store import MySQLStore
from ..stt.local_shadow import LocalSttShadow
from ..stt.macos_aec import (
    MacosAecDuplex,
    MacosAecUnavailableError,
    detect_platform_aec_summary,
)
from ..stt.wake_monitor import WakeMonitor
from ..tts.echo_guard import EchoGuard
from ..tts.gateway import GatewayTtsClient
from ..tts.kokoro import KokoroTtsClient
from ..tts.player import SpeechInterruption, TtsPlayer
from ..tts.sound_cues import SoundCuePlayer
from ..tts.supertonic import SupertonicTtsClient
from ..tts.voicevox import VoicevoxClient
from .approval import ApprovalMixin
from .barge_in import BargeInMixin
from .diagnostics import TurnTraceLogger
from .report_arbiter import ReportQueue
from .speech_io import SpeechIoMixin
from .subagents import SubagentMixin
from .turn_handler import TurnHandlerMixin

Mode = Literal["ACTIVE", "SLEEP"]


@dataclass
class StatusSnapshot:
    mode: Mode = "ACTIVE"
    session_id: str = ""
    claude_session_id: str = ""
    main_agent_label: str = ""
    sub_agent_label: str = ""
    work_dir: str = ""
    work_dir_name: str = ""
    response_style_source: str = ""
    aec_backend: str = ""
    active_remaining_sec: int = 600
    soniox_connected: bool = False
    camera_connected: bool = False
    mysql_connected: bool = False
    tts_connected: bool = False
    tts_speaking: bool = False
    claude_main_busy: bool = False
    asd_threshold: float = 0.0
    faces: list[dict[str, Any]] = field(default_factory=list)
    tasks: list[BackgroundTask] = field(default_factory=list)
    pending_reports: int = 0
    pending_permission: PermissionRequest | None = None



class AmbientOrchestrator(
    ApprovalMixin,
    BargeInMixin,
    SpeechIoMixin,
    TurnHandlerMixin,
    SubagentMixin,
):
    """Drives the end-to-end ambient dialogue loop and notifies any UI via callbacks."""

    def __init__(
        self,
        settings: Settings,
        *,
        use_camera: bool = True,
        use_mic: bool = True,
        workspace_dir: str | Path | None = None,
        work_dir: str | Path | None = None,
        response_style: ResponseStyle | None = None,
        project_config: ProjectConfig | None = None,
        claude_session_id: str | None = None,
        reset_session: bool = False,
        mic_device: int | None = None,
        camera_index: int | None = None,
        external_duplex: Any | None = None,
        on_log: Callable[[str], None] | None = None,
        on_live_stt: Callable[[str], None] | None = None,
        on_chat: Callable[[str, str, str], None] | None = None,
    ) -> None:
        self.settings = settings
        self.use_camera = use_camera
        self.use_mic = use_mic
        self.mic_device = mic_device
        self.camera_index = settings.camera_index if camera_index is None else camera_index
        self._external_duplex = external_duplex
        self._on_log = on_log
        self._on_live_stt = on_live_stt
        # Structured transcript feed for chat-style UIs: (role, speaker, text), role in {"user", "ai"}
        self._on_chat = on_chat

        self.mode: Mode = "ACTIVE"
        self.session_id: str = self._new_session_id()
        self.asd_threshold: float = settings.asd_threshold
        self._last_activity_ts: float = time.monotonic()

        project_root = detect_project_root()
        self._project_root = project_root
        self.workspace_dir = ensure_workspace_dir(
            workspace_dir if workspace_dir is not None else settings.claude_workspace_dir,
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
        settings = eff_settings
        self.settings = settings
        self.asd_threshold = settings.asd_threshold

        self._models_dir = resolve_app_path(settings.models_dir, project_root=project_root)
        self._data_dir = resolve_app_path(settings.data_dir, project_root=project_root)

        self.mysql = MySQLStore(settings)
        self.echo_guard = EchoGuard()
        self._partial_candidate_ducked = False
        self._partial_candidate_duck_timer: asyncio.TimerHandle | None = None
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
                models_dir=self._models_dir,
                voice=settings.kokoro_voice,
                speed_scale=settings.kokoro_speed_scale,
            )
            self._effective_tts_backend = "kokoro"
        else:
            tts_client = SupertonicTtsClient(
                models_dir=self._models_dir,
                voice=settings.supertonic_voice,
                speed_scale=settings.supertonic_speed_scale,
                total_steps=settings.supertonic_steps,
            )
            self._effective_tts_backend = "supertonic"
        self.tts = TtsPlayer(
            tts_client,
            on_play_start=self._on_tts_play_start,
            on_synth_done=self._on_tts_synth_done,
            normalize=settings.tts_normalize_enabled,
            track_progress=bool(getattr(settings, "tts_progress_tracking_enabled", True)),
        )
        self.jev = JevClient(settings.ai_gateway_api_key, settings.jev_endpoint, settings.jev_model)

        eff_session = (claude_session_id if claude_session_id is not None else settings.claude_session_id).strip() or None
        main_prompt = compose_main_system_prompt(
            settings=settings,
            workspace_dir=self.workspace_dir,
            work_dir=self.work_dir,
            response_style=self.response_style,
            project=self.project_config,
        )
        subagent_extra = compose_subagent_extra_instructions(
            project=self.project_config,
        )
        acp_main_cmd = effective_acp_main_command(settings)
        acp_sub_cmd = effective_acp_sub_command(settings)
        self._main_notice = ""
        main: ClaudeMainSession | AcpMainSession | None = None
        self.main_model_label = settings.claude_main_model
        self.main_agent_label = format_agent_label(
            backend="claude",
            claude_model=settings.claude_main_model,
            acp_command=acp_main_cmd,
            acp_model="",
        )
        if settings.main_backend.strip().lower() == "acp":
            acp_main_model = effective_acp_main_model(settings)
            try:
                main = AcpMainSession(
                    acp_main_cmd,
                    model=acp_main_model,
                    system_prompt=main_prompt,
                    cwd=self.work_dir,
                    session_store_path=self.state_dir / "session-acp.json",
                    reset_session=reset_session,
                    trust_unverified=settings.acp_trust_unverified_agent,
                    request_timeout_sec=settings.acp_request_timeout_sec,
                    readonly_tools=settings.acp_main_readonly_tools_enabled,
                    on_log=self._log,
                )
                self.main_agent_label = format_agent_label(
                    backend="acp",
                    claude_model="",
                    acp_command=acp_main_cmd,
                    acp_model=acp_main_model,
                )
                self.main_model_label = self.main_agent_label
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
                cwd=self.work_dir,
                session_id=eff_session,
                session_store_path=self.state_dir / "session.json",
                session_name=settings.claude_session_name,
                reset_session=reset_session,
                autocompact_pct=settings.claude_autocompact_pct,
                on_log=self._log,
            )
            self.main_agent_label = format_agent_label(
                backend="claude",
                claude_model=settings.claude_main_model,
                acp_command=acp_main_cmd,
                acp_model="",
            )
            self.main_model_label = settings.claude_main_model
        self.claude_main: ClaudeMainSession | AcpMainSession = main
        add_dirs = [d.strip() for d in settings.claude_add_dirs.split(",") if d.strip()]
        add_dirs.append(str(self.workspace_dir))
        add_dirs.append(str(project_root))
        task_kwargs: dict[str, Any] = {
            "cwd": self.work_dir,
            "add_dirs": add_dirs,
            "obsidian_vault_dir": settings.obsidian_vault_dir,
            "cli_bin": detect_cli_executable(project_root),
            "extra_instructions": subagent_extra,
            "protected_self_root": project_root if settings.protect_self_source_edits else None,
            "permission_timeout_sec": settings.permission_timeout_sec,
            "on_update": self._on_task_update,
            "on_complete": self._on_task_complete,
            "on_permission_request": self._on_permission_request,
            "on_permission_log": self._log,
        }
        task_mgr: OpusTaskManager | None = None
        self._backend_notice = ""
        self.sub_agent_label = format_agent_label(
            backend="claude",
            claude_model=settings.claude_sub_model,
            acp_command=acp_sub_cmd,
            acp_model="",
        )
        if settings.sub_backend.strip().lower() == "acp":
            try:
                task_mgr = AcpTaskManager(
                    acp_sub_cmd,
                    default_model=settings.acp_model,
                    force_ask=settings.acp_force_ask,
                    trust_unverified=settings.acp_trust_unverified_agent,
                    request_timeout_sec=settings.acp_request_timeout_sec,
                    **task_kwargs,
                )
                self.sub_agent_label = format_agent_label(
                    backend="acp",
                    claude_model="",
                    acp_command=acp_sub_cmd,
                    acp_model=settings.acp_model,
                )
                self._backend_notice = f"[ACP] 裏タスクは ACP バックエンドを使います: {' '.join(task_mgr.argv)}"
            except AcpUnsafeConfigError as exc:
                self._backend_notice = f"[WARN] ACP バックエンドを無効化し Claude に戻しました: {exc}"
        if task_mgr is None:
            task_mgr = OpusTaskManager(model=settings.claude_sub_model, **task_kwargs)
            self.sub_agent_label = format_agent_label(
                backend="claude",
                claude_model=settings.claude_sub_model,
                acp_command=acp_sub_cmd,
                acp_model="",
            )
        self.opus_manager: OpusTaskManager = task_mgr
        self._pending_permissions: deque[PermissionRequest] = deque()
        cue_sink = (
            external_duplex.enqueue_cue
            if external_duplex is not None and hasattr(external_duplex, "enqueue_cue")
            else None
        )
        self.cues = SoundCuePlayer(
            enabled=settings.sound_cues,
            volume=settings.sound_cues_volume,
            on_samples=cue_sink,
        )
        self._seen_task_ids: set[str] = set()
        self._done_task_ids: set[str] = set()
        self.camera: CameraWorker | None = None
        self._external_visual_scene: VisualScene | None = None
        self._external_visual_last_person_ts: float = 0.0

        self.soniox_connected: bool = False

        # Two separate context lanes (20 items each) so background TV/chatter
        # never pushes out direct AI dialogue history.
        self._ai_dialogue_history: deque[dict[str, Any]] = deque(maxlen=20)
        self._ambient_background_log: deque[dict[str, Any]] = deque(maxlen=20)
        self._last_ambient_sent_to_claude_ts: float = 0.0
        self._last_ai_reply_ts: float = 0.0
        self._last_partial_ts: float = 0.0
        # Per-speaker tracking within the current STT session (labels S1/S2/... are session-scoped).
        # Pure factual metadata passed as reference context to the LLM (no hardcoded drop filter).
        self._last_partial_by_speaker: dict[str, float] = {}
        self._speaker_stats: dict[str, dict[str, Any]] = {}
        self._last_dialogue_speaker: str | None = None
        self._last_dialogue_speaker_ts: float = 0.0
        # Endpoint debounce: Soniox <end> fires on short pauses, so keep endpoint text until the
        # speaker has actually stopped (no new partial for stt_endpoint_hold_sec).
        self._endpoint_hold_task: asyncio.Task[None] | None = None
        self._endpoint_hold_segs: list[tuple[str, str]] = []
        self._endpoint_hold_started_ts: float = 0.0
        # One-shot note of an utterance cut off by barge-in / <stop_tts/> (consumed by next prompt).
        self._pending_interruption: SpeechInterruption | None = None
        # Monotonic time the owner last approved a report offer (skip re-asking for a while).
        self._report_approved_at: float = 0.0
        # speaker -> (buffered_text, merge_count, updated_at, target_action)
        self._pending_by_speaker: dict[str, tuple[str, int, float, str]] = {}
        self._wait_more_timer: asyncio.Task[None] | None = None
        self._wait_more_speaker: str | None = None
        # (speaker, text, is_manual, forced_action)
        self._utterance_queue: asyncio.Queue[tuple[str, str, bool, str | None]] = asyncio.Queue()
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
        # macOS native CoreAudio VoiceProcessingIO full-duplex AEC (darwin only; untouched on Linux).
        self.macos_aec: MacosAecDuplex | None = None
        self.aec_backend: str = "none"
        self._loop: asyncio.AbstractEventLoop | None = None

        self._soniox_task: asyncio.Task[None] | None = None
        self._processor_task: asyncio.Task[None] | None = None
        self._timer_task: asyncio.Task[None] | None = None
        self._stopped = False
        self._recent_partials: deque[str] = deque(maxlen=8)
        self._log_file = project_root / "logs" / "ambient-talk.log"
        self._log_file.parent.mkdir(parents=True, exist_ok=True)
        trace_path = resolve_app_path(
            getattr(settings, "turn_trace_path", "logs/turns.jsonl"),
            project_root=project_root,
        )
        self.turn_tracer = TurnTraceLogger(
            trace_path,
            enabled=bool(getattr(settings, "turn_trace_enabled", True)),
            max_bytes=int(getattr(settings, "turn_trace_max_bytes", 5 * 1024 * 1024)),
            backup_count=int(getattr(settings, "turn_trace_backups", 5)),
        )

    def _reset_speaker_tracking(self) -> None:
        """Reset ephemeral STT speaker-label tracking when a new STT stream/session starts."""
        self._last_partial_by_speaker.clear()
        self._speaker_stats.clear()
        self._last_dialogue_speaker = None
        self._last_dialogue_speaker_ts = 0.0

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

    def _effective_config_snapshot(self) -> dict[str, Any]:
        s = self.settings
        return {
            "aec_backend": self.aec_backend,
            "stt_provider": getattr(s, "stt_provider", "soniox"),
            "stt_endpoint_hold_sec": getattr(s, "stt_endpoint_hold_sec", 0.9),
            "stt_speak_quiet_sec": getattr(s, "stt_speak_quiet_sec", 0.6),
            "barge_in_on_owner_mouth": getattr(s, "barge_in_on_owner_mouth", True),
            "barge_in_camera_mode": getattr(s, "barge_in_camera_mode", "threshold"),
            "barge_in_min_chars": getattr(s, "barge_in_min_chars", 4),
            "barge_in_min_chars_no_face": getattr(s, "barge_in_min_chars_no_face", 8),
            "barge_in_candidate_duck_timeout_sec": getattr(s, "barge_in_candidate_duck_timeout_sec", 8.0),
            "barge_in_long_chars": getattr(s, "barge_in_long_chars", 40),
            "barge_in_grace_sec": getattr(s, "barge_in_grace_sec", 1.5),
            "barge_in_echo_fuzzy_threshold": getattr(s, "barge_in_echo_fuzzy_threshold", 0.72),
            "skip_backchannel_tts": getattr(s, "skip_backchannel_tts", True),
            "tts_resume_after_silent": getattr(s, "tts_resume_after_silent", True),
            "asd_threshold": self.asd_threshold,
        }

    def _pop_recent_partials(self) -> list[str]:
        items = list(self._recent_partials)
        self._recent_partials.clear()
        return items

    def _on_tts_play_start(self, sentence: str) -> None:
        self.echo_guard.record_ai_speech(sentence)
        # A response may begin while the user's finalized utterance is waiting behind the
        # current generation. Keep it softly ducked until the LLM has judged that utterance.
        if self._partial_candidate_ducked:
            self.tts.duck(float(getattr(self.settings, "tts_duck_gain", 0.2)))

    def _on_tts_synth_done(self, sentence: str, synth_ms: float, dur_sec: float) -> None:
        try:
            with self._log_file.open("a", encoding="utf-8") as fh:
                fh.write(
                    f"{time.strftime('%Y-%m-%d %H:%M:%S')} [TTS] synth={synth_ms:.0f}ms audio={dur_sec:.2f}s {sentence}\n"
                )
        except OSError:
            pass
        tracer = getattr(self, "turn_tracer", None)
        if tracer is not None:
            tracer.record_tts_synth(
                session_id=self.session_id,
                backend=self._effective_tts_backend,
                sentence=sentence,
                synth_ms=synth_ms,
                audio_sec=dur_sec,
            )

    def _emit_chat(self, role: str, speaker: str, text: str) -> None:
        if self._on_chat and text.strip():
            try:
                self._on_chat(role, speaker, text.strip())
            except Exception:
                pass

    def _set_live_stt(self, text: str) -> None:
        if self._on_live_stt:
            self._on_live_stt(text)

    def update_external_visual_scene(self, scene: VisualScene | None) -> None:
        """Accept a lightweight VisualScene JSON snapshot computed on a remote client (e.g. phone)."""
        now = time.monotonic()
        if scene is None or not scene.camera_active:
            self._external_visual_scene = None
            return
        scene.updated_at = now
        if scene.people or scene.person_count > 0:
            self._external_visual_last_person_ts = now
            scene.seconds_since_last_person = 0.0
        elif scene.seconds_since_last_person is None and self._external_visual_last_person_ts > 0.0:
            scene.seconds_since_last_person = max(0.0, now - self._external_visual_last_person_ts)
        self._external_visual_scene = scene.finalize()

    def get_visual_scene(
        self,
        window_sec: float = 2.5,
        *,
        live_speaking: bool = False,
    ) -> VisualScene:
        """Return the current unified VisualScene from local PC camera or phone vision."""
        if self.camera is not None:
            return self.camera.get_visual_scene(window_sec=window_sec, live_speaking=live_speaking)
        ext = self._external_visual_scene
        if ext is not None and (time.monotonic() - ext.updated_at) <= 10.0:
            if not ext.people and ext.person_count == 0 and self._external_visual_last_person_ts > 0.0:
                ext.seconds_since_last_person = max(0.0, time.monotonic() - self._external_visual_last_person_ts)
                ext.finalize()
            return ext
        return VisualScene(source="none", camera_active=False).finalize()

    def get_status(self) -> StatusSnapshot:
        scene = self.get_visual_scene(window_sec=1.5, live_speaking=True)
        faces = scene.to_legacy_faces()
        rem = max(0, int(self.settings.active_timeout_seconds - (time.monotonic() - self._last_activity_ts)))
        return StatusSnapshot(
            mode=self.mode,
            session_id=self.session_id,
            claude_session_id=self.claude_main.session_id or "",
            main_agent_label=self.main_agent_label,
            sub_agent_label=self.sub_agent_label,
            work_dir=str(self.work_dir),
            work_dir_name=self.work_dir_name,
            response_style_source=self.response_style.source,
            aec_backend=self.aec_backend,
            active_remaining_sec=rem if self.mode == "ACTIVE" else 0,
            soniox_connected=self.soniox_connected,
            camera_connected=scene.camera_active,
            mysql_connected=self.mysql.connected,
            tts_connected=self.tts.available,
            tts_speaking=self.tts.is_speaking,
            claude_main_busy=self.claude_main.busy,
            asd_threshold=self.asd_threshold,
            faces=faces,
            tasks=list(self.opus_manager.tasks.values()),
            pending_reports=len(self.opus_manager.pending_reports),
            pending_permission=self.active_permission,
        )


    async def start(self) -> None:
        self._loop = asyncio.get_running_loop()
        from .. import __version__
        self._log(f"[SYS] Ambient Talk v{__version__} 起動中...")
        self._log(f"[CFG] エージェント: main={self.main_agent_label} / sub={self.sub_agent_label}")
        self._log(f"[CFG] 作業フォルダ: {self.work_dir} (state={self.state_dir})")
        proj_sources = ", ".join(self.project_config.sources) if self.project_config.sources else "なし"
        self._log(
            f"[CFG] 応答方針: {self.response_style.source} / プロジェクト設定: {proj_sources}"
        )
        self._emit_chat("system", "SYS", f"Ambient Talk v{__version__} 起動 ({self.main_agent_label} / {self.sub_agent_label} @ {self.work_dir_name})")

        # 1. MySQL 8 (graceful offline fallback)
        if await self.mysql.connect():
            self._log(f"[OK ] MySQL 8 接続済み ({self.settings.mysql_host}:{self.settings.mysql_port}/{self.settings.mysql_database})")
        else:
            self._log("[WARN] MySQL 8 未接続（docker compose up -d で有効化。現在はメモリのみで継続）")

        self._init_platform_aec()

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
            sid_short = (self.claude_main.session_id or "auto")[:12]
            self._log(
                f"[OK ] メイン窓口常駐起動済み (agent={self.main_agent_label}, sub={self.sub_agent_label}, cwd={self.work_dir}, session={sid_short})"
            )
        except Exception as exc:
            self._log(f"[WARN] Claude 常駐事前起動スキップ: {exc}")

        # 3. Camera worker (MediaPipe face/gaze + MobileFaceNet ID + LR-ASD ONNX)
        if self.use_camera:
            try:
                self.camera = CameraWorker(
                    camera_index=self.camera_index,
                    fps=self.settings.camera_fps,
                    data_dir=self._data_dir,
                    models_dir=self._models_dir,
                    match_threshold=self.settings.face_match_threshold,
                    asd_threshold=self.asd_threshold,
                    asd_hold_sec=self.settings.asd_hold_sec,
                    asd_window_sec=self.settings.asd_window_sec,
                    mouth_delta_threshold=self.settings.mouth_delta_threshold,
                    max_unpinned=self.settings.max_unpinned_identities,
                    asd_enabled=bool(getattr(self.settings, "camera_asd_enabled", True)),
                )
                self.camera.start()
                cam_feats = ["Face"]
                if getattr(self.camera, "_asd", None) is not None:
                    cam_feats.append("LR-ASD")
                self._log(
                    f"[OK ] カメラ稼働中 (/dev/video{self.camera_index}, owner={self.camera.registry.has_owner}, {'+'.join(cam_feats)})"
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
        self._stop_macos_aec()
        await self.mysql.close()
        if self.camera is not None:
            self.camera.stop()
            self.camera = None

    def adjust_asd_threshold(self, delta: float) -> float:
        new_val = round(max(-2.0, min(3.0, self.asd_threshold + delta)), 2)
        self.asd_threshold = new_val
        if self.camera is not None:
            self.camera.set_asd_threshold(new_val)
        self._log(f"[CFG] asd_threshold -> {new_val:+.1f}")
        return new_val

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
            self._stop_macos_aec()
            self._start_wake_monitor()
            if self._reports.current is not None:
                # Mic is off in SLEEP: nobody can answer the offer -> keep it for later.
                self._reports.defer(time.monotonic(), count_attempt=False)
            self._set_live_stt("(SLEEP: Soniox 停止中・ローカル呼びかけ監視のみ)")
            self._log("[MODE] -> SLEEP (Soniox 停止。裏タスクは稼働継続)")
        else:
            self.session_id = self._new_session_id()
            self._last_activity_ts = time.monotonic()
            self._pending_by_speaker.clear()
            self._log(f"[MODE] -> ACTIVE (session={self.session_id})")
            self._stop_wake_monitor()
            self._start_macos_aec_if_enabled()
            self._start_soniox()
            self._start_local_stt()
            await self._flush_pending_reports()

    def _init_platform_aec(self) -> None:
        """Initialize OS-native AEC (macOS VoiceProcessingIO) and log active AEC backend clearly."""
        if self._external_duplex is not None:
            self.tts.set_audio_output(self._external_duplex)
            self.aec_backend = "phone:webrtc"
            self._log("[OK ] AEC: Phone WebRTC ブリッジ有効 (スマホ側のマイク/スピーカー/ハードウェアAECを使用)")
            self._emit_chat("system", "PHONE", "スマホ音声ブリッジ (WebRTC + ハードウェア AEC) 待機中")
            return
        if not self.use_mic:
            self.aec_backend = "none"
            self._log("[INFO] AEC: マイク無効 (--no-mic) のためスキップ")
            return
        mode_key, desc = detect_platform_aec_summary(
            macos_aec_enabled=bool(getattr(self.settings, "macos_aec_enabled", True)),
            mic_device=self.mic_device,
        )
        if mode_key == "macos:vpio":
            self._start_macos_aec_if_enabled(log_startup=True)
            return
        self.aec_backend = mode_key
        if mode_key == "linux:pipewire":
            self._log(f"[OK ] AEC: {desc}")
        else:
            self._log(f"[INFO] AEC: {desc}")

    def _start_macos_aec_if_enabled(self, *, log_startup: bool = False) -> None:
        if self._external_duplex is not None:
            self.tts.set_audio_output(self._external_duplex)
            return
        if (
            sys.platform != "darwin"
            or not self.use_mic
            or self.mic_device is not None
            or not bool(getattr(self.settings, "macos_aec_enabled", True))
        ):
            return
        if self.macos_aec is not None and self.macos_aec.is_running:
            self.tts.set_audio_output(self.macos_aec)
            return
        try:
            cache_dir = self.workspace_dir / "cache"
            duplex = MacosAecDuplex(cache_dir=cache_dir)
            duplex.start()
            self.macos_aec = duplex
            self.tts.set_audio_output(duplex)
            self.aec_backend = "macos:vpio"
            if log_startup:
                self._log("[OK ] AEC: macOS CoreAudio VoiceProcessingIO (OS ネイティブ AEC 稼働中)")
                self._emit_chat("system", "AEC", "macOS VoiceProcessingIO (ネイティブ AEC) 有効")
        except (MacosAecUnavailableError, Exception) as exc:
            self.macos_aec = None
            self.tts.set_audio_output(None)
            self.aec_backend = "fallback"
            self._log(f"[WARN] AEC: macOS VoiceProcessingIO 起動失敗（sounddevice + EchoGuard で継続）: {exc}")

    def _stop_macos_aec(self) -> None:
        if self._external_duplex is not None:
            return
        self.tts.set_audio_output(None)
        duplex = self.macos_aec
        if duplex is not None:
            try:
                duplex.stop()
            except Exception:
                pass
            self.macos_aec = None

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
        await self._utterance_queue.put(("MANUAL", cleaned, True, None))
