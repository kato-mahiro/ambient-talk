"""Core Ambient Talk orchestrator: SLEEP/ACTIVE lifecycle, Soniox, Camera, Jev, Claude, TTS, MySQL."""

from __future__ import annotations

import asyncio
import time
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from ..audio.echo_guard import EchoGuard
from ..audio.tts_player import SpeechInterruption, TtsPlayer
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
from ..clients.soniox import SpeakerSegment, stream_mic_to_soniox
from ..clients.supertonic_tts import SupertonicTtsClient
from ..clients.voicevox import VoicevoxClient
from ..clients.workspace import detect_cli_executable, detect_project_root, ensure_claude_workspace
from ..config import Settings
from ..perception.camera_worker import CameraWorker
from ..pipeline.decision import ActionKind, decide_action
from ..reading import to_hiragana_reading
from ..storage.mysql_store import MySQLStore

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
        self.claude_main = ClaudeMainSession(
            model=settings.claude_main_model,
            system_prompt=(MAIN_SYSTEM_PROMPT if self.use_jev else DIRECT_SYSTEM_PROMPT),
            cwd=self.workspace_dir,
            session_id=eff_session,
            session_store_path=self.workspace_dir / "session.json",
            session_name=settings.claude_session_name,
            reset_session=reset_session,
            autocompact_pct=settings.claude_autocompact_pct,
        )
        add_dirs = [d.strip() for d in settings.claude_add_dirs.split(",") if d.strip()]
        add_dirs.append(str(project_root))
        self.opus_manager = OpusTaskManager(
            model=settings.claude_sub_model,
            cwd=self.workspace_dir,
            add_dirs=add_dirs,
            obsidian_vault_dir=settings.obsidian_vault_dir,
            cli_bin=detect_cli_executable(project_root),
            permission_timeout_sec=settings.permission_timeout_sec,
            on_update=self._on_task_update,
            on_complete=self._on_task_complete,
            on_permission_request=self._on_permission_request,
            on_permission_log=self._log,
        )
        self._pending_permissions: deque[PermissionRequest] = deque()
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
        # One-shot note of an utterance cut off by barge-in / <stop_tts/> (consumed by next prompt).
        self._pending_interruption: SpeechInterruption | None = None
        # speaker -> (buffered_text, merge_count, updated_at, target_action, last_scores)
        self._pending_by_speaker: dict[str, tuple[str, int, float, ActionKind, JevScores | None]] = {}
        self._wait_more_timer: asyncio.Task[None] | None = None
        self._wait_more_speaker: str | None = None
        # (speaker, text, is_manual, forced_action, forced_scores)
        self._utterance_queue: asyncio.Queue[
            tuple[str, str, bool, ActionKind | None, JevScores | None]
        ] = asyncio.Queue()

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
        self._log(f"[⚠️ 承認待ち] [{req.task_id}] {req.detail} ({req.reason})")
        self._log("  -> 声で「いいよ / だめ」 または Ctrl+Y(許可) / Ctrl+N(拒否)")
        prompt_spoken = f"ちょっと確認していい？{req.spoken_summary} いいよか、だめで教えてね。"
        self.echo_guard.record_ai_speech(prompt_spoken)
        self._log(f"  🤖 <speak> {prompt_spoken}")
        self._emit_chat("ai", "ドロシー", prompt_spoken)
        await self.tts.enqueue(prompt_spoken)
        try:
            return await req.future
        finally:
            try:
                self._pending_permissions.remove(req)
            except ValueError:
                pass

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

    def _is_owner_voice_authorized(self, faces: list[dict[str, Any]], *, is_manual: bool) -> tuple[bool, str]:
        """Prevent TV or non-owner bystanders from voice-approving dangerous commands."""
        if is_manual or not faces:
            return True, "ok"
        anyone_mouth = any(bool(f.get("mouth_moving")) for f in faces)
        if not anyone_mouth:
            return False, "カメラ上で誰も口が動いていない（テレビ/外部音声の可能性）"
        owner_visible = any(bool(f.get("is_owner_face")) for f in faces)
        if owner_visible and not any(bool(f.get("is_owner_face")) and bool(f.get("mouth_moving")) for f in faces):
            return False, "オーナー本人の発話ではないため"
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
        self._log("[SYS] Ambient Talk 起動中...")

        # 1. MySQL 8 (graceful offline fallback)
        if await self.mysql.connect():
            self._log(f"[OK ] MySQL 8 接続済み ({self.settings.mysql_host}:{self.settings.mysql_port}/{self.settings.mysql_database})")
        else:
            self._log("[WARN] MySQL 8 未接続（docker compose up -d で有効化。現在はメモリのみで継続）")

        # 2. TTS (Vercel AI Gateway ElevenLabs Flash default, or local Supertonic/Kokoro/VOICEVOX)
        if await self.tts.start():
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

        # 2.5 Pre-warm persistent Claude CLI subprocess (stream-json)
        try:
            await self.claude_main.start()
            route_mode = "Jev -> Claude" if self.use_jev else "Direct Claude (Jev OFF)"
            sid_short = (self.claude_main.session_id or "auto")[:12]
            self._log(
                f"[OK ] Claude メイン窓口常駐起動済み (model={self.settings.claude_main_model}, {route_mode}, cwd={self.workspace_dir}, session={sid_short})"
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

        if self.mode == "ACTIVE":
            self._start_soniox()

    async def stop(self) -> None:
        self._stopped = True
        self._cancel_wait_more_timer()
        self._stop_soniox()
        for task in (self._processor_task, self._timer_task):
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
        return any(
            f.get("face_id") == "face_owner" and f.get("mouth_moving") for f in faces_now
        )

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
        if not any(
            (f.get("face_id") == "face_owner" or f.get("is_owner_face")) and f.get("mouth_moving")
            for f in faces_now
        ):
            return False
        norm = "".join(ch for ch in plain if ch.isalnum())
        if not norm or norm in self._BACKCHANNEL_PARTIALS:
            return False
        # Own TTS picked up by STT (exact / prefix / contained, raw + kana) -> never stop for it.
        guard = self.echo_guard
        if guard.text_echo_similarity(plain, to_hiragana_reading(plain)) >= guard.similarity_threshold:
            return False
        if any(w in norm for w in self._STOP_INTENT_WORDS):
            return True
        return len(norm) >= int(getattr(self.settings, "barge_in_min_chars", 4))

    def _trigger_partial_barge_in(self, plain: str) -> None:
        if self._partial_barge_task is not None and not self._partial_barge_task.done():
            return
        self._log(f"[BARGE-IN] オーナー発話を検知 (途中結果) -> 即TTS停止: {plain[:30]}")
        self._partial_barge_task = asyncio.create_task(self.barge_in_stop())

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
            self._stop_soniox()
            self._set_live_stt("(SLEEP: Soniox/Jev 停止中・API コスト 0)")
            self._log("[MODE] -> SLEEP (Soniox/Jev 停止。裏 Opus タスクは稼働継続)")
        else:
            self.session_id = self._new_session_id()
            self._last_activity_ts = time.monotonic()
            self._pending_by_speaker.clear()
            self._log(f"[MODE] -> ACTIVE (session={self.session_id})")
            self._start_soniox()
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

    def _start_soniox(self) -> None:
        if not self.use_mic:
            return
        if not self.settings.soniox_api_key:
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

    async def _soniox_loop(self) -> None:
        while not self._stopped and self.mode == "ACTIVE":
            try:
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
                    for seg in final_segs:
                        spk = f"S{seg.speaker}" if seg.speaker else "S?"
                        self._utterance_queue.put_nowait((spk, seg.text, False, None, None))

                await stream_mic_to_soniox(
                    self.settings.soniox_api_key,
                    ws_url=self.settings.soniox_ws_url,
                    model=self.settings.soniox_model,
                    device=self.mic_device,
                    enable_diarization=True,
                    on_partial=_on_partial,
                    on_endpoint=_on_endpoint,
                    on_audio_pcm=(self.camera.feed_audio_pcm if self.camera is not None else None),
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

    async def _processor_loop(self) -> None:
        while not self._stopped:
            spk, raw_seg, is_manual, forced_action, forced_scores = await self._utterance_queue.get()
            if self.mode != "ACTIVE" and not is_manual:
                continue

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
                    continue
                self._emit_chat("user", spk, raw_seg)
                # Only cancel the WAIT_MORE timer if the SAME speaker continued talking
                if self._wait_more_speaker == spk:
                    self._cancel_wait_more_timer()

            # Fast-path voice approval while a dangerous background tool call is waiting
            if is_manual and forced_action is None:
                self._emit_chat("user", spk, raw_seg)

            if self.active_permission is not None and forced_action is None:
                verdict = parse_voice_approval(raw_seg.strip())
                if verdict == "deny":
                    self.tts.stop()
                    await self.resolve_permission(False, source=f"voice:{spk}", speak_ack=True)
                    continue
                if verdict == "allow":
                    ok_auth, auth_reason = self._is_owner_voice_authorized(faces, is_manual=is_manual)
                    if ok_auth:
                        self.tts.stop()
                        await self.resolve_permission(True, source=f"voice:{spk}", speak_ack=True)
                        continue
                    self._log(f"[PERM SKIP] 音声承認を保留 ({auth_reason}): [{spk}] {raw_seg.strip()}")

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
                continue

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
                continue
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
                    continue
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
                continue

            if action == "IGNORED":
                continue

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
        callout_hints = ("ドリー", "ドロシー", "どりー", "どろしー", "もしもし", "聞こえ", "ねえ")
        has_callout = any(h in combined_raw or h in combined_kana for h in callout_hints)
        anyone_mouth_moving = any(bool(f.get("mouth_moving")) for f in faces)
        if (
            not is_manual
            and forced_action is None
            and self.active_permission is None
            and faces
            and not anyone_mouth_moving
            and not has_callout
            and (sec_since_ai is None or sec_since_ai > 12.0)
        ):
            self._ambient_background_log.append(
                {"speaker_label": primary_spk, "text": combined_raw, "ts": now_ts}
            )
            self._log(f"[{ts}] 📺 カメラ無発話スキップ (Direct) | [{primary_spk}] {combined_raw} (faces={face_names})")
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
        running = [f"{t.task_id}: {t.goal[:40]} ({t.current_step})" for t in self.opus_manager.running_tasks]
        running_line = "\n".join(running) if running else "なし"
        header = "[AMBIENT_INPUT_COMMIT]" if (forced_action is not None or next_merge_count >= 2) else "[AMBIENT_INPUT]"
        commit_note = (
            "※発話終了として確定してください。<wait/> は使わず <speak> か <silent/> を選んでください。\n"
            if (forced_action is not None or next_merge_count >= 2)
            else ""
        )
        interruption_note, interruption_snap = self._take_interruption_note()
        prompt = (
            f"{header}\n"
            f"{ambient_block}"
            f"{interruption_note}"
            f"{self._permission_prompt_block()}"
            f"AI発話中(ai_speaking): {ai_speaking} / 前回AI発話からの経過秒数: {sec_since_ai}\n"
            f"カメラ顔情報: {faces}\n"
            f"最新発話:\n{utterance_lines}\n"
            f"稼働中の裏タスク:\n{running_line}\n"
            f"{commit_note}"
        )

        stopped_old_tts = False

        async def _on_speak(seg: str) -> None:
            nonlocal stopped_old_tts
            if not stopped_old_tts:
                self._cancel_wait_more_timer()
                self._pending_by_speaker.clear()
                self.tts.stop()
                stopped_old_tts = True
            self.echo_guard.record_ai_speech(seg)
            self._log(f"  🤖 <speak> {seg}")
            self._emit_chat("ai", "ドロシー", seg)
            await self.tts.enqueue(seg)

        t0 = time.perf_counter()
        try:
            res = await self.claude_main.send(prompt, silent_mode=False, on_speak=_on_speak)
        except Exception as exc:
            self._log(f"[CLAUDE ERR] {exc}")
            self.tts.unduck()
            self._restore_interruption(interruption_snap)
            return
        claude_ms = (time.perf_counter() - t0) * 1000

        if res.cancelled:
            self._log("  [CLAUDE] バージインにより生成をキャンセルしました")
            self._restore_interruption(interruption_snap)
            return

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
        elif res.spoken_segments:
            self._last_activity_ts = time.monotonic()
            self._last_ai_reply_ts = self._last_activity_ts
            self._ai_dialogue_history.append(
                {"role": "user", "speaker_label": primary_spk, "text": combined_raw, "ts": self._last_activity_ts}
            )
            self._ai_dialogue_history.append(
                {"role": "ai", "speaker_label": "AI", "text": " ".join(res.spoken_segments), "ts": self._last_activity_ts}
            )
            self._log(f"[{ts}] 🗣️ 返事する (Direct {claude_ms:.0f}ms) | [{primary_spk}] {combined_raw} (faces={face_names})")
            decision_label = "DIRECT_RESPOND"
        else:
            if ai_speaking:
                self.tts.unduck()
            self._ambient_background_log.append(
                {"speaker_label": primary_spk, "text": combined_raw, "ts": now_ts}
            )
            self._last_ambient_sent_to_claude_ts = max(self._last_ambient_sent_to_claude_ts, now_ts)
            self._log(f"[{ts}] 🤫 聞き流し (Direct {claude_ms:.0f}ms) | [{primary_spk}] {combined_raw} (faces={face_names})")
            decision_label = "DIRECT_PROACTIVE" if res.dispatched_tasks else "DIRECT_SILENT"

        if res.approve_tool and self.active_permission is not None:
            ok_auth, auth_reason = self._is_owner_voice_authorized(faces, is_manual=is_manual)
            if ok_auth:
                await self.resolve_permission(True, source="claude_direct", speak_ack=not bool(res.spoken_segments))
            else:
                self._log(f"[PERM SKIP] Claude経由の承認を保留 ({auth_reason})")
        elif res.deny_tool and self.active_permission is not None:
            await self.resolve_permission(False, source="claude_direct", speak_ack=not bool(res.spoken_segments))

        for abort_target in res.aborted_tasks:
            stopped = await self.opus_manager.abort(abort_target)
            self._log(f"  [OPUS ABORT] {abort_target} -> stopped={stopped}")

        for spec in res.dispatched_tasks:
            proactive = not bool(res.spoken_segments)
            task = self.opus_manager.dispatch(spec.goal, model=spec.model, proactive=proactive)
            kind_label = "先回り" if proactive else "依頼"
            self._log(f"  🚀 [{task.model.upper()} {task.task_id} 起動({kind_label})] {spec.goal}")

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

        running = [f"{t.task_id}: {t.goal[:40]} ({t.current_step})" for t in self.opus_manager.running_tasks]
        running_line = "\n".join(running) if running else "なし"
        header = "[PROACTIVE_SILENT]" if silent_mode else "[USER_UTTERANCE]"
        interruption_note, interruption_snap = ("", None) if silent_mode else self._take_interruption_note()
        prompt = (
            f"{header}\n"
            f"{ambient_block}"
            f"{interruption_note}"
            f"{self._permission_prompt_block()}"
            f"話者ラベル(セッション内一時): {spk}\n"
            f"発言(raw): {raw}\n"
            f"読み(kana): {kana}\n"
            f"カメラ顔情報: {faces}\n"
            f"稼働中の裏タスク:\n{running_line}\n"
        )

        async def _on_speak(seg: str) -> None:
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

        if res.approve_tool and self.active_permission is not None:
            ok_auth, auth_reason = self._is_owner_voice_authorized(faces, is_manual=(spk == "MANUAL"))
            if ok_auth:
                await self.resolve_permission(True, source="claude_jev", speak_ack=not bool(res.spoken_segments))
            else:
                self._log(f"[PERM SKIP] Claude経由の承認を保留 ({auth_reason})")
        elif res.deny_tool and self.active_permission is not None:
            await self.resolve_permission(False, source="claude_jev", speak_ack=not bool(res.spoken_segments))

        for abort_target in res.aborted_tasks:
            stopped = await self.opus_manager.abort(abort_target)
            self._log(f"  [OPUS ABORT] {abort_target} -> stopped={stopped}")

        for spec in res.dispatched_tasks:
            task = self.opus_manager.dispatch(spec.goal, model=spec.model, proactive=silent_mode)
            kind_label = "先回り" if silent_mode else "依頼"
            self._log(f"  🚀 [{task.model.upper()} {task.task_id} 起動({kind_label})] {spec.goal}")

    async def _on_task_update(self, task: BackgroundTask) -> None:
        # Status polling by TUI picks up task updates; log notable transitions
        if task.status in ("completed", "failed"):
            self._log(f"  📦 [OPUS {task.task_id} {task.status}] {task.goal[:50]}")

    async def _on_task_complete(self, task: BackgroundTask) -> None:
        if self._stopped or task.reported or task.status == "aborted":
            return

        if self.mode == "ACTIVE":
            # Brief quiet pause like claude-code-voice-relay before narrating completion
            await asyncio.sleep(1.5)
            # Wait briefly if the main session or TTS is actively mid-reply
            for _ in range(20):
                if task.reported or task.status == "aborted":
                    return
                if not self.claude_main.busy and not self.tts.is_speaking:
                    break
                await asyncio.sleep(0.3)
            if task.reported or task.status == "aborted":
                return
            await self._report_task(task)
            return

        # SLEEP mode: check local perception (owner present, alone, quiet)
        faces = self.camera.get_recent_faces_snapshot(window_sec=2.5) if self.camera else []
        owner_present = any(f.get("is_owner_face") for f in faces)
        alone = len(faces) == 1 and owner_present
        quiet = not self.tts.is_speaking

        if alone and quiet:
            self._log(f"[SLEEP REPORT] オーナー在席・1人・静かなため {task.task_id} を即報告します")
            await self._report_task(task)
        else:
            self._log(
                f"[SLEEP QUEUE] {task.task_id} 完了を未報告キューに保持 "
                f"(owner={owner_present}, faces={len(faces)})"
            )

    async def _flush_pending_reports(self) -> None:
        pending = self.opus_manager.pending_reports
        if not pending:
            return
        self._log(f"[SYS] 未報告の完了タスクが {len(pending)} 件あります。報告を生成します...")
        for task in pending:
            await self._report_task(task)

    async def _report_task(self, task: BackgroundTask) -> None:
        if task.reported or task.status == "aborted":
            return
        task.reported = True
        kind = "先回り裏調査" if task.proactive else "裏タスク"
        prompt = (
            f"[TASK_COMPLETED]\n"
            f"タスクID: {task.task_id} ({kind}, status={task.status})\n"
            f"内容: {task.goal}\n"
            f"結果:\n{task.result_text[:1500]}\n\n"
            f"ユーザーへ自然な短い話し言葉(1〜2文)で、<speak>...</speak> の中に完了報告を書いてください。"
        )

        async def _on_speak(seg: str) -> None:
            self.echo_guard.record_ai_speech(seg)
            self._log(f"  🤖 <speak> {seg}")
            self._emit_chat("ai", "ドロシー", seg)
            await self.tts.enqueue(seg)

        try:
            res = await self.claude_main.send(prompt, silent_mode=False, on_speak=_on_speak)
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
