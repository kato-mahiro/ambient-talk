"""STT streaming (Soniox/ElevenLabs/Local shadow), wake monitor, endpoint hold, and sleep timer."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

from ..agents.instructions import collect_agent_call_names
from ..agents.workspace import resolve_app_path
from ..stt.elevenlabs import stream_mic_to_elevenlabs
from ..stt.local_shadow import LocalSttShadow
from ..stt.soniox import SpeakerSegment, stream_mic_to_soniox
from ..stt.wake_monitor import WakeMonitor


class SpeechIoMixin:
    """Manages audio input streams, endpoint holding, wait-more timers, and sleep wakeups."""

    def _duck_for_partial_candidate(self, *, reason: str) -> None:
        """Temporarily lower TTS while a possible interruption is being recognized.

        This is reversible feedback only: it neither cancels the agent nor decides whether the
        utterance is an interruption. The finalized utterance always reaches the main LLM.
        """
        if not getattr(self, "_partial_candidate_ducked", False):
            self._partial_candidate_ducked = True
            self._log(f"[BARGE CANDIDATE] 一時ダッキング ({reason})")
        tts = getattr(self, "tts", None)
        if tts is not None:
            tts.duck(float(getattr(self.settings, "tts_duck_gain", 0.2)))

        timer = getattr(self, "_partial_candidate_duck_timer", None)
        if timer is not None:
            timer.cancel()
        timeout = max(0.1, float(getattr(self.settings, "barge_in_candidate_duck_timeout_sec", 8.0)))
        try:
            self._partial_candidate_duck_timer = asyncio.get_running_loop().call_later(
                timeout, self._release_partial_candidate_duck
            )
        except RuntimeError:
            self._partial_candidate_duck_timer = None

    def _cancel_partial_candidate_duck_timeout(self) -> None:
        timer = getattr(self, "_partial_candidate_duck_timer", None)
        if timer is not None:
            timer.cancel()
        self._partial_candidate_duck_timer = None

    def _release_partial_candidate_duck(self) -> None:
        self._cancel_partial_candidate_duck_timeout()
        if not getattr(self, "_partial_candidate_ducked", False):
            return
        self._partial_candidate_ducked = False
        tts = getattr(self, "tts", None)
        if tts is not None:
            tts.unduck()

    def _release_partial_candidate_duck_if_idle(self) -> None:
        if not getattr(self, "_partial_candidate_ducked", False):
            return
        inflight = getattr(self, "_inflight_utterance_tasks", set())
        if len(inflight) > 1:
            return
        if not self._utterance_queue.empty() or self._endpoint_hold_segs:
            return
        hold = float(getattr(self.settings, "stt_endpoint_hold_sec", 0.9))
        quiet = time.monotonic() - self._last_partial_ts
        if quiet < max(0.0, hold):
            self._cancel_partial_candidate_duck_timeout()
            try:
                self._partial_candidate_duck_timer = asyncio.get_running_loop().call_later(
                    max(0.05, hold - quiet), self._release_partial_candidate_duck_if_idle
                )
            except RuntimeError:
                self._partial_candidate_duck_timer = None
            return
        self._release_partial_candidate_duck()

    def _cancel_endpoint_hold(self) -> None:
        """Drop a pending endpoint turn (e.g. on stop / SLEEP)."""
        if self._endpoint_hold_task is not None and not self._endpoint_hold_task.done():
            self._endpoint_hold_task.cancel()
        self._endpoint_hold_task = None
        self._endpoint_hold_segs.clear()
        self._endpoint_hold_started_ts = 0.0
        self._release_partial_candidate_duck()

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

    def _last_partial_for_speakers(self, speakers: set[str] | None = None) -> float:
        """Return latest partial timestamp for the target speakers (falling back to global)."""
        by_spk: dict[str, float] = getattr(self, "_last_partial_by_speaker", {})
        if speakers and by_spk:
            matched = [by_spk[s] for s in speakers if s in by_spk]
            if matched:
                return max(matched)
        return float(getattr(self, "_last_partial_ts", 0.0) or 0.0)

    async def _flush_endpoint_after_quiet(self) -> None:
        hold = max(0.05, float(getattr(self.settings, "stt_endpoint_hold_sec", 0.9)))
        max_hold = max(hold, float(getattr(self.settings, "stt_endpoint_hold_max_sec", 6.0)))
        deadline = self._endpoint_hold_started_ts + max_hold
        try:
            while not self._stopped:
                buffered_spks = {s for s, _ in self._endpoint_hold_segs}
                last_ts = self._last_partial_for_speakers(buffered_spks)
                quiet = time.monotonic() - last_ts
                if (quiet >= hold and not self._owner_visibly_speaking()) or time.monotonic() >= deadline:
                    break
                await asyncio.sleep(min(0.1, max(0.02, hold - quiet if quiet < hold else 0.1)))
        except asyncio.CancelledError:
            return
        segs = self._endpoint_hold_segs
        buffered_spks = {s for s, _ in segs}
        last_ts = self._last_partial_for_speakers(buffered_spks)
        quiet_for = time.monotonic() - last_ts
        self._endpoint_hold_segs = []
        self._endpoint_hold_started_ts = 0.0
        self._endpoint_hold_task = None
        if segs:
            self._log(f"[STT HOLD] 発話の続きを待ってから確定 (無音 {quiet_for:.2f}s)")
            self._enqueue_endpoint_segments(segs)
        else:
            self._release_partial_candidate_duck()

    def _enqueue_endpoint_segments(self, kept: list[tuple[str, str]]) -> None:
        if not kept:
            return
        now_enq = time.monotonic()
        merge = bool(getattr(self.settings, "stt_merge_endpoint_segments", True))
        enqueued = 0
        if merge:
            # Merge consecutive segments of the SAME speaker only so distinct speakers (e.g.
            # background radio S1 vs. owner S2) are never squashed into one speaker label.
            grouped: list[tuple[str, list[str]]] = []
            for spk, txt in kept:
                cleaned = (txt or "").strip()
                if not cleaned:
                    continue
                if grouped and grouped[-1][0] == spk:
                    grouped[-1][1].append(cleaned)
                else:
                    grouped.append((spk, [cleaned]))
            for spk, parts in grouped:
                merged_text = " ".join(parts).strip()
                if merged_text:
                    self._utterance_queue.put_nowait((spk, merged_text, False, None))
                    self._stt_enqueue_times.append(now_enq)
                    enqueued += 1
        else:
            for spk, txt in kept:
                self._utterance_queue.put_nowait((spk, txt, False, None))
                self._stt_enqueue_times.append(now_enq)
                enqueued += 1
        self._log(
            f"[STT METRIC] merge={'on' if merge else 'off'} "
            f"raw_segs={len(kept)} enqueued={enqueued} q_depth={self._utterance_queue.qsize()}"
        )

    async def _wait_for_owner_quiet(self, speaker: str | None = None) -> None:
        """Hold the first spoken segment while the speaking user is still talking (ignore other/radio speakers)."""
        quiet_sec = float(getattr(self.settings, "stt_speak_quiet_sec", 0.6))
        max_wait = float(getattr(self.settings, "stt_speak_max_wait_sec", 5.0))
        if quiet_sec <= 0 or max_wait <= 0:
            return
        watched = {speaker} if speaker else None
        deadline = time.monotonic() + max_wait
        while not self._stopped:
            quiet = time.monotonic() - self._last_partial_for_speakers(watched)
            if (quiet >= quiet_sec and not self._owner_visibly_speaking()) or time.monotonic() >= deadline:
                return
            await asyncio.sleep(min(0.1, max(0.02, quiet_sec - quiet if quiet < quiet_sec else 0.1)))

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
                text, _, _, target_action = self._pending_by_speaker.pop(spk)
                self._log(f"[WAIT_MORE -> 自動確定] 無音 {delay_sec:.1f}s 経過のため返答を開始します")
                await self._utterance_queue.put((spk, text, False, target_action))
            except asyncio.CancelledError:
                return

        self._wait_more_timer = asyncio.create_task(_timer())

    def _init_wake_monitor(self) -> None:
        """Create the SLEEP-only wake monitor and warm its models in the background."""
        if getattr(self, "_external_duplex", None) is not None:
            self._log("[WAKE] スマホモードのためローカルマイク呼びかけ監視はスキップ（スマホ画面から復帰可能）")
            return
        if not self.settings.wake_monitor_enabled:
            self._log("[WAKE] ローカル呼びかけ監視は設定で無効です")
            return
        if not self.use_mic:
            return
        model_dir = self.settings.wake_monitor_model_dir.strip()
        models_root = resolve_app_path(self.settings.models_dir)
        try:
            def _owner_in_front() -> bool:
                if self.camera is None:
                    return True
                faces = self.camera.get_recent_faces_snapshot(window_sec=3.0)
                return self._has_owner_face(faces)

            vad_only = bool(getattr(self.settings, "wake_on_owner_speech", True))
            wake_alias_parts = [
                *collect_agent_call_names(self.settings),
                *(a.strip() for a in self.settings.wake_monitor_aliases.split(",") if a.strip()),
            ]
            combined_wake_aliases = ",".join(dict.fromkeys(wake_alias_parts))
            self.wake_monitor = WakeMonitor(
                on_wake=self._on_wake_detected,
                on_log=lambda m: (self._log(m), self._emit_chat("system", "WAKE", m) if m.startswith("[WAKE STT]") else None),
                model_dir=Path(model_dir) if model_dir else models_root / "sense-voice",
                vad_model_path=models_root / "silero_vad.onnx",
                aliases=combined_wake_aliases,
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
            models_root = resolve_app_path(self.settings.models_dir)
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
                external_duplex = getattr(self, "_external_duplex", None)
                if external_duplex is not None:
                    if not getattr(external_duplex, "connected", False):
                        self.soniox_connected = False
                        self._log("[STT] スマホ音声の接続待ち...")
                        ready = await external_duplex.wait_connected()
                        if not ready or self._stopped or self.mode != "ACTIVE":
                            return
                provider = (getattr(self.settings, "stt_provider", "soniox") or "soniox").strip().lower()
                if provider == "elevenlabs":
                    self._log(f"[STT] ElevenLabs Scribe v2 接続中 (model={self.settings.elevenlabs_stt_model})...")
                else:
                    self._log(f"[STT] Soniox 接続中 (model={self.settings.soniox_model})...")
                self.echo_guard.reset_session()
                reset_spk = getattr(self, "_reset_speaker_tracking", None)
                if callable(reset_spk):
                    reset_spk()
                self.soniox_connected = True

                def _fmt(segs: list[SpeakerSegment]) -> str:
                    return " ".join(f"[S{s.speaker or '?'}] {s.text}" for s in segs)

                def _on_partial(final_segs: list[SpeakerSegment], prov_segs: list[SpeakerSegment]) -> None:
                    line = " ".join(p for p in (_fmt(final_segs), _fmt(prov_segs)) if p)
                    self._set_live_stt(line)
                    if line:
                        now_p = time.monotonic()
                        all_segs = (*final_segs, *prov_segs)
                        partial_spks = {f"S{s.speaker}" if s.speaker else "S?" for s in all_segs}
                        plain = " ".join(s.text for s in all_segs).strip()
                        if plain and (not self._recent_partials or self._recent_partials[-1] != plain):
                            self._recent_partials.append(plain)
                        by_spk: dict[str, float] = getattr(self, "_last_partial_by_speaker", {})
                        if plain:
                            sim = self.echo_guard.text_echo_similarity(plain)
                            faces_now = (
                                self.camera.get_recent_faces_snapshot(window_sec=1.0, live_speaking=True)
                                if self.camera
                                else []
                            )
                            if sim < self.echo_guard.similarity_threshold:
                                for spk_p in partial_spks:
                                    by_spk[spk_p] = now_p
                                self._last_partial_ts = now_p
                                # This only attenuates audio temporarily. It never interrupts the
                                # current agent/TTS; semantic routing happens on the final utterance.
                                if self._response_pending():
                                    should_duck, duck_reason = self._evaluate_partial_duck(plain, faces_now)
                                    if should_duck:
                                        self._duck_for_partial_candidate(reason=duck_reason)
                                # Preserve the separately configurable owner-only live ducking behavior.
                                if self.tts.is_speaking and self._should_duck_for_live_speech(faces_now):
                                    self.tts.duck(self.settings.tts_duck_gain)

                def _on_endpoint(final_segs: list[SpeakerSegment]) -> None:
                    self._set_live_stt("")
                    kept: list[tuple[str, str]] = []
                    for seg in final_segs:
                        spk = f"S{seg.speaker}" if seg.speaker else "S?"
                        kept.append((spk, seg.text))
                    if kept:
                        # Keep the temporary duck through endpoint hold and LLM arbitration.
                        self._cancel_partial_candidate_duck_timeout()
                    else:
                        self._release_partial_candidate_duck()
                    # Fast-path: _processor_loop may be blocked inside _confirm_subagent awaiting
                    # the user's yes/no, so resolve it here before queuing.
                    if kept:
                        spk0 = kept[0][0]
                        combined = " ".join(txt for _, txt in kept if txt).strip()
                        faces = self.camera.get_recent_faces_snapshot(window_sec=2.5) if self.camera else []
                        decision = self._decide_subagent_confirm(spk0, combined, faces, is_manual=False)
                        if decision is not None:
                            self.tts.stop()
                            self._release_partial_candidate_duck()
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
                if external_duplex is not None and getattr(external_duplex, "is_running", False):
                    aec_duplex = external_duplex
                else:
                    aec_duplex = self.macos_aec if (self.macos_aec is not None and self.macos_aec.is_running) else None
                if provider == "elevenlabs":
                    await stream_mic_to_elevenlabs(
                        self.settings.elevenlabs_api_key,
                        ws_url=self.settings.elevenlabs_stt_ws_url,
                        model=self.settings.elevenlabs_stt_model,
                        device=self.mic_device,
                        on_partial=_on_partial,
                        on_endpoint=_on_endpoint,
                        on_audio_pcm=_on_audio_pcm,
                        aec_duplex=aec_duplex,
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
                        aec_duplex=aec_duplex,
                    )
                self.soniox_connected = False
                if external_duplex is not None and not getattr(external_duplex, "connected", False):
                    self._log("[STT] スマホ音声切断のため STT を待機状態に戻しました")
                    continue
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
