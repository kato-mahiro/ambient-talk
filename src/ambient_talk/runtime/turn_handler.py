"""Utterance processing pipeline: echo guard, approvals, main-agent turns, and DB logging."""

from __future__ import annotations

import asyncio
import time
from typing import Any

from ..agents.instructions import collect_agent_call_names
from ..agents.permissions import parse_voice_approval
from ..reading import to_hiragana_reading
from .barge_in import BargeInMixin


class TurnHandlerMixin:
    """Processes finalized utterances, invokes the main agent, and streams speech to TTS."""

    def _emit_turn_trace(self, **kwargs: Any) -> None:
        tracer = getattr(self, "turn_tracer", None)
        if tracer is None:
            return
        cfg_fn = getattr(self, "_effective_config_snapshot", None)
        tracer.record_turn(
            session_id=getattr(self, "session_id", ""),
            work_dir=str(getattr(self, "work_dir", "")),
            main_agent=getattr(self, "main_agent_label", getattr(self, "main_model_label", "")),
            effective_config=cfg_fn() if callable(cfg_fn) else {},
            **kwargs,
        )

    async def _run_utterance_task(
        self,
        item: tuple[str, str, bool, str | None],
        started_at: float,
        enq_ts: float | None,
        parallel: bool,
    ) -> None:
        self._turn_active = True
        wait_ms = max(0.0, (started_at - enq_ts) * 1000.0) if enq_ts is not None else None
        try:
            await self._process_utterance(*item, queue_wait_ms=wait_ms, started_at=started_at)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._log(f"[PROC ERR] {exc}")
        finally:
            if not self._inflight_utterance_tasks:
                self._turn_active = False
            proc_ms = (time.monotonic() - started_at) * 1000.0
            if wait_ms is not None:
                self._log(
                    f"[PROC METRIC] parallel={'on' if parallel else 'off'} "
                    f"queue_wait_ms={wait_ms:.0f} proc_ms={proc_ms:.0f} total_ms={wait_ms + proc_ms:.0f}"
                )

    async def _processor_loop(self) -> None:
        while not self._stopped:
            item = await self._utterance_queue.get()
            started_at = time.monotonic()
            _, _, is_manual, forced_action = item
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
        forced_action: str | None,
        *,
        queue_wait_ms: float | None = None,
        started_at: float | None = None,
    ) -> None:
        """Handle one queued utterance (echo guard, approvals, direct agent decision, reply)."""
        if self.mode != "ACTIVE" and not is_manual:
            return

        now_ts = time.monotonic()
        turn_started = started_at if started_at is not None else now_ts
        pop_partials = getattr(self, "_pop_recent_partials", None)
        partials = pop_partials() if callable(pop_partials) else []
        faces = self.camera.get_recent_faces_snapshot(window_sec=2.5) if self.camera else []
        ai_speaking = self.tts.is_speaking
        echo_checked = False
        echo_reason = ""
        echo_similarity: float | None = None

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
            echo_checked = True
            echo_reason = echo.reason
            echo_similarity = getattr(echo, "similarity", None)
            if echo.is_echo:
                self._log(f"[ECHO DROP] ({echo.reason}) [{spk}] {raw_seg.strip()}")
                self._emit_turn_trace(
                    speaker=spk,
                    raw_text=raw_seg.strip(),
                    kana_text=raw_kana,
                    is_manual=is_manual,
                    ai_speaking=ai_speaking,
                    sec_since_ai=self._sec_since_last_ai(now_ts),
                    faces=faces,
                    route="echo_guard",
                    outcome="ECHO_DROP",
                    reason=echo.reason,
                    partials=partials,
                    echo_checked=True,
                    echo_is_echo=True,
                    echo_reason=echo.reason,
                    echo_similarity=echo_similarity,
                    queue_wait_ms=queue_wait_ms,
                    total_ms=(time.monotonic() - turn_started) * 1000.0,
                )
                self.tts.unduck()
                return
            self.cues.play("heard")
            self._emit_chat("user", spk, raw_seg)
            # Only cancel the WAIT_MORE timer if the SAME speaker continued talking
            if self._wait_more_speaker == spk:
                self._cancel_wait_more_timer()
        bg_spks: set[str] = getattr(self, "_background_speakers", set())
        if is_manual or spk not in bg_spks or self._has_callout_hint(raw_seg):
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

        await self._handle_direct_utterance(
            spk=spk,
            raw_seg=raw_seg,
            is_manual=is_manual,
            forced_action=forced_action,
            faces=faces,
            ai_speaking=ai_speaking,
            now_ts=now_ts,
            partials=partials,
            echo_checked=echo_checked,
            echo_reason=echo_reason,
            echo_similarity=echo_similarity,
            queue_wait_ms=queue_wait_ms,
            started_at=turn_started,
        )

    def _has_callout_hint(self, raw: str, kana: str | None = None) -> bool:
        """True if text contains the agent's configured name/aliases or a direct callout phrase."""
        if not raw:
            return False
        kana_txt = kana if kana is not None else to_hiragana_reading(raw)
        generic_callouts = (
            "もしもし",
            "聞こえ", "きこえ", "聞いて", "きいて", "ねえ", "ねぇ",
            "どう思", "どうおもう", "教えて", "おしえて", "ちょっとまっ",
            "おはよう", "こんにちは", "こんばんは", "起きてる", "起きてます",
        )
        dynamic_names: list[str] = []
        for name in collect_agent_call_names(self.settings):
            dynamic_names.append(name)
            kana_name = to_hiragana_reading(name)
            if kana_name and kana_name != name:
                dynamic_names.append(kana_name)
        return any(h in raw or h in kana_txt for h in (*dynamic_names, *generic_callouts))

    def _record_speaker_silent(self, speakers: set[str]) -> None:
        """Track consecutive listen-through turns for speakers who never engaged with the AI."""
        threshold = int(getattr(self.settings, "background_speaker_silent_streak", 2))
        if threshold <= 0:
            return
        active_spks: set[str] = getattr(self, "_active_dialogue_speakers", set())
        bg_spks: set[str] = getattr(self, "_background_speakers", set())
        streaks: dict[str, int] = getattr(self, "_speaker_silent_streak", {})
        for spk in speakers:
            if not spk or spk == "MANUAL" or spk in active_spks:
                continue
            count = streaks.get(spk, 0) + 1
            streaks[spk] = count
            if count >= threshold and spk not in bg_spks:
                bg_spks.add(spk)
                self._log(
                    f"[BG SPEAKER] 話者 {spk} を背景/ラジオ話者としてマーク (連続聞き流し {count}回)"
                )

    def _record_speaker_engaged(self, speakers: set[str]) -> None:
        """Mark speakers as active human dialogue participants (clears any background flag)."""
        active_spks: set[str] = getattr(self, "_active_dialogue_speakers", set())
        bg_spks: set[str] = getattr(self, "_background_speakers", set())
        streaks: dict[str, int] = getattr(self, "_speaker_silent_streak", {})
        for spk in speakers:
            if not spk:
                continue
            streaks.pop(spk, None)
            bg_spks.discard(spk)
            active_spks.add(spk)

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
        forced_action: str | None,
        faces: list[dict[str, Any]],
        ai_speaking: bool,
        now_ts: float,
        partials: list[str] | None = None,
        echo_checked: bool = False,
        echo_reason: str = "",
        echo_similarity: float | None = None,
        queue_wait_ms: float | None = None,
        started_at: float | None = None,
    ) -> None:
        """Let the main agent directly decide speak/silent/wait/stop_tts."""
        turn_started = started_at if started_at is not None else now_ts
        batch: list[tuple[str, str]] = [(spk, raw_seg.strip())]

        # Coalesce any extra utterances already queued while the main agent was busy (skip echoes)
        if forced_action is None:
            while not self._utterance_queue.empty():
                try:
                    n_spk, n_raw, n_manual, n_forced = self._utterance_queue.get_nowait()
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

        # Filter out known background/radio speakers unless they utter a callout keyword
        # (safety valve: calling the agent's name immediately clears background status).
        bg_spks: set[str] = getattr(self, "_background_speakers", set())
        streaks: dict[str, int] = getattr(self, "_speaker_silent_streak", {})
        if (
            not is_manual
            and forced_action is None
            and self.active_permission is None
            and self._pending_subagent_confirm is None
            and bg_spks
        ):
            filtered_lines: list[tuple[str, str]] = []
            dropped_bg: list[tuple[str, str]] = []
            for u_spk, u_txt in merged_lines:
                if u_spk in bg_spks:
                    if self._has_callout_hint(u_txt):
                        bg_spks.discard(u_spk)
                        streaks.pop(u_spk, None)
                        self._log(f"[BG SPEAKER] 呼びかけ検知により話者 {u_spk} の背景マークを解除")
                        filtered_lines.append((u_spk, u_txt))
                    else:
                        dropped_bg.append((u_spk, u_txt))
                else:
                    filtered_lines.append((u_spk, u_txt))
            for d_spk, d_txt in dropped_bg:
                self._ambient_background_log.append(
                    {"speaker_label": d_spk, "text": d_txt, "ts": now_ts}
                )
            if dropped_bg and not filtered_lines:
                ts_bg = time.strftime("%H:%M:%S")
                bg_raw = " / ".join(txt for _, txt in dropped_bg)
                bg_spk = dropped_bg[-1][0]
                self._log(f"[{ts_bg}] 📻 背景話者スキップ | [{bg_spk}] {bg_raw}")
                self._emit_chat("system", "判定", f"📻 背景話者スルー: [{bg_spk}] {bg_raw}")
                self._emit_turn_trace(
                    speaker=bg_spk,
                    raw_text=bg_raw,
                    kana_text=to_hiragana_reading(bg_raw),
                    is_manual=is_manual,
                    ai_speaking=ai_speaking,
                    sec_since_ai=self._sec_since_last_ai(now_ts),
                    faces=faces,
                    route="bg_speaker",
                    outcome="BG_SPEAKER_SKIP",
                    reason="background_speaker_without_callout",
                    partials=partials,
                    echo_checked=echo_checked,
                    echo_reason=echo_reason,
                    echo_similarity=echo_similarity,
                    has_callout=False,
                    engaged_recently=False,
                    queue_wait_ms=queue_wait_ms,
                    total_ms=(time.monotonic() - turn_started) * 1000.0,
                )
                return
            if dropped_bg:
                self._log(
                    f"  📻 [BG FILTER] 背景話者 {len(dropped_bg)} 件を分離し、人間の発話のみ処理"
                )
                merged_lines = filtered_lines
                primary_spk = merged_lines[-1][0]

        combined_raw = " / ".join(txt for _, txt in merged_lines)
        combined_kana = to_hiragana_reading(combined_raw)
        sec_since_ai = self._sec_since_last_ai(now_ts)
        face_names = ", ".join(f["face_id"] for f in faces) if faces else "none"
        ts = time.strftime("%H:%M:%S")

        # Zero-cost local pre-filter: if visible faces exist, nobody on camera is speaking (LR-ASD),
        # not right after AI spoke, and no wake/callout keywords -> skip LLM (saves quota on TV).
        # Camera is auxiliary only: when no face is visible (off-camera speech), never skip here.
        has_callout = self._has_callout_hint(combined_raw, combined_kana)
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
            and not anyone_mouth_moving
            and not has_callout
            and not engaged_recently
            and (sec_since_ai is None or sec_since_ai > 12.0)
        ):
            self._ambient_background_log.append(
                {"speaker_label": primary_spk, "text": combined_raw, "ts": now_ts}
            )
            self._record_speaker_silent({u_spk for u_spk, _ in merged_lines})
            self._log(f"[{ts}] 📺 カメラ無発話スキップ (Direct) | [{primary_spk}] {combined_raw} (faces={face_names})")
            self._emit_chat("system", "判定", f"📺 カメラ無発話スルー: {combined_raw}")
            self._emit_turn_trace(
                speaker=primary_spk,
                raw_text=combined_raw,
                kana_text=combined_kana,
                is_manual=is_manual,
                ai_speaking=ai_speaking,
                sec_since_ai=sec_since_ai,
                faces=faces,
                route="direct_local",
                outcome="LOCAL_NO_MOUTH",
                reason="no_callout_and_not_recently_engaged_with_faces",
                partials=partials,
                echo_checked=echo_checked,
                echo_reason=echo_reason,
                echo_similarity=echo_similarity,
                has_callout=has_callout,
                engaged_recently=engaged_recently,
                queue_wait_ms=queue_wait_ms,
                total_ms=(time.monotonic() - turn_started) * 1000.0,
            )
            if self.mysql.connected:
                try:
                    await self.mysql.log_utterance(
                        session_id=self.session_id,
                        raw_text=combined_raw,
                        reading_kana=combined_kana,
                        speaker_label=primary_spk,
                        faces_snapshot=faces,
                        location="unknown",
                        snr_db=None,
                        decision="LOCAL_NO_MOUTH",
                        is_addressed=0.0,
                        is_meaningful_log=0.2,
                        needs_proactive_action=0.0,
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
            or BargeInMixin._is_backchannel_only(self, norm_combined, combined_kana)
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
            self._emit_turn_trace(
                speaker=primary_spk,
                raw_text=combined_raw,
                kana_text=combined_kana,
                is_manual=is_manual,
                ai_speaking=ai_speaking,
                sec_since_ai=sec_since_ai,
                faces=faces,
                route="direct_local",
                outcome="LOCAL_BACKCHANNEL",
                reason="backchannel_only",
                partials=partials,
                echo_checked=echo_checked,
                echo_reason=echo_reason,
                echo_similarity=echo_similarity,
                has_callout=has_callout,
                engaged_recently=engaged_recently,
                backchannel_input=True,
                queue_wait_ms=queue_wait_ms,
                total_ms=(time.monotonic() - turn_started) * 1000.0,
            )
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
                    await self._wait_for_owner_quiet(speaker=primary_spk)
                if filler_task is not None and not filler_task.done():
                    filler_task.cancel()
                self._cancel_wait_more_timer()
                self._pending_by_speaker.clear()
                self.tts.stop()
                stopped_old_tts = True
            self.echo_guard.record_ai_speech(seg)
            self._log(f"  🤖 <speak> {seg}")
            self._emit_chat("ai", self.settings.agent_name, seg)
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
            claude_ms = (time.perf_counter() - t0) * 1000
            if filler_task is not None:
                filler_task.cancel()
            if filler_played.get("value"):
                self.tts.stop()
            self._log(f"[AGENT ERR] {exc}")
            self._emit_chat("system", "ERR", f"エージェントエラー: {str(exc)[:200]}")
            self._emit_turn_trace(
                speaker=primary_spk,
                raw_text=combined_raw,
                kana_text=combined_kana,
                is_manual=is_manual,
                ai_speaking=ai_speaking,
                sec_since_ai=sec_since_ai,
                faces=faces,
                route="direct",
                outcome="AGENT_ERR",
                reason=type(exc).__name__,
                partials=partials,
                echo_checked=echo_checked,
                echo_reason=echo_reason,
                echo_similarity=echo_similarity,
                has_callout=has_callout,
                engaged_recently=engaged_recently,
                backchannel_input=backchannel_input,
                agent_latency_ms=claude_ms,
                error=str(exc),
                queue_wait_ms=queue_wait_ms,
                total_ms=(time.monotonic() - turn_started) * 1000.0,
            )
            self.tts.unduck()
            self._restore_interruption(interruption_snap)
            return
        claude_ms = (time.perf_counter() - t0) * 1000

        if res.cancelled:
            if filler_task is not None:
                filler_task.cancel()
            self._log("  [CLAUDE] バージインにより生成をキャンセルしました")
            self._emit_turn_trace(
                speaker=primary_spk,
                raw_text=combined_raw,
                kana_text=combined_kana,
                is_manual=is_manual,
                ai_speaking=ai_speaking,
                sec_since_ai=sec_since_ai,
                faces=faces,
                route="direct",
                outcome="DIRECT_CANCELLED",
                reason="barge_in",
                partials=partials,
                echo_checked=echo_checked,
                echo_reason=echo_reason,
                echo_similarity=echo_similarity,
                has_callout=has_callout,
                engaged_recently=engaged_recently,
                backchannel_input=backchannel_input,
                agent_latency_ms=claude_ms,
                cancelled=True,
                queue_wait_ms=queue_wait_ms,
                total_ms=(time.monotonic() - turn_started) * 1000.0,
            )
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
            )
            self._schedule_wait_more_flush(primary_spk, now_ts, delay_sec=2.0)
            self._log(f"[{ts}] ⏳ 続き待ち (Direct {claude_ms:.0f}ms) | [{primary_spk}] {combined_raw} (faces={face_names})")
            self._emit_turn_trace(
                speaker=primary_spk,
                raw_text=combined_raw,
                kana_text=combined_kana,
                is_manual=is_manual,
                ai_speaking=ai_speaking,
                sec_since_ai=sec_since_ai,
                faces=faces,
                route="direct",
                outcome="DIRECT_WAIT",
                reason="wait_tag",
                partials=partials,
                echo_checked=echo_checked,
                echo_reason=echo_reason,
                echo_similarity=echo_similarity,
                has_callout=has_callout,
                engaged_recently=engaged_recently,
                backchannel_input=backchannel_input,
                agent_latency_ms=claude_ms,
                is_wait=True,
                queue_wait_ms=queue_wait_ms,
                total_ms=(time.monotonic() - turn_started) * 1000.0,
            )
            return
        elif effective_spoken:
            self._last_activity_ts = time.monotonic()
            self._last_ai_reply_ts = self._last_activity_ts
            self._record_speaker_engaged({u_spk for u_spk, _ in merged_lines})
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
                # Drop any queued/playing filler ack when no real reply was produced.
                self.tts.stop()
                self._log(f"[{ts}] 🔇 応答なしのため相槌TTSを破棄 (filler)")
            explicit_non_speech = (
                res.is_silent
                or turn_skip_tts
                or bool(res.dispatched_tasks)
                or bool(res.aborted_tasks)
                or res.approve_tool
                or res.deny_tool
            )
            if explicit_non_speech:
                self._ambient_background_log.append(
                    {"speaker_label": primary_spk, "text": combined_raw, "ts": now_ts}
                )
                self._last_ambient_sent_to_claude_ts = max(self._last_ambient_sent_to_claude_ts, now_ts)
                if res.is_silent and not res.dispatched_tasks and not has_callout:
                    self._record_speaker_silent({u_spk for u_spk, _ in merged_lines})
                self._log(f"[{ts}] 🤫 聞き流し (Direct {claude_ms:.0f}ms) | [{primary_spk}] {combined_raw} (faces={face_names})")
                self._emit_chat("system", "判定", f"🤫 聞き流し: {combined_raw}")
                decision_label = "DIRECT_PROACTIVE" if res.dispatched_tasks else "DIRECT_SILENT"
            else:
                snippet = " ".join((res.full_text or "").split())[:200] or "(empty)"
                self._log(
                    f"[{ts}] ⚠️ 応答異常（タグなし / Direct {claude_ms:.0f}ms）| [{primary_spk}] {combined_raw} -> raw={snippet}"
                )
                self._emit_chat("system", "WARN", f"⚠️ 応答異常（タグなし）: {snippet}")
                decision_label = "DIRECT_PROTOCOL_WARN"

        self._emit_turn_trace(
            speaker=primary_spk,
            raw_text=combined_raw,
            kana_text=combined_kana,
            is_manual=is_manual,
            ai_speaking=ai_speaking,
            sec_since_ai=sec_since_ai,
            faces=faces,
            route="direct",
            outcome=decision_label,
            reason="turn_skip_tts" if turn_skip_tts else "",
            partials=partials,
            echo_checked=echo_checked,
            echo_reason=echo_reason,
            echo_similarity=echo_similarity,
            has_callout=has_callout,
            engaged_recently=engaged_recently,
            backchannel_input=backchannel_input,
            agent_latency_ms=claude_ms,
            spoken_segments=effective_spoken,
            dispatched_count=len(res.dispatched_tasks),
            aborted_count=len(res.aborted_tasks),
            is_silent=res.is_silent,
            is_wait=res.is_wait,
            stop_tts=res.stop_tts,
            raw_reply_snippet=res.full_text,
            queue_wait_ms=queue_wait_ms,
            total_ms=(time.monotonic() - turn_started) * 1000.0,
        )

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
                await self.mysql.log_utterance(
                    session_id=self.session_id,
                    raw_text=combined_raw,
                    reading_kana=combined_kana,
                    speaker_label=primary_spk,
                    faces_snapshot=faces,
                    location="unknown",
                    snr_db=None,
                    decision=decision_label,
                    is_addressed=1.0 if is_resp else 0.0,
                    is_meaningful_log=1.0,
                    needs_proactive_action=1.0 if (not is_resp and res.dispatched_tasks) else 0.0,
                    proactive_triggered=(decision_label == "DIRECT_PROACTIVE"),
                )
            except Exception as exc:
                self._log(f"[MYSQL WARN] 保存失敗: {exc}")
