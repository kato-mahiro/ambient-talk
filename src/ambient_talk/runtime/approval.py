"""Tool permission approval, sub-agent confirmation, and report offer arbitration mixin."""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any

from ..agents.permissions import PermissionRequest, parse_voice_approval
from .report_arbiter import build_report_offer, parse_report_reply


class ApprovalMixin:
    """Handles permission prompts, sub-agent start/stop confirmations, and report offers."""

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
        speak_task = asyncio.create_task(self._speak_permission_prompt_when_free(req))
        try:
            return await req.future
        finally:
            if not speak_task.done():
                # Allow an already-finished or silent waiter to exit promptly without blocking approval.
                speak_task.add_done_callback(lambda t: t.exception() if not t.cancelled() else None)
            self._spoken_permission_ids.discard(req.request_id)
            try:
                self._pending_permissions.remove(req)
            except ValueError:
                pass

    def _resolve_permission_task_goal(self, req: PermissionRequest) -> str:
        goal = (req.task_goal or "").strip()
        if goal:
            return goal
        mgr = getattr(self, "opus_manager", None)
        t_obj = mgr.tasks.get(req.task_id) if mgr is not None else None
        return (getattr(t_obj, "goal", "") or "").strip()

    def _build_permission_ask_prompt(self, req: PermissionRequest) -> str:
        task_goal = self._resolve_permission_task_goal(req)
        raw_input_preview = ""
        if req.tool_input:
            try:
                raw_input_preview = json.dumps(req.tool_input, ensure_ascii=False)[:400]
            except Exception:
                raw_input_preview = str(req.tool_input)[:400]
        input_line = f"引数抜粋: {raw_input_preview}\n" if raw_input_preview else ""
        return (
            "[PERMISSION_REQUEST]\n"
            f"タスクID: {req.task_id}\n"
            f"何のための作業か（タスク目的）: {task_goal or '(不明)'}\n"
            f"承認が必要な理由: {req.reason}\n"
            f"ツール名: {req.tool_name}\n"
            f"実行内容の詳細: {req.detail}\n"
            f"{input_line}\n"
            "裏エージェントが上記の操作を実行する前に、オーナーの承認が必要です。\n"
            "【応答方針・喋り方】（ひらがな表記・口調・長さ）に従い、次の3点をわかりやすく <speak>...</speak> で伝えて確認してください:\n"
            "1. 何のための作業か（目的）\n"
            "2. どんな処理を実行しようとしているか（長いコード・URL・英語名は噛み砕いて簡潔に説明）\n"
            "3. 実行してよいか（「いいよ」か「だめ」で答えてもらう）\n"
            "※このターンでは <approve_tool/>・<deny_tool/>・<dispatch_task> は出力せず、<speak> だけで確認してください。"
        )

    async def _speak_permission_prompt_when_free(self, req: PermissionRequest) -> None:
        """Voice the permission prompt via the main agent so it explains purpose & action naturally.

        Highest-priority speech: waits for a short silence (and for earlier prompts),
        and is spoken anyway after ``permission_prompt_max_wait_sec``. Falls back to a short
        local line if the main agent is unavailable or fails.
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

        spoken_any = False

        async def _on_speak(seg: str) -> None:
            nonlocal spoken_any
            if req.future.done():
                return
            if not spoken_any:
                spoken_any = True
                self._spoken_permission_ids.add(req.request_id)
            self.echo_guard.record_ai_speech(seg)
            self._log(f"  🤖 <speak> {seg}")
            self._emit_chat("ai", self.settings.agent_name, seg)
            await self.tts.enqueue(seg)

        send_fn = getattr(getattr(self, "claude_main", None), "send", None)
        if callable(send_fn):
            prompt = self._build_permission_ask_prompt(req)
            try:
                res = await send_fn(prompt, silent_mode=False, on_speak=_on_speak)
                if res.spoken_segments and not req.future.done():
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
                self._log(
                    f"[PERM ASK ERR] メインエージェントによる確認文生成に失敗したため定型文へフォールバック: {exc}"
                )

        if not spoken_any and not req.future.done():
            prompt_spoken = f"ちょっと かくにん して いい？{req.spoken_summary} いいよ か、だめ で おしえてね。"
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
            ack = "りょうかい、じっこう するね。" if allow else "わかった、やめて おくね。"
            self.echo_guard.record_ai_speech(ack)
            self._log(f"  🤖 <speak> {ack}")
            self._emit_chat("ai", self.settings.agent_name, ack)
            await self.tts.enqueue(ack)
        return True

    async def _confirm_subagent_action(self, kind: str, label: str) -> bool:
        """Voice intent check before starting/stopping a sub-agent.

        ``kind`` is "start" or "stop". Speaks one short line and waits for a spoken yes/no.
        Timeout counts as "no": nothing starts or stops without the owner's confirmation.
        """
        enabled = (
            self.settings.subagent_confirm_before_start
            if kind == "start"
            else self.settings.subagent_confirm_before_stop
        )
        if not enabled:
            return True
        short = " ".join((label or "この作業").split())
        if len(short) > 20:
            short = short[:20] + "…"
        spoken = f"「{short}」を止めていい？" if kind == "stop" else f"「{short}」について調べていい？"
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
        self._emit_chat("ai", self.settings.agent_name, text)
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
        # While a conversation with the AI is still ongoing (within the window of the last real
        # AI reply), report directly as soon as the current exchange goes quiet.
        # Ambient listen-through utterances (<silent/>, which only bump _last_user_utterance_ts)
        # and unanswered/declined arbiter prompts do NOT count as an active conversation.
        direct_window = float(getattr(self.settings, "report_direct_after_dialogue_sec", 60.0))
        last_ai_ts = float(getattr(self, "_last_ai_reply_ts", 0.0) or 0.0)
        if last_ai_ts == float(getattr(self, "_last_non_dialogue_say_ts", -1.0) or -1.0):
            last_ai_ts = 0.0
        in_recent_dialogue = (
            direct_window > 0
            and last_ai_ts > 0
            and (now - last_ai_ts) <= direct_window
        )
        if in_recent_dialogue:
            self._log(
                f"[ARBITER] 会話の続き（直前応答から {int(now - last_ai_ts)}秒）のため確認せず {task.task_id} の報告を開始します"
            )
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
        await self._say(text, history=False)
        self._last_non_dialogue_say_ts = float(getattr(self, "_last_ai_reply_ts", 0.0) or 0.0)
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
            await self._say("わかった、そのほうこくはやめておくね。", history=False)
            self._last_non_dialogue_say_ts = float(getattr(self, "_last_ai_reply_ts", 0.0) or 0.0)
            return True
        if verdict == "later":
            outcome = self._reports.defer(now)
            self._log(f"[ARBITER] {task.task_id} の報告を{'破棄' if outcome == 'dropped' else '保留（次の沈黙で再確認）'}")
            await self._say(
                "わかった、またあとでね。" if outcome != "dropped" else "わかった、このほうこくはやめておくね。",
                history=False,
            )
            self._last_non_dialogue_say_ts = float(getattr(self, "_last_ai_reply_ts", 0.0) or 0.0)
            return True
        # Unrelated / ambiguous: let the utterance go through normally and ask again at the
        # next quiet stretch (counts as an attempt so it can never loop forever).
        outcome = self._reports.defer(now, delay_sec=0.0)
        self._report_offer_note = (
            "【報告の確認について】\n"
            f"  直前に{self.settings.agent_name}は「{cur.text}」と聞いたが、返事は報告への許可ではなかったので報告は保留中。\n"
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
        task_goal = self._resolve_permission_task_goal(req)
        goal_line = f"  目的: {task_goal}\n" if task_goal else ""
        return (
            "【現在承認待ちの操作】\n"
            f"  タスク: {req.task_id} / ツール: {req.tool_name} / 理由: {req.reason}\n"
            f"{goal_line}"
            f"  詳細: {req.detail}\n"
            "  ※ユーザーが明確に許可したら <approve_tool/>、拒否したら <deny_tool/> を出力してください。\n"
        )

