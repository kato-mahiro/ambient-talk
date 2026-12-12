"""Tool permission approval, sub-agent confirmation, and report offer arbitration mixin."""

from __future__ import annotations

import asyncio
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
            self._emit_chat("ai", self.settings.agent_name, ack)
            await self.tts.enqueue(ack)
        return True

    # A dispatch goal that touches these paths/words edits ambient-talk itself.
    _SELF_MODIFY_PATH_MARKERS = (
        "src/ambient_talk/",
        ".ambient-talk/",
        ".env",
        "pyproject.toml",
        "config.py",
        "orchestrator.py",
        "agents/",
        "cli/",
        "perception/",
        "runtime/",
        "storage/",
        "stt/",
        "tools/",
        "tts/",
        "tui/",
        "response.md",
        "project.md",
        "agents.md",
    )
    _SELF_MODIFY_WORDS = ("設定", "実装", "コード", "自己改変")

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
        return (
            "【現在承認待ちの操作】\n"
            f"  タスク: {req.task_id} / ツール: {req.tool_name} / 理由: {req.reason}\n"
            f"  詳細: {req.detail}\n"
            "  ※ユーザーが明確に許可したら <approve_tool/>、拒否したら <deny_tool/> を出力してください。\n"
        )

