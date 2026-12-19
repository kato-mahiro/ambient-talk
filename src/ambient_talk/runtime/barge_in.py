"""Barge-in detection, ducking, backchannel filtering, fillers, and speech interruption tracking."""

from __future__ import annotations

import random
import time
from collections.abc import Callable

from ..reading import to_hiragana_reading
from ..tts.player import SpeechInterruption


class BargeInMixin:
    """Controls TTS ducking, partial-STT barge-in, filler phrases, and interruption notes."""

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

    def _evaluate_partial_duck(self, plain: str, faces_now: list[dict]) -> tuple[bool, str]:
        """Decide whether partial speech should provisionally duck TTS, not stop it.

        Semantic interruption decisions are left to the main LLM after endpoint. Camera data
        only adjusts the ducking threshold; it never filters the finalized utterance.
        """
        if not getattr(self.settings, "barge_in_on_owner_mouth", True):
            return False, "disabled"
        norm = "".join(ch for ch in plain if ch.isalnum())
        if not norm or norm in self._BACKCHANNEL_PARTIALS:
            return False, "backchannel_exact"
        if getattr(self.settings, "barge_in_ignore_backchannel", True) and BargeInMixin._is_backchannel_only(
            self, norm, to_hiragana_reading(plain)
        ):
            return False, "backchannel_only"
        # Own TTS picked up by STT (exact / prefix / contained, raw + kana) -> do not duck for it.
        guard = self.echo_guard
        kana = to_hiragana_reading(plain)
        if guard.text_echo_similarity(plain, kana) >= guard.similarity_threshold:
            return False, "echo_exact"
        # Fuzzy match (STT-garbled echo of what we are/were saying) for short partials.
        fuzzy_th = float(getattr(self.settings, "barge_in_echo_fuzzy_threshold", 0.72))
        if (
            fuzzy_th > 0
            and len(norm) <= int(getattr(self.settings, "barge_in_echo_fuzzy_max_chars", 24))
            and guard.fuzzy_echo_similarity(plain, kana) >= fuzzy_th
        ):
            return False, "echo_fuzzy"
        # Suppress start-up echo without assigning any special meaning to the recognized words.
        grace = float(getattr(self.settings, "barge_in_grace_sec", 1.5))
        since = float(getattr(getattr(self, "tts", None), "speaking_since", 0.0) or 0.0)
        in_grace = grace > 0 and since > 0 and (time.monotonic() - since) < grace
        if in_grace:
            return False, "in_grace"
        mode = str(getattr(self.settings, "barge_in_camera_mode", "threshold") or "threshold").strip().lower()
        owner_mouth = mode != "ignore" and self._has_owner_face(faces_now, mouth_moving=True)
        # Optional legacy mode gates only the temporary duck, never the LLM turn.
        if mode == "gate" and not owner_mouth:
            return False, "no_owner_mouth"
        long_chars = int(getattr(self.settings, "barge_in_long_chars", 40))
        if long_chars > 0 and len(norm) >= long_chars:
            return True, "long_partial"
        if mode == "ignore":
            min_chars = int(getattr(self.settings, "barge_in_min_chars", 4))
        else:
            # "threshold" (and any unknown value) uses the camera only to adjust sensitivity.
            min_chars = (
                int(getattr(self.settings, "barge_in_min_chars", 4))
                if owner_mouth
                else int(getattr(self.settings, "barge_in_min_chars_no_face", 8))
            )
        if len(norm) >= min_chars:
            return True, "owner_mouth_min_chars" if owner_mouth else "no_face_min_chars"
        return False, "too_short"

    def _should_duck_for_partial(self, plain: str, faces_now: list[dict]) -> bool:
        should_duck, _reason = BargeInMixin._evaluate_partial_duck(self, plain, faces_now)
        return should_duck

    def _response_pending(self) -> bool:
        """True while the main agent is generating or TTS has queued/current response audio."""
        main = getattr(self, "claude_main", None)
        if main is not None and bool(getattr(main, "busy", False)):
            return True
        tts = getattr(self, "tts", None)
        return bool(
            tts is not None
            and (getattr(tts, "is_speaking", False) or getattr(tts, "has_pending", False))
        )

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

    def _is_backchannel_only(self, norm: str, kana: str) -> bool:
        """True if the partial (raw or kana) is just a run of short acknowledgements ("うんうんそうだね")."""
        max_chars = int(getattr(self.settings, "barge_in_backchannel_max_chars", 16))
        tokens = BargeInMixin._BACKCHANNEL_TOKENS + ("だね", "ですね", "です")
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

    def _remember_interruption(
        self,
        snap: SpeechInterruption | None,
        *,
        source: str,
        reason: str = "",
        attach_note: bool = True,
    ) -> None:
        """Keep what was actually voiced vs. left unsaid so the next Claude turn knows (once)."""
        # Defensive: ignore anything that is not a real snapshot (e.g. a stubbed/legacy stop()).
        if not isinstance(snap, SpeechInterruption) or not getattr(
            self.settings, "tts_progress_tracking_enabled", True
        ):
            return
        try:
            snap.source = source
            snap.reason = reason
            if attach_note:
                self._pending_interruption = snap
            spoken = snap.spoken_text.strip()
            remaining = snap.remaining_text.strip()
            self._log(
                f"[TTS PROGRESS] 中断({source}/{reason or '-'}) "
                f"話した: {spoken[:60] or '(なし)'} / 未発話: {remaining[:60]}"
            )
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

    async def _resume_interrupted_speech(self, snap: SpeechInterruption | None) -> bool:
        """Re-enqueue the unspoken remainder after a turn resolved to <silent/>.

        This is the safety net for a playback stop that the LLM later judges unnecessary.
        Explicit stops and direct user stop controls are never resumed.
        """
        if snap is None or not getattr(self.settings, "tts_resume_after_silent", True):
            return False
        if not isinstance(snap, SpeechInterruption):
            return False
        remaining = snap.remaining_text.strip()
        if not remaining:
            return False
        max_age = float(getattr(self.settings, "tts_resume_max_age_sec", 30.0))
        if max_age > 0 and (time.monotonic() - snap.created_at) > max_age:
            return False
        if str(getattr(snap, "reason", "") or "") in (
            "stop_word",
            "call_word",
            "stop_tts",
            "explicit_control",
            "disabled",
        ) or str(getattr(snap, "source", "") or "") == "stop_tts":
            return False
        tts = getattr(self, "tts", None)
        if tts is None:
            return False
        if getattr(tts, "is_speaking", False) or getattr(tts, "has_pending", False):
            return False
        wait_quiet = getattr(self, "_wait_for_owner_quiet", None)
        if callable(wait_quiet):
            await wait_quiet()
            if getattr(tts, "is_speaking", False) or getattr(tts, "has_pending", False):
                return False
        self.echo_guard.record_ai_speech(remaining)
        self._log(f"[TTS RESUME] 中断した続きを再開: {remaining[:60]}")
        emit_chat = getattr(self, "_emit_chat", None)
        if callable(emit_chat):
            emit_chat("ai", getattr(self.settings, "agent_name", "AI"), remaining)
        await tts.enqueue(remaining)
        self._last_ai_reply_ts = time.monotonic()
        self._ai_dialogue_history.append(
            {
                "role": "ai",
                "speaker_label": "AI",
                "text": remaining,
                "resumed": True,
                "ts": self._last_ai_reply_ts,
            }
        )
        return True

    async def barge_in_stop(
        self,
        *,
        source: str = "barge-in",
        reason: str = "",
        partial_text: str = "",
        faces: list[dict] | None = None,
    ) -> None:
        """Immediately halt TTS playback and cancel any ongoing main Claude generation."""
        snap = self.tts.stop()
        self._remember_interruption(
            snap,
            source=source,
            reason=reason or "explicit_control",
        )
        cancelled = await self.claude_main.cancel_current()
        self._log(f"[BARGE-IN] 音声停止 (main_cancelled={cancelled})")
        tracer = getattr(self, "turn_tracer", None)
        if tracer is not None:
            cfg_fn = getattr(self, "_effective_config_snapshot", None)
            tracer.record_barge_in(
                session_id=getattr(self, "session_id", ""),
                source=source,
                reason=reason,
                partial_text=partial_text,
                faces=faces,
                spoken_before_stop=snap.spoken_text if isinstance(snap, SpeechInterruption) else "",
                remaining_unspoken=snap.remaining_text if isinstance(snap, SpeechInterruption) else "",
                main_cancelled=cancelled,
                effective_config=cfg_fn() if callable(cfg_fn) else {},
            )
