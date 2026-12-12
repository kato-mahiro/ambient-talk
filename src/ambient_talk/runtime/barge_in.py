"""Barge-in detection, ducking, backchannel filtering, fillers, and speech interruption tracking."""

from __future__ import annotations

import asyncio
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

    _STOP_INTENT_WORDS = (
        "ストップ", "すとっぷ", "止まって", "とまって", "止めて", "やめて", "待って", "まって",
        "ちょっと待", "うるさい", "黙って", "だまって", "静かに",
    )

    def _evaluate_partial_barge_in(self, plain: str, faces_now: list[dict]) -> tuple[bool, str]:
        """Evaluate partial-STT barge-in and return `(should_stop, reason)`."""
        if not getattr(self.settings, "barge_in_on_owner_mouth", True):
            return False, "disabled"
        norm = "".join(ch for ch in plain if ch.isalnum())
        if not norm or norm in self._BACKCHANNEL_PARTIALS:
            return False, "backchannel_exact"
        if getattr(self.settings, "barge_in_ignore_backchannel", True) and BargeInMixin._is_backchannel_only(
            self, norm, to_hiragana_reading(plain)
        ):
            return False, "backchannel_only"
        # Own TTS picked up by STT (exact / prefix / contained, raw + kana) -> never stop for it.
        guard = self.echo_guard
        if guard.text_echo_similarity(plain, to_hiragana_reading(plain)) >= guard.similarity_threshold:
            return False, "echo_exact"
        # Fuzzy match (STT-garbled echo of what we are/were saying) for short partials.
        fuzzy_th = float(getattr(self.settings, "barge_in_echo_fuzzy_threshold", 0.72))
        if fuzzy_th > 0 and len(norm) <= int(getattr(self.settings, "barge_in_echo_fuzzy_max_chars", 24)):
            if guard.fuzzy_echo_similarity(plain, to_hiragana_reading(plain)) >= fuzzy_th:
                return False, "echo_fuzzy"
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
            return True, "call_word"
        # Grace period right after TTS starts: only the name (above) or a stop word may cut it off.
        grace = float(getattr(self.settings, "barge_in_grace_sec", 1.5))
        since = float(getattr(getattr(self, "tts", None), "speaking_since", 0.0) or 0.0)
        in_grace = grace > 0 and since > 0 and (time.monotonic() - since) < grace
        # (c) a long enough utterance is treated as a real interruption (0 disables).
        long_chars = int(getattr(self.settings, "barge_in_long_chars", 40))
        if long_chars > 0 and len(norm) >= long_chars and not in_grace:
            return True, "long_utterance"
        # (a) owner's face visibly talking: short / camera-less / other-speaker partials never stop.
        if not self._has_owner_face(faces_now, mouth_moving=True):
            return False, "no_owner_mouth"
        # Stop words need the owner's mouth too (background TV saying "待って" must not cut us off).
        if any(w in norm for w in self._STOP_INTENT_WORDS):
            return True, "stop_word"
        if in_grace:
            return False, "in_grace"
        if len(norm) >= int(getattr(self.settings, "barge_in_min_chars", 4)):
            return True, "owner_mouth_min_chars"
        return False, "too_short"

    def _should_barge_in_on_partial(self, plain: str, faces_now: list[dict]) -> bool:
        """Owner visibly talking over TTS -> stop right away (no endpoint / Claude wait).

        Requires the owner's face with LR-ASD mouth_moving, and ignores bare backchannels
        ("うん", "なるほど") so the partial must grow into real speech first.
        """
        should_stop, _reason = BargeInMixin._evaluate_partial_barge_in(self, plain, faces_now)
        return should_stop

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

    def _trigger_partial_barge_in(
        self,
        plain: str,
        *,
        reason: str = "partial",
        faces: list[dict] | None = None,
    ) -> None:
        if self._partial_barge_task is not None and not self._partial_barge_task.done():
            return
        self._log(f"[BARGE-IN] オーナー発話を検知 (途中結果/{reason}) -> 即TTS停止: {plain[:30]}")
        self._partial_barge_task = asyncio.create_task(
            self.barge_in_stop(source="partial", reason=reason, partial_text=plain, faces=faces)
        )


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
        self._remember_interruption(snap, source=source)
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
