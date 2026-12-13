"""Application-level echo guard tuned to complement PipeWire WebRTC AEC.

Filters genuine self-TTS acoustic echoes while avoiding false positives on short human speech.
"""

from __future__ import annotations

import itertools
import re
import time
from collections import deque
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any

from ..reading import to_hiragana_reading

_PUNCT_RE = re.compile(r"[\s。、．，,.!?！？「」『』()（）・…ー\-|]+")
_HOMOGRAPH_RE = re.compile(r"\(([^()]+)\)")


def _normalize(text: str) -> str:
    return _PUNCT_RE.sub("", text).lower()


def _kana_variants(kana_text: str, *, max_combinations: int = 16) -> list[str]:
    """Expand homograph groups like `(あす|あした|みょうにち)` into normalized candidate strings."""
    if "(" not in kana_text or "|" not in kana_text:
        return [_normalize(kana_text)]
    parts: list[list[str]] = []
    pos = 0
    for m in _HOMOGRAPH_RE.finditer(kana_text):
        if m.start() > pos:
            parts.append([kana_text[pos : m.start()]])
        opts = [o for o in m.group(1).split("|") if o][:3]
        parts.append(opts or [m.group(0)])
        pos = m.end()
    if pos < len(kana_text):
        parts.append([kana_text[pos:]])

    variants: list[str] = []
    for combo in itertools.islice(itertools.product(*parts), max_combinations):
        cand = _normalize("".join(combo))
        if cand and cand not in variants:
            variants.append(cand)
    return variants or [_normalize(kana_text)]


def _contiguous_echo_overlap(heard: str, spoken: str) -> float:
    """Measure contiguous matching coverage of `heard` inside `spoken`.

    Unlike raw bigram overlap, requires multi-character contiguous matches (>= 3 chars)
    so short unrelated human phrases like '無視ってなった' never falsely match scattered
    particles inside a long AI reply.
    """
    if not heard or not spoken:
        return 0.0
    if heard in spoken:
        return 1.0 if len(heard) >= 4 else 0.0

    matcher = SequenceMatcher(None, heard, spoken, autojunk=False)
    matched = sum(block.size for block in matcher.get_matching_blocks() if block.size >= 3)
    if matched < 4:
        return 0.0
    return matched / len(heard)


@dataclass
class _SpokenRecord:
    ts: float
    raw_norm: str
    kana_norm: str


@dataclass
class EchoCheckResult:
    is_echo: bool
    reason: str
    similarity: float = 0.0


class EchoGuard:
    """Tracks recent AI speech and filters acoustic echoes picked up by the microphone."""

    def __init__(
        self,
        *,
        memory_sec: float = 15.0,
        tail_guard_sec: float = 1.8,
        similarity_threshold: float = 0.68,
        visual_mouth_drop: bool = False,
    ) -> None:
        self.memory_sec = memory_sec
        self.tail_guard_sec = tail_guard_sec
        self.similarity_threshold = similarity_threshold
        self.visual_mouth_drop = visual_mouth_drop
        self._spoken: deque[_SpokenRecord] = deque(maxlen=30)
        self._ai_speaker_label: str | None = None

    def reset_session(self) -> None:
        """Clear session-ephemeral speaker label when STT reconnects."""
        self._ai_speaker_label = None

    def record_ai_speech(self, text: str, *, now: float | None = None) -> None:
        ts = time.monotonic() if now is None else now
        raw_norm = _normalize(text)
        if not raw_norm:
            return
        kana_norm = _normalize(to_hiragana_reading(text))
        self._spoken.append(_SpokenRecord(ts=ts, raw_norm=raw_norm, kana_norm=kana_norm))
        self._prune(ts)

    def _prune(self, now: float) -> None:
        cutoff = now - self.memory_sec
        while self._spoken and self._spoken[0].ts < cutoff:
            self._spoken.popleft()

    def text_echo_similarity(self, raw_text: str, kana_text: str = "", *, now: float | None = None) -> float:
        ts = time.monotonic() if now is None else now
        self._prune(ts)
        if not self._spoken:
            return 0.0

        h_raw = _normalize(raw_text)
        h_kana_raw = kana_text or to_hiragana_reading(raw_text)
        h_kana_list = _kana_variants(h_kana_raw)
        if not h_raw and not h_kana_list:
            return 0.0

        combined_raw = "".join(r.raw_norm for r in self._spoken)
        combined_kana = "".join(r.kana_norm for r in self._spoken)

        best = _contiguous_echo_overlap(h_raw, combined_raw)
        for hk in h_kana_list:
            best = max(best, _contiguous_echo_overlap(hk, combined_kana))
        for rec in self._spoken:
            best = max(best, _contiguous_echo_overlap(h_raw, rec.raw_norm))
            for hk in h_kana_list:
                best = max(best, _contiguous_echo_overlap(hk, rec.kana_norm))
        return round(best, 3)

    def fuzzy_echo_similarity(self, raw_text: str, kana_text: str = "", *, now: float | None = None) -> float:
        """Best fuzzy (STT-misheard tolerant) match of a short partial against recent AI speech.

        Slides a window of the partial's length (+-1) over recent spoken kana/raw text and returns the
        best SequenceMatcher ratio. Catches echoes where STT garbled a few characters
        (e.g. 'うん、今日' for 'うん、再起動') that the strict contiguous check misses.
        """
        ts = time.monotonic() if now is None else now
        self._prune(ts)
        if not self._spoken:
            return 0.0
        h_raw = _normalize(raw_text)
        cands = [(h_raw, "raw")] if h_raw else []
        for hk in _kana_variants(kana_text or to_hiragana_reading(raw_text)):
            if hk:
                cands.append((hk, "kana"))
        best = 0.0
        for h, kind in cands:
            n = len(h)
            if n < 3 or n > 40:
                continue
            for rec in self._spoken:
                src = rec.raw_norm if kind == "raw" else rec.kana_norm
                for w in (n - 1, n, n + 1):
                    if w < 2 or w > len(src):
                        continue
                    for i in range(0, len(src) - w + 1):
                        r = SequenceMatcher(None, h, src[i : i + w], autojunk=False).ratio()
                        if r > best:
                            best = r
        return round(best, 3)

    def check(
        self,
        *,
        raw_text: str,
        kana_text: str = "",
        speaker_label: str | None = None,
        ai_speaking: bool,
        last_tts_ended_at: float,
        faces: list[dict[str, Any]] | None = None,
        now: float | None = None,
    ) -> EchoCheckResult:
        ts = time.monotonic() if now is None else now
        in_tail = last_tts_ended_at > 0 and (ts - last_tts_ended_at) <= self.tail_guard_sec
        in_echo_window = ai_speaking or in_tail
        anyone_talking = bool(faces) and any(bool(f.get("mouth_moving")) for f in faces)
        if not in_echo_window:
            # Even after tail_guard_sec (e.g. delayed by STT endpoint hold), catch near-exact
            # echoes of recent AI speech within memory_sec when visible faces show no mouth motion.
            if faces and not anyone_talking and self._spoken:
                delayed_sim = self.text_echo_similarity(raw_text, kana_text, now=ts)
                if delayed_sim >= 0.85:
                    if speaker_label:
                        self._ai_speaker_label = speaker_label
                    return EchoCheckResult(
                        is_echo=True,
                        reason=f"delayed_text_match(sim={delayed_sim:.2f})",
                        similarity=delayed_sim,
                    )
            return EchoCheckResult(is_echo=False, reason="outside_window")

        # 1. Contiguous text / phonetic overlap against recent AI utterances
        # If a visible person is actively speaking (LR-ASD mouth_moving=True), require near-exact
        # echo (>= 0.96) so humans repeating or quoting the AI ("え、スライドを作る人？何の話？") pass.
        effective_sim_th = 0.96 if anyone_talking else self.similarity_threshold
        sim = self.text_echo_similarity(raw_text, kana_text, now=ts)
        if sim >= effective_sim_th:
            if speaker_label and not anyone_talking:
                self._ai_speaker_label = speaker_label
            return EchoCheckResult(
                is_echo=True,
                reason=f"text_match(sim={sim:.2f})",
                similarity=sim,
            )

        # 2. Secondary echo check while AI is actively speaking (or within 0.8s tail):
        # Always drop garbled audio from a confirmed AI speaker label when nobody visible is
        # speaking; only drop low-similarity/short fragments by mouth-motion when opted in.
        tight_tail = last_tts_ended_at > 0 and (ts - last_tts_ended_at) <= 0.8
        if (ai_speaking or tight_tail) and not anyone_talking:
            norm_len = len(_normalize(raw_text))
            is_known_ai_spk = (
                speaker_label is not None
                and self._ai_speaker_label is not None
                and speaker_label == self._ai_speaker_label
            )
            if is_known_ai_spk or (self.visual_mouth_drop and faces and (norm_len <= 10 or sim >= 0.30)):
                return EchoCheckResult(
                    is_echo=True,
                    reason="no_visible_mouth_motion_during_tts",
                    similarity=sim,
                )

        return EchoCheckResult(is_echo=False, reason="human_speech", similarity=sim)
