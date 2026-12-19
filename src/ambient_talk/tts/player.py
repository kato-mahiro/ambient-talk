"""Two-stage parallel-prefetch VOICEVOX TTS player with live ducking and instant barge-in stop.

Stage 1 (_synth_loop): Synthesizes queued phrases via VOICEVOX ahead of playback.
Stage 2 (_play_loop):  Streams synthesized PCM back-to-back with zero inter-sentence synthesis gap.
"""

from __future__ import annotations

import asyncio
import io
import random
import re
import threading
import time
import wave
from collections.abc import Callable
from typing import Any

import numpy as np
import sounddevice as sd

_CLAUSE_BREAK_RE = re.compile(r"[。！？!?、\n]")


def split_sentences(text: str, *, min_chars: int = 28) -> list[str]:
    """Split text at punctuation while keeping clauses >= min_chars so TTS never stutters."""
    s = text.strip()
    if not s:
        return []
    out: list[str] = []
    start = 0
    while start < len(s):
        m = _CLAUSE_BREAK_RE.search(s, pos=start + max(0, min_chars - 1))
        if m is None:
            tail = s[start:].strip()
            if tail:
                out.append(tail)
            break
        cut = m.end()
        if len(s) - cut < 12:
            tail = s[start:].strip()
            if tail:
                out.append(tail)
            break
        chunk = s[start:cut].strip()
        if chunk:
            out.append(chunk)
        start = cut
    return out


def _decode_wav_mono_float32(wav_bytes: bytes) -> tuple[np.ndarray, int]:
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sw == 4:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sw}")
    if ch > 1:
        data = data.reshape(-1, ch).mean(axis=1)
    return data, sr


def normalize_pcm(
    samples: np.ndarray,
    *,
    target_dbfs: float = -20.0,
    min_gain: float = 0.5,
    max_gain: float = 2.0,
    silence_dbfs: float = -50.0,
    min_samples: int = 2400,
    peak_limit: float = 0.98,
) -> np.ndarray:
    """Gently scale PCM toward target RMS; gain clamped, peak-limited, skipped for tiny/silent audio."""
    if samples.size < min_samples:
        return samples
    x = samples.astype(np.float32, copy=False)
    rms = float(np.sqrt(np.mean(np.square(x, dtype=np.float32))))
    if rms <= 0.0 or 20.0 * np.log10(rms) < silence_dbfs:
        return samples
    gain = float(np.clip(10.0 ** (target_dbfs / 20.0) / rms, min_gain, max_gain))
    peak = float(np.max(np.abs(x)))
    if peak > 0.0:
        gain = min(gain, peak_limit / peak)
    if abs(gain - 1.0) < 1e-3:
        return samples
    return (x * gain).astype(np.float32)


class SpeechSegment:
    """One TTS clause and how much of it actually reached the speaker."""

    __slots__ = ("text", "gen", "status", "played_frac")

    def __init__(self, text: str, gen: int) -> None:
        self.text = text
        self.gen = gen
        self.status = "pending"  # pending -> playing -> done
        self.played_frac = 0.0


class SpeechInterruption:
    """Snapshot of an utterance cut off mid-way: what was voiced vs. left unsaid."""

    def __init__(
        self,
        spoken: str,
        partial: str,
        partial_frac: float,
        unspoken: str,
        *,
        reason: str = "",
        source: str = "",
    ) -> None:
        self.spoken = spoken
        self.partial = partial
        self.partial_frac = partial_frac
        self.unspoken = unspoken
        self.reason = reason
        self.source = source
        self.created_at = time.monotonic()

    @property
    def spoken_text(self) -> str:
        """Text actually heard, including the voiced head of the partially played clause."""
        head = ""
        if self.partial:
            n = int(len(self.partial) * max(0.0, min(1.0, self.partial_frac)))
            head = self.partial[:n]
        return f"{self.spoken}{head}"

    @property
    def remaining_text(self) -> str:
        tail = ""
        if self.partial:
            n = int(len(self.partial) * max(0.0, min(1.0, self.partial_frac)))
            tail = self.partial[n:]
        return f"{tail}{self.unspoken}"

    def to_prompt_note(self, *, max_chars: int = 120) -> str:
        def _clip(s: str) -> str:
            s = s.strip()
            return s if len(s) <= max_chars else s[: max_chars - 1] + "…"

        age = max(0, int(time.monotonic() - self.created_at))
        spoken = _clip(self.spoken_text) or "（まだ何も話していない）"
        remaining = _clip(self.remaining_text)
        return (
            f"【前回のあなたの発話は割り込みで中断されました（{age}秒前）】\n"
            f"  実際に声に出した部分: {spoken}\n"
            f"  言えなかった残り: {remaining}\n"
            "  ※この発話が聞き流し（<silent/>）になった場合、残りは自動で再開することがあります。"
            "応答する場合は、残りをそのまま繰り返さず、今の話に必要な要点だけ自然に言い直してください。\n"
        )


class SpeechProgressTracker:
    """Records per-clause playback state (pending / playing / done) for the current utterance."""

    def __init__(self, *, idle_reset_sec: float = 5.0) -> None:
        self._segments: list[SpeechSegment] = []
        self._idle_reset_sec = idle_reset_sec
        self._last_event = 0.0

    @property
    def segments(self) -> list[SpeechSegment]:
        return list(self._segments)

    def add(self, text: str, gen: int) -> SpeechSegment:
        now = time.monotonic()
        # A new reply after a quiet gap starts a fresh utterance record.
        if self._segments and (now - self._last_event) > self._idle_reset_sec and all(
            s.status == "done" for s in self._segments
        ):
            self._segments.clear()
        seg = SpeechSegment(text, gen)
        self._segments.append(seg)
        self._last_event = now
        return seg

    def mark_playing(self, seg: SpeechSegment) -> None:
        seg.status = "playing"
        seg.played_frac = 0.0
        self._last_event = time.monotonic()

    def mark_done(self, seg: SpeechSegment) -> None:
        seg.status = "done"
        seg.played_frac = 1.0
        self._last_event = time.monotonic()

    def interrupt(self, gen: int) -> SpeechInterruption | None:
        """Snapshot and clear the current utterance; None when nothing was left unsaid."""
        segs = [s for s in self._segments if s.gen == gen]
        self._segments.clear()
        if not segs or all(s.status == "done" for s in segs):
            return None
        spoken = "".join(s.text for s in segs if s.status == "done")
        playing = next((s for s in segs if s.status == "playing"), None)
        unspoken = "".join(s.text for s in segs if s.status == "pending")
        if playing is None and not unspoken:
            return None
        return SpeechInterruption(
            spoken=spoken,
            partial=playing.text if playing else "",
            partial_frac=playing.played_frac if playing else 0.0,
            unspoken=unspoken,
        )


class TtsPlayer:
    """Prefetches TTS synthesis in parallel with playback; supports ducking and instant stop."""

    def __init__(
        self,
        client: Any,
        *,
        on_play_start: Callable[[str], None] | None = None,
        on_synth_done: Callable[[str, float, float], None] | None = None,
        normalize: bool = True,
        track_progress: bool = True,
        audio_output: Any | None = None,
    ) -> None:
        self._normalize = normalize
        self._track_progress = track_progress
        self._audio_output: Any | None = audio_output
        self.progress = SpeechProgressTracker()
        self._play_frac = 0.0
        self.client = client
        self._on_play_start = on_play_start
        self._on_synth_done = on_synth_done
        self.available: bool = False
        self._text_queue: asyncio.Queue[tuple[int, str, SpeechSegment | None]] = asyncio.Queue()
        self._audio_queue: asyncio.Queue[
            tuple[int, str, np.ndarray, int, SpeechSegment | None]
        ] = asyncio.Queue(maxsize=4)
        self._synth_task: asyncio.Task[None] | None = None
        self._play_task: asyncio.Task[None] | None = None
        self._generation = 0
        self._gain = 1.0
        self._stop_event = threading.Event()
        self._speaking = False
        self._last_ended_at = 0.0
        self._speaking_since = 0.0  # start of the current continuous speech run (barge-in grace)
        self._cached_clips: dict[str, list[tuple[str, np.ndarray, int]]] = {}

    @property
    def is_speaking(self) -> bool:
        return self._speaking

    @property
    def has_pending(self) -> bool:
        """True while playing or while sentences are still queued for synthesis/playback."""
        return self._speaking or not self._text_queue.empty() or not self._audio_queue.empty()

    @property
    def last_ended_at(self) -> float:
        return self._last_ended_at

    @property
    def speaking_since(self) -> float:
        """Monotonic start of the current speech run (sentence gaps < 1s count as one run)."""
        return self._speaking_since

    async def start(self) -> bool:
        try:
            await self.client.version()
            self.available = True
        except Exception:
            self.available = False
        self._synth_task = asyncio.create_task(self._synth_loop())
        self._play_task = asyncio.create_task(self._play_loop())
        return self.available

    async def close(self) -> None:
        self.stop()
        for task in (self._synth_task, self._play_task):
            if task is not None:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
        self._synth_task = None
        self._play_task = None
        await self.client.close()

    async def warm_cache(self, phrases_by_category: dict[str, list[str]]) -> int:
        """Pre-synthesize short filler phrases in parallel into memory for 0ms playback."""
        if not self.available:
            return 0

        async def _synth_one(phrase: str) -> tuple[str, np.ndarray, int] | None:
            try:
                if hasattr(self.client, "synthesize_pcm"):
                    samples, sr = await self.client.synthesize_pcm(phrase)
                else:
                    wav_bytes = await self.client.synthesize(phrase)
                    samples, sr = _decode_wav_mono_float32(wav_bytes)
                if samples.size == 0:
                    return None
                if self._normalize:
                    samples = normalize_pcm(samples)
                return (phrase, samples, sr)
            except Exception:
                return None

        loaded = 0
        for cat, phrases in phrases_by_category.items():
            results = await asyncio.gather(*(_synth_one(p) for p in phrases))
            clips = [r for r in results if r is not None]
            if clips:
                self._cached_clips[cat] = clips
                loaded += len(clips)
        return loaded

    async def enqueue_cached(self, category: str) -> str | None:
        """Queue a pre-synthesized filler clip directly for playback (0ms synthesis)."""
        clips = self._cached_clips.get(category)
        if not clips:
            return None
        last = getattr(self, "_last_cached_phrase", None)
        candidates = [c for c in clips if c[0] != last] if len(clips) > 1 else clips
        phrase, samples, sr = random.choice(candidates)
        self._last_cached_phrase = phrase
        await self._audio_queue.put((self._generation, phrase, samples, sr, None))
        return phrase

    async def enqueue(self, text: str) -> None:
        if not text.strip():
            return
        gen = self._generation
        for sentence in split_sentences(text):
            seg = self.progress.add(sentence, gen) if self._track_progress else None
            await self._text_queue.put((gen, sentence, seg))

    def duck(self, gain: float = 0.2) -> None:
        # Called by the orchestrator only for verified owner speech when
        # settings.tts_ducking_enabled is on (off by default); unduck() restores 1.0.
        self._gain = max(0.0, min(1.0, gain))

    def unduck(self) -> None:
        self._gain = 1.0

    def set_audio_output(self, audio_output: Any | None) -> None:
        """Attach or detach an external full-duplex audio output (e.g. macOS VoiceProcessingIO)."""
        self._audio_output = audio_output

    def stop(self) -> SpeechInterruption | None:
        """Immediately halt playback and discard all queued/in-flight utterances (barge-in).

        Returns what was actually voiced vs. left unsaid when the stop cut an utterance short
        (None if nothing was pending or progress tracking is disabled).
        """
        snap: SpeechInterruption | None = None
        if self._track_progress:
            try:
                for s in self.progress.segments:
                    if s.status == "playing":
                        s.played_frac = self._play_frac
                snap = self.progress.interrupt(self._generation)
            except Exception:
                snap = None
        self._generation += 1
        self._stop_event.set()
        out = self._audio_output
        if out is not None and hasattr(out, "clear_speaker"):
            try:
                out.clear_speaker()
            except Exception:
                pass
        for q in (self._text_queue, self._audio_queue):
            while not q.empty():
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    break
        self._gain = 1.0
        return snap

    def _play_pcm_blocking(self, samples: np.ndarray, samplerate: int) -> None:
        pos = 0
        total = len(samples)
        self._play_frac = 0.0
        block = 1024
        now = time.monotonic()
        if now - self._last_ended_at > 1.0 or self._speaking_since <= 0.0:
            self._speaking_since = now
        self._speaking = True
        try:
            out = self._audio_output
            if out is not None and getattr(out, "is_running", False):
                def _on_prog(frac: float) -> None:
                    self._play_frac = frac

                out.play_blocking(
                    samples,
                    samplerate,
                    gain_fn=lambda: self._gain,
                    stop_event=self._stop_event,
                    on_progress=_on_prog,
                )
                return
            with sd.OutputStream(samplerate=samplerate, channels=1, dtype="float32", blocksize=block) as stream:
                while pos < total and not self._stop_event.is_set():
                    chunk = samples[pos : pos + block]
                    if len(chunk) < block:
                        padded = np.zeros(block, dtype=np.float32)
                        padded[: len(chunk)] = chunk
                        chunk = padded
                    stream.write((chunk * self._gain).reshape(-1, 1))
                    pos += block
                    self._play_frac = min(1.0, pos / total) if total else 1.0
        finally:
            self._speaking = False
            self._last_ended_at = time.monotonic()

    async def _synth_loop(self) -> None:
        while True:
            gen, sentence, seg = await self._text_queue.get()
            if gen != self._generation:
                continue
            if not self.available:
                try:
                    await self.client.version()
                    self.available = True
                except Exception:
                    continue
            try:
                t0 = time.perf_counter()
                if hasattr(self.client, "synthesize_pcm"):
                    samples, sr = await self.client.synthesize_pcm(sentence)
                else:
                    wav_bytes = await self.client.synthesize(sentence)
                    if gen != self._generation:
                        continue
                    samples, sr = _decode_wav_mono_float32(wav_bytes)
                synth_ms = (time.perf_counter() - t0) * 1000.0
                if gen != self._generation or samples.size == 0:
                    continue
                if self._on_synth_done is not None:
                    dur_sec = samples.size / float(sr) if sr else 0.0
                    self._on_synth_done(sentence, synth_ms, dur_sec)
                await self._audio_queue.put((gen, sentence, samples, sr, seg))
            except Exception:
                self.available = False

    async def _play_loop(self) -> None:
        while True:
            gen, sentence, samples, sr, seg = await self._audio_queue.get()
            if gen != self._generation:
                continue
            self._play_frac = 0.0
            if seg is not None:
                self.progress.mark_playing(seg)
            if self._on_play_start is not None:
                self._on_play_start(sentence)
            self._stop_event.clear()
            if self._normalize:
                samples = normalize_pcm(samples)
            await asyncio.to_thread(self._play_pcm_blocking, samples, sr)
            if seg is not None and gen == self._generation and not self._stop_event.is_set():
                self.progress.mark_done(seg)
