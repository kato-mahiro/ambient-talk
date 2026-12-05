"""Two-stage parallel-prefetch VOICEVOX TTS player with live ducking and instant barge-in stop.

Stage 1 (_synth_loop): Synthesizes queued phrases via VOICEVOX ahead of playback.
Stage 2 (_play_loop):  Streams synthesized PCM back-to-back with zero inter-sentence synthesis gap.
"""

from __future__ import annotations

import asyncio
import io
import re
import threading
import time
import wave
from collections.abc import Callable
from typing import Any

import numpy as np
import sounddevice as sd

_CLAUSE_BREAK_RE = re.compile(r"[。！？!?、\n]")


def split_sentences(text: str, *, min_chars: int = 12) -> list[str]:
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
        if len(s) - cut < 6:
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


class TtsPlayer:
    """Prefetches TTS synthesis in parallel with playback; supports ducking and instant stop."""

    def __init__(
        self,
        client: Any,
        *,
        on_play_start: Callable[[str], None] | None = None,
        on_synth_done: Callable[[str, float, float], None] | None = None,
        normalize: bool = True,
    ) -> None:
        self._normalize = normalize
        self.client = client
        self._on_play_start = on_play_start
        self._on_synth_done = on_synth_done
        self.available: bool = False
        self._text_queue: asyncio.Queue[tuple[int, str]] = asyncio.Queue()
        self._audio_queue: asyncio.Queue[tuple[int, str, np.ndarray, int]] = asyncio.Queue(maxsize=4)
        self._synth_task: asyncio.Task[None] | None = None
        self._play_task: asyncio.Task[None] | None = None
        self._generation = 0
        self._gain = 1.0
        self._stop_event = threading.Event()
        self._speaking = False
        self._last_ended_at = 0.0

    @property
    def is_speaking(self) -> bool:
        return self._speaking

    @property
    def last_ended_at(self) -> float:
        return self._last_ended_at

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

    async def enqueue(self, text: str) -> None:
        if not text.strip():
            return
        gen = self._generation
        for sentence in split_sentences(text):
            await self._text_queue.put((gen, sentence))

    def duck(self, gain: float = 0.2) -> None:
        # Called by the orchestrator only for verified owner speech when
        # settings.tts_ducking_enabled is on (off by default); unduck() restores 1.0.
        self._gain = max(0.0, min(1.0, gain))

    def unduck(self) -> None:
        self._gain = 1.0

    def stop(self) -> None:
        """Immediately halt playback and discard all queued/in-flight utterances (barge-in)."""
        self._generation += 1
        self._stop_event.set()
        for q in (self._text_queue, self._audio_queue):
            while not q.empty():
                try:
                    q.get_nowait()
                except asyncio.QueueEmpty:
                    break
        self._gain = 1.0

    def _play_pcm_blocking(self, samples: np.ndarray, samplerate: int) -> None:
        pos = 0
        total = len(samples)
        block = 1024
        self._speaking = True
        try:
            with sd.OutputStream(samplerate=samplerate, channels=1, dtype="float32", blocksize=block) as stream:
                while pos < total and not self._stop_event.is_set():
                    chunk = samples[pos : pos + block]
                    if len(chunk) < block:
                        padded = np.zeros(block, dtype=np.float32)
                        padded[: len(chunk)] = chunk
                        chunk = padded
                    stream.write((chunk * self._gain).reshape(-1, 1))
                    pos += block
        finally:
            self._speaking = False
            self._last_ended_at = time.monotonic()

    async def _synth_loop(self) -> None:
        while True:
            gen, sentence = await self._text_queue.get()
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
                await self._audio_queue.put((gen, sentence, samples, sr))
            except Exception:
                self.available = False

    async def _play_loop(self) -> None:
        while True:
            gen, sentence, samples, sr = await self._audio_queue.get()
            if gen != self._generation:
                continue
            if self._on_play_start is not None:
                self._on_play_start(sentence)
            self._stop_event.clear()
            if self._normalize:
                samples = normalize_pcm(samples)
            await asyncio.to_thread(self._play_pcm_blocking, samples, sr)
