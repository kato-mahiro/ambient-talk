"""WebRTC full-duplex audio bridge implementing the orchestrator's duplex protocol.

- Upstream (phone mic -> PC STT): receives remote WebRTC AudioFrames, resamples to
  16 kHz mono int16 PCM via PyAV, and buffers them for ``read_mic_16k_pcm()``.
- Downstream (PC TTS + sound cues -> phone speaker): serves a continuous 48 kHz mono
  20 ms WebRTC ``MediaStreamTrack`` fed by ``play_blocking()`` (matching ``TtsPlayer``'s
  ``audio_output`` contract) plus non-blocking sound cue mixing.
"""

from __future__ import annotations

import asyncio
import threading
import time
from collections import deque
from collections.abc import Callable
from fractions import Fraction
from typing import Any

import av
import numpy as np
from aiortc import MediaStreamTrack

MIC_SAMPLE_RATE = 16000
OUT_SAMPLE_RATE = 48000
OUT_FRAME_SAMPLES = 960  # 20 ms at 48 kHz (standard WebRTC Opus frame)
OUT_FRAME_DURATION = OUT_FRAME_SAMPLES / OUT_SAMPLE_RATE
# Keep at most ~100 ms buffered ahead of the WebRTC track so barge-in stops immediately.
MAX_OUT_LEAD_SAMPLES = OUT_FRAME_SAMPLES * 5


def resample_float32_mono(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Resample 1-D float32 audio from ``src_rate`` to ``dst_rate``."""
    mono = np.asarray(samples, dtype=np.float32)
    if mono.ndim > 1:
        mono = mono.mean(axis=1)
    if mono.size == 0 or src_rate == dst_rate or src_rate <= 0:
        return mono
    target_len = max(1, int(round(mono.size * dst_rate / src_rate)))
    x_old = np.linspace(0.0, 1.0, num=mono.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
    return np.interp(x_new, x_old, mono).astype(np.float32)


class PhoneOutputAudioTrack(MediaStreamTrack):
    """Continuous 48 kHz mono WebRTC AudioTrack driven by ``PhoneDuplex``."""

    kind = "audio"

    def __init__(self, duplex: PhoneDuplex) -> None:
        super().__init__()
        self._duplex = duplex
        self._pts = 0
        self._start_ts: float | None = None

    async def recv(self) -> av.AudioFrame:
        if self.readyState != "live":
            raise av.FFmpegError(0, "Track ended")

        now = time.monotonic()
        if self._start_ts is None:
            self._start_ts = now
        else:
            target = self._start_ts + (self._pts / OUT_SAMPLE_RATE)
            delay = target - now
            if delay > 0:
                await asyncio.sleep(delay)
            elif delay < -0.25:
                # Resync clock after long pauses / GC spikes so we don't burst frames.
                self._start_ts = now - (self._pts / OUT_SAMPLE_RATE)

        pcm_f32 = self._duplex.pull_speaker_frame(OUT_FRAME_SAMPLES)
        pcm_i16 = np.clip(pcm_f32 * 32767.0, -32768.0, 32767.0).astype(np.int16)
        frame = av.AudioFrame.from_ndarray(pcm_i16.reshape(1, -1), format="s16", layout="mono")
        frame.sample_rate = OUT_SAMPLE_RATE
        frame.pts = self._pts
        frame.time_base = Fraction(1, OUT_SAMPLE_RATE)
        self._pts += OUT_FRAME_SAMPLES
        return frame


class PhoneDuplex:
    """Thread-safe full-duplex audio buffer bridging ``AmbientOrchestrator`` and WebRTC."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._running = True
        self._connected = False
        self._muted = False

        # Upstream mic PCM ring (16 kHz mono int16 bytes, cap ~2 seconds)
        self._mic_buf = bytearray()
        self._mic_max_bytes = MIC_SAMPLE_RATE * 2 * 2

        # Downstream TTS + cue buffers (48 kHz mono float32 chunks)
        self._tts_chunks: deque[np.ndarray] = deque()
        self._tts_queued_samples = 0
        self._tts_consumed_total = 0
        self._tts_gen = 0
        self._cue_chunks: deque[np.ndarray] = deque()
        self._space_event = threading.Event()
        self._space_event.set()

        # Asyncio notification for phone connection state
        self._loop: asyncio.AbstractEventLoop | None = None
        self._connected_async: asyncio.Event | None = None
        self._disconnected_async: asyncio.Event | None = None

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        """Bind the orchestrator's asyncio event loop for async connection waiters."""
        self._loop = loop
        self._connected_async = asyncio.Event()
        self._disconnected_async = asyncio.Event()
        if self._connected:
            self._connected_async.set()
        else:
            self._disconnected_async.set()

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def connected(self) -> bool:
        return self._connected

    @property
    def muted(self) -> bool:
        return self._muted

    def set_muted(self, muted: bool) -> None:
        with self._lock:
            self._muted = bool(muted)

    def set_connected(self, connected: bool) -> None:
        with self._lock:
            self._connected = bool(connected)
            if not connected:
                self._mic_buf.clear()
                self._tts_chunks.clear()
                self._tts_queued_samples = 0
                self._cue_chunks.clear()
                self._tts_gen += 1
                self._space_event.set()
        loop = self._loop
        if loop is not None and not loop.is_closed():
            def _update() -> None:
                if self._connected_async is not None:
                    if connected:
                        self._connected_async.set()
                    else:
                        self._connected_async.clear()
                if self._disconnected_async is not None:
                    if connected:
                        self._disconnected_async.clear()
                    else:
                        self._disconnected_async.set()
            loop.call_soon_threadsafe(_update)

    async def wait_connected(self) -> bool:
        """Wait until a phone audio session is connected (returns False if stopped)."""
        if not self._running:
            return False
        if self._connected:
            return True
        if self._connected_async is None:
            self.bind_loop(asyncio.get_running_loop())
        assert self._connected_async is not None
        while self._running and not self._connected:
            try:
                await asyncio.wait_for(self._connected_async.wait(), timeout=0.5)
            except asyncio.TimeoutError:
                continue
        return self._running and self._connected

    def stop(self) -> None:
        self._running = False
        self.set_connected(False)
        self._space_event.set()

    # ---- Upstream (phone mic -> PC STT) ----------------------------------------------------

    def push_mic_16k_pcm(self, pcm_bytes: bytes) -> None:
        """Append 16 kHz mono int16 PCM received from the phone mic."""
        if not pcm_bytes or not self._running:
            return
        with self._lock:
            if self._muted:
                data = bytes(len(pcm_bytes))
            else:
                data = pcm_bytes
            self._mic_buf.extend(data)
            overflow = len(self._mic_buf) - self._mic_max_bytes
            if overflow > 0:
                # Keep alignment to 2-byte int16 sample boundary.
                overflow += overflow % 2
                del self._mic_buf[:overflow]

    def clear_mic(self) -> None:
        with self._lock:
            self._mic_buf.clear()

    def read_mic_16k_pcm(self, ms: int = 80) -> bytes:
        """Read up to ``ms`` milliseconds of 16 kHz mono int16 PCM (non-blocking)."""
        if not self._running or not self._connected:
            return b""
        want = max(320, int(MIC_SAMPLE_RATE * max(10, ms) / 1000) * 2)
        with self._lock:
            if len(self._mic_buf) < 320:
                return b""
            take = min(len(self._mic_buf), want)
            take -= take % 2
            if take <= 0:
                return b""
            out = bytes(self._mic_buf[:take])
            del self._mic_buf[:take]
            return out

    # ---- Downstream (PC TTS + cues -> phone speaker) ---------------------------------------

    def clear_speaker(self) -> None:
        """Immediately drop all queued/in-flight TTS audio (barge-in)."""
        with self._lock:
            self._tts_chunks.clear()
            self._tts_queued_samples = 0
            self._tts_gen += 1
            self._space_event.set()

    def enqueue_cue(self, samples: list[float] | np.ndarray, samplerate: int) -> None:
        """Mix a short UI sound cue into the outgoing WebRTC audio track (non-blocking)."""
        if not self._running or not self._connected:
            return
        arr = resample_float32_mono(np.asarray(samples, dtype=np.float32), samplerate, OUT_SAMPLE_RATE)
        if arr.size == 0:
            return
        with self._lock:
            self._cue_chunks.append(arr)
            # Keep cue queue bounded (~2 seconds max).
            while len(self._cue_chunks) > 8:
                self._cue_chunks.popleft()

    def play_blocking(
        self,
        samples: np.ndarray,
        samplerate: int,
        *,
        gain_fn: Callable[[], float] | None = None,
        stop_event: threading.Event | None = None,
        on_progress: Callable[[float], None] | None = None,
    ) -> None:
        """Play mono float32 audio through the WebRTC output track (blocks until played/stopped)."""
        if not self._running or not self._connected:
            return
        pcm48 = resample_float32_mono(samples, samplerate, OUT_SAMPLE_RATE)
        total = int(pcm48.size)
        if total == 0:
            return

        with self._lock:
            my_gen = self._tts_gen
            base_consumed = self._tts_consumed_total + self._tts_queued_samples

        pos = 0
        while pos < total and self._running and self._connected:
            if stop_event is not None and stop_event.is_set():
                self.clear_speaker()
                return
            wait_needed = False
            with self._lock:
                if self._tts_gen != my_gen:
                    return
                if self._tts_queued_samples < MAX_OUT_LEAD_SAMPLES:
                    end = min(total, pos + OUT_FRAME_SAMPLES)
                    gain = float(gain_fn()) if gain_fn is not None else 1.0
                    chunk = (pcm48[pos:end] * gain).astype(np.float32, copy=False)
                    self._tts_chunks.append(chunk)
                    self._tts_queued_samples += int(chunk.size)
                    pos = end
                    played = max(0, min(total, self._tts_consumed_total - base_consumed))
                    if self._tts_queued_samples >= MAX_OUT_LEAD_SAMPLES:
                        self._space_event.clear()
                    frac = played / total
                else:
                    played = max(0, min(total, self._tts_consumed_total - base_consumed))
                    frac = played / total
                    self._space_event.clear()
                    wait_needed = True
            if on_progress is not None:
                on_progress(frac)
            if wait_needed:
                self._space_event.wait(timeout=0.05)

        # Wait until the remaining queued tail of this utterance has been pulled by the track.
        while self._running and self._connected:
            if stop_event is not None and stop_event.is_set():
                self.clear_speaker()
                return
            with self._lock:
                if self._tts_gen != my_gen:
                    return
                played = max(0, min(total, self._tts_consumed_total - base_consumed))
                done = played >= total or self._tts_queued_samples == 0
                if not done:
                    self._space_event.clear()
            if on_progress is not None:
                on_progress(min(1.0, played / total))
            if done:
                return
            self._space_event.wait(timeout=0.05)

    def _pop_samples_locked(self, queue: deque[np.ndarray], count: int) -> tuple[np.ndarray, int]:
        out = np.zeros(count, dtype=np.float32)
        filled = 0
        while filled < count and queue:
            head = queue[0]
            take = min(count - filled, int(head.size))
            out[filled : filled + take] = head[:take]
            filled += take
            if take >= head.size:
                queue.popleft()
            else:
                queue[0] = head[take:]
        return out, filled

    def pull_speaker_frame(self, count: int = OUT_FRAME_SAMPLES) -> np.ndarray:
        """Pull ``count`` float32 samples at 48 kHz for the WebRTC output track."""
        with self._lock:
            tts_out, tts_filled = self._pop_samples_locked(self._tts_chunks, count)
            if tts_filled > 0:
                self._tts_queued_samples = max(0, self._tts_queued_samples - tts_filled)
                self._tts_consumed_total += tts_filled
                if self._tts_queued_samples < MAX_OUT_LEAD_SAMPLES:
                    self._space_event.set()
            cue_out, cue_filled = self._pop_samples_locked(self._cue_chunks, count)
        if cue_filled > 0:
            return np.clip(tts_out + cue_out, -1.0, 1.0)
        return tts_out

    def create_output_track(self) -> PhoneOutputAudioTrack:
        return PhoneOutputAudioTrack(self)


async def consume_remote_audio_track(
    track: Any,
    duplex: PhoneDuplex,
    *,
    on_log: Callable[[str], None] | None = None,
) -> None:
    """Read incoming WebRTC audio frames, resample to 16 kHz mono int16, and feed ``duplex``."""
    resampler = av.AudioResampler(format="s16", layout="mono", rate=MIC_SAMPLE_RATE)
    try:
        while True:
            frame = await track.recv()
            for out_frame in resampler.resample(frame):
                arr = out_frame.to_ndarray()
                duplex.push_mic_16k_pcm(arr.tobytes())
    except asyncio.CancelledError:
        return
    except Exception as exc:
        if on_log is not None:
            on_log(f"[PHONE AUDIO] リモート音声トラック終了: {type(exc).__name__}")
