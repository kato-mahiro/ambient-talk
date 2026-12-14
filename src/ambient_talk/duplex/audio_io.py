"""Full-duplex PCM audio I/O bridge (macOS CoreAudio AEC preferred, sounddevice fallback)."""

from __future__ import annotations

import asyncio
import contextlib
import queue
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from ..stt.macos_aec import MacosAecDuplex, MacosAecUnavailableError

INPUT_SAMPLE_RATE = 16000
OUTPUT_SAMPLE_RATE = 24000


def compute_pcm16_rms(pcm_bytes: bytes) -> float:
    """Compute normalized RMS amplitude (0.0..1.0) of little-endian 16-bit mono PCM."""
    if len(pcm_bytes) < 2:
        return 0.0
    usable = len(pcm_bytes) - (len(pcm_bytes) % 2)
    samples = np.frombuffer(pcm_bytes[:usable], dtype="<i2").astype(np.float32) / 32768.0
    if samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(samples * samples)))


def pcm16_bytes_to_float32(pcm_bytes: bytes) -> np.ndarray:
    """Convert little-endian 16-bit mono PCM bytes to float32 [-1.0, 1.0]."""
    if len(pcm_bytes) < 2:
        return np.empty(0, dtype=np.float32)
    usable = len(pcm_bytes) - (len(pcm_bytes) % 2)
    return (np.frombuffer(pcm_bytes[:usable], dtype="<i2").astype(np.float32) / 32768.0).copy()


class DuplexAudioBridge:
    """Streams 16 kHz mic PCM out and plays 24 kHz model PCM in with low-latency barge-in clear."""

    def __init__(
        self,
        *,
        use_mic: bool = True,
        mic_device: int | None = None,
        macos_aec_enabled: bool = True,
        cache_dir: Path | None = None,
        chunk_ms: int = 60,
        on_mic_pcm: Callable[[bytes, float], None] | None = None,
        on_log: Callable[[str], None] | None = None,
    ) -> None:
        self.use_mic = use_mic
        self.mic_device = mic_device
        self.macos_aec_enabled = macos_aec_enabled
        self.cache_dir = cache_dir
        self.chunk_ms = max(20, int(chunk_ms))
        self._on_mic_pcm = on_mic_pcm
        self._on_log = on_log

        self._aec: MacosAecDuplex | None = None
        self._sd_in: Any | None = None
        self._sd_out: Any | None = None
        self._out_queue: queue.Queue[bytes | None] = queue.Queue(maxsize=256)
        self._stop_event = threading.Event()
        self._muted = False
        self._mic_thread: threading.Thread | None = None
        self._spk_thread: threading.Thread | None = None
        self._last_spk_write_ts: float = 0.0
        self._speaking_hold_sec: float = 0.25
        self.aec_backend: str = "none"
        self.started: bool = False

    def _log(self, msg: str) -> None:
        if self._on_log:
            self._on_log(msg)

    @property
    def is_speaking(self) -> bool:
        if not self._out_queue.empty():
            return True
        if (
            self._aec is not None
            and self._aec.is_running
            and self._aec.speaker_queued_frames() > 0
        ):
            return True
        return (time.monotonic() - self._last_spk_write_ts) < self._speaking_hold_sec

    def set_mic_muted(self, muted: bool) -> None:
        self._muted = bool(muted)
        if muted and self._aec is not None:
            self._aec.clear_mic()

    def enqueue_output_pcm24k(self, pcm_bytes: bytes) -> None:
        """Queue 24 kHz 16-bit mono PCM from Gemini Live API for immediate playback."""
        if not pcm_bytes or self._stop_event.is_set():
            return
        self._last_spk_write_ts = time.monotonic()
        try:
            self._out_queue.put_nowait(pcm_bytes)
        except queue.Full:
            with contextlib.suppress(queue.Empty):
                self._out_queue.get_nowait()
            with contextlib.suppress(queue.Full):
                self._out_queue.put_nowait(pcm_bytes)

    def clear_output(self) -> None:
        """Immediately flush pending playback audio (used on server interrupted / Ctrl+S)."""
        while True:
            try:
                self._out_queue.get_nowait()
            except queue.Empty:
                break
        self._last_spk_write_ts = 0.0
        if self._aec is not None:
            self._aec.clear_speaker()

    async def start(self) -> None:
        if self.started:
            return
        self._stop_event.clear()

        use_macos_vpio = (
            sys.platform == "darwin"
            and self.macos_aec_enabled
            and self.mic_device is None
        )
        if use_macos_vpio:
            try:
                aec = MacosAecDuplex(cache_dir=self.cache_dir)
                await asyncio.to_thread(aec.start)
                self._aec = aec
                self.aec_backend = "macos:vpio"
                self._log("[AUDIO] macOS CoreAudio VoiceProcessingIO (OS ネイティブ AEC) を起動しました")
            except MacosAecUnavailableError as exc:
                self._log(f"[WARN] macOS AEC 起動失敗のため sounddevice へフォールバックします: {exc}")
                self._aec = None
                self.aec_backend = "sounddevice"
        else:
            self.aec_backend = "sounddevice"

        if self._aec is not None:
            self._spk_thread = threading.Thread(
                target=self._vpio_speaker_loop, name="duplex-vpio-spk", daemon=True
            )
            self._spk_thread.start()
            if self.use_mic:
                self._mic_thread = threading.Thread(
                    target=self._vpio_mic_loop, name="duplex-vpio-mic", daemon=True
                )
                self._mic_thread.start()
        else:
            self._start_sounddevice()

        self.started = True

    def _start_sounddevice(self) -> None:
        import sounddevice as sd

        self._sd_out = sd.RawOutputStream(
            samplerate=OUTPUT_SAMPLE_RATE,
            channels=1,
            dtype="int16",
            blocksize=int(OUTPUT_SAMPLE_RATE * 0.04),
        )
        self._sd_out.start()
        self._spk_thread = threading.Thread(
            target=self._sd_speaker_loop, name="duplex-sd-spk", daemon=True
        )
        self._spk_thread.start()

        if self.use_mic:
            blocksize = int(INPUT_SAMPLE_RATE * self.chunk_ms / 1000)

            def _mic_cb(indata: bytes, frames: int, time_info: Any, status: Any) -> None:
                del frames, time_info, status
                if self._stop_event.is_set() or self._muted or self._on_mic_pcm is None:
                    return
                raw = bytes(indata)
                if raw:
                    self._on_mic_pcm(raw, compute_pcm16_rms(raw))

            self._sd_in = sd.RawInputStream(
                samplerate=INPUT_SAMPLE_RATE,
                channels=1,
                dtype="int16",
                blocksize=blocksize,
                device=self.mic_device,
                callback=_mic_cb,
            )
            self._sd_in.start()
            self._log(f"[AUDIO] sounddevice フルデュプレックス起動 (device={self.mic_device or 'default'})")

    def _vpio_mic_loop(self) -> None:
        # Accumulate fixed-size 16 kHz mono int16 PCM chunks (e.g. 60 ms = 1920 bytes)
        # instead of busy-looping on tiny non-blocking VPIO reads.
        target_bytes = max(640, int(INPUT_SAMPLE_RATE * self.chunk_ms / 1000) * 2)
        buf = bytearray()
        while not self._stop_event.is_set():
            aec = self._aec
            if aec is None or not aec.is_running:
                break
            if self._muted:
                buf.clear()
                time.sleep(0.04)
                continue
            pcm = aec.read_mic_16k_pcm(chunk_ms=self.chunk_ms)
            if pcm:
                buf.extend(pcm)
                while len(buf) >= target_bytes:
                    chunk = bytes(buf[:target_bytes])
                    del buf[:target_bytes]
                    if self._on_mic_pcm is not None:
                        self._on_mic_pcm(chunk, compute_pcm16_rms(chunk))
            time.sleep(0.015)

    def _vpio_speaker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                chunk = self._out_queue.get(timeout=0.05)
            except queue.Empty:
                continue
            if chunk is None:
                break
            aec = self._aec
            if aec is None or not aec.is_running:
                break
            samples = pcm16_bytes_to_float32(chunk)
            if samples.size > 0:
                self._last_spk_write_ts = time.monotonic()
                aec.write_speaker_float32(samples, OUTPUT_SAMPLE_RATE)

    def _sd_speaker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                chunk = self._out_queue.get(timeout=0.05)
            except queue.Empty:
                continue
            if chunk is None:
                break
            stream = self._sd_out
            if stream is None:
                break
            try:
                self._last_spk_write_ts = time.monotonic()
                stream.write(chunk)
            except Exception as exc:
                self._log(f"[WARN] スピーカー再生エラー: {exc}")

    async def stop(self) -> None:
        if not self.started and self._aec is None and self._sd_in is None and self._sd_out is None:
            return
        self._stop_event.set()
        self.clear_output()
        with contextlib.suppress(queue.Full):
            self._out_queue.put_nowait(None)
        if self._mic_thread is not None:
            await asyncio.to_thread(self._mic_thread.join, 1.5)
            self._mic_thread = None
        if self._spk_thread is not None:
            await asyncio.to_thread(self._spk_thread.join, 1.5)
            self._spk_thread = None
        if self._sd_in is not None:
            try:
                self._sd_in.stop()
                self._sd_in.close()
            except Exception as exc:  # noqa: BLE001
                self._log(f"[WARN] マイク終了エラー: {exc}")
            self._sd_in = None
        if self._sd_out is not None:
            try:
                self._sd_out.stop()
                self._sd_out.close()
            except Exception as exc:  # noqa: BLE001
                self._log(f"[WARN] スピーカー終了エラー: {exc}")
            self._sd_out = None
        if self._aec is not None:
            await asyncio.to_thread(self._aec.stop)
            self._aec = None
        self.started = False
