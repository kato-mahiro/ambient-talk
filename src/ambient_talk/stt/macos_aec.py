"""macOS native VoiceProcessingIO (CoreAudio AEC) full-duplex audio bridge.

Only active on macOS (`sys.platform == "darwin"`). Linux PipeWire AEC and other platforms
never import or touch CoreAudio. Compiles `_macos_vpio.c` once into a content-hashed `.dylib`
cache using Apple's system `clang` and binds it via `ctypes`.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

VPIO_SAMPLE_RATE = 48000
TARGET_STT_SAMPLE_RATE = 16000
_C_SOURCE = Path(__file__).with_name("_macos_vpio.c")


class MacosAecUnavailableError(RuntimeError):
    """Raised when macOS VoiceProcessingIO cannot be built or started."""


def resample_float32_mono(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Resample mono float32 PCM cleanly using linear interpolation (or 3:1 box avg for 48k->16k)."""
    mono = samples[:, 0] if samples.ndim > 1 else samples
    mono = np.asarray(mono, dtype=np.float32)
    if mono.size == 0 or src_rate == dst_rate:
        return mono
    # Fast anti-aliased 3:1 decimation for 48 kHz -> 16 kHz mic capture
    if src_rate == 48000 and dst_rate == 16000 and mono.size >= 3:
        usable = (mono.size // 3) * 3
        return mono[:usable].reshape(-1, 3).mean(axis=1, dtype=np.float32)
    target_len = max(1, round(mono.size * dst_rate / float(src_rate)))
    x_old = np.linspace(0.0, 1.0, num=mono.size, endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
    return np.interp(x_new, x_old, mono).astype(np.float32)


def float32_to_pcm16_bytes(samples: np.ndarray) -> bytes:
    """Convert mono float32 [-1.0, 1.0] to little-endian signed 16-bit PCM bytes."""
    if samples.size == 0:
        return b""
    clipped = np.clip(samples, -1.0, 1.0)
    return (clipped * 32767.0).astype("<i2").tobytes()


def _resolve_cache_dir(cache_dir: Path | None) -> Path:
    candidates: list[Path] = []
    if cache_dir is not None:
        candidates.append(cache_dir)
    candidates.append(Path(tempfile.gettempdir()) / "ambient-talk-cache")
    for cand in candidates:
        try:
            cand.mkdir(parents=True, exist_ok=True)
            probe = cand / ".write_probe"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink(missing_ok=True)
            return cand
        except OSError:
            continue
    return Path(tempfile.gettempdir())


def ensure_vpio_dylib(*, cache_dir: Path | None = None) -> Path:
    """Compile `_macos_vpio.c` into a cached `.dylib` on macOS (or reuse existing)."""
    if sys.platform != "darwin":
        raise MacosAecUnavailableError("macOS 以外の環境では VoiceProcessingIO は使用できません。")
    if not _C_SOURCE.is_file():
        raise MacosAecUnavailableError(f"C ソースが見つかりません: {_C_SOURCE}")

    src_bytes = _C_SOURCE.read_bytes()
    digest = hashlib.sha256(src_bytes).hexdigest()[:12]
    out_dir = _resolve_cache_dir(cache_dir)
    dylib_path = out_dir / f"macos_vpio_{digest}.dylib"
    if dylib_path.is_file():
        return dylib_path

    clang = shutil.which("clang")
    if not clang:
        raise MacosAecUnavailableError(
            "clang が見つかりません (`xcode-select --install` で Command Line Tools を導入してください)。"
        )

    tmp_out = out_dir / f".macos_vpio_{digest}.{os.getpid()}.dylib"
    cmd = [
        clang,
        "-O2",
        "-shared",
        "-fPIC",
        "-framework",
        "AudioToolbox",
        "-framework",
        "CoreAudio",
        "-o",
        str(tmp_out),
        str(_C_SOURCE),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        tmp_out.unlink(missing_ok=True)
        err_tail = (res.stderr or res.stdout or "").strip()[-400:]
        raise MacosAecUnavailableError(f"VoiceProcessingIO ビルド失敗: {err_tail}")
    tmp_out.replace(dylib_path)
    return dylib_path


def _bind_vpio_lib(dylib_path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(dylib_path))
    lib.vpio_create_and_start.argtypes = [ctypes.c_double, ctypes.POINTER(ctypes.c_int)]
    lib.vpio_create_and_start.restype = ctypes.c_void_p
    lib.vpio_read_mic.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32,
    ]
    lib.vpio_read_mic.restype = ctypes.c_uint32
    lib.vpio_mic_available.argtypes = [ctypes.c_void_p]
    lib.vpio_mic_available.restype = ctypes.c_uint32
    lib.vpio_clear_mic.argtypes = [ctypes.c_void_p]
    lib.vpio_clear_mic.restype = None
    lib.vpio_write_speaker.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32,
    ]
    lib.vpio_write_speaker.restype = ctypes.c_uint32
    lib.vpio_speaker_queued.argtypes = [ctypes.c_void_p]
    lib.vpio_speaker_queued.restype = ctypes.c_uint32
    lib.vpio_clear_speaker.argtypes = [ctypes.c_void_p]
    lib.vpio_clear_speaker.restype = None
    lib.vpio_get_stats.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.vpio_get_stats.restype = None
    lib.vpio_stop_and_destroy.argtypes = [ctypes.c_void_p]
    lib.vpio_stop_and_destroy.restype = None
    return lib


class MacosAecDuplex:
    """Full-duplex macOS VoiceProcessingIO audio engine shared by STT (mic) and TTS (speaker)."""

    def __init__(
        self,
        *,
        sample_rate: int = VPIO_SAMPLE_RATE,
        cache_dir: Path | None = None,
    ) -> None:
        self.sample_rate = int(sample_rate)
        self._cache_dir = cache_dir
        self._lib: ctypes.CDLL | None = None
        self._ctx: int | None = None
        self._lock = threading.RLock()

    @property
    def is_running(self) -> bool:
        return self._ctx is not None

    def start(self) -> None:
        with self._lock:
            if self._ctx is not None:
                return
            dylib = ensure_vpio_dylib(cache_dir=self._cache_dir)
            lib = _bind_vpio_lib(dylib)
            err = ctypes.c_int(0)
            ctx = lib.vpio_create_and_start(float(self.sample_rate), ctypes.byref(err))
            if not ctx:
                raise MacosAecUnavailableError(
                    f"CoreAudio VoiceProcessingIO 起動失敗 (OSStatus={err.value})"
                )
            self._lib = lib
            self._ctx = int(ctx)

    def stop(self) -> None:
        with self._lock:
            ctx = self._ctx
            lib = self._lib
            self._ctx = None
            if ctx is not None and lib is not None:
                lib.vpio_stop_and_destroy(ctypes.c_void_p(ctx))

    def clear_mic(self) -> None:
        ctx = self._ctx
        lib = self._lib
        if ctx is not None and lib is not None:
            lib.vpio_clear_mic(ctypes.c_void_p(ctx))

    def clear_speaker(self) -> None:
        ctx = self._ctx
        lib = self._lib
        if ctx is not None and lib is not None:
            lib.vpio_clear_speaker(ctypes.c_void_p(ctx))

    def speaker_queued_frames(self) -> int:
        """Return the number of float32 frames currently queued for playback."""
        ctx = self._ctx
        lib = self._lib
        if ctx is None or lib is None:
            return 0
        return int(lib.vpio_speaker_queued(ctypes.c_void_p(ctx)))

    def write_speaker_float32(
        self,
        samples: np.ndarray,
        samplerate: int,
        *,
        gain: float = 1.0,
    ) -> int:
        """Append mono float32 PCM directly to the VoiceProcessingIO playback ring buffer."""
        ctx = self._ctx
        lib = self._lib
        if ctx is None or lib is None or samples.size == 0:
            return 0
        pcm = resample_float32_mono(samples, samplerate, self.sample_rate)
        if pcm.size == 0:
            return 0
        if gain != 1.0:
            pcm = np.clip(pcm * float(gain), -1.0, 1.0).astype(np.float32)
        chunk = np.ascontiguousarray(pcm, dtype=np.float32)
        c_ctx = ctypes.c_void_p(ctx)
        pos = 0
        total = chunk.size
        while pos < total and self.is_running:
            written = int(
                lib.vpio_write_speaker(
                    c_ctx,
                    chunk[pos:].ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                    total - pos,
                )
            )
            if written > 0:
                pos += written
                continue
            time.sleep(0.005)
        return pos

    def read_mic_float32(self, max_frames: int) -> np.ndarray:
        ctx = self._ctx
        lib = self._lib
        if ctx is None or lib is None or max_frames <= 0:
            return np.empty(0, dtype=np.float32)
        buf = np.empty(max_frames, dtype=np.float32)
        got = lib.vpio_read_mic(
            ctypes.c_void_p(ctx),
            buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            max_frames,
        )
        return buf[:got]

    def read_mic_16k_pcm(self, chunk_ms: int = 80) -> bytes:
        """Read up to `chunk_ms` of AEC-processed mic audio as 16 kHz mono int16 PCM."""
        want_frames = max(160, int(self.sample_rate * chunk_ms / 1000))
        raw = self.read_mic_float32(want_frames)
        if raw.size == 0:
            return b""
        down = resample_float32_mono(raw, self.sample_rate, TARGET_STT_SAMPLE_RATE)
        return float32_to_pcm16_bytes(down)

    def play_blocking(
        self,
        samples: np.ndarray,
        samplerate: int,
        *,
        gain_fn: Callable[[], float],
        stop_event: threading.Event,
        on_progress: Callable[[float], None] | None = None,
    ) -> None:
        """Play mono float32 PCM through VoiceProcessingIO output bus with low-latency barge-in."""
        ctx = self._ctx
        lib = self._lib
        if ctx is None or lib is None:
            raise MacosAecUnavailableError("VoiceProcessingIO が稼働していません。")

        pcm = resample_float32_mono(samples, samplerate, self.sample_rate)
        total = pcm.size
        if total == 0:
            return

        # Keep at most ~85ms buffered ahead so ducking, progress tracking, and barge-in stop stay crisp.
        max_ahead = max(2048, int(self.sample_rate * 0.085))
        block = 1024
        pos = 0
        c_ctx = ctypes.c_void_p(ctx)

        while pos < total and not stop_event.is_set():
            if not self.is_running:
                return
            queued = lib.vpio_speaker_queued(c_ctx)
            if queued >= max_ahead:
                time.sleep(0.01)
                continue
            end = min(total, pos + block)
            gain = float(gain_fn())
            chunk = np.ascontiguousarray(pcm[pos:end] * gain, dtype=np.float32)
            written = lib.vpio_write_speaker(
                c_ctx,
                chunk.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                chunk.size,
            )
            pos += int(written)
            if on_progress is not None:
                played_approx = max(0, pos - int(queued))
                on_progress(min(1.0, played_approx / float(total)))
            if written == 0:
                time.sleep(0.01)

        if stop_event.is_set():
            lib.vpio_clear_speaker(c_ctx)
            return

        # Wait until the remaining ~85ms drains out of the speaker (or barge-in interrupts).
        while not stop_event.is_set() and self.is_running:
            queued = lib.vpio_speaker_queued(c_ctx)
            if queued == 0:
                if on_progress is not None:
                    on_progress(1.0)
                break
            if on_progress is not None:
                played_approx = max(0, total - int(queued))
                on_progress(min(1.0, played_approx / float(total)))
            time.sleep(0.01)

        if stop_event.is_set():
            lib.vpio_clear_speaker(c_ctx)


def detect_platform_aec_summary(
    *,
    platform: str | None = None,
    macos_aec_enabled: bool = True,
    mic_device: int | None = None,
) -> tuple[str, str]:
    """Return `(mode_key, human_description)` describing expected AEC for the current OS."""
    plat = platform or sys.platform
    if plat == "linux":
        if os.environ.get("PULSE_SOURCE") == "ambient_aec_source" or os.path.exists(
            os.path.expanduser("~/.config/pipewire/pipewire.conf.d/60-ambient-echo-cancel.conf")
        ):
            return "linux:pipewire", "Linux PipeWire WebRTC AEC (ambient_aec_source)"
        return "none", "なし（Linux PipeWire echo-cancel 未設定・アプリ側 EchoGuard のみ）"
    if plat == "darwin":
        if not macos_aec_enabled:
            return "disabled", "無効（MACOS_AEC_ENABLED=false・アプリ側 EchoGuard のみ）"
        if mic_device is not None:
            return "disabled", f"無効（--device {mic_device} 明示指定・アプリ側 EchoGuard のみ）"
        return "macos:vpio", "macOS CoreAudio VoiceProcessingIO (OS ネイティブ AEC)"
    return "none", "なし（アプリ側 EchoGuard のみ）"
