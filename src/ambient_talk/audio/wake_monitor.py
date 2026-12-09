"""Local wake-word monitor that runs only while the orchestrator is in SLEEP.

Silero VAD (sherpa-onnx) listens continuously at very low CPU cost; SenseVoice
int8 transcribes only the detected speech segments. When the transcript matches
one of the configured aliases, ``on_wake`` fires so the orchestrator can return
to ACTIVE. No cloud API is used.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
import unicodedata
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import sounddevice as sd

from ..clients.soniox import resolve_input_device
from ..perception.models import ensure_sense_voice_model

logger = logging.getLogger(__name__)

TARGET_SAMPLE_RATE = 16000
_DEFAULT_ALIASES = "どりー,どろしー,ドリー,ドロシー,うっぴー,ウッピー,もしもし,ねえ"


def _normalize_text(text: str) -> str:
    """Lowercase, fold katakana to hiragana, and drop punctuation/spaces."""
    text = unicodedata.normalize("NFKC", text).lower()
    chars: list[str] = []
    for ch in text:
        code = ord(ch)
        # Katakana (ァ..ヶ) -> Hiragana (ぁ..ゖ)
        if 0x30A1 <= code <= 0x30F6:
            ch = chr(code - 0x60)
        if ch.isalnum() or "\u3041" <= ch <= "\u3096" or "\u4e00" <= ch <= "\u9fff":
            chars.append(ch)
    return "".join(chars)


def _alias_variants(alias: str) -> set[str]:
    """Common ASR spellings: long-vowel mark and small tsu are optional."""
    base = _normalize_text(alias)
    variants = {base}
    for _ in range(2):
        for v in list(variants):
            if "ー" in v:
                variants.add(v.replace("ー", ""))
            if "っ" in v:
                variants.add(v.replace("っ", ""))
    return {v for v in variants if v}


class WakeMonitor:
    """VAD + offline ASR wake-word detector for the SLEEP state."""

    def __init__(
        self,
        *,
        on_wake: Callable[[], None],
        on_log: Callable[[str], None] | None = None,
        model_dir: str | Path,
        vad_model_path: str | Path | None = None,
        aliases: str = _DEFAULT_ALIASES,
        cooldown_seconds: float = 3.0,
        device: int | None = None,
        min_segment_sec: float = 0.2,
        max_segment_sec: float = 10.0,
        vad_only: bool = False,
        should_wake: Callable[[], bool] | None = None,
    ) -> None:
        self._on_wake = on_wake
        self._on_log = on_log
        self._vad_only = vad_only
        self._should_wake = should_wake
        self.model_dir = Path(model_dir)
        self.vad_model_path = (
            Path(vad_model_path)
            if vad_model_path is not None
            else self.model_dir.parent / "silero_vad.onnx"
        )
        self.aliases = [a.strip() for a in aliases.split(",") if a.strip()]
        self._variants: list[tuple[str, str]] = [
            (alias, variant)
            for alias in self.aliases
            for variant in sorted(_alias_variants(alias))
        ]
        self.cooldown_seconds = max(0.0, float(cooldown_seconds))
        self.device = device
        self.min_segment_sec = min_segment_sec
        self.max_segment_sec = max_segment_sec

        self._state_lock = threading.Lock()
        self._prepare_lock = threading.Lock()
        self._prepared = False
        self._failed = False
        self._want_running = False
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._stream: sd.InputStream | None = None
        self._queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=64)
        self._recognizer: Any = None
        self._vad: Any = None
        self._capture_rate = TARGET_SAMPLE_RATE
        self._last_wake_ts = 0.0

    # -- lifecycle ---------------------------------------------------------

    @property
    def running(self) -> bool:
        thread = self._thread
        return thread is not None and thread.is_alive() and self._stream is not None

    @property
    def available(self) -> bool:
        return self._prepared and not self._failed

    def prepare(self) -> bool:
        """Download (first run) and load the SenseVoice + Silero models."""
        with self._prepare_lock:
            if self._prepared:
                return True
            if self._failed:
                return False
            try:
                import sherpa_onnx

                model_path, tokens_path = ensure_sense_voice_model(self.model_dir)
                if not self.vad_model_path.exists():
                    raise FileNotFoundError(f"Silero VAD model not found: {self.vad_model_path}")
                vad_config = sherpa_onnx.VadModelConfig()
                vad_config.silero_vad.model = str(self.vad_model_path)
                vad_config.silero_vad.threshold = 0.5
                vad_config.silero_vad.min_silence_duration = 0.5
                vad_config.silero_vad.min_speech_duration = 0.25
                vad_config.silero_vad.window_size = 512
                vad_config.sample_rate = TARGET_SAMPLE_RATE
                vad_config.num_threads = 1
                vad_config.provider = "cpu"
                # Kept for cheap reuse; the per-run stateful VAD is created in _run().
                self._vad_config = vad_config
                self._whisper = None
                try:
                    from faster_whisper import WhisperModel

                    self._whisper = WhisperModel("tiny", device="cpu", compute_type="int8")
                    logger.info("[WAKE] faster-whisper (tiny, ja) 読込完了")
                except Exception as w_exc:
                    logger.warning("[WAKE] faster-whisper 読込失敗、SenseVoice にフォールバック: %s", w_exc)
                    self._recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
                        model=str(model_path),
                        tokens=str(tokens_path),
                        num_threads=1,
                        use_itn=True,
                        language="ja",
                        debug=False,
                    )
                self._prepared = True
                logger.info("[WAKE] SenseVoice/Silero モデル読込完了 (%s)", model_path)
                return True
            except Exception as exc:
                self._failed = True
                logger.warning("[WAKE] モデル準備失敗のため呼びかけ監視を無効化: %s", exc)
                return False

    def start(self) -> bool:
        """Start monitoring in a background thread (idempotent)."""
        with self._state_lock:
            if self._failed:
                return False
            self._want_running = True
            if self._thread is not None and self._thread.is_alive():
                return True
            self._stop_event.clear()
            self._queue = queue.Queue(maxsize=64)
            self._thread = threading.Thread(target=self._run, name="wake-monitor", daemon=True)
            thread = self._thread
        thread.start()
        logger.info("[WAKE] 呼びかけ監視スレッド起動")
        return True

    def stop(self) -> None:
        """Stop monitoring and wait for the stream/thread to close."""
        with self._state_lock:
            self._want_running = False
            self._stop_event.set()
            thread = self._thread

        if thread is not None and thread.is_alive() and threading.current_thread() is not thread:
            # The thread may still be downloading models on first start; it exits
            # after prepare() without opening the mic, so a short join is enough.
            thread.join(timeout=5.0 if self._prepared else 0.5)

        with self._state_lock:
            if thread is not None and not thread.is_alive():
                self._thread = None
                self._stream = None
        logger.info("[WAKE] 呼びかけ監視停止")

    def aclose(self) -> None:
        self.stop()
        self._recognizer = None
        self._prepared = False

    # -- internals ---------------------------------------------------------

    def _run(self) -> None:
        try:
            if not self.prepare():
                return
            with self._state_lock:
                if not self._want_running:
                    return
                self._vad = self._build_vad()
            device = resolve_input_device(self.device)
            try:
                sd.check_input_settings(
                    device=device, channels=1, samplerate=TARGET_SAMPLE_RATE, dtype="float32"
                )
                self._capture_rate = TARGET_SAMPLE_RATE
            except Exception:
                # The PipeWire AEC node runs at 48 kHz; capture there and resample.
                info = sd.query_devices(device, kind="input")
                self._capture_rate = int(info["default_samplerate"])

            def _callback(indata: np.ndarray, frames: int, _time: Any, status: sd.CallbackFlags) -> None:
                if status:
                    logger.debug("[WAKE] audio status: %s", status)
                if self._stop_event.is_set():
                    return
                frame = np.ascontiguousarray(indata[:, 0], dtype=np.float32).copy()
                try:
                    self._queue.put_nowait(frame)
                except queue.Full:
                    # Drop the oldest frame; a short gap is harmless for wake words.
                    try:
                        self._queue.get_nowait()
                        self._queue.put_nowait(frame)
                    except (queue.Empty, queue.Full):
                        pass

            stream = sd.InputStream(
                device=device,
                channels=1,
                samplerate=self._capture_rate,
                dtype="float32",
                blocksize=512,
                callback=_callback,
            )
            stream.start()
            with self._state_lock:
                self._stream = stream
            logger.info(
                "[WAKE] ローカル呼びかけ監視を開始 (device=%s, rate=%d, aliases=%s)",
                device,
                self._capture_rate,
                ",".join(self.aliases),
            )
            if self._on_log is not None:
                self._on_log(
                    f"[WAKE] マイク監視開始 (device={device}, rate={self._capture_rate}, aliases={','.join(self.aliases)})"
                )

            while not self._stop_event.is_set():
                try:
                    frame = self._queue.get(timeout=0.5)
                except queue.Empty:
                    continue
                self._feed(frame)
        except Exception as exc:  # noqa: BLE001 - never crash the orchestrator
            logger.warning("[WAKE] 監視スレッド異常終了: %s", exc)
        finally:
            with self._state_lock:
                stream, self._stream = self._stream, None
            if stream is not None:
                try:
                    stream.stop()
                    stream.close()
                except Exception:
                    pass
            logger.info("[WAKE] 監視ループ終了")

    def _build_vad(self) -> Any:
        import sherpa_onnx

        return sherpa_onnx.VoiceActivityDetector(self._vad_config, buffer_size_in_seconds=30)

    def _feed(self, frame: np.ndarray) -> None:
        if self._capture_rate != TARGET_SAMPLE_RATE and frame.size > 1:
            target_len = max(1, int(round(frame.size * TARGET_SAMPLE_RATE / self._capture_rate)))
            x_old = np.linspace(0.0, 1.0, num=frame.size, endpoint=False)
            x_new = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
            frame = np.interp(x_new, x_old, frame).astype(np.float32)

        vad = self._vad
        if vad is None:
            return
        vad.accept_waveform(frame)
        while not vad.empty():
            segment = vad.front
            samples = np.asarray(segment.samples, dtype=np.float32).copy()
            vad.pop()
            self._handle_segment(samples)

    def _handle_segment(self, samples: np.ndarray) -> None:
        duration = samples.size / TARGET_SAMPLE_RATE
        if duration < self.min_segment_sec or duration > self.max_segment_sec:
            return
        if self._vad_only:
            if self._should_wake is not None and not self._should_wake():
                return
            now = time.monotonic()
            if now - self._last_wake_ts < self.cooldown_seconds:
                return
            self._last_wake_ts = now
            logger.info("[WAKE] オーナー在席中の発話検出 (VAD %.2fs) -> 起動", duration)
            if self._on_log is not None:
                self._on_log(f"[WAKE] オーナー在席中の発話検出 (VAD {duration:.2f}s)")
            try:
                self._on_wake()
            except Exception as exc:  # noqa: BLE001 - callback runs on the worker thread
                logger.warning("[WAKE] on_wake コールバック失敗: %s", exc)
            return
        if self._whisper is None and self._recognizer is None:
            return
        try:
            if self._whisper is not None:
                segments, _ = self._whisper.transcribe(samples, language="ja", beam_size=1, vad_filter=False)
                text = "".join(s.text for s in segments).strip()
            else:
                stream = self._recognizer.create_stream()
                stream.accept_waveform(TARGET_SAMPLE_RATE, samples)
                self._recognizer.decode_stream(stream)
                text = stream.result.text.strip()
        except Exception as exc:  # noqa: BLE001 - recognition errors must not stop monitoring
            logger.debug("[WAKE] 認識エラー: %s", exc)
            return
        if not text:
            return
        alias = self._match(text)
        if alias is None:
            logger.debug("[WAKE] 非該当: %s", text)
            return
        now = time.monotonic()
        if now - self._last_wake_ts < self.cooldown_seconds:
            logger.debug("[WAKE] クールダウン中の検出を無視: %s", text)
            return
        self._last_wake_ts = now
        logger.info("[WAKE] 呼びかけ検出: '%s' (alias=%s)", text, alias)
        if self._on_log is not None:
            self._on_log(f"[WAKE] 呼びかけ検出: '{text}' (alias={alias})")
        try:
            self._on_wake()
        except Exception as exc:  # noqa: BLE001 - callback runs on the worker thread
            logger.warning("[WAKE] on_wake コールバック失敗: %s", exc)

    def _match(self, text: str) -> str | None:
        normalized = _normalize_text(text)
        if text.strip() and self._on_log is not None:
            self._on_log(f"[WAKE STT] '{text.strip()}' (norm={normalized})")
        if not normalized:
            return None
        for alias, variant in self._variants:
            if variant and variant in normalized:
                return alias
        for fallback in ("不理", "dolly", "dorothy"):
            if fallback in normalized:
                return fallback
        return None
