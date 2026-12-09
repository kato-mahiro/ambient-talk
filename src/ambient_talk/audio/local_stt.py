"""Shadow local STT (Silero VAD + SenseVoice int8) running alongside Soniox.

This worker consumes the same 16 kHz mono int16 PCM chunks that Soniox already
receives from the shared microphone (via ``on_audio_pcm``), runs Silero VAD to
find speech segments, and transcribes them locally with SenseVoice. Results are
only written to the log for comparison/tuning; the orchestrator's decision path
still uses Soniox text. Set ``STT_LOCAL_ENABLED=false`` to turn it off.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from ..perception.models import ensure_sense_voice_model

logger = logging.getLogger(__name__)

TARGET_SAMPLE_RATE = 16000


class LocalSttShadow:
    """Background VAD + offline ASR worker fed from an existing PCM stream."""

    def __init__(
        self,
        *,
        log_fn: Callable[[str], None] | None = None,
        model_dir: str | Path,
        vad_model_path: str | Path | None = None,
        on_result: Callable[[str, float], None] | None = None,
        max_queue: int = 50,
        min_segment_sec: float = 0.3,
        max_segment_sec: float = 15.0,
        max_consecutive_failures: int = 5,
        num_threads: int = 4,
    ) -> None:
        self._log_fn = log_fn
        # ``on_result(text, duration_sec)`` is called on the worker thread after each
        # recognised VAD segment (duration_sec = that segment's audio length).
        # Used by the STT comparison tool; the orchestrator keeps using log_fn only.
        self._on_result = on_result
        self.model_dir = Path(model_dir)
        self.vad_model_path = (
            Path(vad_model_path)
            if vad_model_path is not None
            else self.model_dir.parent / "silero_vad.onnx"
        )
        self.max_queue = max(1, int(max_queue))
        self.min_segment_sec = min_segment_sec
        self.max_segment_sec = max_segment_sec
        self.max_consecutive_failures = max(1, int(max_consecutive_failures))
        self.num_threads = max(1, int(num_threads))

        self._state_lock = threading.Lock()
        self._prepare_lock = threading.Lock()
        self._prepared = False
        self._failed = False
        self._want_running = False
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=self.max_queue)
        self._recognizer: Any = None
        self._vad: Any = None
        self._vad_config: Any = None
        self._consecutive_failures = 0
        self._segments = 0

    # -- lifecycle ---------------------------------------------------------

    @property
    def running(self) -> bool:
        thread = self._thread
        return thread is not None and thread.is_alive()

    @property
    def available(self) -> bool:
        return self._prepared and not self._failed

    @property
    def failed(self) -> bool:
        """True when model loading or repeated recognition errors disabled the worker."""
        return self._failed

    def start(self) -> bool:
        """Start the worker thread (idempotent). Models load inside the thread."""
        with self._state_lock:
            if self._failed:
                return False
            self._want_running = True
            if self._thread is not None and self._thread.is_alive():
                return True
            self._stop_event.clear()
            self._queue = queue.Queue(maxsize=self.max_queue)
            self._thread = threading.Thread(target=self._run, name="local-stt", daemon=True)
            thread = self._thread
        thread.start()
        logger.info("[LOCAL STT] 影認識スレッド起動")
        return True

    def stop(self) -> None:
        """Stop the worker and wait briefly for it to exit."""
        with self._state_lock:
            self._want_running = False
            self._stop_event.set()
            thread = self._thread

        if thread is not None and thread.is_alive() and threading.current_thread() is not thread:
            # First start may still be downloading/loading the model (~a few seconds).
            thread.join(timeout=5.0 if self._prepared else 0.5)

        with self._state_lock:
            if thread is not None and not thread.is_alive():
                self._thread = None
                self._vad = None
        logger.info("[LOCAL STT] 影認識停止")

    def aclose(self) -> None:
        self.stop()
        self._recognizer = None
        self._vad_config = None
        self._prepared = False

    # -- audio input -------------------------------------------------------

    def feed_pcm(self, pcm: bytes) -> None:
        """Queue one 16 kHz mono int16 PCM chunk (called from the audio callback)."""
        if not pcm or self._stop_event.is_set():
            return
        try:
            samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0
        except (TypeError, ValueError) as exc:
            logger.debug("[LOCAL STT] PCM 変換失敗: %s", exc)
            return
        try:
            self._queue.put_nowait(samples)
        except queue.Full:
            # Drop the oldest chunk; a short gap only makes one segment less accurate.
            try:
                self._queue.get_nowait()
                self._queue.put_nowait(samples)
            except (queue.Empty, queue.Full):
                pass

    # -- internals ---------------------------------------------------------

    def _log(self, msg: str) -> None:
        logger.info("%s", msg)
        if self._log_fn is not None:
            try:
                self._log_fn(msg)
            except Exception:  # noqa: BLE001 - logging must never break audio
                pass

    def _run(self) -> None:
        try:
            if not self.prepare():
                return
            with self._state_lock:
                if not self._want_running:
                    return
                self._vad = self._build_vad()
            while not self._stop_event.is_set():
                try:
                    frame = self._queue.get(timeout=0.5)
                except queue.Empty:
                    continue
                self._feed(frame)
        except Exception as exc:  # noqa: BLE001 - never crash the orchestrator
            logger.warning("[LOCAL STT] ワーカー異常終了: %s", exc)
        finally:
            with self._state_lock:
                self._vad = None
            logger.info("[LOCAL STT] ワーカーループ終了")

    def prepare(self) -> bool:
        """Load SenseVoice and the Silero VAD config (idempotent)."""
        with self._prepare_lock:
            if self._prepared:
                return True
            if self._failed:
                return False
            try:
                import sherpa_onnx

                model_path, tokens_path = ensure_sense_voice_model(self.model_dir)
                if not self.vad_model_path.exists():
                    raise FileNotFoundError(
                        f"Silero VAD model not found: {self.vad_model_path}"
                    )
                vad_config = sherpa_onnx.VadModelConfig()
                vad_config.silero_vad.model = str(self.vad_model_path)
                vad_config.silero_vad.threshold = 0.5
                vad_config.silero_vad.min_silence_duration = 0.5
                vad_config.silero_vad.min_speech_duration = 0.25
                vad_config.silero_vad.window_size = 512
                vad_config.sample_rate = TARGET_SAMPLE_RATE
                vad_config.num_threads = 1
                vad_config.provider = "cpu"
                self._vad_config = vad_config

                self._recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
                    model=str(model_path),
                    tokens=str(tokens_path),
                    num_threads=self.num_threads,
                    use_itn=True,
                    language="ja",
                    debug=False,
                )
                self._prepared = True
                self._log(f"[LOCAL STT] SenseVoice モデル読込完了 ({model_path})")
                return True
            except Exception as exc:
                self._failed = True
                self._log(f"[LOCAL STT] モデル準備失敗のため影認識を無効化: {exc}")
                return False

    def _build_vad(self) -> Any:
        import sherpa_onnx

        return sherpa_onnx.VoiceActivityDetector(self._vad_config, buffer_size_in_seconds=30)

    def _feed(self, frame: np.ndarray) -> None:
        vad = self._vad
        if vad is None:
            return
        try:
            vad.accept_waveform(frame)
            while not vad.empty():
                segment = vad.front
                samples = np.asarray(segment.samples, dtype=np.float32).copy()
                vad.pop()
                self._handle_segment(samples)
        except Exception as exc:  # noqa: BLE001 - VAD errors must not stop the app
            self._record_failure(f"VAD/認識処理エラー: {exc}")

    def _handle_segment(self, samples: np.ndarray) -> None:
        duration = samples.size / TARGET_SAMPLE_RATE
        if duration < self.min_segment_sec or duration > self.max_segment_sec:
            return
        recognizer = self._recognizer
        if recognizer is None:
            return
        try:
            stream = recognizer.create_stream()
            stream.accept_waveform(TARGET_SAMPLE_RATE, samples)
            recognizer.decode_stream(stream)
            text = stream.result.text.strip()
        except Exception as exc:  # noqa: BLE001 - recognition errors must not stop the app
            self._record_failure(f"認識エラー: {exc}")
            return

        self._consecutive_failures = 0
        if not text:
            return
        self._segments += 1
        self._log(f"[LOCAL STT] {time.strftime('%H:%M:%S')} {text}")
        if self._on_result is not None:
            try:
                self._on_result(text, duration)
            except Exception:  # callbacks must never break audio
                logger.debug("[LOCAL STT] on_result コールバック失敗", exc_info=True)

    def _record_failure(self, reason: str) -> None:
        self._consecutive_failures += 1
        if (
            self._consecutive_failures == 1
            or self._consecutive_failures >= self.max_consecutive_failures
        ):
            logger.warning("[LOCAL STT] %s", reason)
        else:
            logger.debug("[LOCAL STT] %s", reason)
        if self._consecutive_failures < self.max_consecutive_failures:
            return
        self._failed = True
        self._stop_event.set()
        self._log(
            f"[LOCAL STT] 連続失敗 {self._consecutive_failures} 回のため影認識を自動停止しました"
        )
