"""Local ultra-fast Japanese TTS engine powered by Kokoro-82M v1.0 INT8 ONNX + Misaki JAG2P.

Runs purely on CPU via onnxruntime (no PyTorch, no Docker required).
Supports Japanese voices: jf_alpha, jf_gongitsune, jf_nezumi, jf_tebukuro, jm_kumo.
"""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from typing import Any

import numpy as np

from ..perception.models import MODELS_DIR, ensure_kokoro_models


def _trim_silence(samples: np.ndarray, sr: int, *, threshold: float = 0.004, pad_ms: int = 25) -> np.ndarray:
    """Trim leading/trailing near-silence for crisp conversational pacing."""
    if samples.size == 0:
        return samples
    nz = np.flatnonzero(np.abs(samples) > threshold)
    if nz.size == 0:
        return samples
    pad = int(sr * pad_ms / 1000)
    start = max(0, int(nz[0]) - pad)
    end = min(samples.size, int(nz[-1]) + pad)
    return samples[start:end]


class KokoroTtsClient:
    """Async wrapper around Kokoro-82M v1.0 INT8 ONNX + Misaki Japanese G2P."""

    def __init__(
        self,
        *,
        models_dir: Path = MODELS_DIR,
        voice: str = "jf_alpha",
        speed_scale: float = 1.08,
    ) -> None:
        self.models_dir = models_dir
        self.voice = voice
        self.speed_scale = speed_scale
        self._lock = threading.Lock()
        self._kokoro: Any = None
        self._g2p: Any = None

    def _ensure_loaded_sync(self) -> None:
        if self._kokoro is not None and self._g2p is not None:
            return
        with self._lock:
            if self._kokoro is not None and self._g2p is not None:
                return
            model_path, voices_path = ensure_kokoro_models(models_dir=self.models_dir)
            # Fall back to bundled unidic-lite dictionary when full unidic hasn't been downloaded
            try:
                import unidic
                import unidic_lite

                if not (Path(unidic.DICDIR) / "mecabrc").exists():
                    unidic.DICDIR = unidic_lite.DICDIR
            except ImportError:
                pass

            import onnxruntime as ort
            from kokoro_onnx import Kokoro
            from misaki import ja

            self._g2p = ja.JAG2P()
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 4
            opts.inter_op_num_threads = 1
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            sess = ort.InferenceSession(
                str(model_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            self._kokoro = Kokoro.from_session(sess, str(voices_path))

    def _synthesize_sync(self, text: str) -> tuple[np.ndarray, int]:
        self._ensure_loaded_sync()
        cleaned = text.strip().replace("%", "パーセント").replace("％", "パーセント")
        if not cleaned:
            return np.zeros(0, dtype=np.float32), 24000
        with self._lock:
            phonemes, _ = self._g2p(cleaned)
            if not phonemes or not str(phonemes).strip():
                return np.zeros(0, dtype=np.float32), 24000
            samples, sr = self._kokoro.create(
                phonemes,
                voice=self.voice,
                speed=self.speed_scale,
                is_phonemes=True,
            )
        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        return _trim_silence(arr, int(sr)), int(sr)

    async def version(self) -> str:
        await asyncio.to_thread(self._ensure_loaded_sync)
        return f"kokoro-v1.0-int8 ({self.voice})"

    async def synthesize_pcm(self, text: str) -> tuple[np.ndarray, int]:
        return await asyncio.to_thread(self._synthesize_sync, text)

    async def close(self) -> None:
        return None
