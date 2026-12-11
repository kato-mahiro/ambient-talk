"""Local ultra-fast multilingual/Japanese TTS powered by Supertone Supertonic-3 ONNX (CPU)."""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from typing import Any

import numpy as np

from ..perception.models import MODELS_DIR


def _trim_silence(samples: np.ndarray, sr: int, *, threshold: float = 0.004, pad_ms: int = 20) -> np.ndarray:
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


class SupertonicTtsClient:
    """Async wrapper around Supertonic-3 ONNX (native Japanese, ultra-low CPU latency)."""

    def __init__(
        self,
        *,
        models_dir: Path = MODELS_DIR,
        model_name: str = "supertonic-3",
        voice: str = "F1",
        speed_scale: float = 1.08,
        total_steps: int = 5,
        intra_op_threads: int = 4,
    ) -> None:
        self.model_dir = Path(models_dir) / model_name
        self.model_name = model_name
        self.voice = voice
        self.speed_scale = speed_scale
        self.total_steps = total_steps
        self.intra_op_threads = intra_op_threads
        self._lock = threading.Lock()
        self._tts: Any = None
        self._style: Any = None

    def _ensure_loaded_sync(self) -> None:
        if self._tts is not None and self._style is not None:
            return
        with self._lock:
            if self._tts is not None and self._style is not None:
                return
            from supertonic import TTS

            tts = TTS(
                model=self.model_name,
                model_dir=self.model_dir,
                auto_download=True,
                intra_op_num_threads=self.intra_op_threads,
                inter_op_num_threads=1,
            )
            self._tts = tts
            self._style = tts.get_voice_style(self.voice)

    def _sanitize_text(self, text: str) -> str:
        cleaned = (
            text.strip()
            .replace("%", "パーセント")
            .replace("％", "パーセント")
            .replace("〜", "から")
            .replace("~", "から")
        )
        if not cleaned or self._tts is None:
            return cleaned
        is_valid, unsupported = self._tts.model.text_processor.validate_text(cleaned)
        if not is_valid and unsupported:
            bad = set(unsupported)
            cleaned = "".join(ch for ch in cleaned if ch not in bad).strip()
        return cleaned

    def _synthesize_sync(self, text: str) -> tuple[np.ndarray, int]:
        self._ensure_loaded_sync()
        cleaned = self._sanitize_text(text)
        if not cleaned:
            sr = int(self._tts.sample_rate) if self._tts is not None else 44100
            return np.zeros(0, dtype=np.float32), sr
        with self._lock:
            wav, _ = self._tts.synthesize(
                text=cleaned,
                voice_style=self._style,
                lang="ja",
                total_steps=self.total_steps,
                speed=self.speed_scale,
                silence_duration=0.05,
            )
            sr = int(self._tts.sample_rate)
        arr = np.asarray(wav, dtype=np.float32).reshape(-1)
        return _trim_silence(arr, sr), sr

    async def version(self) -> str:
        await asyncio.to_thread(self._ensure_loaded_sync)
        return f"{self.model_name} ({self.voice}, steps={self.total_steps})"

    async def synthesize_pcm(self, text: str) -> tuple[np.ndarray, int]:
        return await asyncio.to_thread(self._synthesize_sync, text)

    async def close(self) -> None:
        return None
