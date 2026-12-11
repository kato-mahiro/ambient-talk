"""Ultra-low-latency cloud TTS via Vercel AI Gateway (default: ElevenLabs Flash v2.5, ~0.6s, 0% CPU)."""

from __future__ import annotations

import base64
import io

import httpx
import numpy as np


def _trim_silence(samples: np.ndarray, sr: int, *, threshold: float = 0.003, pad_ms: int = 20) -> np.ndarray:
    if samples.size == 0:
        return samples
    nz = np.flatnonzero(np.abs(samples) > threshold)
    if nz.size == 0:
        return samples
    pad = int(sr * pad_ms / 1000)
    start = max(0, int(nz[0]) - pad)
    end = min(samples.size, int(nz[-1]) + pad)
    return samples[start:end]


def _decode_audio_bytes(raw: bytes, fmt: str) -> tuple[np.ndarray, int]:
    """Decode raw PCM (pcm_24000 / pcm_16000 / pcm_44100) or compressed audio (mp3/wav)."""
    low = fmt.lower()
    if low.startswith("pcm"):
        sr = 24000
        if "_" in low:
            try:
                sr = int(low.split("_", 1)[1])
            except ValueError:
                sr = 24000
        # Ensure even byte length for int16 PCM
        if len(raw) % 2 == 1:
            raw = raw[:-1]
        arr = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        return arr, sr

    import soundfile as sf

    data, sr = sf.read(io.BytesIO(raw), dtype="float32")
    arr = np.asarray(data, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    return arr.reshape(-1), int(sr)


GATEWAY_VOICE_PRESETS: dict[str, tuple[str, str]] = {
    "yui": ("fUjY9K2nAIwlALOwSiwc", "日本語ネイティブ女性・温かく自然"),
    "morioki": ("8EkOjt4xTPGMclNlh1pk", "日本語ネイティブ女性・ソフトで会話向き"),
    "otani": ("3JDquces8E8bkmvbh6Bc", "日本語ネイティブ男性・クリアで落ち着き"),
    "chris": ("iP95p4xoKVk53GoZ742B", "マルチリンガル男性・カジュアル"),
    "brian": ("nPczCjzI2devNBz1zQrb", "マルチリンガル男性・低音で落ち着き"),
    "alice": ("Xb7hH8MSUJpSbSDYk0k2", "マルチリンガル女性・クリア"),
    "jessica": ("cgSgspJ2msm6clMCkdW9", "マルチリンガル女性・軽快"),
    "rachel": ("21m00Tcm4TlvDq8ikWAM", "英語ベース女性・落ち着き"),
}


def resolve_gateway_voice(voice: str) -> str:
    """Resolve friendly preset name (e.g. 'yui', 'morioki') to its ElevenLabs voice ID."""
    preset = GATEWAY_VOICE_PRESETS.get(voice.strip().lower())
    return preset[0] if preset is not None else voice


class GatewayTtsClient:
    """Persistent Keep-Alive HTTP client for Vercel AI Gateway `/v4/ai/speech-model`."""

    def __init__(
        self,
        api_key: str,
        *,
        endpoint: str = "https://ai-gateway.vercel.sh/v4/ai/speech-model",
        model: str = "elevenlabs/eleven-flash-v2.5",
        voice: str = "yui",
        output_format: str = "pcm_24000",
        language: str = "ja",
    ) -> None:
        self.api_key = api_key
        self.endpoint = endpoint
        self.model = model
        self.voice_label = voice
        self.voice = resolve_gateway_voice(voice)
        self.output_format = output_format
        self.language = language
        self._client: httpx.AsyncClient | None = None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(timeout=20.0)
        return self._client

    async def close(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
            self._client = None

    async def version(self) -> str:
        if not self.api_key:
            raise ValueError("AI_GATEWAY_API_KEY is not configured")
        self._get_client()
        return f"{self.model} (voice={self.voice_label}, {self.output_format})"

    async def synthesize_pcm(self, text: str) -> tuple[np.ndarray, int]:
        cleaned = text.strip()
        if not cleaned:
            return np.zeros(0, dtype=np.float32), 24000
        if not self.api_key:
            raise ValueError("AI_GATEWAY_API_KEY is not configured")

        body: dict[str, str] = {
            "text": cleaned,
            "outputFormat": self.output_format,
            "language": self.language,
        }
        if self.voice:
            body["voice"] = self.voice

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "ai-gateway-protocol-version": "0.0.1",
            "ai-model-id": self.model,
        }
        resp = await self._get_client().post(self.endpoint, headers=headers, json=body)
        resp.raise_for_status()
        payload = resp.json()
        audio_b64 = payload.get("audio", "")
        if not isinstance(audio_b64, str) or not audio_b64:
            return np.zeros(0, dtype=np.float32), 24000

        raw = base64.b64decode(audio_b64)
        arr, sr = _decode_audio_bytes(raw, self.output_format)
        return _trim_silence(arr, sr), sr
