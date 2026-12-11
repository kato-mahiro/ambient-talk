"""VOICEVOX Engine local HTTP client with persistent Keep-Alive pooling (compatible with AivisSpeech)."""

from __future__ import annotations

import httpx


class VoicevoxClient:
    def __init__(
        self,
        base_url: str = "http://127.0.0.1:50021",
        speaker_id: int = 3,
        speed_scale: float = 1.12,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.speaker_id = speaker_id
        self.speed_scale = speed_scale
        self._client: httpx.AsyncClient | None = None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(base_url=self.base_url, timeout=30.0)
        return self._client

    async def close(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
            self._client = None

    async def version(self) -> str:
        resp = await self._get_client().get("/version", timeout=5.0)
        resp.raise_for_status()
        return resp.text.strip().strip('"')

    async def synthesize(self, text: str, speaker_id: int | None = None) -> bytes:
        sid = self.speaker_id if speaker_id is None else speaker_id
        client = self._get_client()
        q_resp = await client.post(
            "/audio_query",
            params={"text": text, "speaker": sid},
        )
        q_resp.raise_for_status()
        query = q_resp.json()
        # Snappy conversational pacing with minimal leading/trailing silence
        query["speedScale"] = self.speed_scale
        query["prePhonemeLength"] = 0.04
        query["postPhonemeLength"] = 0.05

        s_resp = await client.post(
            "/synthesis",
            params={"speaker": sid},
            json=query,
        )
        s_resp.raise_for_status()
        return s_resp.content
