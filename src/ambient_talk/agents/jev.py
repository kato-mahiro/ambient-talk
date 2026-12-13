"""Lightweight Jev (TypeSafe AI) client via Vercel AI Gateway for pre-reply filler classification."""

from __future__ import annotations

import json

import httpx


class JevClient:
    """Classifies whether/which short filler phrase to play while waiting for the main agent."""

    def __init__(self, api_key: str, endpoint: str, model: str = "typesafe-ai/jev") -> None:
        self.api_key = api_key
        self.endpoint = endpoint
        self.model = model

    async def classify_filler(self, text: str) -> str:
        """Fast classification for pre-reply filler: none / neutral / positive / negative / thinking."""
        if not self.api_key or not text.strip():
            return "none"
        payload = {
            "model": self.model,
            "state": json.dumps({"utterance": text}, ensure_ascii=False),
            "questions": {
                "filler": {
                    "type": "choice",
                    "options": ["none", "neutral", "positive", "negative", "thinking"],
                    "description": (
                        "Should the AI play a short filler/backchannel before replying? "
                        "thinking=question/request needing thought, neutral=normal statement, "
                        "positive=affirmative/empathy, negative=concern/difficulty, none=monologue/TV/ignore."
                    ),
                }
            },
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        try:
            async with httpx.AsyncClient(timeout=2.5) as client:
                resp = await client.post(self.endpoint, json=payload, headers=headers)
                resp.raise_for_status()
                data = resp.json()
            ans = (data.get("answers") or {}).get("filler") or {}
            choice = str(ans.get("choice") or "none").lower()
            if choice in ("neutral", "positive", "negative", "thinking"):
                return choice
        except Exception:
            pass
        return "none"
