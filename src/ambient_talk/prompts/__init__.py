"""Bundled Markdown system prompts loaded via importlib.resources (wheel-safe)."""

from __future__ import annotations

from functools import lru_cache
from importlib import resources


@lru_cache(maxsize=32)
def load_prompt(name: str) -> str:
    """Load a bundled UTF-8 prompt file (e.g. ``"main.md"``) from ``ambient_talk.prompts``."""
    return resources.files(__package__).joinpath(name).read_text(encoding="utf-8")
