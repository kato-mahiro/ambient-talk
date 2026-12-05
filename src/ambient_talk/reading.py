"""Japanese reading conversion using SudachiPy with exact-POS homograph expansion.

Produces a clean hiragana reading line paired with raw ASR text:
- Preserves phonetic readings for homophones (e.g. 自信/地震 -> じしん, 高速/拘束 -> こうそく)
- Expands homographs with exact POS + conjugation match so the converter never locks onto
  the wrong reading (e.g. 人気 -> (にんき|ひとけ|じんき), 市場 -> (しじょう|いちば),
  辛い -> (つらい|からい)), while filtering out unrelated conjugation noise (e.g. 来たら -> きたら).
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

from sudachipy import Dictionary, SplitMode

_KANJI_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf々〆ヵヶ]")
_KATA_RE = re.compile(r"[\u30a1-\u30f6]")


def _kata_to_hira(text: str) -> str:
    return "".join(
        chr(ord(ch) - 0x60) if "\u30a1" <= ch <= "\u30f6" else ch
        for ch in text
    )


def _strip_first_dakuten(reading: str) -> str:
    """Normalize voiced/semi-voiced first kana to its base form to suppress rendaku noise."""
    if not reading:
        return reading
    first = unicodedata.normalize("NFD", reading[0])[0]
    return first + reading[1:]


@lru_cache(maxsize=1)
def _get_dict_and_tokenizer():
    dictionary = Dictionary()
    return dictionary, dictionary.tokenizer()


def _collect_readings(
    surface: str,
    primary: str,
    pos: tuple[str, ...],
    max_candidates: int,
) -> list[str]:
    dictionary, _ = _get_dict_and_tokenizer()
    readings: list[str] = []
    seen: set[str] = set()
    base_forms: set[str] = set()

    def _add(raw_reading: str, *, allow_rendaku: bool) -> None:
        hira = _kata_to_hira(raw_reading)
        if not hira or hira in seen:
            return
        base = _strip_first_dakuten(hira)
        if not allow_rendaku and base in base_forms:
            return
        seen.add(hira)
        base_forms.add(base)
        readings.append(hira)

    _add(primary, allow_rendaku=True)

    for entry in dictionary.lookup(surface):
        if len(readings) >= max_candidates:
            break
        if tuple(entry.part_of_speech()) != pos:
            continue
        _add(entry.reading_form(), allow_rendaku=False)

    return readings


def to_hiragana_reading(text: str, *, max_candidates: int = 4) -> str:
    """Convert text to hiragana, expanding homographs as `(r1|r2)` using exact POS match."""
    if not text:
        return text
    _, tokenizer = _get_dict_and_tokenizer()
    parts: list[str] = []
    for token in tokenizer.tokenize(text, SplitMode.C):
        surface = token.surface()
        if _KANJI_RE.search(surface):
            readings = _collect_readings(
                surface=surface,
                primary=token.reading_form(),
                pos=tuple(token.part_of_speech()),
                max_candidates=max_candidates,
            )
            if len(readings) >= 2:
                parts.append(f"({'|'.join(readings)})")
                continue
            if readings:
                parts.append(readings[0])
                continue
        if not surface.strip() or token.reading_form() == "キゴウ":
            parts.append(surface)
            continue
        parts.append(_kata_to_hira(token.reading_form()))
    return "".join(parts)


def annotate_reading(
    text: str,
    *,
    max_candidates: int = 4,
    only_ambiguous: bool = True,
) -> str:
    """Append inline hiragana readings to kanji morphemes."""
    if not text:
        return text
    _, tokenizer = _get_dict_and_tokenizer()
    parts: list[str] = []
    for token in tokenizer.tokenize(text, SplitMode.C):
        surface = token.surface()
        if _KANJI_RE.search(surface):
            readings = _collect_readings(
                surface=surface,
                primary=token.reading_form(),
                pos=tuple(token.part_of_speech()),
                max_candidates=max_candidates,
            )
            if readings and (not only_ambiguous or len(readings) >= 2):
                parts.append(f"{surface}({'|'.join(readings)})")
                continue
        parts.append(surface)
    return "".join(parts)


def to_plain_hiragana(text: str) -> str:
    """Convert any stray kanji/katakana in TTS speech text to plain single-reading hiragana."""
    if not text:
        return text
    if not _KANJI_RE.search(text):
        return _kata_to_hira(text) if _KATA_RE.search(text) else text
    _, tokenizer = _get_dict_and_tokenizer()
    parts: list[str] = []
    for token in tokenizer.tokenize(text, SplitMode.C):
        surface = token.surface()
        if _KANJI_RE.search(surface):
            reading = token.reading_form()
            if reading and reading != "キゴウ":
                parts.append(_kata_to_hira(reading))
                continue
        parts.append(_kata_to_hira(surface))
    return "".join(parts)
