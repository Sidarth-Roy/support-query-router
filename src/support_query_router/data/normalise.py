"""Text normalisation used for exact and near-duplicate detection (SPEC R5.6)."""

from __future__ import annotations

import unicodedata

_APOSTROPHES = frozenset("'\u2019\u2018`")


def normalise_text(text: str) -> str:
    """Lowercase, strip punctuation and collapse whitespace.

    Apostrophes are removed ("don't" -> "dont"); other punctuation becomes a space
    ("carry-on" -> "carry on"), so words joined by punctuation stay separate words.
    """
    chars: list[str] = []
    for ch in text.lower():
        if ch in _APOSTROPHES:
            continue
        chars.append(" " if unicodedata.category(ch).startswith("P") else ch)
    return " ".join("".join(chars).split())
