"""Cleaning for tweets before they enter the real-world sets (ticket T-202)."""

from __future__ import annotations

import html
import re

_HANDLE = re.compile(r"@\w+")
_URL = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)


def clean_tweet(text: str, max_chars: int) -> str:
    """Unescape HTML entities, drop @handles and URLs, collapse whitespace, truncate."""
    text = html.unescape(text)
    text = _URL.sub(" ", text)
    text = _HANDLE.sub(" ", text)
    return " ".join(text.split())[:max_chars].rstrip()


def word_count(text: str) -> int:
    return len(text.split())
