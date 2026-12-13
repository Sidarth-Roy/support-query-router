import pytest

from support_query_router.data.normalise import normalise_text
from support_query_router.data.text_clean import clean_tweet, word_count


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("  Hello,   WORLD!! ", "hello world"),
        ("I don't know", "i dont know"),
        ("I don\u2019t know", "i dont know"),
        ("checked carry-on bag?", "checked carry on bag"),
        ("tabs\tand\nnewlines", "tabs and newlines"),
        ("...", ""),
        ("Price: $100", "price $100"),
    ],
)
def test_normalise_text(raw: str, expected: str) -> None:
    assert normalise_text(raw) == expected


def test_normalise_is_idempotent() -> None:
    once = normalise_text("Where's MY bag -- now?!")
    assert normalise_text(once) == once


def test_clean_tweet_removes_handles_urls_and_entities() -> None:
    raw = "@united my bag &amp; coat are lost http://t.co/abc   www.example.com @SouthwestAir"
    assert clean_tweet(raw, 512) == "my bag & coat are lost"


def test_clean_tweet_truncates() -> None:
    assert clean_tweet("abcdef ghi", 5) == "abcde"
    assert clean_tweet("abcd efgh", 5) == "abcd"


def test_word_count() -> None:
    assert word_count(" one  two three ") == 3
    assert word_count("") == 0
