import pytest

from support_query_router.data.normalise import normalise_text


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
