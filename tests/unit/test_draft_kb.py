import importlib.util
from pathlib import Path

import pytest
import yaml

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "draft_kb.py"
spec = importlib.util.spec_from_file_location("draft_kb", SCRIPT)
assert spec and spec.loader
draft_kb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(draft_kb)


def test_plan_is_proportional_with_a_floor() -> None:
    topics = {"BIG": [f"i{n}" for n in range(9)], "SMALL": ["a"]}
    calls = draft_kb.plan(topics)
    per_topic = {t: sum(c for tt, _, _, c in calls if tt == t) for t in topics}
    assert per_topic == {"BIG": 270, "SMALL": 30}
    assert [index for t, index, _, _ in calls if t == "BIG"] == list(range(9))


def test_floor_applies_to_tiny_topics(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(draft_kb, "TOTAL_CHUNKS", 20)
    calls = draft_kb.plan({"BIG": [f"i{n}" for n in range(9)], "SMALL": ["a"]})
    assert sum(c for t, _, _, c in calls if t == "SMALL") == 15


def test_cache_key_has_model_version_topic_and_index() -> None:
    path = draft_kb.cache_path("REFUNDS", 3)
    assert path.parts[-3:] == ("openai_gpt-oss-120b", "v1", "REFUNDS-03.json")


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("7.66s", 7.66),
        ("2m59.5s", 179.5),
        ("1h", 3600),
        ("120ms", 0.12),
        ("4", 4),
        (None, 9),
        ("?", 9),
    ],
)
def test_seconds_parses_reset_headers(value: str | None, expected: float) -> None:
    assert draft_kb.seconds(value, 9) == pytest.approx(expected)


def test_render_writes_valid_front_matter() -> None:
    text = draft_kb.render("refunds-001", "REFUNDS", "Refunds: how long?", "Body text.")
    _, meta, body = text.split("---\n", 2)
    assert yaml.safe_load(meta) == {
        "id": "refunds-001",
        "topic": "REFUNDS",
        "title": "Refunds: how long?",
        "version": 1,
    }
    assert body == "Body text.\n"


def test_render_maps_typographic_characters_to_ascii() -> None:
    text = draft_kb.render(
        "a-001", "REFUNDS", "It\u2019s 1\u20112 days", "GBP\u202f5 \u201cfee\u201d"
    )
    assert "title: It's 1-2 days" in text
    assert text.endswith('GBP 5 "fee"\n')


def test_render_strips_trailing_whitespace() -> None:
    assert draft_kb.render("a-001", "REFUNDS", "T", "one  \ntwo\t\n").endswith("one\ntwo\n")


def test_edited_chunks_lists_versions_above_one(tmp_path: Path) -> None:
    for version in (1, 2):
        path = tmp_path / "REFUNDS" / f"refunds-00{version}.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        front = f"id: refunds-00{version}\ntopic: REFUNDS\ntitle: t\nversion: {version}\n"
        path.write_text(f"---\n{front}---\nbody\n", encoding="utf-8", newline="\n")
    assert draft_kb.edited_chunks(tmp_path) == ["refunds-002"]


def test_main_refuses_on_the_committed_kb() -> None:
    assert draft_kb.edited_chunks()  # kb/ has hand-edited chunks
    assert draft_kb.main() == 1
