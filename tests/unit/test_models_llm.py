"""The `llm` classifier offline: prompt building, answer parsing, calibration and predict()."""

from pathlib import Path
from typing import Any

import pytest

from support_query_router.data.taxonomy import load_taxonomy
from support_query_router.llm.cache import DiskCache
from support_query_router.llm.http import LlmError
from support_query_router.models import llm
from support_query_router.models.types import LABELS

FakeGroq = Any  # the fake_groq fixture, see conftest.py


def test_pick_examples_is_seeded_and_per_topic() -> None:
    rows = [(f"id{i}", f"text {i}", "TOP_UP" if i % 2 else "REFUNDS") for i in range(20)]
    a = llm.pick_examples(rows, 3, seed=42)
    assert a == llm.pick_examples(list(reversed(rows)), 3, seed=42)
    assert [t for _, t in a] == ["REFUNDS"] * 3 + ["TOP_UP"] * 3
    assert a != llm.pick_examples(rows, 3, seed=7)


def test_render_prompt_lists_every_topic_and_example() -> None:
    template = llm.PROMPT_PATH.read_text(encoding="utf-8")
    prompt = llm.render_prompt(template, load_taxonomy(), [("where is my card?", "CARD_ORDER")])
    assert "{{" not in prompt
    for label in LABELS:
        assert f"- {label}:" in prompt
    assert "card_arrival" in prompt
    assert '"where is my card?" -> CARD_ORDER' in prompt
    assert llm.prompt_version(prompt).startswith("classify_v1-")


def test_schema_allows_only_known_labels() -> None:
    item = llm.SCHEMA["properties"]["answers"]["items"]
    assert item["properties"]["topic"]["enum"] == list(LABELS)
    assert item["required"] == ["id", "topic", "confidence"]


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ({"topic": "TOP_UP", "confidence": 0.9}, ("TOP_UP", 0.9)),
        ({"topic": "OUT_OF_SCOPE", "confidence": 1.7}, ("OUT_OF_SCOPE", 1.0)),
        ({"topic": "TOP_UP", "confidence": -1}, ("TOP_UP", 0.0)),
        ({"topic": "WEATHER", "confidence": 0.9}, None),
        ({"topic": "TOP_UP", "confidence": "high"}, None),
        ({"topic": "TOP_UP", "confidence": float("nan")}, None),
        ({"error": "missing from reply"}, None),
        (None, None),
    ],
)
def test_raw_answer(answer: Any, expected: Any) -> None:
    assert llm.raw_answer(answer) == expected


def test_calibrate_interpolates_and_clips() -> None:
    assert llm.calibrate(0.5, [0.0, 1.0], [0.2, 0.8]) == pytest.approx(0.5)
    assert llm.calibrate(2.0, [0.0, 1.0], [0.2, 0.8]) == pytest.approx(0.8)


def test_predict_one_request_per_query_with_calibration(
    tmp_path: Path, fake_groq: FakeGroq
) -> None:
    client, bodies = fake_groq(
        lambda texts: {"answers": [{"id": 1, "topic": "TOP_UP", "confidence": 0.8}]}
    )
    clf = llm.LlmClassifier(client, "system", DiskCache(tmp_path), calibration=([0, 1], [0, 0.5]))
    preds = clf.predict(["top up failed", "top up again"])
    assert [p.topic for p in preds] == ["TOP_UP", "TOP_UP"]
    assert preds[0].confidence == pytest.approx(0.4)
    assert preds[0].model_name == "llm" and preds[0].model_version == clf.version
    assert len(bodies) == 2 and bodies[0]["model"] == llm.MODEL_ID
    clf.predict(["top up failed"])
    assert len(bodies) == 2  # served from the cache


def test_predict_without_cache_or_calibration(fake_groq: FakeGroq) -> None:
    client, _ = fake_groq(lambda t: {"answers": [{"id": 1, "topic": "REFUNDS", "confidence": 0.3}]})
    pred = llm.LlmClassifier(client, "system").predict(["refund?"])[0]
    assert pred.confidence == pytest.approx(0.3)


def test_predict_raises_without_a_valid_answer(fake_groq: FakeGroq) -> None:
    client, _ = fake_groq(lambda t: {"answers": []})
    with pytest.raises(LlmError, match="no valid answer"):
        llm.LlmClassifier(client, "system").predict(["hello"])
