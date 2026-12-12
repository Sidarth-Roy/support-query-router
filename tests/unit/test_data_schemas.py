import pandas as pd
import pytest

from travel_rag_router.data.schemas import (
    SchemaViolation,
    bitext_schema,
    validate,
)
from travel_rag_router.data.taxonomy import Taxonomy

TAX = Taxonomy(topics=("BAGGAGE", "FLIGHT"), intent_to_topic={"bag": "BAGGAGE", "fly": "FLIGHT"})


def _bitext() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": ["b1", "b2", "b3"],
            "text": ["my bag", "book a flight", "lost bag"],
            "intent": ["bag", "fly", "bag"],
            "topic": ["BAGGAGE", "FLIGHT", "BAGGAGE"],
            "source": ["bitext"] * 3,
        }
    )


def test_valid_bitext_passes_all_variants() -> None:
    df = _bitext()
    validate(df, bitext_schema(TAX, 20), "map_taxonomy")
    df["text_norm"] = df["text"]
    df["cluster_id"] = df["id"]
    validate(df, bitext_schema(TAX, 20, deduped=True), "dedupe")
    df["split"] = ["bitext_train", "bitext_val", "bitext_test"]
    out = validate(df, bitext_schema(TAX, 20, deduped=True, split=True), "split")
    assert len(out) == 3


def test_violations_name_rule_and_row_ids() -> None:
    df = _bitext()
    df.loc[1, "id"] = "b1"  # duplicate id
    df.loc[2, "text"] = "   "  # empty text
    df.loc[0, "intent"] = "nope"  # intent not in taxonomy
    with pytest.raises(SchemaViolation) as info:
        validate(df, bitext_schema(TAX, 20), "map_taxonomy")
    message = str(info.value)
    assert "stage 'map_taxonomy'" in message
    assert "rule id: field_uniqueness" in message
    assert "rule text: text_non_empty" in message and "ids [b3]" in message
    assert "rule intent: intent_in_taxonomy" in message
    assert "topic_matches_intent" in message


def test_text_length_and_split_rules() -> None:
    df = _bitext()
    df.loc[1, "text"] = "x" * 21
    df["text_norm"] = df["id"]
    df["cluster_id"] = df["id"]
    df["split"] = ["bitext_train", "bitext_val", "holdout"]
    with pytest.raises(SchemaViolation) as info:
        validate(df, bitext_schema(TAX, 20, deduped=True, split=True), "split")
    message = str(info.value)
    assert "rule text: text_max_20_chars" in message and "ids [b2]" in message
    assert "rule split: split_valid" in message and "ids [b3]" in message


def test_many_offending_ids_are_truncated() -> None:
    n = 25
    df = pd.DataFrame(
        {
            "id": [f"r{i:02d}" for i in range(n)],
            "text": ["ok"] * n,
            "intent": ["bag"] * n,
            "topic": ["FLIGHT"] * n,
            "source": ["bitext"] * n,
        }
    )
    with pytest.raises(SchemaViolation, match=r"\(\+5 more\)"):
        validate(df, bitext_schema(TAX, 20), "x")
