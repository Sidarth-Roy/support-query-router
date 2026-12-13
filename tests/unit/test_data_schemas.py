import pandas as pd
import pytest

from support_query_router.data.schemas import (
    SchemaViolation,
    bitext_schema,
    eval_set_schema,
    validate,
)
from support_query_router.data.taxonomy import Taxonomy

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


def _eval() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": ["e1", "e2"],
            "text": ["lost my bag", "what plug do i need"],
            "topic": ["BAGGAGE", None],
            "source": ["tweets", "clinc150"],
            "label_source": ["dataset_map", "dataset_map"],
            "split": ["realworld_dev", "oos_test"],
            "original_label": ["Lost Luggage", "plug_type"],
        }
    ).astype({"topic": "object"})


def test_eval_schema_accepts_null_topic_only_for_oos() -> None:
    validate(_eval(), eval_set_schema(TAX, 512), "build_eval_sets")
    bad = _eval()
    bad.loc[0, "topic"] = None
    bad.loc[1, "label_source"] = "guess"
    with pytest.raises(SchemaViolation) as info:
        validate(bad, eval_set_schema(TAX, 512), "build_eval_sets")
    message = str(info.value)
    assert "topic_null_iff_oos" in message and "e1" in message
    assert "label_source_valid" in message


def test_missing_column_is_reported() -> None:
    bad = _eval().drop(columns=["source"])
    with pytest.raises(SchemaViolation, match="source"):
        validate(bad, eval_set_schema(TAX, 512), "build_eval_sets")


def _v11_tax() -> Taxonomy:
    return Taxonomy(
        topics=("BAGGAGE", "FLIGHT"),
        intent_to_topic={"bag": "BAGGAGE", "fly": "FLIGHT"},
        out_of_scope="OUT_OF_SCOPE",
    )


def _processed() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": ["b1", "b2", "c1"],
            "text": ["my bag", "book a flight", "play music"],
            "text_norm": ["my bag", "book a flight", "play music"],
            "intent": ["bag", "fly", "play_music"],
            "topic": ["BAGGAGE", "FLIGHT", "OUT_OF_SCOPE"],
            "source": ["banking77", "banking77", "clinc150"],
            "label_source": ["dataset_map"] * 3,
            "split": ["b77_train", "realworld_test", "oos_train"],
            "cluster_id": ["b1", "b2", "c1"],
        }
    )


def test_processed_schema_accepts_valid_rows_and_names_each_broken_rule() -> None:
    from support_query_router.data.schemas import processed_schema

    validate(_processed(), processed_schema(_v11_tax(), 20), "split")
    bad = _processed()
    bad.loc[0, "topic"] = "FLIGHT"  # topic does not match the intent
    bad.loc[1, "split"] = "oos_test"  # a banking topic in an oos split
    bad.loc[2, "split"] = "b77_val"  # CLINC row outside the oos splits
    with pytest.raises(SchemaViolation) as err:
        validate(bad, processed_schema(_v11_tax(), 20), "split")
    message = str(err.value)
    assert "banking77_topic_matches_intent" in message
    assert "out_of_scope_iff_oos_split" in message
    assert "clinc150_only_in_oos_splits" in message
    with pytest.raises(ValueError, match="reserved out_of_scope"):
        processed_schema(TAX, 20)


def test_b77_schema_checks_split_and_source() -> None:
    from support_query_router.data.schemas import b77_schema

    df = _processed().iloc[:2].drop(columns=["text_norm", "label_source", "split", "cluster_id"])
    df["b77_split"] = ["train", "test"]
    validate(df, b77_schema(_v11_tax(), 20), "map_taxonomy")
    df.loc[1, "b77_split"] = "validation"
    with pytest.raises(SchemaViolation, match=r"b77_split_valid.*b2"):
        validate(df, b77_schema(_v11_tax(), 20), "map_taxonomy")
