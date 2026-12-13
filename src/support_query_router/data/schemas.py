"""Pandera schemas for every stage boundary (SPEC R5.7).

`b77_schema` / `processed_schema` serve the default v1.1 pipeline; `bitext_schema` /
`eval_set_schema` serve the legacy airline pipeline.

`validate` raises SchemaViolation whose message names each broken rule and the ids of the
offending rows, so a failing DVC stage says exactly what to fix.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import pandas as pd  # type: ignore[import-untyped]
import pandera.pandas as pa

from support_query_router.data.taxonomy import Taxonomy

BITEXT_SPLITS = ("bitext_train", "bitext_val", "bitext_test")
EVAL_SPLITS = ("realworld_dev", "realworld_test", "oos_dev", "oos_test")
B77_SPLITS = ("b77_train", "b77_val", "realworld_dev", "realworld_test")
OOS_SPLITS = ("oos_train", "oos_dev", "oos_test")
V11_SPLITS = B77_SPLITS + OOS_SPLITS
PROCESSED_COLUMNS = [
    "id",
    "text",
    "text_norm",
    "intent",
    "topic",
    "source",
    "label_source",
    "split",
    "cluster_id",
]
LABEL_SOURCES = ("dataset_map", "jury_consensus")
MAX_IDS_IN_MESSAGE = 20


class SchemaViolation(ValueError):
    """A dataframe broke a stage-boundary schema."""


def _text_column(max_chars: int) -> pa.Column:
    return pa.Column(
        str,
        checks=[
            pa.Check(lambda s: s.str.strip().str.len() > 0, name="text_non_empty"),
            pa.Check(lambda s: s.str.len() <= max_chars, name=f"text_max_{max_chars}_chars"),
        ],
        nullable=False,
    )


def _isin(values: Iterable[str], name: str) -> pa.Check:
    allowed = sorted(values)
    return pa.Check(lambda s: s.isin(allowed), name=name, error=f"{name}: allowed {allowed}")


def _id_column() -> pa.Column:
    return pa.Column(str, unique=True, nullable=False, checks=pa.Check.str_length(min_value=1))


def _topic_matches_intent(taxonomy: Taxonomy) -> pa.Check:
    mapping = taxonomy.intent_to_topic
    return pa.Check(
        lambda df: df["intent"].map(mapping) == df["topic"], name="topic_matches_intent"
    )


def bitext_schema(
    taxonomy: Taxonomy, max_chars: int, *, deduped: bool = False, split: bool = False
) -> pa.DataFrameSchema:
    """Bitext rows after map_taxonomy; `deduped` adds text_norm/cluster_id, `split` adds split."""
    columns: dict[str, pa.Column] = {
        "id": _id_column(),
        "text": _text_column(max_chars),
        "intent": pa.Column(str, _isin(list(taxonomy.intents), "intent_in_taxonomy")),
        "topic": pa.Column(str, _isin(list(taxonomy.topics), "topic_in_taxonomy")),
        "source": pa.Column(str, pa.Check.eq("bitext", name="source_is_bitext")),
    }
    if deduped:
        columns["text_norm"] = pa.Column(str, unique=True)
        columns["cluster_id"] = pa.Column(str, pa.Check.str_length(min_value=1))
    if split:
        columns["split"] = pa.Column(str, _isin(list(BITEXT_SPLITS), "split_valid"))
    return pa.DataFrameSchema(columns, checks=[_topic_matches_intent(taxonomy)], strict=False)


def eval_set_schema(
    taxonomy: Taxonomy, max_chars: int, splits: Iterable[str] = EVAL_SPLITS
) -> pa.DataFrameSchema:
    """Real-world and out-of-scope rows. topic is null exactly when the split is oos_*."""
    return pa.DataFrameSchema(
        {
            "id": _id_column(),
            "text": _text_column(max_chars),
            "topic": pa.Column(
                str,
                _isin(list(taxonomy.topics), "topic_in_taxonomy"),
                nullable=True,
            ),
            "source": pa.Column(str, _isin(["clinc150", "tweets"], "source_known")),
            "label_source": pa.Column(str, _isin(list(LABEL_SOURCES), "label_source_valid")),
            "split": pa.Column(str, _isin(list(splits), "split_valid")),
            "original_label": pa.Column(str, nullable=True),
        },
        checks=[
            pa.Check(
                lambda df: df["topic"].isna() == df["split"].str.startswith("oos_"),
                name="topic_null_iff_oos",
            )
        ],
        strict=True,
    )


def b77_schema(taxonomy: Taxonomy, max_chars: int, *, deduped: bool = False) -> pa.DataFrameSchema:
    """Banking77 rows after map_taxonomy; `deduped` adds text_norm and cluster_id."""
    columns: dict[str, pa.Column] = {
        "id": _id_column(),
        "text": _text_column(max_chars),
        "intent": pa.Column(str, _isin(list(taxonomy.intents), "intent_in_taxonomy")),
        "topic": pa.Column(str, _isin(list(taxonomy.topics), "topic_in_taxonomy")),
        "source": pa.Column(str, pa.Check.eq("banking77", name="source_is_banking77")),
        "b77_split": pa.Column(str, _isin(["train", "test"], "b77_split_valid")),
    }
    if deduped:
        columns["text_norm"] = pa.Column(str, unique=True)
        columns["cluster_id"] = pa.Column(str, pa.Check.str_length(min_value=1))
    return pa.DataFrameSchema(columns, checks=[_topic_matches_intent(taxonomy)], strict=True)


def processed_schema(
    taxonomy: Taxonomy, max_chars: int, splits: Iterable[str] = V11_SPLITS
) -> pa.DataFrameSchema:
    """Every v1.1 output split (SPEC 5.3).

    topic is the reserved OUT_OF_SCOPE label exactly on oos_* rows; Banking77 rows carry the
    taxonomy topic of their intent; CLINC150 rows appear only in oos_* splits.
    """
    if taxonomy.out_of_scope is None:
        raise ValueError("the v1.1 taxonomy must define the reserved out_of_scope label")
    oos_label = taxonomy.out_of_scope
    mapping = taxonomy.intent_to_topic

    def _b77_topic_matches(df: pd.DataFrame) -> pd.Series:
        b77 = df["source"] == "banking77"
        return ~b77 | (df["intent"].map(mapping) == df["topic"])

    return pa.DataFrameSchema(
        {
            "id": _id_column(),
            "text": _text_column(max_chars),
            "text_norm": pa.Column(str, pa.Check.str_length(min_value=1)),
            "intent": pa.Column(str, pa.Check.str_length(min_value=1)),
            "topic": pa.Column(str, _isin(list(taxonomy.labels), "label_in_taxonomy")),
            "source": pa.Column(str, _isin(["banking77", "clinc150"], "source_known")),
            "label_source": pa.Column(str, _isin(list(LABEL_SOURCES), "label_source_valid")),
            "split": pa.Column(str, _isin(list(splits), "split_valid")),
            "cluster_id": pa.Column(str, pa.Check.str_length(min_value=1)),
        },
        checks=[
            pa.Check(
                lambda df: (df["topic"] == oos_label) == df["split"].str.startswith("oos_"),
                name="out_of_scope_iff_oos_split",
            ),
            pa.Check(_b77_topic_matches, name="banking77_topic_matches_intent"),
            pa.Check(
                lambda df: (df["source"] == "clinc150") <= df["split"].str.startswith("oos_"),
                name="clinc150_only_in_oos_splits",
            ),
        ],
        strict=True,
        ordered=True,
    )


def _offending_ids(df: pd.DataFrame, index_values: Iterable[Any]) -> list[str]:
    ids: list[str] = []
    for value in index_values:
        if value is None or (isinstance(value, float) and value != value):
            continue
        if value in df.index:
            ids.append(str(df.at[value, "id"]) if "id" in df.columns else str(value))
    return sorted(set(ids))


def format_failures(df: pd.DataFrame, failure_cases: pd.DataFrame, stage: str) -> str:
    """One line per broken rule, with up to MAX_IDS_IN_MESSAGE offending row ids."""
    lines = [f"schema check failed at stage '{stage}':"]
    cases_all = failure_cases.copy()
    frame_level = cases_all["schema_context"] == "DataFrameSchema"
    cases_all["rule"] = [
        str(check) if frame or column is None or column != column else f"{column}: {check}"
        for frame, column, check in zip(
            frame_level, cases_all["column"], cases_all["check"], strict=True
        )
    ]
    for rule, cases in cases_all.groupby("rule", sort=True):
        ids = _offending_ids(df, cases["index"].tolist())
        shown = ", ".join(ids[:MAX_IDS_IN_MESSAGE])
        more = f" (+{len(ids) - MAX_IDS_IN_MESSAGE} more)" if len(ids) > MAX_IDS_IN_MESSAGE else ""
        detail = f"ids [{shown}]{more}" if ids else f"cases {cases['failure_case'].tolist()[:5]}"
        lines.append(f"  - rule {rule}: {len(cases)} failure(s); {detail}")
    return "\n".join(lines)


def validate(df: pd.DataFrame, schema: pa.DataFrameSchema, stage: str) -> pd.DataFrame:
    """Validate lazily so every broken rule is reported at once."""
    frame = df.reset_index(drop=True)
    try:
        return schema.validate(frame, lazy=True)
    except pa.errors.SchemaErrors as exc:
        raise SchemaViolation(format_failures(frame, exc.failure_cases, stage)) from None
