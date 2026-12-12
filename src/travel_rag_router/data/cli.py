"""Pipeline stages run by dvc.yaml: `python -m travel_rag_router.data.cli <stage>`.

Stages (SPEC 5.2): ingest -> map_taxonomy -> dedupe -> validate -> split.
Paths are relative to the repository root, where DVC runs the commands.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import pandas as pd  # type: ignore[import-untyped]

from travel_rag_router.data import config as cfg
from travel_rag_router.data.config import Params, load_params, raw_path
from travel_rag_router.data.dedupe import (
    build_index,
    cluster_labels,
    drop_label_conflicts,
    exact_dedupe,
)
from travel_rag_router.data.normalise import normalise_text
from travel_rag_router.data.reports import bitext_split_report, write_text
from travel_rag_router.data.schemas import bitext_schema, validate
from travel_rag_router.data.sources import fetch_source
from travel_rag_router.data.split import assign_splits, check_no_leakage
from travel_rag_router.data.taxonomy import Taxonomy, load_taxonomy

BITEXT_MAPPED = cfg.INTERIM_DIR / "bitext_mapped.parquet"
BITEXT_DEDUPED = cfg.INTERIM_DIR / "bitext_deduped.parquet"
BITEXT_DEDUPE_STATS = cfg.INTERIM_DIR / "bitext_dedupe_stats.json"
BITEXT_VALIDATED = cfg.INTERIM_DIR / "bitext_validated.parquet"
SPLIT_REPORT = cfg.REPORTS_DIR / "bitext_split_report.md"


def processed_path(name: str) -> Path:
    return cfg.PROCESSED_DIR / f"{name}.parquet"


def write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)


def stage_ingest(params: Params, taxonomy: Taxonomy) -> None:
    for key, source in params.sources.items():
        path = fetch_source(key, source, cfg.RAW_DIR)
        print(f"ingest: {key} -> {path.as_posix()} (sha256 verified, revision {source.revision})")


def stage_map_taxonomy(params: Params, taxonomy: Taxonomy) -> None:
    raw = pd.read_csv(raw_path(params, "bitext"), dtype=str, keep_default_na=False)
    taxonomy.check_dataset_intents(raw["intent"])
    mapped = pd.DataFrame(
        {
            "id": [f"bitext-{i:05d}" for i in range(len(raw))],
            "text": raw["instruction"].str.strip(),
            "intent": raw["intent"],
            "topic": raw["intent"].map(taxonomy.intent_to_topic),
            "source": "bitext",
            "dataset_category": raw["category"],
        }
    )
    schema = bitext_schema(taxonomy, params.text.max_chars)
    mapped = validate(mapped, schema, "map_taxonomy")
    differs = int((mapped["topic"] != mapped["dataset_category"]).sum())
    print(f"map_taxonomy: {len(mapped)} rows, {mapped['intent'].nunique()} intents")
    print(f"map_taxonomy: {differs} rows where the per-intent topic differs from 'category'")
    write_parquet(mapped, BITEXT_MAPPED)


def stage_dedupe(params: Params, taxonomy: Taxonomy) -> None:
    mapped = pd.read_parquet(BITEXT_MAPPED)
    mapped["text_norm"] = mapped["text"].map(normalise_text)
    per_text = mapped.groupby("text_norm")
    conflicting_topics = int((per_text["topic"].nunique() > 1).sum())
    conflicting_intents = int((per_text["intent"].nunique() > 1).sum()) - conflicting_topics
    is_intent_name = mapped["text"].isin(taxonomy.intents)
    rows_in = len(mapped)
    mapped = mapped.loc[~is_intent_name].reset_index(drop=True)
    mapped, label_conflicts = drop_label_conflicts(mapped)
    deduped, dropped = exact_dedupe(mapped)
    index = build_index(deduped["text_norm"].tolist(), params.dedupe, params.seed)
    deduped["cluster_id"] = cluster_labels(index, deduped["id"].tolist())
    schema = bitext_schema(taxonomy, params.text.max_chars, deduped=True)
    deduped = validate(deduped, schema, "dedupe")
    stats = {
        "rows_in": rows_in,
        "intent_name_texts_dropped": int(is_intent_name.sum()),
        "duplicate_groups_with_different_topics": conflicting_topics,
        "label_conflict_rows_dropped": label_conflicts,
        "duplicate_groups_with_different_intents_same_topic_kept_first": conflicting_intents,
        "exact_duplicates_dropped": dropped,
        "rows_out": len(deduped),
        "near_duplicate_pairs": len(index.pairs()),
        "clusters": int(deduped["cluster_id"].nunique()),
    }
    print("dedupe: " + json.dumps(stats))
    write_parquet(deduped, BITEXT_DEDUPED)
    write_text(BITEXT_DEDUPE_STATS, json.dumps(stats, indent=2))


def stage_validate(params: Params, taxonomy: Taxonomy) -> None:
    deduped = pd.read_parquet(BITEXT_DEDUPED)
    taxonomy.check_dataset_intents(deduped["intent"])
    schema = bitext_schema(taxonomy, params.text.max_chars, deduped=True)
    validated = validate(deduped, schema, "validate")
    print(f"validate: {len(validated)} rows pass the bitext schema")
    write_parquet(validated, BITEXT_VALIDATED)


def stage_split(params: Params, taxonomy: Taxonomy) -> None:
    df = pd.read_parquet(BITEXT_VALIDATED)
    stats = json.loads(BITEXT_DEDUPE_STATS.read_text(encoding="utf-8"))
    ids, groups = df["id"].tolist(), df["cluster_id"].tolist()
    splits = assign_splits(df["intent"].tolist(), groups, params.split.bitext, params.seed)
    df["split"] = splits
    index = build_index(df["text_norm"].tolist(), params.dedupe, params.seed)
    summary = check_no_leakage(splits, groups, index, ids)
    print(f"split: {summary}")
    schema = bitext_schema(taxonomy, params.text.max_chars, deduped=True, split=True)
    df = validate(df, schema, "split")
    for name in params.split.bitext.fractions:
        part = df[df["split"] == name].reset_index(drop=True)
        print(f"split: {name} {len(part)} rows")
        write_parquet(part, processed_path(name))
    write_text(SPLIT_REPORT, bitext_split_report(df, stats, summary, params))


STAGES: dict[str, Callable[[Params, Taxonomy], None]] = {
    "ingest": stage_ingest,
    "map_taxonomy": stage_map_taxonomy,
    "dedupe": stage_dedupe,
    "validate": stage_validate,
    "split": stage_split,
}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m travel_rag_router.data.cli")
    parser.add_argument("stage", choices=list(STAGES))
    parser.add_argument("--params", type=Path, default=cfg.PARAMS_PATH)
    parser.add_argument("--taxonomy", type=Path, default=cfg.TAXONOMY_PATH)
    args = parser.parse_args(argv)
    STAGES[args.stage](load_params(args.params), load_taxonomy(args.taxonomy))
    return 0


if __name__ == "__main__":
    sys.exit(main())
