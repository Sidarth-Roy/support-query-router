"""Legacy v1.0 airline pipeline stages (ADR 0014), run by pipelines/airline_v1/dvc.yaml:
`python -m support_query_router.data.airline_v1.cli <stage>`.

Stages: ingest -> map_taxonomy -> dedupe -> validate -> split -> build_eval_sets.
Paths are relative to the repository root, where DVC runs the commands (wdir: ../..).
Not part of the default pipeline; `uv run dvc repro pipelines/airline_v1/dvc.yaml` runs it.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import pandas as pd  # type: ignore[import-untyped]

from support_query_router.data.airline_v1 import config as cfg
from support_query_router.data.airline_v1.config import Params, load_params, raw_path
from support_query_router.data.airline_v1.reports import bitext_split_report, coverage_report
from support_query_router.data.dedupe import (
    build_index,
    cluster_labels,
    cross_group_pairs,
    drop_label_conflicts,
    exact_dedupe,
)
from support_query_router.data.normalise import normalise_text
from support_query_router.data.realworld import (
    DATASET_MAP,
    EVAL_COLUMNS,
    ClincLabelMap,
    TweetLabelMap,
    clinc_rows,
    parse_class_label_names,
    tweet_candidates,
)
from support_query_router.data.reports import write_text
from support_query_router.data.schemas import bitext_schema, eval_set_schema, validate
from support_query_router.data.sources import fetch_source
from support_query_router.data.split import assign_splits, check_no_leakage
from support_query_router.data.taxonomy import Taxonomy, load_taxonomy

BITEXT_MAPPED = cfg.INTERIM_DIR / "bitext_mapped.parquet"
BITEXT_DEDUPED = cfg.INTERIM_DIR / "bitext_deduped.parquet"
BITEXT_DEDUPE_STATS = cfg.INTERIM_DIR / "bitext_dedupe_stats.json"
BITEXT_VALIDATED = cfg.INTERIM_DIR / "bitext_validated.parquet"
JURY_QUEUE = cfg.INTERIM_DIR / "jury_queue.parquet"
SPLIT_REPORT = cfg.REPORTS_DIR / "bitext_split_report.md"
COVERAGE_REPORT = cfg.REPORTS_DIR / "realworld_coverage.md"
EVAL_SETS = ("realworld_dev", "realworld_test", "oos_dev", "oos_test")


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


def _clinc_sets(
    params: Params, taxonomy: Taxonomy, banned: set[str], stats: dict[str, int]
) -> pd.DataFrame:
    readme = raw_path(params, "clinc_readme").read_text(encoding="utf-8")
    names = parse_class_label_names(readme, params.eval_sets.clinc_config)
    label_map = ClincLabelMap.parse(
        cfg.read_yaml(cfg.LABEL_MAPS_DIR / "clinc.yaml"), taxonomy, names
    )
    parts = [
        clinc_rows(pd.read_parquet(raw_path(params, key)), names, label_map, clinc_split)
        for key, clinc_split in (("clinc_validation", "validation"), ("clinc_test", "test"))
    ]
    clinc = pd.concat(parts, ignore_index=True)
    stats["clinc_rows_kept_by_label_map"] = len(clinc)
    clinc["text_norm"] = clinc["text"].map(normalise_text)
    clinc, dropped = exact_dedupe(clinc)
    stats["clinc_exact_duplicates_dropped"] = dropped
    in_bitext = clinc["text_norm"].isin(banned)
    stats["clinc_rows_equal_to_bitext_train_dropped"] = int(in_bitext.sum())
    return clinc[~in_bitext].reset_index(drop=True)


def _tweet_sets(
    params: Params, taxonomy: Taxonomy, banned: set[str], stats: dict[str, int]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    label_map = TweetLabelMap.parse(cfg.read_yaml(cfg.LABEL_MAPS_DIR / "tweets.yaml"), taxonomy)
    raw = pd.read_csv(raw_path(params, "tweets"), dtype={"tweet_id": str})
    cand = tweet_candidates(raw, label_map, params.text.max_chars, params.eval_sets.tweet_min_words)
    stats.update(cand.stats)
    rows = cand.rows
    rows["text_norm"] = rows["text"].map(normalise_text)
    rows, dropped = exact_dedupe(rows)
    stats["tweets_exact_duplicates_dropped"] = dropped
    in_bitext = rows["text_norm"].isin(banned)
    stats["tweets_equal_to_bitext_train_dropped"] = int(in_bitext.sum())
    rows = rows[~in_bitext].reset_index(drop=True)

    index = build_index(rows["text_norm"].tolist(), params.dedupe, params.seed)
    groups = cluster_labels(index, rows["id"].tolist())
    strata = [
        topic if bucket == "map" else f"AMBIGUOUS:{label}"
        for topic, bucket, label in zip(
            rows["topic"], rows["bucket"], rows["original_label"], strict=True
        )
    ]
    splits = assign_splits(strata, groups, params.split.tweets, params.seed)
    summary = check_no_leakage(splits, groups, index, rows["id"].tolist())
    print(f"build_eval_sets: tweets {summary}")
    rows["split"] = splits
    rows["cluster_id"] = groups
    rows["source"] = "tweets"
    rows["label_source"] = DATASET_MAP
    mapped = rows[rows["bucket"] == "map"]
    jury = rows[rows["bucket"] == "ambiguous"]
    jury_cols = ["id", "text", "source", "original_label", "split", "cluster_id"]
    return mapped[EVAL_COLUMNS].reset_index(drop=True), jury[jury_cols].reset_index(drop=True)


def stage_build_eval_sets(params: Params, taxonomy: Taxonomy) -> None:
    train = pd.read_parquet(processed_path("bitext_train"))
    banned = set(train["text_norm"])
    stats: dict[str, int] = {}
    clinc = _clinc_sets(params, taxonomy, banned, stats)
    tweets, jury = _tweet_sets(params, taxonomy, banned, stats)

    all_clinc_index = build_index(clinc["text_norm"].tolist(), params.dedupe, params.seed)
    halves = [s.rsplit("_", 1)[1] for s in clinc["split"]]
    clinc_cross = len(cross_group_pairs(all_clinc_index, halves))

    eval_df = pd.concat([clinc[EVAL_COLUMNS], tweets], ignore_index=True)
    eval_df = eval_df.astype({"topic": "object", "original_label": "object"})
    eval_df = validate(eval_df, eval_set_schema(taxonomy, params.text.max_chars), "build_eval_sets")
    for name in EVAL_SETS:
        part = eval_df[eval_df["split"] == name].reset_index(drop=True)
        print(f"build_eval_sets: {name} {len(part)} rows")
        write_parquet(part, processed_path(name))
    print(f"build_eval_sets: jury_queue {len(jury)} rows")
    write_parquet(jury, JURY_QUEUE)
    report = coverage_report(eval_df, jury, stats, taxonomy.topics, clinc_cross, params)
    write_text(COVERAGE_REPORT, report)


STAGES: dict[str, Callable[[Params, Taxonomy], None]] = {
    "ingest": stage_ingest,
    "map_taxonomy": stage_map_taxonomy,
    "dedupe": stage_dedupe,
    "validate": stage_validate,
    "split": stage_split,
    "build_eval_sets": stage_build_eval_sets,
}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m support_query_router.data.airline_v1.cli")
    parser.add_argument("stage", choices=list(STAGES))
    parser.add_argument("--params", type=Path, default=cfg.PARAMS_PATH)
    parser.add_argument("--taxonomy", type=Path, default=cfg.TAXONOMY_PATH)
    args = parser.parse_args(argv)
    taxonomy = load_taxonomy(args.taxonomy, expected_intents=cfg.EXPECTED_INTENTS)
    STAGES[args.stage](load_params(args.params), taxonomy)
    return 0


if __name__ == "__main__":
    sys.exit(main())
