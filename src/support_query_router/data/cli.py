"""Default (SPEC v1.1) pipeline stages, run by dvc.yaml as
`python -m support_query_router.data.cli <stage>`.

Stages (SPEC 5.2): ingest -> map_taxonomy -> dedupe -> validate -> split -> build_eval_sets.
Banking77 gives b77_train / b77_val / realworld_dev (its train split) and realworld_test (its
test split); CLINC150 gives oos_train / oos_dev / oos_test. Paths are relative to the
repository root, where DVC runs the commands. The legacy airline pipeline is
`support_query_router.data.airline_v1.cli`.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pandas as pd  # type: ignore[import-untyped]

from support_query_router.data import config as cfg
from support_query_router.data.config import Params, load_params, raw_path
from support_query_router.data.dedupe import NearDupIndex, build_index, cluster_labels
from support_query_router.data.normalise import normalise_text
from support_query_router.data.oos import ClincOosMap, capped_sample, clinc_named_rows
from support_query_router.data.realworld import DATASET_MAP, parse_class_label_names
from support_query_router.data.reports import eval_sets_report, split_report, write_text
from support_query_router.data.schemas import (
    B77_SPLITS,
    OOS_SPLITS,
    PROCESSED_COLUMNS,
    V11_SPLITS,
    b77_schema,
    processed_schema,
    validate,
)
from support_query_router.data.sources import fetch_source
from support_query_router.data.split import assign_splits, check_no_leakage
from support_query_router.data.taxonomy import OUT_OF_SCOPE, Taxonomy, TaxonomyError, load_taxonomy

B77_MAPPED = cfg.INTERIM_DIR / "b77_mapped.parquet"
B77_DEDUPED = cfg.INTERIM_DIR / "b77_deduped.parquet"
B77_DEDUPE_STATS = cfg.INTERIM_DIR / "b77_dedupe_stats.json"
B77_VALIDATED = cfg.INTERIM_DIR / "b77_validated.parquet"
SPLIT_REPORT = cfg.REPORTS_DIR / "b77_split_report.md"
EVAL_SETS_REPORT = cfg.REPORTS_DIR / "eval_sets_report.md"
OOS_MAP_PATH = cfg.LABEL_MAPS_DIR / "clinc_oos.yaml"


class CoverageError(RuntimeError):
    """An output set breaks the SPEC R5.11 minimum counts."""


def processed_path(name: str) -> Path:
    return cfg.PROCESSED_DIR / f"{name}.parquet"


def write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)


def stage_ingest(params: Params, taxonomy: Taxonomy) -> None:
    for key, source in params.sources.items():
        path = fetch_source(key, source, cfg.RAW_DIR)
        print(f"ingest: {key} -> {path.as_posix()} (sha256 verified, revision {source.revision})")


def _b77_rows(df: pd.DataFrame, names: list[str], split: str, taxonomy: Taxonomy) -> pd.DataFrame:
    intents = [names[int(label)] for label in df["label"]]
    return pd.DataFrame(
        {
            "id": [f"b77-{split}-{i:05d}" for i in range(len(df))],
            "text": [" ".join(str(t).split()) for t in df["text"]],
            "intent": intents,
            "topic": [taxonomy.intent_to_topic.get(i, "") for i in intents],
            "source": "banking77",
            "b77_split": split,
        }
    )


def stage_map_taxonomy(params: Params, taxonomy: Taxonomy) -> None:
    readme = raw_path(params, "b77_readme").read_text(encoding="utf-8")
    names = parse_class_label_names(readme, "default", feature="label")
    taxonomy.check_dataset_intents(names)  # SPEC R4.3: the card's 77 names == taxonomy
    parts = []
    for split in ("train", "test"):
        part = _b77_rows(pd.read_parquet(raw_path(params, f"b77_{split}")), names, split, taxonomy)
        taxonomy.check_dataset_intents(part["intent"])  # every intent occurs in each split
        parts.append(part)
    mapped = validate(
        pd.concat(parts, ignore_index=True),
        b77_schema(taxonomy, params.text.max_chars),
        "map_taxonomy",
    )
    for split, part in zip(("train", "test"), parts, strict=True):
        print(
            f"map_taxonomy: banking77 {split} {len(part)} rows, {part['intent'].nunique()} intents"
        )
    write_parquet(mapped, B77_MAPPED)


def _dedupe_b77(
    mapped: pd.DataFrame, taxonomy: Taxonomy, params: Params
) -> tuple[pd.DataFrame, dict[str, int]]:
    """ADR 0016 rules on Banking77, test rows first so the frozen test split wins every tie."""
    stats: dict[str, int] = {
        "train_rows_in": int((mapped["b77_split"] == "train").sum()),
        "test_rows_in": int((mapped["b77_split"] == "test").sum()),
    }
    df = mapped.assign(text_norm=mapped["text"].map(normalise_text))
    is_intent_name = df["text"].isin(taxonomy.intents)
    stats["intent_name_texts_dropped"] = int(is_intent_name.sum())
    df = df.loc[~is_intent_name]
    order = df["b77_split"].map({"test": 0, "train": 1})
    df = df.assign(_order=order).sort_values(["_order", "id"], kind="stable")
    per_text = df.groupby("text_norm")
    topics, intents = per_text["topic"].nunique(), per_text["intent"].nunique()
    stats["duplicate_groups_with_different_topics_kept_first"] = int((topics > 1).sum())
    stats["duplicate_groups_with_different_intents_same_topic_kept_first"] = int(
        ((intents > 1) & (topics == 1)).sum()
    )
    first_split = per_text["b77_split"].transform("first")
    repeat = df["text_norm"].duplicated(keep="first")
    stats["test_exact_duplicates_dropped"] = int((repeat & (df["b77_split"] == "test")).sum())
    stats["train_rows_equal_to_a_test_row_dropped"] = int(
        (repeat & (df["b77_split"] == "train") & (first_split == "test")).sum()
    )
    stats["train_exact_duplicates_dropped"] = int(
        (repeat & (df["b77_split"] == "train") & (first_split == "train")).sum()
    )
    df = df.loc[~repeat].drop(columns="_order").reset_index(drop=True)

    index = build_index(df["text_norm"].tolist(), params.dedupe, params.seed)
    df["cluster_id"] = cluster_labels(index, df["id"].tolist())
    test_clusters = set(df.loc[df["b77_split"] == "test", "cluster_id"])
    near_test = (df["b77_split"] == "train") & df["cluster_id"].isin(test_clusters)
    stats["train_rows_near_duplicate_of_a_test_row_dropped"] = int(near_test.sum())
    stats["near_duplicate_pairs"] = len(index.pairs())
    df = df.loc[~near_test].sort_values("id", kind="stable").reset_index(drop=True)
    stats["train_rows_out"] = int((df["b77_split"] == "train").sum())
    stats["test_rows_out"] = int((df["b77_split"] == "test").sum())
    stats["clusters"] = int(df["cluster_id"].nunique())
    return df, stats


def stage_dedupe(params: Params, taxonomy: Taxonomy) -> None:
    mapped = pd.read_parquet(B77_MAPPED)
    deduped, stats = _dedupe_b77(mapped, taxonomy, params)
    deduped = validate(deduped, b77_schema(taxonomy, params.text.max_chars, deduped=True), "dedupe")
    print("dedupe: " + json.dumps(stats))
    write_parquet(deduped, B77_DEDUPED)
    write_text(B77_DEDUPE_STATS, json.dumps(stats, indent=2))


def stage_validate(params: Params, taxonomy: Taxonomy) -> None:
    deduped = pd.read_parquet(B77_DEDUPED)
    for split in ("train", "test"):
        taxonomy.check_dataset_intents(deduped.loc[deduped["b77_split"] == split, "intent"])
    schema = b77_schema(taxonomy, params.text.max_chars, deduped=True)
    validated = validate(deduped, schema, "validate")
    print(f"validate: {len(validated)} rows pass the banking77 schema")
    write_parquet(validated, B77_VALIDATED)


def _processed(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(label_source=DATASET_MAP)[PROCESSED_COLUMNS].reset_index(drop=True)


def stage_split(params: Params, taxonomy: Taxonomy) -> None:
    df = pd.read_parquet(B77_VALIDATED)
    stats = json.loads(B77_DEDUPE_STATS.read_text(encoding="utf-8"))
    is_train = (df["b77_split"] == "train").to_numpy()
    train = df.loc[is_train]
    splits = np.full(len(df), "realworld_test", dtype=object)
    splits[is_train] = assign_splits(
        train["intent"].tolist(), train["cluster_id"].tolist(), params.split.b77, params.seed
    )
    df["split"] = splits
    index = build_index(df["text_norm"].tolist(), params.dedupe, params.seed)
    summary = check_no_leakage(
        df["split"].tolist(), df["cluster_id"].tolist(), index, df["id"].tolist()
    )
    print(f"split: {summary}")
    out = validate(
        _processed(df),
        processed_schema(taxonomy, params.text.max_chars, splits=B77_SPLITS),
        "split",
    )
    for name in B77_SPLITS:
        part = out[out["split"] == name].reset_index(drop=True)
        print(f"split: {name} {len(part)} rows")
        write_parquet(part, processed_path(name))
    write_text(SPLIT_REPORT, split_report(out, stats, summary, params, taxonomy.topics))


def _has_neighbour_in(index: NearDupIndex, rows: Sequence[int], targets: set[int]) -> list[bool]:
    return [any(j in targets for j in index.neighbours(i)) for i in rows]


def _build_oos(
    params: Params, oos_map: ClincOosMap, names: list[str], banking: pd.DataFrame
) -> tuple[dict[str, pd.DataFrame], dict[str, int]]:
    """oos_test, then oos_dev, then oos_train; each loses rows that equal or nearly equal a
    row of any Banking77 split or of a set built before it, so no pair crosses splits."""
    stats: dict[str, int] = {}
    named = {
        split: clinc_named_rows(pd.read_parquet(raw_path(params, f"clinc_{split}")), names, split)
        for split in ("train", "validation", "test")
    }
    included = oos_map.included_intents
    candidates = {
        "oos_test": named["test"][named["test"]["intent"] == oos_map.oos_label],
        "oos_dev": named["validation"][named["validation"]["intent"] == oos_map.oos_label],
        "oos_train": named["train"][
            (named["train"]["intent"] == oos_map.oos_label)
            | named["train"]["intent"].isin(included)
        ],
    }
    order = ("oos_test", "oos_dev", "oos_train")
    pool = pd.concat(
        [banking[["id", "text", "text_norm"]]]
        + [
            candidates[n].assign(text_norm=candidates[n]["text"].map(normalise_text)) for n in order
        ],
        ignore_index=True,
    )
    pool["set"] = ["banking"] * len(banking) + [n for n in order for _ in range(len(candidates[n]))]
    index = build_index(pool["text_norm"].tolist(), params.dedupe, params.seed)
    kept_rows = set(np.flatnonzero((pool["set"] == "banking").to_numpy()).tolist())
    kept_norms = set(banking["text_norm"])
    out: dict[str, pd.DataFrame] = {}
    for name in order:
        rows = np.flatnonzero((pool["set"] == name).to_numpy()).tolist()
        stats[f"{name}_candidates"] = len(rows)
        part = pool.iloc[rows].copy()
        part["_row"] = rows
        dup = part["text_norm"].duplicated(keep="first")
        stats[f"{name}_exact_duplicates_dropped"] = int(dup.sum())
        part = part[~dup]
        equal = part["text_norm"].isin(kept_norms)
        stats[f"{name}_equal_to_an_earlier_set_dropped"] = int(equal.sum())
        part = part[~equal]
        near = np.array(_has_neighbour_in(index, part["_row"].tolist(), kept_rows), dtype=bool)
        stats[f"{name}_near_duplicate_of_an_earlier_set_dropped"] = int(near.sum())
        part = part[~near]
        if name == "oos_train":
            is_oos = part["intent"] == oos_map.oos_label
            sampled = capped_sample(part[~is_oos], "intent", params.oos.per_intent_cap, params.seed)
            stats["oos_train_clinc_oos_rows"] = int(is_oos.sum())
            stats["oos_train_in_domain_rows_sampled"] = len(sampled)
            part = pd.concat([part[is_oos], sampled], ignore_index=True)
        part = part.sort_values("id", kind="stable").reset_index(drop=True)
        kept_rows |= set(part["_row"].tolist())
        kept_norms |= set(part["text_norm"])
        out[name] = part.assign(
            topic=OUT_OF_SCOPE,
            source="clinc150",
            label_source=DATASET_MAP,
            split=name,
            cluster_id=part["id"],
        )[PROCESSED_COLUMNS]
        stats[f"{name}_rows_out"] = len(out[name])
    return out, stats


def _check_coverage(sets: dict[str, pd.DataFrame], params: Params, topics: Sequence[str]) -> None:
    cfg_e = params.eval_sets
    problems: list[str] = []
    n_test, n_dev = len(sets["realworld_test"]), len(sets["realworld_dev"])
    if n_test < cfg_e.realworld_test_min_rows:
        problems.append(f"realworld_test has {n_test} rows < {cfg_e.realworld_test_min_rows}")
    if n_dev < cfg_e.realworld_dev_min_rows:
        problems.append(f"realworld_dev has {n_dev} rows < {cfg_e.realworld_dev_min_rows}")
    counts = sets["realworld_test"]["topic"].value_counts()
    thin = [
        f"{t} ({int(counts.get(t, 0))})"
        for t in topics
        if counts.get(t, 0) < cfg_e.min_topic_test_rows
    ]
    if thin:
        problems.append(f"topics under {cfg_e.min_topic_test_rows} realworld_test rows: {thin}")
    if problems:
        raise CoverageError("SPEC R5.11 not met: " + "; ".join(problems))


def stage_build_eval_sets(params: Params, taxonomy: Taxonomy) -> None:
    readme = raw_path(params, "clinc_readme").read_text(encoding="utf-8")
    names = parse_class_label_names(readme, params.oos.clinc_config)
    oos_map = ClincOosMap.parse(cfg.read_yaml(OOS_MAP_PATH), names, params.oos.oos_label)
    sets = {name: pd.read_parquet(processed_path(name)) for name in B77_SPLITS}
    banking = pd.concat(sets.values(), ignore_index=True)
    oos_sets, stats = _build_oos(params, oos_map, names, banking)
    sets |= oos_sets
    _check_coverage(sets, params, taxonomy.topics)

    every = pd.concat([sets[n] for n in V11_SPLITS], ignore_index=True)
    every = validate(every, processed_schema(taxonomy, params.text.max_chars), "build_eval_sets")
    index = build_index(every["text_norm"].tolist(), params.dedupe, params.seed)
    summary = check_no_leakage(
        every["split"].tolist(), every["cluster_id"].tolist(), index, every["id"].tolist()
    )
    print(f"build_eval_sets: all splits {summary}")
    for name in OOS_SPLITS:
        print(f"build_eval_sets: {name} {len(sets[name])} rows")
        write_parquet(sets[name], processed_path(name))
    intent_group = {
        i: oos_map.group_of(i) for i in set(every.loc[every["source"] == "clinc150", "intent"])
    }
    write_text(
        EVAL_SETS_REPORT,
        eval_sets_report(every, stats, summary, params, taxonomy.topics, intent_group),
    )


STAGES: dict[str, Callable[[Params, Taxonomy], None]] = {
    "ingest": stage_ingest,
    "map_taxonomy": stage_map_taxonomy,
    "dedupe": stage_dedupe,
    "validate": stage_validate,
    "split": stage_split,
    "build_eval_sets": stage_build_eval_sets,
}


def load_v11_taxonomy(path: Path = cfg.TAXONOMY_PATH) -> Taxonomy:
    """The default taxonomy: 11 topics, 77 intents and the reserved OUT_OF_SCOPE label (R4.1)."""
    taxonomy = load_taxonomy(path)
    if taxonomy.out_of_scope != OUT_OF_SCOPE:
        raise TaxonomyError(
            f"{path}: out_of_scope must be {OUT_OF_SCOPE!r}, got {taxonomy.out_of_scope!r}"
        )
    return taxonomy


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m support_query_router.data.cli")
    parser.add_argument("stage", choices=list(STAGES))
    parser.add_argument("--params", type=Path, default=cfg.PARAMS_PATH)
    parser.add_argument("--taxonomy", type=Path, default=cfg.TAXONOMY_PATH)
    args = parser.parse_args(argv)
    STAGES[args.stage](load_params(args.params), load_v11_taxonomy(args.taxonomy))
    return 0


if __name__ == "__main__":
    sys.exit(main())
