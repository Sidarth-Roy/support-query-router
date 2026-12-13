"""Real-world and out-of-scope eval sets of the legacy airline pipeline (T-202), plus the
dataset-card label-name parser shared with the default Banking77 pipeline.

Labels come only from the datasets' own labels through pipelines/airline_v1/label_maps/*.yaml
(label_source = dataset_map). Ambiguous tweet reasons are queued for the LLM jury (T-203);
nothing here calls an LLM.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd  # type: ignore[import-untyped]
import yaml  # type: ignore[import-untyped]

from support_query_router.data.taxonomy import Taxonomy
from support_query_router.data.text_clean import clean_tweet, word_count

DATASET_MAP = "dataset_map"
EVAL_COLUMNS = ["id", "text", "topic", "source", "label_source", "split", "original_label"]
CLINC_SPLIT_NAMES = {"validation": "dev", "test": "test"}


class LabelMapError(ValueError):
    """A label map is malformed or does not match the dataset's labels."""


def parse_class_label_names(
    readme_text: str, config_name: str, feature: str = "intent"
) -> list[str]:
    """Read a dataset card's YAML front matter and return the class names of `feature`.

    The names are returned in label order (index i is the name of integer label i). A card
    with a single `dataset_info` mapping and no `config_name` (e.g. Banking77) is the
    Hugging Face "default" config.
    """
    parts = readme_text.split("---", 2)
    if len(parts) < 3 or parts[0].strip():
        raise LabelMapError("dataset card has no YAML front matter")
    card: Any = yaml.safe_load(parts[1])
    infos = card.get("dataset_info") if isinstance(card, dict) else None
    if isinstance(infos, dict):
        infos = [infos]
    for info in infos or []:
        if info.get("config_name", "default") != config_name:
            continue
        for feat in info.get("features", []):
            if feat.get("name") != feature:
                continue
            names = feat.get("dtype", {}).get("class_label", {}).get("names", {})
            ordered = {int(k): str(v) for k, v in names.items()}
            if sorted(ordered) != list(range(len(ordered))) or not ordered:
                raise LabelMapError(f"class labels of {feature!r} are not 0..n-1")
            return [ordered[i] for i in range(len(ordered))]
    raise LabelMapError(f"no class_label feature {feature!r} for config {config_name!r}")


def _check_topics(mapping: dict[str, str], taxonomy: Taxonomy, where: str) -> None:
    unknown = sorted({t for t in mapping.values() if t not in taxonomy.topics})
    if unknown:
        raise LabelMapError(f"{where}: topics not in the taxonomy: {unknown}")


@dataclass(frozen=True)
class ClincLabelMap:
    to_topic: dict[str, str]
    oos: frozenset[str]

    @classmethod
    def parse(cls, raw: Any, taxonomy: Taxonomy, label_names: list[str]) -> ClincLabelMap:
        if not isinstance(raw, dict) or set(raw) != {"source", "map", "oos"}:
            raise LabelMapError("clinc label map needs exactly: source, map, oos")
        to_topic = {str(k): str(v) for k, v in raw["map"].items()}
        oos = frozenset(str(x) for x in raw["oos"])
        _check_topics(to_topic, taxonomy, "clinc label map")
        overlap = sorted(oos & to_topic.keys())
        if overlap:
            raise LabelMapError(f"clinc intents both mapped and oos: {overlap}")
        unknown = sorted((oos | to_topic.keys()) - set(label_names))
        if unknown:
            raise LabelMapError(f"clinc intents not in the dataset card: {unknown}")
        return cls(to_topic=to_topic, oos=oos)


@dataclass(frozen=True)
class TweetLabelMap:
    to_topic: dict[str, str]
    ambiguous: frozenset[str]
    excluded: frozenset[str | None]

    @classmethod
    def parse(cls, raw: Any, taxonomy: Taxonomy) -> TweetLabelMap:
        if not isinstance(raw, dict) or set(raw) != {"source", "map", "ambiguous", "excluded"}:
            raise LabelMapError("tweet label map needs exactly: source, map, ambiguous, excluded")
        to_topic = {str(k): str(v) for k, v in raw["map"].items()}
        ambiguous = frozenset(str(x) for x in raw["ambiguous"])
        excluded = frozenset(None if x is None else str(x) for x in raw["excluded"])
        _check_topics(to_topic, taxonomy, "tweet label map")
        buckets: list[set[str | None]] = [set(to_topic), set(ambiguous), set(excluded)]
        seen: set[str | None] = set()
        for bucket in buckets:
            twice = bucket & seen
            if twice:
                raise LabelMapError(
                    f"tweet reasons in more than one bucket: {sorted(map(str, twice))}"
                )
            seen |= bucket
        return cls(to_topic=to_topic, ambiguous=ambiguous, excluded=excluded)

    def bucket(self, reason: str | None) -> str:
        if reason in self.to_topic:
            return "map"
        if reason in self.ambiguous:
            return "ambiguous"
        if reason in self.excluded:
            return "excluded"
        raise LabelMapError(f"tweet reason {reason!r} is in no bucket of the tweet label map")


def clinc_rows(
    df: pd.DataFrame, label_names: list[str], label_map: ClincLabelMap, clinc_split: str
) -> pd.DataFrame:
    """CLINC rows kept for the eval sets: mapped intents -> realworld_*, oos intents -> oos_*."""
    suffix = CLINC_SPLIT_NAMES[clinc_split]
    rows: list[dict[str, Any]] = []
    for position, (text, label) in enumerate(zip(df["text"], df["intent"], strict=True)):
        name = label_names[int(label)]
        if name in label_map.to_topic:
            topic, split = label_map.to_topic[name], f"realworld_{suffix}"
        elif name in label_map.oos:
            topic, split = None, f"oos_{suffix}"
        else:
            continue
        rows.append(
            {
                "id": f"clinc-{clinc_split}-{position:05d}",
                "text": " ".join(str(text).split()),
                "topic": topic,
                "source": "clinc150",
                "label_source": DATASET_MAP,
                "split": split,
                "original_label": name,
            }
        )
    return pd.DataFrame(rows, columns=EVAL_COLUMNS)


@dataclass
class TweetCandidates:
    rows: pd.DataFrame  # columns: id, text, topic, original_label, bucket
    stats: dict[str, int]


def _reason(value: Any) -> str | None:
    return None if value is None or (isinstance(value, float) and value != value) else str(value)


def tweet_candidates(
    df: pd.DataFrame, label_map: TweetLabelMap, max_chars: int, min_words: int
) -> TweetCandidates:
    """Map, de-conflict and clean tweets; return mapped and ambiguous rows in file order."""
    reasons = [_reason(v) for v in df["negativereason"]]
    buckets = [label_map.bucket(r) for r in reasons]  # fails on an unknown reason
    frame = pd.DataFrame(
        {
            "tweet_id": df["tweet_id"].astype(str).tolist(),
            "raw_text": df["text"].astype(str).tolist(),
            "original_label": reasons,
            "bucket": buckets,
        }
    )
    stats: dict[str, int] = {"tweets_in_file": len(frame)}
    labels_per_id = frame.groupby("tweet_id", sort=False)["original_label"].agg(
        lambda s: s.fillna("<none>").nunique()
    )
    conflicting = set(labels_per_id[labels_per_id > 1].index)
    stats["tweets_ids_with_conflicting_reasons_dropped"] = len(conflicting)
    frame = frame[~frame["tweet_id"].isin(conflicting)]
    repeated = frame["tweet_id"].duplicated(keep="first")
    stats["tweets_repeated_rows_dropped"] = int(repeated.sum())
    frame = frame[~repeated]
    stats["tweets_excluded_by_label_map"] = int((frame["bucket"] == "excluded").sum())
    frame = frame[frame["bucket"] != "excluded"].copy()
    frame["text"] = [clean_tweet(t, max_chars) for t in frame["raw_text"]]
    short = frame["text"].map(word_count) < min_words
    stats[f"tweets_under_{min_words}_words_dropped"] = int(short.sum())
    frame = frame[~short]
    frame["topic"] = [
        label_map.to_topic.get(r) if r is not None else None for r in frame["original_label"]
    ]
    frame["id"] = "tweet-" + frame["tweet_id"]
    columns = ["id", "text", "topic", "original_label", "bucket"]
    return TweetCandidates(rows=frame[columns].reset_index(drop=True), stats=stats)
