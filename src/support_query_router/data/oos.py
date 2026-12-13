"""CLINC150 out-of-scope sets: oos_train, oos_dev, oos_test (SPEC v1.1 5.3, ADR 0015).

`configs/label_maps/clinc_oos.yaml` sorts every CLINC intent into exactly one bucket:
the `oos_label` (CLINC's own out-of-scope class), `excluded` (banking, credit cards and
other intents that overlap the Banking77 topics; never used) or `included` (non-banking
in-domain intents whose train rows are extra OUT_OF_SCOPE training examples).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any

import pandas as pd  # type: ignore[import-untyped]

from support_query_router.data.realworld import LabelMapError


def _groups(raw: Any, key: str) -> dict[str, tuple[str, ...]]:
    value = raw.get(key)
    if not isinstance(value, dict) or not value:
        raise LabelMapError(f"clinc_oos label map: '{key}' must be a non-empty mapping")
    out: dict[str, tuple[str, ...]] = {}
    for group, names in value.items():
        if not isinstance(names, list) or not names:
            raise LabelMapError(f"clinc_oos label map: {key}.{group} must be a non-empty list")
        if not all(isinstance(n, str) and n for n in names):
            raise LabelMapError(f"clinc_oos label map: {key}.{group} has a non-string name")
        out[str(group)] = tuple(names)
    return out


@dataclass(frozen=True)
class ClincOosMap:
    oos_label: str
    excluded: dict[str, tuple[str, ...]]
    included: dict[str, tuple[str, ...]]

    @property
    def included_intents(self) -> frozenset[str]:
        return frozenset(n for names in self.included.values() for n in names)

    @property
    def excluded_intents(self) -> frozenset[str]:
        return frozenset(n for names in self.excluded.values() for n in names)

    def group_of(self, intent: str) -> str:
        """The `included` group (CLINC domain) of an intent, or 'oos' for the oos label."""
        if intent == self.oos_label:
            return "oos"
        for group, names in self.included.items():
            if intent in names:
                return group
        raise LabelMapError(f"CLINC intent {intent!r} is not an out-of-scope training intent")

    @classmethod
    def parse(cls, raw: Any, label_names: list[str], oos_label: str) -> ClincOosMap:
        """Validate the map against the dataset card's intent names and params' oos label."""
        expected_keys = {"source", "config", "oos_label", "excluded", "included"}
        if not isinstance(raw, dict) or set(raw) != expected_keys:
            raise LabelMapError(f"clinc_oos label map needs exactly: {sorted(expected_keys)}")
        if raw["oos_label"] != oos_label:
            raise LabelMapError(
                f"clinc_oos label map oos_label {raw['oos_label']!r} != params {oos_label!r}"
            )
        excluded, included = _groups(raw, "excluded"), _groups(raw, "included")
        listed = [oos_label]
        listed += [n for names in excluded.values() for n in names]
        listed += [n for names in included.values() for n in names]
        twice = sorted(n for n, k in Counter(listed).items() if k > 1)
        if twice:
            raise LabelMapError(f"CLINC intents listed more than once: {twice}")
        names = set(label_names)
        unknown = sorted(set(listed) - names)
        if unknown:
            raise LabelMapError(f"CLINC intents not in the dataset card: {unknown}")
        missing = sorted(names - set(listed))
        if missing:
            raise LabelMapError(f"CLINC intents in no bucket of the label map: {missing}")
        return cls(oos_label=oos_label, excluded=excluded, included=included)


def clinc_named_rows(df: pd.DataFrame, label_names: list[str], clinc_split: str) -> pd.DataFrame:
    """CLINC rows with stable ids, whitespace-collapsed text and the intent name."""
    return pd.DataFrame(
        {
            "id": [f"clinc-{clinc_split}-{i:05d}" for i in range(len(df))],
            "text": [" ".join(str(t).split()) for t in df["text"]],
            "intent": [label_names[int(label)] for label in df["intent"]],
        }
    )


def capped_sample(df: pd.DataFrame, by: str, cap: int, seed: int) -> pd.DataFrame:
    """At most `cap` rows per value of `by`, sampled with a fixed seed; output sorted by id."""
    parts = [
        group.sample(n=min(cap, len(group)), random_state=seed)
        for _, group in df.groupby(by, sort=True)
    ]
    if not parts:
        return df.iloc[0:0]
    return pd.concat(parts).sort_values("id", kind="stable").reset_index(drop=True)
