"""CLINC150 out-of-scope sets: oos_train, oos_dev, oos_test (SPEC v1.2 5.3, ADR 0015, 0017).

`configs/label_maps/clinc_oos.yaml` sorts every CLINC intent into exactly one bucket:
the `oos_label` (CLINC's own out-of-scope class), `excluded` (banking, credit cards and
other intents that overlap the Banking77 topics; never used) or `included` (non-banking
in-domain intents whose train rows are extra OUT_OF_SCOPE training examples).

SPEC R5.13: a seeded draw holds out whole `included` intents (at least one per domain).
Their rows never reach oos_train; oos_dev gets CLINC `oos` val rows, then the held-out
intents' val rows, then a seeded sample of their train rows, sized so that oos_dev's share
of the dev mixture matches the test mixture's out-of-scope share. The test sets enter that
calculation only as integer row counts (`dev_oos_target`).
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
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


def draw_heldout_intents(
    included: Mapping[str, Sequence[str]], per_domain: int, seed: int
) -> dict[str, tuple[str, ...]]:
    """`per_domain` whole intents from every `included` domain, drawn with a fixed seed.

    Domains and intents are sorted first, so the draw does not depend on YAML order. Each
    domain's intents are permuted once and the first `per_domain` are taken, so a larger
    `per_domain` keeps the intents of a smaller one (nested draws)."""
    if per_domain < 1:
        raise ValueError(f"per_domain must be at least 1, got {per_domain}")
    rng = np.random.default_rng(seed)
    out: dict[str, tuple[str, ...]] = {}
    for domain in sorted(included):
        intents = sorted(included[domain])
        if per_domain > len(intents):
            raise ValueError(
                f"domain {domain!r} has {len(intents)} intents, fewer than per_domain={per_domain}"
            )
        order = rng.permutation(len(intents))
        out[domain] = tuple(intents[int(i)] for i in order[:per_domain])
    return out


def oos_share(oos_rows: int, in_scope_rows: int) -> float:
    """Out-of-scope share of a mixture: oos / (in-scope + oos); 0.0 for an empty mixture."""
    total = oos_rows + in_scope_rows
    return oos_rows / total if total else 0.0


@dataclass(frozen=True)
class DevShareTarget:
    """oos_dev sizes whose dev-mixture share is within tolerance of the test share."""

    test_share: float
    tolerance: float
    low: int
    high: int
    target: int


def _row_count(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int row count, got {type(value).__name__}")
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")
    return value


def dev_oos_target(
    *, realworld_dev_rows: int, realworld_test_rows: int, oos_test_rows: int, tolerance: float
) -> DevShareTarget:
    """How many oos_dev rows make oos_dev / (realworld_dev + oos_dev) match
    oos_test / (realworld_test + oos_test) within `tolerance` (SPEC R5.13).

    Takes plain integer row counts only (a DataFrame, Series, float or bool is a TypeError),
    so no text, label or prediction of a frozen test set can enter the calculation.
    `target` is the size whose share is closest to the test share (ties: the smaller)."""
    dev = _row_count("realworld_dev_rows", realworld_dev_rows)
    rw_test = _row_count("realworld_test_rows", realworld_test_rows)
    oos_test = _row_count("oos_test_rows", oos_test_rows)
    if rw_test + oos_test == 0:
        raise ValueError("the test mixture has no rows")
    share = oos_share(oos_test, rw_test)

    def within(n: int) -> bool:
        return abs(oos_share(n, dev) - share) <= tolerance + 1e-12

    if not 0.0 < share + tolerance < 1.0 or dev == 0:
        raise ValueError(f"no oos_dev size reaches test share {share:.4f} with {dev} dev rows")
    low = (
        0
        if share - tolerance <= 0
        else math.ceil((share - tolerance) * dev / (1 - share + tolerance))
    )
    high = math.floor((share + tolerance) * dev / (1 - share - tolerance))
    low, high = max(low - 1, 0), high + 1  # float safety; tightened by the exact check below
    while low <= high and not within(low):
        low += 1
    while high >= low and not within(high):
        high -= 1
    if low > high:
        raise ValueError(f"no oos_dev size reaches test share {share:.4f} with {dev} dev rows")
    exact = share * dev / (1 - share)
    options = sorted({min(max(n, low), high) for n in (math.floor(exact), math.ceil(exact))})
    target = min(options, key=lambda n: (abs(oos_share(n, dev) - share), n))
    return DevShareTarget(test_share=share, tolerance=tolerance, low=low, high=high, target=target)


@dataclass(frozen=True)
class HeldoutDraw:
    """The held-out intents actually used for oos_dev and why (data report, SPEC R5.13)."""

    seed: int
    per_domain_param: int
    per_domain_used: int
    intents: dict[str, tuple[str, ...]]
    reasons: tuple[str, ...]
    target: DevShareTarget

    def intent_list(self) -> list[str]:
        return sorted(i for intents in self.intents.values() for i in intents)


DEV_SOURCES = ("oos_val", "heldout_val", "heldout_train")


def dev_candidates(
    val: pd.DataFrame, train: pd.DataFrame, oos_label: str, heldout: frozenset[str], seed: int
) -> pd.DataFrame:
    """Ordered oos_dev candidates (SPEC R5.13): CLINC `oos` val rows, then the held-out
    intents' val rows (both by id), then the held-out intents' train rows in a seeded random
    order. CLINC test-split rows are never candidates. Adds a `dev_source` column."""
    if oos_label in heldout:
        raise ValueError(f"the oos label {oos_label!r} cannot be a held-out intent")
    parts = [
        val[val["intent"] == oos_label].sort_values("id", kind="stable"),
        val[val["intent"].isin(heldout)].sort_values("id", kind="stable"),
        train[train["intent"].isin(heldout)]
        .sort_values("id", kind="stable")
        .sample(frac=1.0, random_state=seed),
    ]
    return pd.concat(
        [p.assign(dev_source=src) for p, src in zip(parts, DEV_SOURCES, strict=True)],
        ignore_index=True,
    )
