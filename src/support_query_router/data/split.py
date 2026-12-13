"""Grouped, stratified splits and the leakage checks that guard them (SPEC R5.5, R5.6)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold  # type: ignore[import-untyped]

from support_query_router.data.config import SplitSpec
from support_query_router.data.dedupe import NearDupIndex


class LeakageError(RuntimeError):
    """A near-duplicate cluster or pair spans two splits."""


def assign_splits(
    strata: Sequence[str], groups: Sequence[str], spec: SplitSpec, seed: int
) -> list[str]:
    """Assign each row a split name, keeping every group in one split.

    StratifiedGroupKFold cuts the rows into `n_folds` folds that are balanced per stratum
    and never split a group. Consecutive folds are then handed out to the splits in the
    order of `spec.fractions` (e.g. 14/3/3 of 20 folds for 70/15/15).
    """
    n_rows = len(strata)
    if n_rows != len(groups):
        raise ValueError("strata and groups must have the same length")
    fold_of = np.full(n_rows, -1, dtype=np.int64)
    splitter = StratifiedGroupKFold(n_splits=spec.n_folds, shuffle=True, random_state=seed)
    placeholder = np.zeros((n_rows, 1))
    for fold, (_, test_idx) in enumerate(
        splitter.split(placeholder, np.asarray(strata), np.asarray(groups))
    ):
        fold_of[test_idx] = fold
    split_of_fold: list[str] = []
    for name, count in spec.fold_counts().items():
        split_of_fold.extend([name] * count)
    return [split_of_fold[int(fold)] for fold in fold_of]


def check_no_leakage(
    splits: Sequence[str], groups: Sequence[str], index: NearDupIndex, ids: Sequence[str]
) -> str:
    """Fail if a group spans two splits or a near-duplicate pair crosses splits.

    Returns a one-paragraph summary of what was checked.
    """
    split_by_group: dict[str, set[str]] = {}
    for split, group in zip(splits, groups, strict=True):
        split_by_group.setdefault(group, set()).add(split)
    spanning = sorted(g for g, s in split_by_group.items() if len(s) > 1)
    if spanning:
        raise LeakageError(f"{len(spanning)} cluster(s) span two splits: {spanning[:20]}")
    pairs = index.pairs()
    crossing = [(i, j) for i, j in pairs if splits[i] != splits[j]]
    if crossing:
        shown = [(ids[i], ids[j]) for i, j in crossing[:20]]
        raise LeakageError(f"{len(crossing)} near-duplicate pair(s) cross splits: {shown}")
    return (
        f"leakage check passed: {len(split_by_group)} clusters, none spans two splits; "
        f"{len(pairs)} near-duplicate pairs, 0 cross splits"
    )
