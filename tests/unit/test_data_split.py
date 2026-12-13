from collections import Counter

import pytest

from support_query_router.data.config import DedupeParams, SplitSpec
from support_query_router.data.dedupe import build_index
from support_query_router.data.split import LeakageError, assign_splits, check_no_leakage

SPEC = SplitSpec(n_folds=20, fractions={"train": 0.70, "val": 0.15, "test": 0.15})
DEDUPE = DedupeParams(lsh_threshold=0.9, num_perm=128, shingle_size=3)


def _rows() -> tuple[list[str], list[str]]:
    strata, groups = [], []
    for label in ("a", "b", "c"):
        for g in range(40):
            size = 3 if g % 5 == 0 else 1
            strata += [label] * size
            groups += [f"{label}-{g}"] * size
    return strata, groups


def test_assign_splits_keeps_groups_together_and_hits_ratios() -> None:
    strata, groups = _rows()
    splits = assign_splits(strata, groups, SPEC, seed=42)
    by_group: dict[str, set[str]] = {}
    for g, s in zip(groups, splits, strict=True):
        by_group.setdefault(g, set()).add(s)
    assert all(len(s) == 1 for s in by_group.values())
    counts = Counter(splits)
    assert abs(counts["train"] / len(splits) - 0.70) < 0.05
    assert abs(counts["val"] / len(splits) - 0.15) < 0.05
    for label in ("a", "b", "c"):
        per_label = Counter(s for s, st in zip(splits, strata, strict=True) if st == label)
        assert set(per_label) == {"train", "val", "test"}


def test_assign_splits_is_deterministic() -> None:
    strata, groups = _rows()
    assert assign_splits(strata, groups, SPEC, 42) == assign_splits(strata, groups, SPEC, 42)


def test_assign_splits_rejects_length_mismatch() -> None:
    with pytest.raises(ValueError, match="same length"):
        assign_splits(["a"], [], SPEC, 42)


def test_split_spec_rejects_bad_fractions() -> None:
    with pytest.raises(ValueError, match="whole number"):
        SplitSpec(n_folds=20, fractions={"a": 0.71, "b": 0.29})
    with pytest.raises(ValueError, match="sum to 1"):
        SplitSpec(n_folds=10, fractions={"a": 0.5, "b": 0.4})


TEXTS = [
    "i would like to know my checked baggage allowance for the flight to madrid please",
    "i would like to know my checked baggage allowance for the flight to madrid please now",
    "where do i print the boarding pass for my trip",
]
IDS = ["t0", "t1", "t2"]


def test_check_no_leakage_passes() -> None:
    index = build_index(TEXTS, DEDUPE, 42)
    summary = check_no_leakage(["train", "train", "test"], ["g0", "g0", "g2"], index, IDS)
    assert "0 cross splits" in summary
    assert "1 near-duplicate pairs" in summary


def test_check_no_leakage_fails_on_group_spanning_splits() -> None:
    index = build_index(TEXTS, DEDUPE, 42)
    with pytest.raises(LeakageError, match=r"cluster\(s\) span two splits: \['g0'\]"):
        check_no_leakage(["train", "test", "test"], ["g0", "g0", "g2"], index, IDS)


def test_check_no_leakage_fails_on_near_duplicate_pair_across_splits() -> None:
    index = build_index(TEXTS, DEDUPE, 42)
    with pytest.raises(LeakageError, match=r"\('t0', 't1'\)"):
        check_no_leakage(["train", "test", "test"], ["g0", "g1", "g2"], index, IDS)
