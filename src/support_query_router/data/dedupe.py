"""Exact dedupe and MinHash LSH near-duplicate clustering (SPEC R5.6).

A near-duplicate pair is two rows that the LSH index returns as candidates for each other
and whose MinHash-estimated Jaccard similarity is at least the threshold. Clustering and
the cross-split leakage check both use `NearDupIndex.neighbours`, so they agree by design.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import pandas as pd  # type: ignore[import-untyped]
from datasketch import MinHash, MinHashLSH  # type: ignore[import-untyped]

from support_query_router.data.config import DedupeParams


def word_shingles(text_norm: str, size: int) -> set[str]:
    """Word n-gram shingles; texts shorter than `size` words fall back to unigrams."""
    words = text_norm.split()
    if len(words) < size:
        return set(words) or {text_norm}
    return {" ".join(words[i : i + size]) for i in range(len(words) - size + 1)}


def exact_dedupe(df: pd.DataFrame, key: str = "text_norm") -> tuple[pd.DataFrame, int]:
    """Drop rows whose `key` repeats an earlier row; keep the first in the current order."""
    keep = ~df[key].duplicated(keep="first")
    return df.loc[keep].reset_index(drop=True), int((~keep).sum())


def drop_label_conflicts(
    df: pd.DataFrame, key: str = "text_norm", label: str = "topic"
) -> tuple[pd.DataFrame, int]:
    """Drop every row of a `key` group whose rows disagree on `label` (unlearnable text)."""
    conflicting = df.groupby(key)[label].transform("nunique") > 1
    return df.loc[~conflicting].reset_index(drop=True), int(conflicting.sum())


@dataclass
class NearDupIndex:
    lsh: Any
    minhashes: list[Any]
    threshold: float

    def neighbours(self, i: int) -> list[int]:
        """Row positions that are near-duplicates of row i (excluding i), sorted."""
        mine = self.minhashes[i]
        found = (int(j) for j in self.lsh.query(mine) if int(j) != i)
        return sorted(j for j in found if mine.jaccard(self.minhashes[j]) >= self.threshold)

    def pairs(self) -> list[tuple[int, int]]:
        """Every near-duplicate pair (i < j)."""
        return [(i, j) for i in range(len(self.minhashes)) for j in self.neighbours(i) if i < j]


def build_index(texts_norm: Sequence[str], params: DedupeParams, seed: int) -> NearDupIndex:
    """MinHash every text (word shingles) and insert it into an LSH index keyed by position."""
    shingle_bytes = [
        [s.encode("utf-8") for s in sorted(word_shingles(t, params.shingle_size))]
        for t in texts_norm
    ]
    minhashes = MinHash.bulk(shingle_bytes, num_perm=params.num_perm, seed=seed)
    lsh = MinHashLSH(threshold=params.lsh_threshold, num_perm=params.num_perm)
    with lsh.insertion_session() as session:
        for position, minhash in enumerate(minhashes):
            session.insert(position, minhash)
    return NearDupIndex(lsh=lsh, minhashes=list(minhashes), threshold=params.lsh_threshold)


def cluster_labels(index: NearDupIndex, ids: Sequence[str]) -> list[str]:
    """Connected components of near-duplicate pairs; each is named by its first row's id."""
    parent = list(range(len(ids)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j in index.pairs():
        root_i, root_j = find(i), find(j)
        if root_i != root_j:
            parent[max(root_i, root_j)] = min(root_i, root_j)
    return [ids[find(i)] for i in range(len(ids))]


def cross_group_pairs(index: NearDupIndex, groups: Sequence[str]) -> list[tuple[int, int]]:
    """Near-duplicate pairs whose rows sit in different groups (e.g. splits)."""
    return [(i, j) for i, j in index.pairs() if groups[i] != groups[j]]
