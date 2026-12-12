"""Latency benchmark: p50/p95 for single queries and batches of 32 (cache off)."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class LatencyResult:
    single_p50_ms: float
    single_p95_ms: float
    batch_size: int
    batch_p50_ms: float
    batch_p95_ms: float
    n_single: int
    n_batches: int

    @property
    def batch_p50_per_query_ms(self) -> float:
        return self.batch_p50_ms / self.batch_size


def _time_ms(fn: Callable[[Sequence[str]], Any], texts: Sequence[str]) -> float:
    start = time.perf_counter()
    fn(texts)
    return (time.perf_counter() - start) * 1000.0


def bench(
    predict: Callable[[Sequence[str]], Any],
    texts: Sequence[str],
    n_single: int = 200,
    n_batches: int = 30,
    batch_size: int = 32,
    warmup: int = 5,
) -> LatencyResult:
    """Time `predict` end to end (embedding included) on texts cycled from `texts`."""
    if not texts:
        raise ValueError("latency bench needs at least one text")
    pool = list(texts)
    for i in range(warmup):
        predict([pool[i % len(pool)]])
    single = [_time_ms(predict, [pool[i % len(pool)]]) for i in range(n_single)]
    batches = [
        _time_ms(predict, [pool[(b * batch_size + j) % len(pool)] for j in range(batch_size)])
        for b in range(n_batches)
    ]
    s50, s95 = np.percentile(single, [50, 95])
    b50, b95 = np.percentile(batches, [50, 95])
    return LatencyResult(
        float(s50), float(s95), batch_size, float(b50), float(b95), n_single, n_batches
    )
