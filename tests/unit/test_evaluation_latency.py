from collections.abc import Sequence

import pytest

from support_query_router.evaluation.latency import bench


def test_bench_counts_calls_and_orders_percentiles() -> None:
    calls: list[int] = []

    def predict(texts: Sequence[str]) -> None:
        calls.append(len(texts))

    result = bench(predict, ["a", "b"], n_single=10, n_batches=3, batch_size=4, warmup=2)
    assert calls.count(1) == 12 and calls.count(4) == 3
    assert 0 <= result.single_p50_ms <= result.single_p95_ms
    assert result.batch_p50_per_query_ms == pytest.approx(result.batch_p50_ms / 4)
    with pytest.raises(ValueError, match="at least one text"):
        bench(predict, [])
