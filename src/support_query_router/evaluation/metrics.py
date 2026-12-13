"""Evaluation metrics: classification, calibration (ECE), routing, threshold rule, bootstrap."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from sklearn.metrics import (  # type: ignore[import-untyped]
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
)

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]
IntArray = npt.NDArray[np.int64]

ECE_BINS = 15
TARGET_PRECISION = 0.97
MIN_ROUTED = 50


# --- classification -------------------------------------------------------------------------


@dataclass(frozen=True)
class TopicScore:
    topic: str
    support: int
    precision: float
    recall: float
    f1: float


def measured_labels(y_true: Sequence[str]) -> list[str]:
    """Topics with at least one true row, sorted. Macro-F1 is averaged over these only."""
    return sorted(set(y_true))


def accuracy(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
    return float(accuracy_score(list(y_true), list(y_pred)))


def macro_f1(y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str]) -> float:
    return float(
        f1_score(list(y_true), list(y_pred), labels=list(labels), average="macro", zero_division=0)
    )


def per_topic(
    y_true: Sequence[str], y_pred: Sequence[str], labels: Sequence[str]
) -> list[TopicScore]:
    p, r, f, s = precision_recall_fscore_support(
        list(y_true), list(y_pred), labels=list(labels), average=None, zero_division=0
    )
    return [
        TopicScore(str(t), int(n), float(pi), float(ri), float(fi))
        for t, pi, ri, fi, n in zip(labels, p, r, f, s, strict=True)
    ]


# --- calibration ----------------------------------------------------------------------------


@dataclass(frozen=True)
class ReliabilityBin:
    lower: float
    upper: float
    count: int
    confidence: float
    accuracy: float


def reliability_bins(
    confidence: npt.ArrayLike, correct: npt.ArrayLike, n_bins: int = ECE_BINS
) -> list[ReliabilityBin]:
    """Equal-width bins on [0, 1]; the last bin includes 1.0."""
    conf = np.asarray(confidence, dtype=np.float64)
    corr = np.asarray(correct, dtype=bool)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, n_bins - 1)
    bins: list[ReliabilityBin] = []
    for b in range(n_bins):
        mask = idx == b
        n = int(mask.sum())
        bins.append(
            ReliabilityBin(
                lower=float(edges[b]),
                upper=float(edges[b + 1]),
                count=n,
                confidence=float(conf[mask].mean()) if n else 0.0,
                accuracy=float(corr[mask].mean()) if n else 0.0,
            )
        )
    return bins


def ece(confidence: npt.ArrayLike, correct: npt.ArrayLike, n_bins: int = ECE_BINS) -> float:
    """Expected calibration error: sum over bins of |accuracy - confidence| * bin share."""
    conf = np.asarray(confidence, dtype=np.float64)
    if conf.size == 0:
        return 0.0
    bins = reliability_bins(conf, correct, n_bins)
    return float(sum(b.count * abs(b.accuracy - b.confidence) for b in bins) / conf.size)


# --- routing and the threshold rule (SPEC R6.5, R6.6) ---------------------------------------


@dataclass(frozen=True)
class RoutingStats:
    threshold: float
    n: int
    routed: int
    routed_correct: int

    @property
    def coverage(self) -> float:
        return self.routed / self.n if self.n else 0.0

    @property
    def fallback_rate(self) -> float:
        return 1.0 - self.coverage if self.n else 0.0

    @property
    def precision(self) -> float:
        return self.routed_correct / self.routed if self.routed else float("nan")


def _routable_mask(n: int, routable: npt.ArrayLike | None) -> BoolArray:
    if routable is None:
        return np.ones(n, dtype=bool)
    mask = np.asarray(routable, dtype=bool)
    if mask.shape != (n,):
        raise ValueError("routable must have one entry per row")
    return mask


def routing_stats(
    confidence: npt.ArrayLike,
    correct: npt.ArrayLike,
    threshold: float,
    routable: npt.ArrayLike | None = None,
) -> RoutingStats:
    """R6.6: `routed = routable and confidence >= threshold`, where `routable` is False for
    rows predicted OUT_OF_SCOPE (R4.2). Out-of-scope rows must arrive as incorrect, so they
    count as wrong whenever they are routed (R6.5)."""
    conf = np.asarray(confidence, dtype=np.float64)
    corr = np.asarray(correct, dtype=bool)
    routed = _routable_mask(conf.size, routable) & (conf >= threshold)
    return RoutingStats(
        threshold=float(threshold),
        n=int(conf.size),
        routed=int(routed.sum()),
        routed_correct=int((routed & corr).sum()),
    )


def best_supported(
    confidence: npt.ArrayLike,
    correct: npt.ArrayLike,
    min_routed: int = MIN_ROUTED,
    routable: npt.ArrayLike | None = None,
) -> RoutingStats | None:
    """Diagnostic: the threshold with the highest routed precision among those routing at
    least `min_routed` rows (ties: more rows routed). None when no threshold has that support."""
    conf = np.asarray(confidence, dtype=np.float64)
    corr = np.asarray(correct, dtype=bool)
    mask = _routable_mask(conf.size, routable)
    best: RoutingStats | None = None
    for t in np.unique(conf[mask]):
        stats = routing_stats(conf, corr, float(t), mask)
        if stats.routed < min_routed:
            continue
        if best is None or (stats.precision, stats.routed) > (best.precision, best.routed):
            best = stats
    return best


@dataclass(frozen=True)
class ThresholdChoice:
    threshold: float
    qualified: bool
    dev: RoutingStats
    reason: str


def select_threshold(
    confidence: npt.ArrayLike,
    correct: npt.ArrayLike,
    target_precision: float = TARGET_PRECISION,
    min_routed: int = MIN_ROUTED,
    routable: npt.ArrayLike | None = None,
) -> ThresholdChoice:
    """SPEC R6.5 on dev data.

    t is the smallest candidate such that every t' >= t routing at least `min_routed` rows has
    routed precision >= target. Rows with `routable` False (predicted OUT_OF_SCOPE) are never
    routed, whatever t is. Candidates are the confidences of routable rows: the routed set only
    changes at those values, so checking them covers every real t'. The chosen t must itself
    route at least `min_routed` rows (minimum support), otherwise no t qualifies and t = 1.0.
    """
    conf_all = np.asarray(confidence, dtype=np.float64)
    corr_all = np.asarray(correct, dtype=bool)
    mask = _routable_mask(conf_all.size, routable)
    conf, corr = conf_all[mask], corr_all[mask]
    candidates = np.unique(conf)  # ascending
    if candidates.size == 0:
        return ThresholdChoice(
            1.0, False, routing_stats(conf_all, corr_all, 1.0, mask), "no routable dev rows"
        )
    # Rows routed at candidate c are the first n_routed(c) rows in descending confidence order.
    cum_correct = np.cumsum(corr[np.argsort(-conf, kind="stable")])
    n_routed = conf.size - np.searchsorted(np.sort(conf), candidates, side="left")
    n_correct = np.where(n_routed > 0, cum_correct[np.maximum(n_routed - 1, 0)], 0)
    precision = np.where(n_routed > 0, n_correct / np.maximum(n_routed, 1), 1.0)
    bad = (n_routed >= min_routed) & (precision < target_precision)
    start = int(np.flatnonzero(bad).max()) + 1 if bad.any() else 0
    if start >= candidates.size or n_routed[start] < min_routed:
        return ThresholdChoice(
            1.0,
            False,
            routing_stats(conf_all, corr_all, 1.0, mask),
            f"no threshold routes >= {min_routed} dev rows at precision >= {target_precision}",
        )
    t = float(candidates[start])
    return ThresholdChoice(
        t, True, routing_stats(conf_all, corr_all, t, mask), "R6.5 rule satisfied"
    )


# --- bootstrap ------------------------------------------------------------------------------


@dataclass(frozen=True)
class Interval:
    estimate: float
    lower: float
    upper: float


def bootstrap_ci(
    n: int,
    statistic: Callable[[IntArray], float],
    n_resamples: int = 1000,
    seed: int = 42,
    level: float = 0.95,
) -> Interval:
    """Percentile bootstrap over row indices; `statistic` gets an index array of length n."""
    if n == 0:
        return Interval(float("nan"), float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    full = statistic(np.arange(n, dtype=np.int64))
    stats = np.array(
        [statistic(rng.integers(0, n, size=n, dtype=np.int64)) for _ in range(n_resamples)]
    )
    stats = stats[~np.isnan(stats)]
    if stats.size == 0:
        return Interval(full, float("nan"), float("nan"))
    alpha = (1.0 - level) / 2.0
    lo, hi = np.quantile(stats, [alpha, 1.0 - alpha])
    return Interval(float(full), float(lo), float(hi))
