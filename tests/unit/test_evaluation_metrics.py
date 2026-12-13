import math

import numpy as np
import pytest

from support_query_router.evaluation import metrics as m


def test_ece_zero_when_confidence_matches_accuracy() -> None:
    conf = np.array([0.8] * 10)
    correct = np.array([True] * 8 + [False] * 2)
    assert m.ece(conf, correct) == pytest.approx(0.0)


def test_ece_hand_computed_two_bins() -> None:
    # bin of 0.9 confidence with 50% accuracy, bin of 0.1 confidence with 0% accuracy
    conf = np.array([0.9, 0.9, 0.1, 0.1])
    correct = np.array([True, False, False, False])
    assert m.ece(conf, correct) == pytest.approx(0.5 * 0.4 + 0.5 * 0.1)
    assert m.ece(np.array([]), np.array([], dtype=bool)) == 0.0


def test_reliability_bins_edges_and_counts() -> None:
    bins = m.reliability_bins([0.0, 1.0, 0.5], [True, True, False], n_bins=2)
    assert [b.count for b in bins] == [2, 1]  # 0.5 falls in the first bin (right-closed)
    assert bins[1].accuracy == 1.0 and bins[1].upper == 1.0


def test_routing_stats() -> None:
    s = m.routing_stats([0.9, 0.8, 0.2, 0.95], [True, False, True, True], 0.8)
    assert (s.n, s.routed, s.routed_correct) == (4, 3, 2)
    assert s.precision == pytest.approx(2 / 3) and s.coverage == 0.75
    assert s.fallback_rate == pytest.approx(0.25)
    empty = m.routing_stats([0.1], [True], 0.5)
    assert math.isnan(empty.precision)
    assert m.routing_stats([], [], 0.5).fallback_rate == 0.0


def _ranked(n_good_top: int, n_bad: int, n_good_low: int) -> tuple[np.ndarray, np.ndarray]:
    """Distinct confidences: a block of correct rows on top, wrong rows, then correct rows."""
    correct = np.array([True] * n_good_top + [False] * n_bad + [True] * n_good_low)
    conf = np.linspace(0.99, 0.01, correct.size)
    return conf, correct


def test_threshold_picks_smallest_t_where_every_higher_t_is_precise() -> None:
    conf, correct = _ranked(100, 5, 0)
    choice = m.select_threshold(conf, correct, target_precision=0.97, min_routed=50)
    assert choice.qualified
    # 100 correct then wrongs: routing 102 rows gives 100/102 = 0.980 >= 0.97, 104 gives 0.962
    assert choice.dev.routed == 103 and choice.dev.precision >= 0.97
    assert choice.threshold == pytest.approx(conf[102])


def test_threshold_ignores_imprecise_thresholds_below_min_support() -> None:
    # One wrong row at the very top: precision is 0/1 when 1 row is routed, but thresholds
    # routing < 50 rows have too little support to count; at 50 rows it is 49/50 = 0.98.
    correct = np.array([False] + [True] * 199)
    conf = np.linspace(0.99, 0.01, correct.size)
    choice = m.select_threshold(conf, correct, 0.97, 50)
    assert choice.qualified and choice.dev.routed == 200
    # Three wrong rows on top: at 50 routed rows precision is 47/50 = 0.94 < 0.97, and that
    # t' is above every candidate t that routes more, so no t qualifies.
    correct3 = np.array([False] * 3 + [True] * 197)
    assert not m.select_threshold(conf, correct3, 0.97, 50).qualified


def test_threshold_no_t_qualifies_returns_one() -> None:
    conf, correct = _ranked(10, 60, 10)
    choice = m.select_threshold(conf, correct, 0.97, 50)
    assert not choice.qualified and choice.threshold == 1.0
    assert choice.dev.routed == 0
    # a precise region exists but with fewer than 50 rows: still no t
    conf2, correct2 = _ranked(40, 60, 0)
    assert not m.select_threshold(conf2, correct2, 0.97, 50).qualified
    assert not m.select_threshold([], [], 0.97, 50).qualified


def test_threshold_handles_ties() -> None:
    conf = np.array([0.9] * 60 + [0.5] * 40)
    correct = np.array([True] * 60 + [False] * 40)
    choice = m.select_threshold(conf, correct, 0.97, 50)
    assert choice.threshold == 0.9 and choice.dev.routed == 60


def test_best_supported() -> None:
    conf, correct = _ranked(10, 60, 10)
    best = m.best_supported(conf, correct, 50)
    assert best is not None and best.routed >= 50
    assert m.best_supported(conf[:10], correct[:10], 50) is None


def test_bootstrap_ci_brackets_estimate_and_is_seeded() -> None:
    values = np.random.default_rng(0).random(200)
    stat = lambda idx: float(values[idx].mean())  # noqa: E731
    a = m.bootstrap_ci(200, stat, n_resamples=300, seed=7)
    b = m.bootstrap_ci(200, stat, n_resamples=300, seed=7)
    assert a == b
    assert a.lower < a.estimate < a.upper
    assert a.estimate == pytest.approx(values.mean())
    assert a.upper - a.lower < 0.2
    assert math.isnan(m.bootstrap_ci(0, stat).estimate)
    nan = m.bootstrap_ci(5, lambda idx: float("nan"), n_resamples=10)
    assert math.isnan(nan.lower)


def test_classification_helpers() -> None:
    y_true = ["A", "A", "B", "B"]
    y_pred = ["A", "C", "B", "B"]
    assert m.measured_labels(y_true) == ["A", "B"]
    assert m.accuracy(y_true, y_pred) == 0.75
    # C is a false prediction but not a measured label
    assert m.macro_f1(y_true, y_pred, ["A", "B"]) == pytest.approx((2 / 3 + 1.0) / 2)
    scores = m.per_topic(y_true, y_pred, ["A", "B"])
    assert [(s.topic, s.support) for s in scores] == [("A", 2), ("B", 2)]


def test_rows_predicted_out_of_scope_are_never_routed() -> None:
    """R4.2 / R6.6: a non-routable row stays unrouted at any threshold, even confidence 1.0."""
    conf = np.array([1.0, 0.9, 0.8])
    correct = np.array([True, True, False])
    routable = np.array([False, True, True])
    stats = m.routing_stats(conf, correct, 0.0, routable)
    assert (stats.routed, stats.routed_correct) == (2, 1)
    with pytest.raises(ValueError, match="one entry per row"):
        m.routing_stats(conf, correct, 0.0, routable[:2])


def test_select_threshold_ignores_out_of_scope_predictions() -> None:
    # 60 correct routable rows at 0.9, 40 wrong rows predicted OUT_OF_SCOPE at 0.99:
    # without the mask no t >= 0.9 reaches 0.97 precision; with it, t = 0.9 qualifies.
    conf = np.array([0.9] * 60 + [0.99] * 40)
    correct = np.array([True] * 60 + [False] * 40)
    routable = np.array([True] * 60 + [False] * 40)
    assert not m.select_threshold(conf, correct).qualified
    choice = m.select_threshold(conf, correct, routable=routable)
    assert choice.qualified and choice.threshold == pytest.approx(0.9)
    assert choice.dev.routed == 60 and choice.dev.precision == 1.0
    none = m.select_threshold(conf, correct, routable=np.zeros(100, dtype=bool))
    assert not none.qualified and none.threshold == 1.0 and none.reason == "no routable dev rows"
    best = m.best_supported(conf, correct, routable=routable)
    assert best is not None and best.routed == 60
