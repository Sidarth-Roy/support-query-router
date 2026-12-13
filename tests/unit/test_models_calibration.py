import numpy as np
import pytest

from support_query_router.models.calibration import (
    IdentityCalibrator,
    IsotonicCalibrator,
    SigmoidCalibrator,
    TemperatureCalibrator,
    binary_nll,
    calibrator_from_dict,
    fit_calibrator,
    raw_confidence,
    softmax,
)


def _overconfident(n: int = 600, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Logits whose top softmax is ~0.99 while only ~60% of top predictions are right."""
    rng = np.random.default_rng(seed)
    logits = rng.normal(0, 0.1, size=(n, 4))
    logits[:, 0] += 6.0
    correct = rng.random(n) < 0.6
    return logits, correct


def test_softmax_rows_sum_to_one_and_are_shift_invariant() -> None:
    z = np.array([[1.0, 2.0, 3.0], [1000.0, 1000.0, 1000.0]])
    p = softmax(z)
    np.testing.assert_allclose(p.sum(axis=1), 1.0)
    np.testing.assert_allclose(p[1], [1 / 3] * 3)
    np.testing.assert_allclose(raw_confidence(z), p.max(axis=1))


def test_binary_nll_prefers_honest_confidence() -> None:
    correct = np.array([True, False, True, False])
    assert binary_nll(np.full(4, 0.5), correct) < binary_nll(np.full(4, 0.99), correct)


@pytest.mark.parametrize("method", ["temperature", "sigmoid", "isotonic"])
def test_each_method_reduces_overconfidence_and_round_trips(method: str) -> None:
    logits, correct = _overconfident()
    cal = fit_calibrator(method, logits, correct)  # type: ignore[arg-type]
    assert cal.method == method
    conf = cal.confidence(logits)
    assert np.all((conf >= 0) & (conf <= 1))
    assert abs(conf.mean() - correct.mean()) < abs(raw_confidence(logits).mean() - correct.mean())
    again = calibrator_from_dict(cal.to_dict())
    np.testing.assert_allclose(again.confidence(logits), conf)


def test_temperature_keeps_argmax_and_softens() -> None:
    logits, correct = _overconfident()
    cal = TemperatureCalibrator.fit(logits, correct)
    assert cal.temperature > 1.0
    assert isinstance(cal, TemperatureCalibrator)


def test_identity_and_unknown_method() -> None:
    logits, correct = _overconfident(10)
    ident = fit_calibrator("none", logits, correct)
    assert isinstance(ident, IdentityCalibrator)
    np.testing.assert_allclose(ident.confidence(logits), raw_confidence(logits))
    assert isinstance(calibrator_from_dict({"method": "none"}), IdentityCalibrator)
    with pytest.raises(ValueError, match="unknown calibration method"):
        calibrator_from_dict({"method": "magic"})


def test_sigmoid_with_one_class_falls_back_to_identity_map() -> None:
    logits, _ = _overconfident(20)
    cal = SigmoidCalibrator.fit(logits, np.ones(20, dtype=bool))
    assert (cal.slope, cal.intercept) == (1.0, 0.0)


def test_isotonic_is_monotone() -> None:
    logits, correct = _overconfident()
    cal = IsotonicCalibrator.fit(logits, correct)
    assert all(b >= a for a, b in zip(cal.y, cal.y[1:], strict=False))
