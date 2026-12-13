import numpy as np

from support_query_router.evaluation.calibration_select import choose_calibrator, cv_ece


def test_choose_calibrator_beats_uncalibrated_on_overconfident_scores() -> None:
    rng = np.random.default_rng(1)
    logits = rng.normal(0, 0.2, size=(400, 3))
    logits[:, 0] += 5.0
    correct = rng.random(400) < 0.5
    choice = choose_calibrator(logits, correct, folds=5, seed=42)
    assert set(choice.cv_ece) == {"none", "temperature", "sigmoid", "isotonic"}
    assert choice.method in {"temperature", "sigmoid", "isotonic"}
    assert choice.cv_ece[choice.method] == min(v for k, v in choice.cv_ece.items() if k != "none")
    assert choice.cv_ece[choice.method] < choice.cv_ece["none"]
    assert cv_ece("sigmoid", logits, correct, 5, 42) == choice.cv_ece["sigmoid"]
