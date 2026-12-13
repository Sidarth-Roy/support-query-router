"""Choose the calibration method by 5-fold cross-validated ECE on dev data (SPEC 6.2)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from sklearn.model_selection import StratifiedKFold  # type: ignore[import-untyped]

from support_query_router.evaluation.metrics import ece
from support_query_router.models.calibration import (
    METHODS,
    Calibrator,
    Method,
    fit_calibrator,
    raw_confidence,
)


@dataclass(frozen=True)
class CalibrationChoice:
    method: Method
    calibrator: Calibrator
    cv_ece: dict[str, float]  # method -> pooled out-of-fold ECE ("none" = uncalibrated)


def cv_ece(
    method: Method,
    logits: npt.NDArray[np.float64],
    correct: npt.NDArray[np.bool_],
    folds: int,
    seed: int,
) -> float:
    """ECE of out-of-fold confidences pooled over `folds` stratified folds."""
    if method == "none":
        return ece(raw_confidence(logits), correct)
    oof = np.zeros(len(correct), dtype=np.float64)
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    for fit_idx, held_idx in splitter.split(logits, correct.astype(int)):
        cal = fit_calibrator(method, logits[fit_idx], correct[fit_idx])
        oof[held_idx] = cal.confidence(logits[held_idx])
    return ece(oof, correct)


def choose_calibrator(
    logits: npt.ArrayLike, correct: npt.ArrayLike, folds: int = 5, seed: int = 42
) -> CalibrationChoice:
    """Pick the method with the lowest CV ECE (ties: earlier in METHODS), refit on all rows."""
    z = np.asarray(logits, dtype=np.float64)
    c = np.asarray(correct, dtype=bool)
    scores: dict[str, float] = {"none": cv_ece("none", z, c, folds, seed)}
    for method in METHODS:
        scores[method] = cv_ece(method, z, c, folds, seed)
    best: Method = min(METHODS, key=lambda m: scores[m])
    return CalibrationChoice(best, fit_calibrator(best, z, c), scores)
