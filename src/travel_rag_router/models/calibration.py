"""Top-label confidence calibration (SPEC section 6.2, ADR 0012).

A calibrator maps a model's raw class scores (logits, shape n x k) to the confidence of the
top class. The predicted topic is always the argmax of the logits; calibration only changes
the confidence. The target is "the top prediction is correct", so out-of-scope rows (which
have no correct topic) are fitted as incorrect: they should get low confidence and fall back.

Every calibrator is a few numbers, so it serialises to a plain dict (stored with the
threshold in configs/thresholds.yaml) and applies with numpy only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

import numpy as np
import numpy.typing as npt
from sklearn.isotonic import IsotonicRegression  # type: ignore[import-untyped]
from sklearn.linear_model import LogisticRegression  # type: ignore[import-untyped]

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]
Method = Literal["none", "temperature", "sigmoid", "isotonic"]
METHODS: tuple[Method, ...] = ("temperature", "sigmoid", "isotonic")

_EPS = 1e-6
TEMPERATURE_GRID = np.geomspace(0.05, 20.0, 400)


def softmax(logits: npt.ArrayLike) -> FloatArray:
    z = np.asarray(logits, dtype=np.float64)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    out: FloatArray = e / e.sum(axis=1, keepdims=True)
    return out


def raw_confidence(logits: npt.ArrayLike) -> FloatArray:
    """Uncalibrated confidence: the largest softmax probability."""
    out: FloatArray = softmax(logits).max(axis=1)
    return out


def _logit(p: FloatArray) -> FloatArray:
    q = np.clip(p, _EPS, 1 - _EPS)
    out: FloatArray = np.log(q / (1 - q))
    return out


def binary_nll(confidence: FloatArray, correct: BoolArray) -> float:
    p = np.clip(confidence, _EPS, 1 - _EPS)
    return float(-np.mean(np.where(correct, np.log(p), np.log(1 - p))))


class Calibrator(Protocol):
    @property
    def method(self) -> Method: ...

    def confidence(self, logits: npt.ArrayLike) -> FloatArray: ...

    def to_dict(self) -> dict[str, Any]: ...


@dataclass(frozen=True)
class IdentityCalibrator:
    method: Method = field(default="none", init=False)

    def confidence(self, logits: npt.ArrayLike) -> FloatArray:
        return raw_confidence(logits)

    def to_dict(self) -> dict[str, Any]:
        return {"method": self.method}


@dataclass(frozen=True)
class TemperatureCalibrator:
    temperature: float
    method: Method = field(default="temperature", init=False)

    def confidence(self, logits: npt.ArrayLike) -> FloatArray:
        return raw_confidence(np.asarray(logits, dtype=np.float64) / self.temperature)

    def to_dict(self) -> dict[str, Any]:
        return {"method": self.method, "temperature": float(self.temperature)}

    @classmethod
    def fit(cls, logits: npt.ArrayLike, correct: BoolArray) -> TemperatureCalibrator:
        """Grid search over T minimising the binary NLL of the top-label confidence."""
        z = np.asarray(logits, dtype=np.float64)
        losses = [binary_nll(raw_confidence(z / t), correct) for t in TEMPERATURE_GRID]
        return cls(temperature=float(TEMPERATURE_GRID[int(np.argmin(losses))]))


@dataclass(frozen=True)
class SigmoidCalibrator:
    """Platt scaling on the logit of the raw top-label confidence."""

    slope: float
    intercept: float
    method: Method = field(default="sigmoid", init=False)

    def confidence(self, logits: npt.ArrayLike) -> FloatArray:
        x = _logit(raw_confidence(logits))
        out: FloatArray = 1.0 / (1.0 + np.exp(-(self.slope * x + self.intercept)))
        return out

    def to_dict(self) -> dict[str, Any]:
        return {"method": self.method, "slope": self.slope, "intercept": self.intercept}

    @classmethod
    def fit(cls, logits: npt.ArrayLike, correct: BoolArray) -> SigmoidCalibrator:
        if len(np.unique(correct)) < 2:
            return cls(slope=1.0, intercept=0.0)
        x = _logit(raw_confidence(logits)).reshape(-1, 1)
        lr = LogisticRegression(alpha=1e-6, max_iter=1000).fit(x, correct.astype(int))
        return cls(slope=float(lr.coef_[0, 0]), intercept=float(lr.intercept_[0]))


@dataclass(frozen=True)
class IsotonicCalibrator:
    """Monotone step map from raw confidence to accuracy, linearly interpolated."""

    x: tuple[float, ...]
    y: tuple[float, ...]
    method: Method = field(default="isotonic", init=False)

    def confidence(self, logits: npt.ArrayLike) -> FloatArray:
        out: FloatArray = np.interp(raw_confidence(logits), self.x, self.y)
        return out

    def to_dict(self) -> dict[str, Any]:
        return {"method": self.method, "x": list(self.x), "y": list(self.y)}

    @classmethod
    def fit(cls, logits: npt.ArrayLike, correct: BoolArray) -> IsotonicCalibrator:
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        iso.fit(raw_confidence(logits), correct.astype(np.float64))
        return cls(
            x=tuple(float(v) for v in iso.X_thresholds_),
            y=tuple(float(v) for v in iso.y_thresholds_),
        )


def fit_calibrator(method: Method, logits: npt.ArrayLike, correct: BoolArray) -> Calibrator:
    if method == "temperature":
        return TemperatureCalibrator.fit(logits, correct)
    if method == "sigmoid":
        return SigmoidCalibrator.fit(logits, correct)
    if method == "isotonic":
        return IsotonicCalibrator.fit(logits, correct)
    return IdentityCalibrator()


def calibrator_from_dict(data: dict[str, Any]) -> Calibrator:
    method = data.get("method")
    if method == "temperature":
        return TemperatureCalibrator(temperature=float(data["temperature"]))
    if method == "sigmoid":
        return SigmoidCalibrator(slope=float(data["slope"]), intercept=float(data["intercept"]))
    if method == "isotonic":
        return IsotonicCalibrator(
            x=tuple(float(v) for v in data["x"]), y=tuple(float(v) for v in data["y"])
        )
    if method == "none":
        return IdentityCalibrator()
    raise ValueError(f"unknown calibration method {method!r}")
