"""Served model files (SPEC R6.2): the logreg weights as hash-checked JSON, no pickle.

`export.py` writes models/serving/logreg.json from the registry; the image bakes it in and
`load_logreg` reads it with the logreg entry of configs/thresholds.yaml.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from support_query_router.evaluation.thresholds import load_threshold_entry
from support_query_router.features.embeddings import Embedder, FastEmbedEmbedder
from support_query_router.models.calibration import calibrator_from_dict
from support_query_router.models.logreg import NAME, LogregClassifier
from support_query_router.models.types import Classifier

BUNDLE_FILE = "logreg.json"


class BundleHashMismatch(ValueError):
    """The model file does not match the sha256 written into it at export."""


class LinearModel:
    """The parts of a fitted LogisticRegression that prediction needs."""

    def __init__(self, classes: Sequence[str], coef: npt.ArrayLike, intercept: npt.ArrayLike):
        self.classes_ = np.asarray(classes)
        self.coef = np.asarray(coef, dtype=np.float64)
        self.intercept = np.asarray(intercept, dtype=np.float64)

    def decision_function(self, x: npt.ArrayLike) -> npt.NDArray[np.float64]:
        out: npt.NDArray[np.float64] = np.asarray(x, dtype=np.float64) @ self.coef.T
        return out + self.intercept


def _hash(body: dict[str, Any]) -> str:
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def write_bundle(path: Path, clf: Any, **meta: str) -> str:
    """Write a fitted multiclass LogisticRegression plus `meta`; returns the sha256."""
    body: dict[str, Any] = {
        **meta,
        "classes": [str(c) for c in clf.classes_],
        "coef": np.asarray(clf.coef_, dtype=np.float64).tolist(),
        "intercept": np.asarray(clf.intercept_, dtype=np.float64).tolist(),
    }
    body["sha256"] = _hash(body)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body), encoding="utf-8")
    return str(body["sha256"])


def read_bundle(path: Path) -> dict[str, Any]:
    body: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    expected = body.pop("sha256", None)
    if expected != _hash(body):
        raise BundleHashMismatch(f"{path}: content does not match its sha256")
    body["sha256"] = expected
    return body


@dataclass(frozen=True)
class ServedModel:
    classifier: Classifier
    version: str
    threshold: float
    qualified: bool  # False: no threshold met the precision target, so never route (R6.5)
    thresholds_hash: str


def load_logreg(
    model_dir: Path, thresholds_path: Path, embedder: Embedder | None = None
) -> ServedModel:
    """Load the exported logreg and its threshold; both must name the same registry version."""
    bundle = read_bundle(model_dir / BUNDLE_FILE)
    entry = load_threshold_entry(NAME, thresholds_path)
    if entry["model_uri"] != bundle["registry_uri"]:
        raise ValueError(
            f"thresholds are for {entry['model_uri']}, model file is {bundle['registry_uri']}"
        )
    clf = LinearModel(bundle["classes"], bundle["coef"], bundle["intercept"])
    classifier = LogregClassifier(
        embedder or FastEmbedEmbedder(bundle["embedding_model"]),
        clf,
        version=bundle["version"],
        calibrator=calibrator_from_dict(entry["calibration"]),
    )
    return ServedModel(
        classifier=classifier,
        version=bundle["version"],
        threshold=float(entry["threshold"]),
        qualified=bool(entry["qualified"]),
        thresholds_hash=str(entry["sha256"]),
    )
