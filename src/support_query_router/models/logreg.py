"""`logreg`: FastEmbed bge-small embeddings -> scikit-learn LogisticRegression (SPEC 6.2)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from support_query_router.features.embeddings import Embedder
from support_query_router.models.calibration import Calibrator, IdentityCalibrator
from support_query_router.models.types import Label, Prediction

NAME = "logreg"
REGISTERED_NAME = "support-router-logreg"


class LogregClassifier:
    """Implements the Classifier protocol around a fitted LogisticRegression.

    `clf.classes_` holds label names (the topics, plus OUT_OF_SCOPE when the model was trained
    with out-of-scope examples, ADR 0015); `calibrator` maps logits to the top-label confidence.
    """

    def __init__(
        self,
        embedder: Embedder,
        clf: Any,
        version: str,
        calibrator: Calibrator | None = None,
    ) -> None:
        self.embedder = embedder
        self.clf = clf
        self.version = version
        self.calibrator: Calibrator = calibrator or IdentityCalibrator()
        self.classes = [Label(str(c)) for c in clf.classes_]

    def logits_from_embeddings(self, vectors: npt.ArrayLike) -> npt.NDArray[np.float64]:
        out: npt.NDArray[np.float64] = np.asarray(
            self.clf.decision_function(vectors), dtype=np.float64
        )
        return out

    def logits(self, texts: Sequence[str]) -> npt.NDArray[np.float64]:
        return self.logits_from_embeddings(self.embedder.embed(texts))

    def predictions_from_logits(self, logits: npt.ArrayLike) -> list[Prediction]:
        z = np.asarray(logits, dtype=np.float64)
        top = z.argmax(axis=1)
        conf = np.clip(self.calibrator.confidence(z), 0.0, 1.0)
        return [
            Prediction(
                topic=self.classes[int(i)],
                confidence=float(c),
                model_name=NAME,
                model_version=self.version,
            )
            for i, c in zip(top, conf, strict=True)
        ]

    def predict(self, texts: Sequence[str]) -> list[Prediction]:
        if not texts:
            return []
        return self.predictions_from_logits(self.logits(texts))
