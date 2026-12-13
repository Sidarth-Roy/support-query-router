import hashlib
from collections.abc import Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression

from support_query_router.models.calibration import TemperatureCalibrator, raw_confidence
from support_query_router.models.logreg import LogregClassifier
from support_query_router.models.types import TOPICS, Topic


class KeywordEmbedder:
    """Deterministic fake: a strong one-hot on the topic named in the text, plus noise."""

    model_name = "fake/keyword"

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        rows = []
        for text in texts:
            seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "little")
            v = np.random.default_rng(seed).normal(0, 0.3, len(TOPICS))
            for i, topic in enumerate(TOPICS):
                if topic.lower() in text.lower():
                    v[i] += 3.0
            rows.append(v)
        return np.asarray(rows, dtype=np.float32)


def _fitted() -> LogregClassifier:
    texts = [f"{t.lower()} question {k}" for t in TOPICS for k in range(8)]
    labels = [t for t in TOPICS for _ in range(8)]
    emb = KeywordEmbedder()
    clf = LogisticRegression(max_iter=500, random_state=0).fit(emb.embed(texts), labels)
    return LogregClassifier(emb, clf, version="7")


def test_predict_returns_topics_and_raw_confidence() -> None:
    model = _fitted()
    preds = model.predict(["seat change please", "my baggage is lost"])
    assert [p.topic for p in preds] == [Topic.SEAT, Topic.BAGGAGE]
    assert all(p.model_name == "logreg" and p.model_version == "7" for p in preds)
    z = model.logits(["seat change please", "my baggage is lost"])
    np.testing.assert_allclose([p.confidence for p in preds], raw_confidence(z), rtol=1e-6)
    assert model.predict([]) == []


def test_calibrator_changes_confidence_not_topic() -> None:
    model = _fitted()
    hot = LogregClassifier(model.embedder, model.clf, "7", TemperatureCalibrator(10.0))
    a, b = model.predict(["refund now"])[0], hot.predict(["refund now"])[0]
    assert a.topic == b.topic == Topic.REFUND
    assert b.confidence < a.confidence
