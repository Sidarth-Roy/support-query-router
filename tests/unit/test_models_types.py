from pathlib import Path

import pytest
from pydantic import ValidationError

from support_query_router.data.taxonomy import load_taxonomy
from support_query_router.models.types import (
    LABELS,
    OUT_OF_SCOPE,
    TOPICS,
    Label,
    Prediction,
    Topic,
    is_routed,
)

REPO = Path(__file__).resolve().parents[2]


def test_topic_enum_matches_taxonomy_file() -> None:
    taxonomy = load_taxonomy(REPO / "configs" / "taxonomy.yaml")
    assert taxonomy.topics == TOPICS
    assert len(Topic) == 11


def test_prediction_validates_confidence_and_name() -> None:
    p = Prediction(topic=Topic.TOP_UP, confidence=0.5, model_name="logreg", model_version="1")
    assert p.topic == "TOP_UP"
    with pytest.raises(ValidationError):
        Prediction(topic=Topic.TOP_UP, confidence=1.5, model_name="logreg", model_version="1")
    with pytest.raises(ValidationError):
        Prediction.model_validate(
            {"topic": "TOP_UP", "confidence": 0.5, "model_name": "bert", "model_version": "1"}
        )
    with pytest.raises(ValidationError):
        Prediction.model_validate(
            {"topic": "OOS", "confidence": 0.5, "model_name": "llm", "model_version": "1"}
        )


def test_labels_are_topics_plus_reserved_out_of_scope() -> None:
    taxonomy = load_taxonomy(REPO / "configs" / "taxonomy.yaml")
    assert taxonomy.labels == LABELS
    assert (*TOPICS, OUT_OF_SCOPE) == LABELS
    assert OUT_OF_SCOPE not in TOPICS and len(Label) == 12


def test_out_of_scope_is_never_routed() -> None:
    """R4.2 / R6.6: routed = (label != OUT_OF_SCOPE) and (confidence >= threshold)."""
    oos = Prediction(
        topic=Label.OUT_OF_SCOPE, confidence=1.0, model_name="logreg", model_version="1"
    )
    assert not is_routed(oos, 0.0)
    hit = Prediction(topic=Label.REFUNDS, confidence=0.8, model_name="logreg", model_version="1")
    assert is_routed(hit, 0.8) and not is_routed(hit, 0.81)


def test_unqualified_threshold_never_routes() -> None:
    sure = Prediction(topic=Label.ACCOUNT, confidence=1.0, model_name="llm", model_version="v")
    assert is_routed(sure, 1.0)
    assert not is_routed(sure, 1.0, qualified=False)
