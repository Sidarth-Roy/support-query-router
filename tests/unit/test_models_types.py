from pathlib import Path

import pytest
from pydantic import ValidationError

from support_query_router.data.taxonomy import load_taxonomy
from support_query_router.models.types import TOPICS, Prediction, Topic

REPO = Path(__file__).resolve().parents[2]


def test_topic_enum_matches_taxonomy_file() -> None:
    # Until T-304 retrains on Banking77, the models lane still implements the v1.0 airline
    # taxonomy, which T-206 moved to pipelines/airline_v1/. T-304 points this back at
    # configs/taxonomy.yaml together with the new Topic enum.
    taxonomy = load_taxonomy(REPO / "pipelines/airline_v1/taxonomy.yaml", expected_intents=33)
    assert taxonomy.topics == TOPICS
    assert len(Topic) == 11


def test_prediction_validates_confidence_and_name() -> None:
    p = Prediction(topic=Topic.SEAT, confidence=0.5, model_name="logreg", model_version="1")
    assert p.topic == "SEAT"
    with pytest.raises(ValidationError):
        Prediction(topic=Topic.SEAT, confidence=1.5, model_name="logreg", model_version="1")
    with pytest.raises(ValidationError):
        Prediction.model_validate(
            {"topic": "SEAT", "confidence": 0.5, "model_name": "bert", "model_version": "1"}
        )
    with pytest.raises(ValidationError):
        Prediction.model_validate(
            {"topic": "OOS", "confidence": 0.5, "model_name": "llm", "model_version": "1"}
        )
