"""The common classifier interface (SPEC section 6.1)."""

from __future__ import annotations

from collections.abc import Sequence
from enum import StrEnum
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

ModelName = Literal["logreg", "encoder", "llm"]


class Topic(StrEnum):
    """The 11 routing topics, in configs/taxonomy.yaml order (SPEC section 4)."""

    BAGGAGE = "BAGGAGE"
    BOARDING_PASS = "BOARDING_PASS"  # noqa: S105 - a topic name, not a secret
    CANCELLATION_FEE = "CANCELLATION_FEE"
    CHECK_IN = "CHECK_IN"
    CONTACT = "CONTACT"
    FLIGHT = "FLIGHT"
    PRICES = "PRICES"
    REFUND = "REFUND"
    SEAT = "SEAT"
    TIME = "TIME"
    TRIP = "TRIP"


TOPICS: tuple[str, ...] = tuple(t.value for t in Topic)


class Prediction(BaseModel):
    """One classifier output. `confidence` is calibrated when a calibrator is attached."""

    model_config = ConfigDict(frozen=True)

    topic: Topic
    confidence: float = Field(ge=0.0, le=1.0)
    model_name: ModelName
    model_version: str


class Classifier(Protocol):
    def predict(self, texts: Sequence[str]) -> list[Prediction]: ...
