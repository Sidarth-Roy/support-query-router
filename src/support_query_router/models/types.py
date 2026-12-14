"""The common classifier interface (SPEC section 6.1) and the routing rule (R4.2, R6.6)."""

from __future__ import annotations

from collections.abc import Sequence
from enum import StrEnum
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

ModelName = Literal["logreg", "encoder", "llm"]


class Topic(StrEnum):
    """The 11 routing topics, in configs/taxonomy.yaml order (SPEC v1.1 section 4)."""

    ACCOUNT = "ACCOUNT"
    CARD_ORDER = "CARD_ORDER"
    CARD_PAYMENTS = "CARD_PAYMENTS"
    CARD_PROBLEMS = "CARD_PROBLEMS"
    CASH_ATM = "CASH_ATM"
    FEES_EXCHANGE = "FEES_EXCHANGE"
    IDENTITY = "IDENTITY"
    REFUNDS = "REFUNDS"
    SECURITY = "SECURITY"
    TOP_UP = "TOP_UP"
    TRANSFERS = "TRANSFERS"


class Label(StrEnum):
    """Every label a classifier may output: the 11 topics plus the reserved OUT_OF_SCOPE
    class (R4.2, ADR 0015). OUT_OF_SCOPE is never a routing topic."""

    ACCOUNT = "ACCOUNT"
    CARD_ORDER = "CARD_ORDER"
    CARD_PAYMENTS = "CARD_PAYMENTS"
    CARD_PROBLEMS = "CARD_PROBLEMS"
    CASH_ATM = "CASH_ATM"
    FEES_EXCHANGE = "FEES_EXCHANGE"
    IDENTITY = "IDENTITY"
    REFUNDS = "REFUNDS"
    SECURITY = "SECURITY"
    TOP_UP = "TOP_UP"
    TRANSFERS = "TRANSFERS"
    OUT_OF_SCOPE = "OUT_OF_SCOPE"


OUT_OF_SCOPE = Label.OUT_OF_SCOPE.value
TOPICS: tuple[str, ...] = tuple(t.value for t in Topic)
LABELS: tuple[str, ...] = tuple(label.value for label in Label)


class Prediction(BaseModel):
    """One classifier output. `confidence` is calibrated when a calibrator is attached.

    `topic` is one of the 11 topics or OUT_OF_SCOPE; an OUT_OF_SCOPE prediction is never
    routed, whatever its confidence (R4.2).
    """

    model_config = ConfigDict(frozen=True)

    topic: Label
    confidence: float = Field(ge=0.0, le=1.0)
    model_name: ModelName
    model_version: str


def is_routed(prediction: Prediction, threshold: float, qualified: bool = True) -> bool:
    """SPEC R6.6: routed = (label != OUT_OF_SCOPE) and (confidence >= threshold).

    An unqualified threshold (R6.5: no t passed on dev) never routes, even at confidence 1.0.
    """
    return (
        qualified and prediction.topic != Label.OUT_OF_SCOPE and prediction.confidence >= threshold
    )


class Classifier(Protocol):
    def predict(self, texts: Sequence[str]) -> list[Prediction]: ...
