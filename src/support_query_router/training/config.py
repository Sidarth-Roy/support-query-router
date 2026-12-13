"""Typed training config (configs/train_logreg.yaml)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from support_query_router.data.config import read_yaml

DEFAULT_CONFIG = Path("configs/train_logreg.yaml")


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class EmbeddingConfig(_Strict):
    model_name: str
    batch_size: int = Field(gt=0, le=512)


class LogregConfig(_Strict):
    c_grid: list[float] = Field(min_length=1)
    class_weight: str | None = "balanced"
    max_iter: int = Field(gt=0)

    @field_validator("c_grid")
    @classmethod
    def _positive(cls, value: list[float]) -> list[float]:
        if any(c <= 0 for c in value):
            raise ValueError("every C must be > 0")
        return sorted(value)


class FrozenSplitError(ValueError):
    """A frozen *_test split was about to feed training, tuning or calibration (SPEC R5.5)."""


def is_test_split(path: Path) -> bool:
    return "_test" in Path(path).name


def refuse_test_split(path: Path) -> Path:
    if is_test_split(path):
        raise FrozenSplitError(f"{path} is a frozen test split and cannot be used for training")
    return path


class DataConfig(_Strict):
    """Training data (SPEC 6.2): `train` files are concatenated (b77_train + oos_train);
    `val` (b77_val) is used only to choose C."""

    train: list[Path] = Field(min_length=1)
    val: Path

    @field_validator("train", mode="before")
    @classmethod
    def _one_or_many(cls, value: object) -> object:
        return [value] if isinstance(value, str | Path) else value

    @field_validator("train")
    @classmethod
    def _train_never_a_test_split(cls, value: list[Path]) -> list[Path]:
        """SPEC R5.5: a frozen *_test split can never feed training or tuning."""
        for path in value:
            refuse_test_split(path)
        return value

    @field_validator("val")
    @classmethod
    def _val_never_a_test_split(cls, value: Path) -> Path:
        return refuse_test_split(value)


class TrainConfig(_Strict):
    seed: int
    registered_name: str
    # R6.2: training registers @candidate only; @challenger is set by a passing eval.
    alias: Literal["candidate"]
    experiment: str
    embedding: EmbeddingConfig
    logreg: LogregConfig
    data: DataConfig


def load_train_config(path: Path = DEFAULT_CONFIG) -> TrainConfig:
    return TrainConfig.model_validate(read_yaml(path))
