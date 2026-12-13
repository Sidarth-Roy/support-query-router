"""Typed training config (configs/train_logreg.yaml)."""

from __future__ import annotations

from pathlib import Path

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


class DataConfig(_Strict):
    train: Path
    val: Path

    @field_validator("train", "val")
    @classmethod
    def _never_a_test_split(cls, value: Path) -> Path:
        """SPEC R5.5: a frozen *_test split can never feed training or tuning."""
        if "_test" in value.name:
            raise ValueError(f"{value} is a frozen test split and cannot be used for training")
        return value


class TrainConfig(_Strict):
    seed: int
    registered_name: str
    alias: str
    experiment: str
    embedding: EmbeddingConfig
    logreg: LogregConfig
    data: DataConfig


def load_train_config(path: Path = DEFAULT_CONFIG) -> TrainConfig:
    return TrainConfig.model_validate(read_yaml(path))
