from pathlib import Path

import pytest
from pydantic import ValidationError

from support_query_router.training.config import TrainConfig, load_train_config

REPO = Path(__file__).resolve().parents[2]


def _raw(**data: object) -> dict[str, object]:
    raw: dict[str, object] = {
        "seed": 1,
        "registered_name": "m",
        "alias": "challenger",
        "experiment": "e",
        "embedding": {"model_name": "x", "batch_size": 8},
        "logreg": {"c_grid": [10.0, 0.1], "class_weight": "balanced", "max_iter": 10},
        "data": {"train": "data/processed/bitext_train.parquet", "val": "v.parquet"},
    }
    raw.update(data)
    return raw


def test_repo_config_loads() -> None:
    cfg = load_train_config(REPO / "configs" / "train_logreg.yaml")
    assert cfg.seed == 42 and cfg.registered_name == "support-router-logreg"
    assert cfg.embedding.model_name == "BAAI/bge-small-en-v1.5"
    assert "_test" not in cfg.data.train.name and "_test" not in cfg.data.val.name


def test_c_grid_sorted_and_positive() -> None:
    assert TrainConfig.model_validate(_raw()).logreg.c_grid == [0.1, 10.0]
    bad = _raw(logreg={"c_grid": [0.0], "max_iter": 10})
    with pytest.raises(ValidationError, match="C must be > 0"):
        TrainConfig.model_validate(bad)


def test_test_split_is_refused() -> None:
    bad = _raw(data={"train": "a.parquet", "val": "data/processed/bitext_test.parquet"})
    with pytest.raises(ValidationError, match="frozen test split"):
        TrainConfig.model_validate(bad)
