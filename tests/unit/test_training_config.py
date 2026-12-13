from pathlib import Path

import pytest
from pydantic import ValidationError

from support_query_router.training.config import TrainConfig, load_train_config

REPO = Path(__file__).resolve().parents[2]


def _raw(**data: object) -> dict[str, object]:
    raw: dict[str, object] = {
        "seed": 1,
        "registered_name": "m",
        "alias": "candidate",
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
    assert cfg.alias == "candidate"  # training never sets @challenger (R6.2)
    assert [p.name for p in cfg.data.train] == ["b77_train.parquet", "oos_train.parquet"]
    assert cfg.data.val.name == "b77_val.parquet"
    assert all("_test" not in p.name for p in [*cfg.data.train, cfg.data.val])


def test_c_grid_sorted_and_positive() -> None:
    assert TrainConfig.model_validate(_raw()).logreg.c_grid == [0.1, 10.0]
    bad = _raw(logreg={"c_grid": [0.0], "max_iter": 10})
    with pytest.raises(ValidationError, match="C must be > 0"):
        TrainConfig.model_validate(bad)


def test_test_split_is_refused() -> None:
    bad = _raw(data={"train": "a.parquet", "val": "data/processed/bitext_test.parquet"})
    with pytest.raises(ValidationError, match="frozen test split"):
        TrainConfig.model_validate(bad)


@pytest.mark.parametrize(
    "data",
    [
        {"train": ["a.parquet", "data/processed/realworld_test.parquet"], "val": "v.parquet"},
        {"train": "data/processed/oos_test.parquet", "val": "v.parquet"},
        {"train": ["a.parquet"], "val": "data/processed/realworld_test.parquet"},
    ],
)
def test_v11_test_splits_are_refused(data: dict[str, object]) -> None:
    with pytest.raises(ValidationError, match="frozen test split"):
        TrainConfig.model_validate(_raw(data=data))


def test_train_accepts_one_or_many_files() -> None:
    one = TrainConfig.model_validate(_raw())
    assert [p.name for p in one.data.train] == ["bitext_train.parquet"]
    many = TrainConfig.model_validate(_raw(data={"train": ["a.parquet", "b.parquet"], "val": "v"}))
    assert [p.name for p in many.data.train] == ["a.parquet", "b.parquet"]


def test_training_cannot_set_challenger() -> None:
    """R6.2: only a passing eval moves @challenger."""
    with pytest.raises(ValidationError):
        TrainConfig.model_validate(_raw(alias="challenger"))
