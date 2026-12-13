from pathlib import Path

import pytest
from pydantic import ValidationError

from support_query_router.data.config import Params, load_params, raw_path

REPO = Path(__file__).resolve().parents[2]


def test_repo_params_load_and_pin_every_source() -> None:
    params = load_params(REPO / "params.yaml")
    assert params.seed == 42
    assert params.split.bitext.fold_counts() == {
        "bitext_train": 14,
        "bitext_val": 3,
        "bitext_test": 3,
    }
    assert params.split.tweets.fold_counts() == {"realworld_dev": 2, "realworld_test": 3}
    assert raw_path(params, "tweets").as_posix() == "data/raw/tweets.csv"
    assert raw_path(params, "clinc_test").as_posix() == "data/raw/clinc_test.parquet"
    for source in params.sources.values():
        assert len(source.sha256) == 64 and len(source.revision) == 40


def test_missing_source_is_rejected() -> None:
    raw = load_params(REPO / "params.yaml").model_dump()
    del raw["sources"]["tweets"]
    with pytest.raises(ValidationError, match="missing"):
        Params.model_validate(raw)


def test_unpinned_revision_is_rejected() -> None:
    raw = load_params(REPO / "params.yaml").model_dump()
    raw["sources"]["bitext"]["revision"] = "main"
    with pytest.raises(ValidationError):
        Params.model_validate(raw)
