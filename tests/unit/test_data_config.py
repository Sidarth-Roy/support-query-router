from pathlib import Path

import pytest
from pydantic import ValidationError

from support_query_router.data.airline_v1.config import Params, load_params, raw_path

REPO = Path(__file__).resolve().parents[2]
AIRLINE_PARAMS = REPO / "pipelines" / "airline_v1" / "params.yaml"


def test_repo_params_load_and_pin_every_source() -> None:
    params = load_params(AIRLINE_PARAMS)
    assert params.seed == 42
    assert params.split.bitext.fold_counts() == {
        "bitext_train": 14,
        "bitext_val": 3,
        "bitext_test": 3,
    }
    assert params.split.tweets.fold_counts() == {"realworld_dev": 2, "realworld_test": 3}
    assert raw_path(params, "tweets").as_posix() == "data/airline_v1/raw/tweets.csv"
    assert raw_path(params, "clinc_test").as_posix() == "data/airline_v1/raw/clinc_test.parquet"
    for source in params.sources.values():
        assert len(source.sha256) == 64 and len(source.revision) == 40


def test_missing_source_is_rejected() -> None:
    raw = load_params(AIRLINE_PARAMS).model_dump()
    del raw["sources"]["tweets"]
    with pytest.raises(ValidationError, match="missing"):
        Params.model_validate(raw)


def test_unpinned_revision_is_rejected() -> None:
    raw = load_params(AIRLINE_PARAMS).model_dump()
    raw["sources"]["bitext"]["revision"] = "main"
    with pytest.raises(ValidationError):
        Params.model_validate(raw)


def test_default_params_pin_banking77_and_clinc() -> None:
    from support_query_router.data import config as v11

    params = v11.load_params(REPO / "params.yaml")
    assert params.seed == 42
    assert params.split.b77.fold_counts() == {"b77_train": 14, "b77_val": 3, "realworld_dev": 3}
    assert set(params.sources) == v11.REQUIRED_SOURCES
    b77 = {k: s for k, s in params.sources.items() if k.startswith("b77_")}
    assert {s.revision for s in b77.values()} == {"1846984189f2bc0ac51c6fc3a600fa9e1714e0c6"}
    clinc = {k: s for k, s in params.sources.items() if k.startswith("clinc_")}
    assert {s.revision for s in clinc.values()} == {"155b9c710419136e17307b80d0a13e68cd46b4ec"}
    assert params.sources["b77_train"].file == "data/train-00000-of-00001.parquet"
    assert params.sources["clinc_train"].file == "plus/train-00000-of-00001.parquet"
    assert v11.raw_path(params, "b77_test").as_posix() == "data/raw/b77_test.parquet"
    assert params.eval_sets.realworld_test_min_rows == 300
    assert params.eval_sets.realworld_dev_min_rows == 200
    assert params.eval_sets.min_topic_test_rows == 50


def test_default_params_reject_missing_source_and_renamed_split() -> None:
    from support_query_router.data import config as v11

    raw = v11.load_params(REPO / "params.yaml").model_dump()
    del raw["sources"]["clinc_train"]
    with pytest.raises(ValidationError, match="missing"):
        v11.Params.model_validate(raw)
    raw = v11.load_params(REPO / "params.yaml").model_dump()
    raw["split"]["b77"]["fractions"] = {"b77_train": 0.7, "b77_test": 0.15, "realworld_dev": 0.15}
    with pytest.raises(ValidationError, match="must name"):
        v11.Params.model_validate(raw)


def test_default_params_hold_out_dev_intents() -> None:
    from support_query_router.data import config as v11

    params = v11.load_params(REPO / "params.yaml")
    held = params.oos.dev_heldout
    assert (held.seed, held.per_domain, held.share_tolerance) == (42, 1, 0.01)
    for bad in ({"per_domain": 0}, {"share_tolerance": 0.0}, {"share_tolerance": 0.011}):
        raw = params.model_dump()
        raw["oos"]["dev_heldout"] |= bad
        with pytest.raises(ValidationError):
            v11.Params.model_validate(raw)
    raw = params.model_dump()
    del raw["oos"]["dev_heldout"]
    with pytest.raises(ValidationError, match="dev_heldout"):
        v11.Params.model_validate(raw)
