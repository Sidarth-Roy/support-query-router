"""Encoder eval end to end on synthetic splits: fake ONNX session, temp MLflow store."""

import json
from collections.abc import Iterator
from pathlib import Path

import mlflow
import pandas as pd
import pytest
from test_models_distilbert import fake_model_dir, session_for

from support_query_router.evaluation import run_eval
from support_query_router.evaluation.encoder_eval import (
    F1_GAIN_ROW,
    INT8_ROW,
    TRAIN_SPLITS,
    TrainingDataMismatch,
    evaluate_encoder,
)
from support_query_router.evaluation.thresholds import load_threshold_entry
from support_query_router.models.types import OUT_OF_SCOPE
from support_query_router.training.tracking import data_hashes


def _rows(split: str, n: int) -> pd.DataFrame:
    if split.startswith("oos_"):
        rows = [(f"{split}-{k}", f"weather {k}", OUT_OF_SCOPE) for k in range(n)]
    else:
        rows = [
            (f"{split}-{t}-{k}", f"{t.lower()} help {k}", t)
            for t in ("CARD_ORDER", "TOP_UP")
            for k in range(n)
        ]
    return pd.DataFrame(rows, columns=["id", "text", "topic"])


@pytest.fixture
def setup(tmp_path: Path) -> Iterator[Path]:
    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"sqlite:///{(tmp_path / 'mlruns.db').as_posix()}")
    data = tmp_path / "processed"
    data.mkdir()
    sizes = {"b77_val": 5, "realworld_dev": 60, "realworld_test": 30, "oos_dev": 40}
    for name in (*run_eval.SPLITS, "b77_train", "oos_train"):
        _rows(name, sizes.get(name, 30)).to_parquet(data / f"{name}.parquet")
    d = fake_model_dir(tmp_path / "models" / "distilbert")
    manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    manifest["data_md5"] = data_hashes({n: data / f"{n}.parquet" for n in TRAIN_SPLITS})
    (d / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    yield tmp_path
    mlflow.set_tracking_uri(previous)


def _opts(tmp: Path, **kw: object) -> run_eval.EvalOptions:
    return run_eval.EvalOptions(
        data_dir=tmp / "processed",
        out_dir=tmp / "eval",
        thresholds_path=tmp / "thresholds.yaml",
        n_bootstrap=20,
        latency_single=3,
        latency_batches=2,
        artifact_root=tmp / "art",
        compare_to=tmp / "missing.json",
        **kw,  # type: ignore[arg-type]
    )


def test_encoder_eval_writes_report_and_threshold(setup: Path) -> None:
    d = setup / "models" / "distilbert"
    res = evaluate_encoder(d, _opts(setup), make_session=lambda _: session_for(d))

    assert res["calibration"]["fitted_on"] == ["realworld_dev", "oos_dev"]
    assert res["threshold"]["qualified"]
    assert res["realworld_test"]["accuracy"] == 1.0
    assert res["routing_test"]["oos_predicted_out_of_scope"] == 1.0
    rows = {t["metric"]: t for t in res["targets"]}
    assert rows[F1_GAIN_ROW]["met"] is None  # no logreg report to compare with
    assert rows[INT8_ROW]["met"] is True and rows[INT8_ROW]["value"] == pytest.approx(0.005)

    entry = load_threshold_entry("encoder", setup / "thresholds.yaml")
    assert entry["model_sha256"] == res["meta"]["model_sha256"]
    assert set(entry["data_md5"]) == {"data.realworld_dev.md5", "data.oos_dev.md5"}
    md = (setup / "eval" / "distilbert-v1.md").read_text(encoding="utf-8")
    assert res["meta"]["eval_run_id"] in md and "no alias was moved" in md
    assert "Registry alias rule" not in md
    assert json.loads((setup / "eval" / "distilbert-v1.json").read_text(encoding="utf-8"))

    # A second run compares with the first report, which stands in for logreg here.
    opts = _opts(setup, report_name="distilbert-v1b")
    opts.compare_to = setup / "eval" / "distilbert-v1.json"
    again = evaluate_encoder(d, opts, make_session=lambda _: session_for(d))
    gain = {t["metric"]: t for t in again["targets"]}[F1_GAIN_ROW]
    assert gain["value"] == pytest.approx(0.0) and gain["met"] is False
    assert again["comparison"]["name"] == "distilbert-v1"

    # A reference scored on other eval data is shown but not judged.
    other = json.loads(opts.compare_to.read_text(encoding="utf-8"))
    other["meta"]["data_md5"]["data.realworld_test.md5"] = "different"
    (setup / "other.json").write_text(json.dumps(other), encoding="utf-8")
    opts = _opts(setup, report_name="distilbert-v1c")
    opts.compare_to = setup / "other.json"
    third = evaluate_encoder(d, opts, make_session=lambda _: session_for(d))
    assert {t["metric"]: t for t in third["targets"]}[F1_GAIN_ROW]["met"] is None


def test_training_data_must_match_local_splits(setup: Path) -> None:
    d = setup / "models" / "distilbert"
    _rows("b77_train", 31).to_parquet(setup / "processed" / "b77_train.parquet")
    with pytest.raises(TrainingDataMismatch):
        evaluate_encoder(d, _opts(setup), make_session=lambda _: session_for(d))


def test_main_dispatches_a_directory_to_the_encoder(
    setup: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[Path] = []
    monkeypatch.setattr(
        "support_query_router.evaluation.encoder_eval.evaluate_encoder",
        lambda path, opts: seen.append(path),
    )
    assert run_eval.main(["--model", str(setup / "models" / "distilbert"), "--no-latency"]) == 0
    assert seen == [setup / "models" / "distilbert"]
