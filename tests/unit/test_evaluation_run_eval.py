"""End to end: train on synthetic data, then run the eval harness (fake embedder, temp MLflow)."""

import hashlib
import json
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
import pytest
from mlflow.tracking import MlflowClient

from support_query_router.evaluation import run_eval
from support_query_router.evaluation.report import fmt, render_report
from support_query_router.evaluation.thresholds import load_threshold_entry
from support_query_router.models.types import TOPICS
from support_query_router.training import train_logreg
from support_query_router.training.config import TrainConfig
from support_query_router.training.registry import ResolvedModel


class KeywordEmbedder:
    def __init__(self, model_name: str = "fake/keyword") -> None:
        self.model_name = model_name

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        rows = []
        for text in texts:
            seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "little")
            v = np.random.default_rng(seed).normal(0, 0.5, len(TOPICS))
            for i, topic in enumerate(TOPICS):
                if topic.lower() in text.lower():
                    v[i] += 3.0
            rows.append(v)
        return np.asarray(rows, dtype=np.float32)


def _bitext(n: int, tag: str) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"id": f"{tag}-{t}-{k}", "text": f"{t.lower()} {tag} {k}", "topic": t}
            for t in TOPICS
            for k in range(n)
        ]
    )


def _realworld(n: int, split: str, jury: int = 0) -> pd.DataFrame:
    rows = [
        {
            "id": f"{split}-{t}-{k}",
            "text": f"real {t.lower()} question {split} {k}",
            "topic": t,
            "source": "clinc150" if k % 2 else "tweets",
            "label_source": "jury_consensus" if k < jury else "dataset_map",
            "split": split,
            "original_label": "x",
        }
        for t in ("BAGGAGE", "FLIGHT")
        for k in range(n)
    ]
    return pd.DataFrame(rows)


def _oos(n: int, split: str) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "id": f"{split}-{k}",
                "text": f"what is the weather like {k} {split}",
                "topic": None,
                "source": "clinc150",
                "label_source": "dataset_map",
                "split": split,
                "original_label": "oos",
            }
            for k in range(n)
        ]
    )


@pytest.fixture
def trained(tmp_path: Path) -> Iterator[tuple[Path, str]]:
    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"sqlite:///{(tmp_path / 'mlruns.db').as_posix()}")
    data = tmp_path / "processed"
    data.mkdir()
    _bitext(10, "train").to_parquet(data / "bitext_train.parquet")
    _bitext(3, "val").to_parquet(data / "bitext_val.parquet")
    _bitext(3, "test").to_parquet(data / "bitext_test.parquet")
    _realworld(60, "realworld_dev").to_parquet(data / "realworld_dev.parquet")
    _realworld(30, "realworld_test", jury=3).to_parquet(data / "realworld_test.parquet")
    _oos(40, "oos_dev").to_parquet(data / "oos_dev.parquet")
    _oos(40, "oos_test").to_parquet(data / "oos_test.parquet")
    cfg = TrainConfig.model_validate(
        {
            "seed": 42,
            "registered_name": "support-router-logreg",
            "alias": "challenger",
            "experiment": "support-router",
            "embedding": {"model_name": "fake/keyword", "batch_size": 8},
            "logreg": {"c_grid": [1.0], "class_weight": "balanced", "max_iter": 500},
            "data": {
                "train": str(data / "bitext_train.parquet"),
                "val": str(data / "bitext_val.parquet"),
            },
        }
    )
    cfg_path = tmp_path / "train.yaml"
    cfg_path.write_text("seed: 42\n", encoding="utf-8")
    result = train_logreg.train(
        cfg, KeywordEmbedder(), cfg_path, tmp_path / "cache", tmp_path / "art"
    )
    yield tmp_path, result.run_id
    mlflow.set_tracking_uri(previous)


def test_evaluate_writes_report_thresholds_and_mlflow(trained: tuple[Path, str]) -> None:
    tmp, train_run = trained
    opts = run_eval.EvalOptions(
        data_dir=tmp / "processed",
        out_dir=tmp / "eval",
        thresholds_path=tmp / "thresholds.yaml",
        cache_dir=tmp / "cache",
        n_bootstrap=30,
        latency_single=5,
        latency_batches=2,
        artifact_root=tmp / "art",
    )
    res = run_eval.evaluate("models:/support-router-logreg@challenger", opts, KeywordEmbedder)

    rw = res["realworld_test"]
    assert rw["topics_measured"] == "2/11" and rw["macro_f1_labels"] == ["BAGGAGE", "FLIGHT"]
    assert rw["n"] == 54  # 6 jury rows excluded from the primary table (R5.12)
    assert res["realworld_test_jury"]["n"] == 6
    assert res["calibration"]["fitted_on"] == ["realworld_dev", "oos_dev"]
    assert res["threshold"]["qualified"]
    assert res["threshold"]["dev"]["precision"] >= 0.97
    assert res["routing_test"]["oos_fallback_rate"] > 0.5
    assert {t["metric"] for t in res["targets"]} >= {"Macro F1, bitext_test"}

    entry = load_threshold_entry("logreg", tmp / "thresholds.yaml")
    assert entry["threshold"] == res["threshold"]["value"]
    assert entry["eval_run_id"] == res["meta"]["eval_run_id"]
    assert set(entry["data_md5"]) == {"data.realworld_dev.md5", "data.oos_dev.md5"}

    md = (tmp / "eval" / "logreg-v1.md").read_text(encoding="utf-8")
    assert res["meta"]["eval_run_id"] in md and "measured topics only (2/11)" in md
    assert json.loads((tmp / "eval" / "logreg-v1.json").read_text(encoding="utf-8"))["meta"]
    assert len(list((tmp / "eval" / "logreg-v1").glob("*.png"))) == 4

    client = MlflowClient()
    run = client.get_run(res["meta"]["eval_run_id"])
    assert run.data.tags["train_run_id"] == train_run
    assert "realworld_test_macro_f1_measured" in run.data.metrics
    train = client.get_run(train_run)
    assert "eval.bitext_test_macro_f1" in train.data.metrics
    assert train.data.tags["last_eval_run_id"] == res["meta"]["eval_run_id"]


def test_load_model_rejects_non_logreg() -> None:
    resolved = ResolvedModel("models:/x@a", "support-router-encoder", "1", "r", {}, {})
    with pytest.raises(NotImplementedError):
        run_eval.load_model(resolved, KeywordEmbedder())


def test_report_handles_unqualified_threshold() -> None:
    assert fmt(None) == "-" and fmt(True) == "yes" and fmt(float("nan")) == "n/a"
    thr: dict[str, Any] = {
        "value": 1.0,
        "qualified": False,
        "reason": "none",
        "target_precision": 0.97,
        "min_routed": 50,
        "dev": {"n": 1, "routed": 0, "precision": None, "coverage": 0.0, "fallback_rate": 1.0},
        "dev_best_supported": None,
    }
    from support_query_router.evaluation.report import _best_line

    assert "no threshold routes" in _best_line(thr)
    assert callable(render_report)


def test_main_wires_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}
    monkeypatch.setattr(run_eval, "evaluate", lambda uri, opts: seen.update(uri=uri, opts=opts))
    monkeypatch.setattr(run_eval.mlflow, "set_tracking_uri", lambda uri: seen.update(t=uri))
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    assert run_eval.main(["--model", "models:/m@a", "--no-latency", "--bootstrap", "5"]) == 0
    assert seen["uri"] == "models:/m@a" and seen["t"] == "sqlite:///mlruns.db"
    assert seen["opts"].latency is False and seen["opts"].n_bootstrap == 5


def test_train_main_wires_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}
    monkeypatch.setattr(train_logreg, "train", lambda cfg, emb, path, cache: seen.update(c=cfg))
    monkeypatch.setattr(train_logreg.mlflow, "set_tracking_uri", lambda uri: None)
    repo = Path(__file__).resolve().parents[2]
    assert train_logreg.main(["--config", str(repo / "configs" / "train_logreg.yaml")]) == 0
    assert seen["c"].registered_name == "support-router-logreg"
