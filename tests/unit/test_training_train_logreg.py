"""Train on synthetic parquet with a fake embedder and a throwaway SQLite MLflow store."""

import hashlib
from collections.abc import Iterator, Sequence
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pytest
from mlflow.tracking import MlflowClient

from support_query_router.models.types import TOPICS
from support_query_router.training import train_logreg
from support_query_router.training.config import TrainConfig
from support_query_router.training.registry import (
    SHA_TAG,
    ModelHashMismatch,
    load_sklearn_checked,
    resolve_model,
)


class KeywordEmbedder:
    model_name = "fake/keyword"

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        rows = []
        for text in texts:
            seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "little")
            v = np.random.default_rng(seed).normal(0, 0.5, len(TOPICS))
            for i, topic in enumerate(TOPICS):
                if topic.lower() in text.lower():
                    v[i] += 2.0
            rows.append(v)
        return np.asarray(rows, dtype=np.float32)


def _split(n_per_topic: int, tag: str) -> pd.DataFrame:
    rows = [
        {"id": f"{tag}-{t}-{k}", "text": f"{t.lower()} {tag} question {k}", "topic": t}
        for t in TOPICS
        for k in range(n_per_topic)
    ]
    return pd.DataFrame(rows)


@pytest.fixture
def mlflow_store(tmp_path: Path) -> Iterator[Path]:
    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"sqlite:///{(tmp_path / 'mlruns.db').as_posix()}")
    yield tmp_path
    mlflow.set_tracking_uri(previous)


def _config(tmp_path: Path) -> tuple[TrainConfig, Path]:
    _split(12, "train").to_parquet(tmp_path / "bitext_train.parquet")
    _split(4, "val").to_parquet(tmp_path / "bitext_val.parquet")
    cfg = TrainConfig.model_validate(
        {
            "seed": 42,
            "registered_name": "support-router-logreg",
            "alias": "challenger",
            "experiment": "unit",
            "embedding": {"model_name": "fake/keyword", "batch_size": 8},
            "logreg": {"c_grid": [0.01, 1.0], "class_weight": "balanced", "max_iter": 500},
            "data": {
                "train": str(tmp_path / "bitext_train.parquet"),
                "val": str(tmp_path / "bitext_val.parquet"),
            },
        }
    )
    path = tmp_path / "train.yaml"
    path.write_text("seed: 42\n", encoding="utf-8")
    return cfg, path


def test_tune_c_prefers_better_and_smaller_on_ties(tmp_path: Path) -> None:
    cfg, _ = _config(tmp_path)
    emb = KeywordEmbedder()
    tr, va = _split(12, "train"), _split(4, "val")
    result = train_logreg.tune_c(
        emb.embed(tr["text"].tolist()), tr["topic"].tolist(),
        emb.embed(va["text"].tolist()), va["topic"].tolist(), cfg,
    )  # fmt: skip
    assert set(result.val_macro_f1) == {0.01, 1.0}
    best = max(result.val_macro_f1.values())
    assert result.val_macro_f1[result.best_c] == best
    assert result.best_c == min(c for c, s in result.val_macro_f1.items() if s == best)


def test_train_logs_registers_and_loads_with_hash_check(mlflow_store: Path) -> None:
    cfg, cfg_path = _config(mlflow_store)
    result = train_logreg.train(
        cfg, KeywordEmbedder(), cfg_path, mlflow_store / "cache", mlflow_store / "art"
    )
    assert result.version == "1" and result.val_macro_f1 > 0.8
    assert list((mlflow_store / "cache").glob("bitext_train-*.npy"))

    resolved = resolve_model("models:/support-router-logreg@challenger")
    assert resolved.run_id == result.run_id and resolved.version == "1"
    assert resolved.params["embedding.model_name"] == "fake/keyword"
    assert resolved.params["logreg.C"] == str(result.best_c)
    run = MlflowClient().get_run(result.run_id)
    assert run.data.tags["data.bitext_train.md5"]
    assert run.data.metrics["bitext_val_macro_f1"] == pytest.approx(result.val_macro_f1)
    assert resolve_model("models:/support-router-logreg/1").run_id == result.run_id

    clf = load_sklearn_checked(resolved)
    assert sorted(clf.classes_) == sorted(TOPICS)

    MlflowClient().set_model_version_tag("support-router-logreg", "1", SHA_TAG, "0" * 64)
    with pytest.raises(ModelHashMismatch):
        load_sklearn_checked(resolve_model("models:/support-router-logreg/1"))


def test_resolve_model_rejects_other_uris() -> None:
    with pytest.raises(ValueError, match="expected models:/"):
        resolve_model("runs:/abc/model")
