"""Train on synthetic parquet with a fake embedder and a throwaway SQLite MLflow store."""

import hashlib
from collections.abc import Iterator, Sequence
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pytest
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from support_query_router.models.types import LABELS, OUT_OF_SCOPE, TOPICS
from support_query_router.training import train_logreg
from support_query_router.training.config import FrozenSplitError, TrainConfig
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


def _oos(n: int, tag: str) -> pd.DataFrame:
    rows = [
        {"id": f"{tag}-oos-{k}", "text": f"weather on mars {tag} {k}", "topic": OUT_OF_SCOPE}
        for k in range(n)
    ]
    return pd.DataFrame(rows)


@pytest.fixture
def mlflow_store(tmp_path: Path) -> Iterator[Path]:
    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"sqlite:///{(tmp_path / 'mlruns.db').as_posix()}")
    yield tmp_path
    mlflow.set_tracking_uri(previous)


def _config(tmp_path: Path) -> tuple[TrainConfig, Path]:
    _split(12, "train").to_parquet(tmp_path / "b77_train.parquet")
    _oos(24, "train").to_parquet(tmp_path / "oos_train.parquet")
    _split(4, "val").to_parquet(tmp_path / "b77_val.parquet")
    cfg = TrainConfig.model_validate(
        {
            "seed": 42,
            "registered_name": "support-router-logreg",
            "alias": "candidate",
            "experiment": "unit",
            "embedding": {"model_name": "fake/keyword", "batch_size": 8},
            "logreg": {"c_grid": [0.01, 1.0], "class_weight": "balanced", "max_iter": 500},
            "data": {
                "train": [
                    str(tmp_path / "b77_train.parquet"),
                    str(tmp_path / "oos_train.parquet"),
                ],
                "val": str(tmp_path / "b77_val.parquet"),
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
    assert list((mlflow_store / "cache").glob("b77_train-*.npy"))
    assert list((mlflow_store / "cache").glob("oos_train-*.npy"))

    resolved = resolve_model("models:/support-router-logreg@candidate")
    assert resolved.run_id == result.run_id and resolved.version == "1"
    assert resolved.params["embedding.model_name"] == "fake/keyword"
    assert resolved.params["logreg.C"] == str(result.best_c)
    run = MlflowClient().get_run(result.run_id)
    assert run.data.tags["data.b77_train.md5"] and run.data.tags["data.oos_train.md5"]
    assert run.data.params["n_train_out_of_scope"] == "24"
    assert run.data.metrics["b77_val_macro_f1"] == pytest.approx(result.val_macro_f1)
    with pytest.raises(MlflowException):  # training never sets @challenger (R6.2)
        resolve_model("models:/support-router-logreg@challenger")
    assert resolve_model("models:/support-router-logreg/1").run_id == result.run_id

    clf = load_sklearn_checked(resolved)
    assert sorted(clf.classes_) == sorted(LABELS)  # 11 topics + OUT_OF_SCOPE

    MlflowClient().set_model_version_tag("support-router-logreg", "1", SHA_TAG, "0" * 64)
    with pytest.raises(ModelHashMismatch):
        load_sklearn_checked(resolve_model("models:/support-router-logreg/1"))


def test_resolve_model_rejects_other_uris() -> None:
    with pytest.raises(ValueError, match="expected models:/"):
        resolve_model("runs:/abc/model")


def test_training_never_reads_a_test_split(
    mlflow_store: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T-304: the loader is never called with a *_test split, and refuses one if asked."""
    cfg, cfg_path = _config(mlflow_store)
    seen: list[str] = []
    real = train_logreg.load_split

    def spy(path: Path) -> pd.DataFrame:
        seen.append(Path(path).name)
        return real(path)

    monkeypatch.setattr(train_logreg, "load_split", spy)
    train_logreg.train(cfg, KeywordEmbedder(), cfg_path, mlflow_store / "cache")
    assert seen == ["b77_train.parquet", "oos_train.parquet", "b77_val.parquet"]
    assert not [name for name in seen if "_test" in name]
    _split(2, "test").to_parquet(mlflow_store / "realworld_test.parquet")
    with pytest.raises(FrozenSplitError):
        real(mlflow_store / "realworld_test.parquet")


def test_load_split_rejects_unknown_labels(tmp_path: Path) -> None:
    pd.DataFrame({"id": ["a"], "text": ["x"], "topic": ["SEAT"]}).to_parquet(tmp_path / "a.parquet")
    with pytest.raises(ValueError, match="not in the Label enum"):
        train_logreg.load_split(tmp_path / "a.parquet")
