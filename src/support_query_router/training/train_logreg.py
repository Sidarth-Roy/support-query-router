"""Train the `logreg` classifier (T-301): embeddings -> LogisticRegression, C tuned on val.

Usage: uv run --group pipeline python -m support_query_router.training.train_logreg [--config PATH]

Trains on bitext_train only, tunes C on bitext_val (macro F1), logs to MLflow, registers
`support-router-logreg` and points the `@challenger` alias at the new version. No *_test
split is read here; test metrics are logged back to this run by the eval harness (T-302).
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlflow
import numpy.typing as npt
import pandas as pd  # type: ignore[import-untyped]
from mlflow.tracking import MlflowClient
from sklearn.linear_model import LogisticRegression  # type: ignore[import-untyped]

from support_query_router.evaluation.metrics import accuracy, macro_f1
from support_query_router.features.embeddings import Embedder, FastEmbedEmbedder, cached_embed
from support_query_router.models.types import TOPICS
from support_query_router.training.config import DEFAULT_CONFIG, TrainConfig, load_train_config
from support_query_router.training.registry import MODEL_FILE, SHA_TAG, ensure_experiment
from support_query_router.training.tracking import (
    data_hashes,
    file_sha256,
    git_sha,
    resolve_tracking_uri,
)


@dataclass(frozen=True)
class TuneResult:
    best_c: float
    val_macro_f1: dict[float, float]
    model: Any


@dataclass(frozen=True)
class TrainResult:
    run_id: str
    version: str
    best_c: float
    val_accuracy: float
    val_macro_f1: float


def tune_c(
    x_train: npt.ArrayLike,
    y_train: Sequence[str],
    x_val: npt.ArrayLike,
    y_val: Sequence[str],
    cfg: TrainConfig,
) -> TuneResult:
    """Fit one model per C on train, score macro F1 on val; ties go to the smaller C."""
    scores: dict[float, float] = {}
    best: tuple[float, float, Any] | None = None
    for c in cfg.logreg.c_grid:  # ascending, so ">" keeps the smaller C on ties
        # scikit-learn 1.10 deprecates C; alpha = 1 / C is the same model (sklearn docs).
        clf = LogisticRegression(
            alpha=1.0 / c,
            class_weight=cfg.logreg.class_weight,
            max_iter=cfg.logreg.max_iter,
            random_state=cfg.seed,
        ).fit(x_train, list(y_train))
        score = macro_f1(y_val, clf.predict(x_val), labels=TOPICS)
        scores[c] = score
        print(f"train_logreg: C={c:g} val macro F1 {score:.4f}", flush=True)
        if best is None or score > best[1]:
            best = (c, score, clf)
    assert best is not None  # noqa: S101 - c_grid has min_length=1
    return TuneResult(best_c=best[0], val_macro_f1=scores, model=best[2])


def _load_split(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path, columns=["id", "text", "topic"])
    unknown = sorted(set(df["topic"]) - set(TOPICS))
    if unknown:
        raise ValueError(f"{path}: topics not in the Topic enum: {unknown}")
    return df


def train(
    cfg: TrainConfig,
    embedder: Embedder,
    config_path: Path,
    cache_dir: Path,
    artifact_root: Path | None = None,
) -> TrainResult:
    train_df, val_df = _load_split(cfg.data.train), _load_split(cfg.data.val)
    x_train = cached_embed(embedder, train_df["text"].tolist(), "bitext_train", cache_dir)
    x_val = cached_embed(embedder, val_df["text"].tolist(), "bitext_val", cache_dir)
    tuned = tune_c(x_train, train_df["topic"].tolist(), x_val, val_df["topic"].tolist(), cfg)
    val_pred = tuned.model.predict(x_val)
    val_acc = accuracy(val_df["topic"].tolist(), val_pred)
    val_f1 = tuned.val_macro_f1[tuned.best_c]

    ensure_experiment(cfg.experiment, artifact_root)
    mlflow.set_experiment(cfg.experiment)
    client = MlflowClient()
    with mlflow.start_run(run_name=f"train-logreg-C{tuned.best_c:g}") as run:
        mlflow.set_tags(
            {
                "git_sha": git_sha(),
                "model": "logreg",
                "stage": "train",
                **data_hashes({"bitext_train": cfg.data.train, "bitext_val": cfg.data.val}),
            }
        )
        mlflow.log_params(
            {
                "seed": cfg.seed,
                "embedding.model_name": embedder.model_name,
                "embedding.batch_size": cfg.embedding.batch_size,
                "logreg.c_grid": json.dumps(cfg.logreg.c_grid),
                "logreg.C": tuned.best_c,
                "logreg.class_weight": str(cfg.logreg.class_weight),
                "logreg.max_iter": cfg.logreg.max_iter,
                "n_train": len(train_df),
                "n_val": len(val_df),
            }
        )
        mlflow.log_metrics({"bitext_val_accuracy": val_acc, "bitext_val_macro_f1": val_f1})
        for i, (c, score) in enumerate(sorted(tuned.val_macro_f1.items())):
            mlflow.log_metric("tune_val_macro_f1", score, step=i)
            mlflow.log_metric("tune_C", c, step=i)
        mlflow.log_artifact(str(config_path), artifact_path="config")
        info = mlflow.sklearn.log_model(
            tuned.model,
            name="model",
            serialization_format="skops",
            registered_model_name=cfg.registered_name,
        )
        version = str(info.registered_model_version)
        with tempfile.TemporaryDirectory() as tmp:
            local = Path(mlflow.artifacts.download_artifacts(info.model_uri, dst_path=tmp))
            sha = file_sha256(local / MODEL_FILE)
        mlflow.set_tag(SHA_TAG, sha)
        client.set_model_version_tag(cfg.registered_name, version, SHA_TAG, sha)
        client.set_model_version_tag(
            cfg.registered_name, version, "embedding_model", embedder.model_name
        )
        client.set_registered_model_alias(cfg.registered_name, cfg.alias, version)
        run_id = run.info.run_id
    print(
        f"train_logreg: run {run_id}, {cfg.registered_name} version {version} "
        f"@{cfg.alias}, C={tuned.best_c:g}, val macro F1 {val_f1:.4f}",
        flush=True,
    )
    return TrainResult(run_id, version, tuned.best_c, val_acc, val_f1)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--cache-dir", type=Path, default=Path("data/cache/embeddings"))
    args = parser.parse_args(argv)
    cfg = load_train_config(args.config)
    mlflow.set_tracking_uri(resolve_tracking_uri())
    embedder = FastEmbedEmbedder(cfg.embedding.model_name, batch_size=cfg.embedding.batch_size)
    train(cfg, embedder, args.config, args.cache_dir)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
