"""MLflow registry helpers: experiments, model resolution and hash-checked loading (R6.2)."""

from __future__ import annotations

import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlflow
from mlflow.tracking import MlflowClient

from support_query_router.training.tracking import file_sha256

MODEL_FILE = "model.skops"
SHA_TAG = "model_sha256"
LOCAL_ARTIFACT_ROOT = Path("mlartifacts")

_MODELS_URI = re.compile(r"^models:/(?P<name>[^/@]+)(?:@(?P<alias>[\w-]+)|/(?P<version>\d+))$")


class ModelHashMismatch(RuntimeError):
    """The downloaded model file does not match the hash recorded at training time."""


@dataclass(frozen=True)
class ResolvedModel:
    uri: str
    name: str
    version: str
    run_id: str
    params: dict[str, str]
    tags: dict[str, str]


def ensure_experiment(name: str, artifact_root: Path | None = None) -> str:
    """Create the experiment if needed. With a local SQLite store, artifacts go to mlartifacts/."""
    existing = mlflow.get_experiment_by_name(name)
    if existing is not None:
        return str(existing.experiment_id)
    location = None
    if mlflow.get_tracking_uri().startswith("sqlite:"):
        location = (artifact_root or LOCAL_ARTIFACT_ROOT).resolve().as_uri()
    return str(mlflow.create_experiment(name, artifact_location=location))


def resolve_model(uri: str, client: MlflowClient | None = None) -> ResolvedModel:
    """Resolve `models:/<name>@<alias>` or `models:/<name>/<version>` to a registry version."""
    match = _MODELS_URI.match(uri)
    if not match:
        raise ValueError(f"expected models:/<name>@<alias> or models:/<name>/<version>, got {uri}")
    client = client or MlflowClient()
    name = match["name"]
    mv: Any = (
        client.get_model_version_by_alias(name, match["alias"])
        if match["alias"]
        else client.get_model_version(name, match["version"])
    )
    run = client.get_run(mv.run_id)
    return ResolvedModel(
        uri=uri,
        name=name,
        version=str(mv.version),
        run_id=str(mv.run_id),
        params=dict(run.data.params),
        tags=dict(mv.tags or {}),
    )


def load_sklearn_checked(resolved: ResolvedModel) -> Any:
    """Download the registered version, verify the skops file hash, then load it."""
    import mlflow.sklearn

    version_uri = f"models:/{resolved.name}/{resolved.version}"
    with tempfile.TemporaryDirectory() as tmp:
        local = Path(mlflow.artifacts.download_artifacts(artifact_uri=version_uri, dst_path=tmp))
        expected = resolved.tags.get(SHA_TAG)
        actual = file_sha256(local / MODEL_FILE)
        if not expected or actual != expected:
            raise ModelHashMismatch(
                f"{version_uri}: {MODEL_FILE} sha256 {actual} != recorded {expected}"
            )
        return mlflow.sklearn.load_model(str(local))
