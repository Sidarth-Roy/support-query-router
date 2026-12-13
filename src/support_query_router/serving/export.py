"""Export the served logreg from the MLflow registry to models/serving/logreg.json (R6.2).

Usage: uv run --group pipeline python -m support_query_router.serving.export [--model URI]

The default model is the version configs/thresholds.yaml was fitted for. The registry file's
hash is checked on download; the JSON copy must give the same logits before it is written.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import mlflow
import numpy as np

from support_query_router.evaluation.thresholds import THRESHOLDS_PATH, load_threshold_entry
from support_query_router.features.embeddings import DEFAULT_MODEL
from support_query_router.models.logreg import NAME
from support_query_router.serving.bundle import BUNDLE_FILE, LinearModel, write_bundle
from support_query_router.training.registry import SHA_TAG, load_sklearn_checked, resolve_model
from support_query_router.training.tracking import resolve_tracking_uri

DEFAULT_OUT = Path("models/serving")


def export_logreg(uri: str, out_dir: Path = DEFAULT_OUT) -> Path:
    resolved = resolve_model(uri)
    clf = load_sklearn_checked(resolved)
    probe = np.random.default_rng(0).normal(size=(8, clf.coef_.shape[1]))
    copy = LinearModel(clf.classes_, clf.coef_, clf.intercept_)
    if not np.allclose(copy.decision_function(probe), clf.decision_function(probe)):
        raise ValueError("exported weights do not reproduce the model's logits")
    path = out_dir / BUNDLE_FILE
    sha = write_bundle(
        path,
        clf,
        name=NAME,
        version=resolved.version,
        registry_uri=f"models:/{resolved.name}/{resolved.version}",
        run_id=resolved.run_id,
        source_sha256=resolved.tags[SHA_TAG],
        embedding_model=resolved.tags.get("embedding_model", DEFAULT_MODEL),
    )
    print(f"export: {path} ({resolved.name} version {resolved.version}, sha256 {sha})")
    return path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", help="models:/<name>/<version> or @alias")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)
    mlflow.set_tracking_uri(resolve_tracking_uri())
    uri = args.model or str(load_threshold_entry(NAME, THRESHOLDS_PATH)["model_uri"])
    export_logreg(uri, args.out)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
