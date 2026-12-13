"""MLflow tracking setup and run provenance (SPEC R6.1): git SHA, data hashes."""

from __future__ import annotations

import hashlib
import os
import subprocess  # nosec B404 - fixed git commands only
from collections.abc import Mapping
from pathlib import Path

LOCAL_TRACKING_URI = "sqlite:///mlruns.db"
PLACEHOLDERS = {"", "changeme"}
EXPERIMENT = "support-router"


def resolve_tracking_uri(env: Mapping[str, str] | None = None) -> str:
    """MLFLOW_TRACKING_URI when set to a real value, else the local SQLite store."""
    value = (env if env is not None else os.environ).get("MLFLOW_TRACKING_URI", "").strip()
    if value in PLACEHOLDERS or "changeme" in value:
        return LOCAL_TRACKING_URI
    return value


def git_sha(cwd: Path | None = None) -> str:
    """HEAD commit, with a '-dirty' suffix when tracked files have uncommitted changes."""
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"],  # noqa: S607
            cwd=cwd,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],  # noqa: S607
            cwd=cwd,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return f"{sha}-dirty" if dirty else sha


def file_md5(path: Path) -> str:
    """MD5 of the file bytes: the same hash DVC records for the file in dvc.lock."""
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def data_hashes(paths: Mapping[str, Path]) -> dict[str, str]:
    """Tag names `data.<name>.md5` for each data file used by a run."""
    return {f"data.{name}.md5": file_md5(path) for name, path in paths.items()}
