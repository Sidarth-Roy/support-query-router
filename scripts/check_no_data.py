"""Fail if git tracks dataset or model files (SPEC R5.1, CLAUDE.md hard constraints).

Forbidden: anything under data/ (any case), and data or model files (*.onnx, *.parquet,
*.csv, *.pt, *.pth, *.safetensors, *.pkl, *.joblib, *.skops) outside tests/fixtures/.
Allowed inside data/: *.dvc files, dvc.lock and .gitignore files (DVC's own metadata).
Usage: python scripts/check_no_data.py   (reads `git ls-files` from the current repo)
"""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Iterable
from pathlib import PurePosixPath

FORBIDDEN_SUFFIXES = (
    ".onnx",
    ".parquet",
    ".csv",
    ".pt",
    ".pth",
    ".safetensors",
    ".pkl",
    ".joblib",
    ".skops",
)
ALLOWED_DATA_NAMES = ("dvc.lock", ".gitignore")
FIXTURES_DIR = "tests/fixtures"


def _is_dvc_metadata(path: PurePosixPath) -> bool:
    return path.suffix == ".dvc" or path.name in ALLOWED_DATA_NAMES


def violations(paths: Iterable[str]) -> list[str]:
    """Return the tracked paths that must not be in git."""
    bad: list[str] = []
    for raw in paths:
        path = PurePosixPath(raw.replace("\\", "/"))
        if _is_dvc_metadata(path):
            continue
        in_fixtures = path.parts[:2] == tuple(FIXTURES_DIR.split("/"))
        under_data = bool(path.parts) and path.parts[0].lower() == "data"
        bad_suffix = path.suffix.lower() in FORBIDDEN_SUFFIXES and not in_fixtures
        if under_data or bad_suffix:
            bad.append(raw)
    return bad


def tracked_files() -> list[str]:
    out = subprocess.run(
        ["git", "ls-files", "-z"],  # noqa: S607
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return [p for p in out.split("\0") if p]


def main() -> int:
    bad = violations(tracked_files())
    if bad:
        print("Data or model files are tracked by git (use DVC instead):")
        for path in bad:
            print(f"  {path}")
        return 1
    print("ok: no data or model files tracked")
    return 0


if __name__ == "__main__":
    sys.exit(main())
