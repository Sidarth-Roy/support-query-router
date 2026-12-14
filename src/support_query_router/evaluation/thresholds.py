"""configs/thresholds.yaml: one entry per model, each with a sha256 of its content (R6.5)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]

THRESHOLDS_PATH = Path("configs/thresholds.yaml")
HEADER = (
    "# Routing thresholds and calibrators per model (SPEC R6.5, R6.6, ADR 0012).\n"
    "# Written by `python -m support_query_router.evaluation.run_eval`; do not edit by hand.\n"
    "# Fitted on realworld_dev + oos_dev only. `sha256` covers every other key of the entry.\n"
)


class ThresholdHashMismatch(ValueError):
    """An entry was edited after it was written."""


def entry_hash(entry: dict[str, Any]) -> str:
    body = {k: v for k, v in entry.items() if k != "sha256"}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def read_thresholds(path: Path = THRESHOLDS_PATH) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    return data if isinstance(data, dict) else {}


def write_threshold_entry(model: str, entry: dict[str, Any], path: Path = THRESHOLDS_PATH) -> str:
    """Replace `model`'s entry, keeping other models; returns the entry's sha256."""
    data = read_thresholds(path)
    sealed = {k: v for k, v in entry.items() if k != "sha256"}
    sealed["sha256"] = entry_hash(sealed)
    data[model] = sealed
    path.parent.mkdir(parents=True, exist_ok=True)
    body = yaml.safe_dump(data, sort_keys=False, default_flow_style=None, width=100)
    path.write_text(HEADER + body, encoding="utf-8", newline="\n")
    return str(sealed["sha256"])


def load_threshold_entry(model: str, path: Path = THRESHOLDS_PATH) -> dict[str, Any]:
    """Read one model's entry and verify its hash."""
    entry = read_thresholds(path).get(model)
    if not isinstance(entry, dict):
        raise KeyError(f"{path} has no entry for {model!r}")
    if entry.get("sha256") != entry_hash(entry):
        raise ThresholdHashMismatch(f"{path}: entry {model!r} does not match its sha256")
    return entry
