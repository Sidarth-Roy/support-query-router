from pathlib import Path

import pytest

from support_query_router.evaluation.thresholds import (
    ThresholdHashMismatch,
    entry_hash,
    load_threshold_entry,
    read_thresholds,
    write_threshold_entry,
)


def test_write_read_verify_and_keep_other_models(tmp_path: Path) -> None:
    path = tmp_path / "thresholds.yaml"
    assert read_thresholds(path) == {}
    sha = write_threshold_entry(
        "logreg", {"threshold": 0.8, "calibration": {"method": "none"}}, path
    )
    write_threshold_entry("encoder", {"threshold": 0.5}, path)
    entry = load_threshold_entry("logreg", path)
    assert entry["sha256"] == sha == entry_hash(entry)
    assert entry["threshold"] == 0.8
    assert load_threshold_entry("encoder", path)["threshold"] == 0.5
    assert path.read_text(encoding="utf-8").startswith("# Routing thresholds")


def test_tampered_entry_and_missing_model(tmp_path: Path) -> None:
    path = tmp_path / "thresholds.yaml"
    write_threshold_entry("logreg", {"threshold": 0.8}, path)
    path.write_text(path.read_text(encoding="utf-8").replace("0.8", "0.1"), encoding="utf-8")
    with pytest.raises(ThresholdHashMismatch):
        load_threshold_entry("logreg", path)
    with pytest.raises(KeyError):
        load_threshold_entry("llm", path)
    path.write_text("- not a mapping\n", encoding="utf-8")
    assert read_thresholds(path) == {}
