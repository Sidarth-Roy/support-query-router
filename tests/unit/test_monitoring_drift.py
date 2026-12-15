"""Drift report: PSI maths and the command, offline with a tiny model and a keyword embedder."""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from support_query_router.evaluation.thresholds import write_threshold_entry
from support_query_router.monitoring import drift
from support_query_router.serving import bundle as bundle_module
from support_query_router.serving.bundle import BUNDLE_FILE, write_bundle
from support_query_router.training.config import FrozenSplitError

WORDS = ("card", "transfer")
URI = "models:/support-router-logreg/7"


class KeywordEmbedder:
    model_name = "fake/keyword"

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), 3), dtype=np.float32)
        for i, text in enumerate(texts):
            hits = [j for j, word in enumerate(WORDS) if word in text.lower()]
            out[i, hits[0] if hits else 2] = 1.0
        return out


def write_model_files(tmp: Path) -> None:
    x = np.repeat(np.eye(3), 5, axis=0) + np.random.default_rng(0).normal(0, 0.05, (15, 3))
    y = ["CARD_ORDER"] * 5 + ["TRANSFERS"] * 5 + ["OUT_OF_SCOPE"] * 5
    meta = {"name": "logreg", "version": "7", "registry_uri": URI, "embedding_model": "fake"}
    write_bundle(tmp / BUNDLE_FILE, LogisticRegression().fit(x, y), **meta)
    entry = {"threshold": 0.4, "qualified": True, "calibration": {"method": "none"}}
    write_threshold_entry("logreg", {**entry, "model_uri": URI}, tmp / "thresholds.yaml")


def test_psi_is_zero_for_the_same_distribution() -> None:
    x = np.random.default_rng(0).normal(size=1000)
    assert drift.numeric_psi(x, x) == pytest.approx(0.0)
    assert drift.psi_from_shares(np.array([0.5, 0.5]), np.array([0.5, 0.5])) == 0.0


def test_psi_grows_with_shift() -> None:
    rng = np.random.default_rng(0)
    ref = rng.normal(size=2000)
    small = drift.numeric_psi(ref, rng.normal(0.1, 1, 2000))
    big = drift.numeric_psi(ref, rng.normal(2.0, 1, 2000))
    assert small < drift.MODERATE < drift.MAJOR < big


def test_psi_is_finite_with_empty_bins() -> None:
    ref = np.array([0.5, 0.5, 0.0, 0.0])
    assert np.isfinite(drift.psi_from_shares(ref, np.array([0.0, 0.0, 0.5, 0.5])))


def test_status_bands() -> None:
    assert [drift.status(v) for v in (0.05, 0.1, 0.3)] == ["stable", "moderate", "major"]


def write_split(path: Path, texts: list[str]) -> Path:
    pd.DataFrame({"text": texts}).to_parquet(path)
    return path


def run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, current: list[str]
) -> tuple[int, dict[str, Any]]:
    write_model_files(tmp_path)
    monkeypatch.setattr(bundle_module, "FastEmbedEmbedder", lambda _name: KeywordEmbedder())
    ref = write_split(tmp_path / "b77_train.parquet", ["my card", "send a transfer", "hello"] * 20)
    cur = write_split(tmp_path / "realworld_dev.parquet", current)
    code = drift.main(
        [
            *("--reference", str(ref), "--current", str(cur)),
            *("--model-dir", str(tmp_path), "--thresholds", str(tmp_path / "thresholds.yaml")),
            *("--out", str(tmp_path / "out"), "--current-n", "30"),
        ]
    )
    md = (tmp_path / "out" / "drift-realworld_dev.md").read_text("utf-8")
    report = json.loads((tmp_path / "out" / "drift-realworld_dev.json").read_text("utf-8"))
    assert "| predicted_topic_mix |" in md
    return code, report


def test_command_reports_no_drift_on_the_same_mix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code, report = run(tmp_path, monkeypatch, ["my card", "send a transfer", "hello"] * 10)
    assert code == 0
    assert report["inputs"]["current_n"] == 30
    assert all(v["status"] == "stable" for v in report["result"]["psi"].values())


def test_command_fails_on_major_drift_and_never_writes_text(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    private = "please wire money to account 12345678 now"
    code, report = run(tmp_path, monkeypatch, [f"{private} transfer"] * 40)
    assert code == 1
    assert report["result"]["psi"]["predicted_topic_mix"]["status"] == "major"
    for name in ("drift-realworld_dev.md", "drift-realworld_dev.json"):
        assert "12345678" not in (tmp_path / "out" / name).read_text("utf-8")


def test_sample_is_seeded_and_refuses_test_splits(tmp_path: Path) -> None:
    path = write_split(tmp_path / "realworld_dev.parquet", [f"q{i}" for i in range(100)])
    assert drift.sample_texts([path], 10, 1) == drift.sample_texts([path], 10, 1)
    assert len(drift.sample_texts([path], 500, 1)) == 100
    with pytest.raises(FrozenSplitError):
        drift.sample_texts([write_split(tmp_path / "realworld_test.parquet", ["x"])], 1, 1)
