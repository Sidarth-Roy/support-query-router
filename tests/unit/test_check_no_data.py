"""Tests for scripts/check_no_data.py."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest


def _load() -> ModuleType:
    path = Path(__file__).resolve().parents[2] / "scripts" / "check_no_data.py"
    spec = importlib.util.spec_from_file_location("check_no_data", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["check_no_data"] = module
    spec.loader.exec_module(module)
    return module


check_no_data = _load()


@pytest.mark.parametrize(
    "path",
    [
        "data/raw/x.csv",
        "data/anything.txt",
        "models/m.onnx",
        "src/pkg/table.parquet",
        "docs/export.csv",
        "tests/other/x.csv",
        "tests/fixtures_not/x.csv",
    ],
)
def test_forbidden_paths_are_reported(path: str) -> None:
    assert check_no_data.violations([path]) == [path]


@pytest.mark.parametrize(
    "path",
    [
        "data/raw.dvc",
        "data/processed/train.parquet.dvc",
        "data/.gitignore",
        "data/raw/.gitignore",
        "dvc.lock",
        "data/dvc.lock",
        "tests/fixtures/tiny.csv",
        "tests/fixtures/models/tiny.onnx",
        "src/support_query_router/app.py",
        "database/schema.sql",
    ],
)
def test_allowed_paths_pass(path: str) -> None:
    assert check_no_data.violations([path]) == []


def test_windows_separators_are_normalised() -> None:
    assert check_no_data.violations(["data\\x.csv"]) == ["data\\x.csv"]


@pytest.mark.parametrize(
    "path", ["Data/raw/x.txt", "DATA\\raw\\x.json", "models/m.safetensors", "m.pkl", "w.pt"]
)
def test_case_and_model_formats_are_caught(path: str) -> None:
    assert check_no_data.violations([path]) == [path]


def test_main_reports_tracked_files(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(check_no_data, "tracked_files", lambda: ["README.md", "data/x.csv"])
    assert check_no_data.main() == 1
    assert "data/x.csv" in capsys.readouterr().out
    monkeypatch.setattr(check_no_data, "tracked_files", lambda: ["README.md"])
    assert check_no_data.main() == 0


def test_tracked_files_reads_this_repo() -> None:
    assert "pyproject.toml" in check_no_data.tracked_files()
