import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "check_env.py"
spec = importlib.util.spec_from_file_location("check_env", SCRIPT)
assert spec and spec.loader
check_env = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_env)

EXAMPLE = "# comment\n\nGROQ_API_KEY=changeme\nAPI_KEY=changeme\nQDRANT_URL=http://x\n"


def test_variable_names_skips_comments_and_blanks() -> None:
    assert check_env.variable_names(EXAMPLE) == ["GROQ_API_KEY", "API_KEY", "QDRANT_URL"]


def test_placeholder_counts_as_missing() -> None:
    present, missing = check_env.check(["A", "B", "C"], {"A": "real", "B": "changeme"})
    assert present == ["A"]
    assert missing == ["B", "C"]


def test_main_never_prints_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    example = tmp_path / ".env.example"
    example.write_text(EXAMPLE, encoding="utf-8")
    secret = "fake-value-for-test-123"  # noqa: S105 - test fixture, not a real secret
    monkeypatch.setenv("GROQ_API_KEY", secret)
    monkeypatch.delenv("API_KEY", raising=False)
    monkeypatch.setenv("QDRANT_URL", "http://localhost:6333")

    code = check_env.main([str(example)])

    out = capsys.readouterr().out
    assert code == 1
    assert secret not in out
    assert "http://localhost:6333" not in out
    assert "set      GROQ_API_KEY" in out
    assert "MISSING  API_KEY" in out


def test_main_returns_zero_when_all_set(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    example = tmp_path / ".env.example"
    example.write_text("ONLY_ONE=changeme\n", encoding="utf-8")
    monkeypatch.setenv("ONLY_ONE", "value")
    assert check_env.main([str(example)]) == 0


def test_export_prefix_is_stripped() -> None:
    assert check_env.variable_names("export A=1\nB=2\n") == ["A", "B"]


def test_template_and_padded_placeholders_count_as_missing() -> None:
    env = {"A": "https://mlflow.example.com/<user>/x", "B": " changeme ", "C": "ok"}
    present, missing = check_env.check(["A", "B", "C"], env)
    assert present == ["C"]
    assert missing == ["A", "B"]


def test_bom_does_not_hide_first_variable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    example = tmp_path / ".env.example"
    example.write_bytes("﻿FIRST=changeme\n".encode())
    monkeypatch.setenv("FIRST", "real")
    assert check_env.main([str(example)]) == 0
    assert "1 set, 0 missing" in capsys.readouterr().out


def test_missing_example_file_is_reported(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert check_env.main([str(tmp_path / "nope")]) == 2
    assert "not found" in capsys.readouterr().err
