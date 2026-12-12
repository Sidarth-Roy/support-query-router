"""Tests for the Claude Code hook scripts in .claude/hooks/."""

import importlib.util
import json
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

HOOKS = Path(__file__).resolve().parents[2] / ".claude" / "hooks"


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, HOOKS / f"{name}.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


format_python = _load("format_python")
stop_tests = _load("stop_tests")


class FakeRun:
    def __init__(self, returncode: int = 0, stdout: str = "", stderr: str = "") -> None:
        self.calls: list[list[str]] = []
        self.kwargs: list[dict[str, Any]] = []
        self._result = SimpleNamespace(returncode=returncode, stdout=stdout, stderr=stderr)

    def __call__(self, cmd: list[str], **kwargs: Any) -> Any:
        self.calls.append(cmd)
        self.kwargs.append(kwargs)
        return self._result


def _edit(path: str) -> str:
    return json.dumps({"tool_name": "Edit", "tool_input": {"file_path": path}})


def test_non_python_file_is_ignored() -> None:
    run = FakeRun()
    assert format_python.main(_edit("/x/README.md"), run) == 0
    assert run.calls == []


def test_python_file_runs_format_and_check_fix() -> None:
    run = FakeRun()
    assert format_python.main(_edit("/x/a.py"), run) == 0
    assert run.calls == [
        ["uv", "run", "ruff", "format", "--", "/x/a.py"],
        ["uv", "run", "ruff", "check", "--fix", "--", "/x/a.py"],
    ]


def test_ruff_failure_still_exits_zero_and_reports(capsys: Any) -> None:
    run = FakeRun(returncode=1, stdout="E501 unfixable")
    assert format_python.main(_edit("/x/a.py"), run) == 0
    assert "E501 unfixable" in capsys.readouterr().err


def test_format_hook_malformed_stdin() -> None:
    run = FakeRun()
    for bad in ("not json", "", "[]", '{"tool_input": 3}', '{"tool_input": {"file_path": 5}}'):
        assert format_python.main(bad, run) == 0
    assert run.calls == []


def test_stop_hook_active_skips_tests() -> None:
    run = FakeRun(returncode=1)
    assert stop_tests.main(json.dumps({"stop_hook_active": True}), run) == 0
    assert run.calls == []


def test_failing_tests_exit_two_with_tail(capsys: Any) -> None:
    run = FakeRun(returncode=1, stdout="\n".join(f"line{i}" for i in range(100)))
    assert stop_tests.main(json.dumps({"stop_hook_active": False}), run) == 2
    assert run.calls == [["task", "test"]]
    err = capsys.readouterr().err
    assert "line99" in err
    assert "line60" in err
    assert "line59\n" not in err
    assert "line0\n" not in err


def test_passing_tests_exit_zero() -> None:
    run = FakeRun(returncode=0)
    assert stop_tests.main("{}", run) == 0
    assert run.calls == [["task", "test"]]


def test_stop_hook_malformed_stdin_still_runs_tests() -> None:
    # Malformed input is treated as "not active": tests still gate the stop.
    run = FakeRun(returncode=0)
    assert stop_tests.main("garbage", run) == 0
    assert stop_tests.main("[1]", run) == 0
    assert run.calls == [["task", "test"], ["task", "test"]]


def test_stop_hook_decodes_output_as_utf8() -> None:
    run = FakeRun(returncode=0)
    stop_tests.main("{}", run)
    assert run.kwargs[-1]["encoding"] == "utf-8"
    assert run.kwargs[-1]["errors"] == "replace"


def test_format_handles_upper_case_and_stub_suffixes() -> None:
    run = FakeRun()
    format_python.main(_edit("/x/A.PY"), run)
    format_python.main(_edit("/x/b.pyi"), run)
    assert len(run.calls) == 4
    assert all(kw["encoding"] == "utf-8" for kw in run.kwargs)


def test_format_survives_decode_error() -> None:
    def boom(cmd: list[str], **_: Any) -> Any:
        raise UnicodeDecodeError("utf-8", b"\x81", 0, 1, "bad")

    assert format_python.main(_edit("/x/a.py"), boom) == 0
