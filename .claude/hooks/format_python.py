"""PostToolUse hook: format and lint-fix the one Python file Claude just edited.

Reads the hook JSON from stdin, uses tool_input.file_path, and runs ruff on that
file only. Never blocks: always exits 0, printing ruff output to stderr.
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Callable
from typing import Any

RunFn = Callable[..., Any]


def _file_path(stdin_text: str) -> str | None:
    try:
        payload = json.loads(stdin_text)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(payload, dict):
        return None
    tool_input = payload.get("tool_input")
    if not isinstance(tool_input, dict):
        return None
    path = tool_input.get("file_path")
    return path if isinstance(path, str) else None


def main(stdin_text: str, run: RunFn = subprocess.run) -> int:
    path = _file_path(stdin_text)
    if path is None or not path.endswith(".py"):
        return 0
    for cmd in (
        ["uv", "run", "ruff", "format", path],
        ["uv", "run", "ruff", "check", "--fix", path],
    ):
        try:
            result = run(cmd, capture_output=True, text=True, check=False)
        except OSError as exc:
            print(f"format_python: could not run {cmd[:4]}: {exc}", file=sys.stderr)
            continue
        if result.returncode != 0:
            output = (result.stdout or "") + (result.stderr or "")
            print(output, file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.stdin.read()))
