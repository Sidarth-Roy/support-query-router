"""Stop hook: run `task test`; exit 2 on failure so Claude keeps working.

If stop_hook_active is true (Claude is already continuing because of this hook),
exit 0 to avoid an infinite loop. Malformed stdin is treated as "not active".
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Callable
from typing import Any

RunFn = Callable[..., Any]
TAIL_LINES = 40


def _stop_hook_active(stdin_text: str) -> bool:
    try:
        payload = json.loads(stdin_text)
    except (json.JSONDecodeError, TypeError):
        return False
    return isinstance(payload, dict) and payload.get("stop_hook_active") is True


def main(stdin_text: str, run: RunFn = subprocess.run) -> int:
    if _stop_hook_active(stdin_text):
        print(
            "stop_tests: stop_hook_active is true, skipping tests to avoid a loop.", file=sys.stderr
        )
        return 0
    try:
        result = run(
            ["task", "test"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except OSError as exc:
        print(f"stop_tests: could not run `task test`: {exc}", file=sys.stderr)
        return 0
    if result.returncode == 0:
        return 0
    output = (result.stdout or "") + (result.stderr or "")
    tail = "\n".join(output.splitlines()[-TAIL_LINES:])
    print(f"`task test` failed (exit {result.returncode}). Last lines:\n{tail}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.stdin.buffer.read().decode("utf-8", errors="replace")))
