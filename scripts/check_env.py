"""Report which variables from .env.example are set, without printing any value.

Task loads .env into the environment before running this script, so it only
reads os.environ and never opens .env itself.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Iterable, Mapping
from pathlib import Path

PLACEHOLDER = "changeme"


def variable_names(example_text: str) -> list[str]:
    """Return variable names declared in .env.example text, in order."""
    names: list[str] = []
    for raw in example_text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name = line.split("=", 1)[0].strip()
        if name.startswith("export "):
            name = name.removeprefix("export ").strip()
        names.append(name)
    return names


def check(names: Iterable[str], env: Mapping[str, str]) -> tuple[list[str], list[str]]:
    """Split names into (set, missing).

    Empty, "changeme", or a value containing "<...>" (e.g. a URL template) counts as missing.
    """
    present: list[str] = []
    missing: list[str] = []
    for name in names:
        value = env.get(name, "").strip()
        if value and value != PLACEHOLDER and "<" not in value:
            present.append(name)
        else:
            missing.append(name)
    return present, missing


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    example = Path(args[0]) if args else Path(".env.example")
    if not example.is_file():
        print(f"check_env: {example} not found", file=sys.stderr)
        return 2
    text = example.read_text(encoding="utf-8-sig")
    present, missing = check(variable_names(text), os.environ)
    for name in present:
        print(f"set      {name}")
    for name in missing:
        print(f"MISSING  {name}")
    print(f"{len(present)} set, {len(missing)} missing")
    if missing:
        print("Missing keys are expected until you finish docs/setup.md (T-002).")
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
