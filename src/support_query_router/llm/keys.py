"""Read an API key from the environment, or from a local .env file. Values are never printed."""

from __future__ import annotations

import os
from pathlib import Path

PLACEHOLDERS = {"", "changeme"}


class MissingKey(RuntimeError):
    """The key is unset or still a placeholder."""


def api_key(name: str, env_file: Path = Path(".env")) -> str:
    """The value of `name` from os.environ, else from `env_file` (KEY=value lines)."""
    value = os.environ.get(name, "").strip()
    if value in PLACEHOLDERS and env_file.is_file():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            key, sep, rest = line.strip().removeprefix("export ").partition("=")
            if sep and key.strip() == name:
                value = rest.strip().strip("'\"")
    if value in PLACEHOLDERS:
        raise MissingKey(f"{name} is not set (environment or {env_file})")
    return value
