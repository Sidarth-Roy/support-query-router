"""SPEC R8.3: any change to the OpenAPI schema must update the snapshot in the same PR.

Update it with:  UPDATE_OPENAPI_SNAPSHOT=1 uv run pytest tests/unit/test_serving_openapi.py
"""

import json
import os
from pathlib import Path

from support_query_router.serving.app import create_app
from support_query_router.serving.settings import Settings

SNAPSHOT = Path(__file__).parents[1] / "fixtures" / "serving" / "openapi.json"


def test_openapi_matches_snapshot() -> None:
    schema = create_app(Settings(_env_file=None), models={}).openapi()  # type: ignore[call-arg]
    schema["info"].pop("version")  # bumped by release-please, not an API change
    text = json.dumps(schema, indent=2, sort_keys=True) + "\n"
    if os.environ.get("UPDATE_OPENAPI_SNAPSHOT") == "1":
        SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
        SNAPSHOT.write_text(text, encoding="utf-8", newline="\n")
    assert SNAPSHOT.read_text(encoding="utf-8") == text, "OpenAPI changed; see module docstring"
