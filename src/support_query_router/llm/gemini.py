"""Google Gemini generateContent with JSON-schema output.

REST reference: https://aistudio.google.com/api-reference/generate-content (POST
v1beta/models/{model}:generateContent; `systemInstruction`, `contents`, and `generationConfig`
with `responseMimeType: application/json` and `responseJsonSchema`). Auth: `x-goog-api-key`.
"""

from __future__ import annotations

import json
from typing import Any

import httpx

from support_query_router.llm.groq import Reply
from support_query_router.llm.http import LlmError, post_json

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"


class GeminiClient:
    def __init__(self, api_key: str, http: httpx.Client | None = None) -> None:
        self._headers = {"x-goog-api-key": api_key}
        self._http = http or httpx.Client()

    def chat_json(
        self,
        model: str,
        system: str,
        user: str,
        schema: dict[str, Any],
        deadline_s: float,
        retries: int = 1,
    ) -> Reply:
        body = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {
                "temperature": 0,
                "responseMimeType": "application/json",
                "responseJsonSchema": schema,
            },
        }
        url = GEMINI_URL.format(model=model)
        response = post_json(self._http, url, self._headers, body, deadline_s, retries)
        try:
            payload = response.json()
            parts = payload["candidates"][0]["content"]["parts"]
            text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
            data = json.loads(text)
            tokens = int(payload.get("usageMetadata", {}).get("totalTokenCount", 0))
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LlmError(f"malformed reply: {type(exc).__name__}") from exc
        if not isinstance(data, dict):
            raise LlmError("reply is not a JSON object")
        return Reply(data, tokens, None)
