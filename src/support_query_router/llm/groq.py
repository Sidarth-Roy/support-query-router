"""Groq chat completions (OpenAI-compatible) with strict JSON-schema output.

Docs: https://console.groq.com/docs/structured-outputs (response_format json_schema, strict),
https://console.groq.com/docs/reasoning (reasoning_effort, include_reasoning for gpt-oss) and
https://console.groq.com/docs/rate-limits (x-ratelimit-* and retry-after headers).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import httpx

from support_query_router.llm.http import LlmError, post_json

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"


@dataclass(frozen=True)
class Reply:
    data: dict[str, Any]
    total_tokens: int
    remaining_requests: int | None  # requests left today (x-ratelimit-remaining-requests)


def _int_header(response: httpx.Response, name: str) -> int | None:
    try:
        return int(response.headers[name])
    except (KeyError, ValueError):
        return None


class GroqClient:
    def __init__(self, api_key: str, http: httpx.Client | None = None) -> None:
        self._headers = {"Authorization": f"Bearer {api_key}"}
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
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0,
            "reasoning_effort": "low",
            "include_reasoning": False,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "answer", "strict": True, "schema": schema},
            },
        }
        response = post_json(self._http, GROQ_URL, self._headers, body, deadline_s, retries)
        try:
            payload = response.json()
            data = json.loads(payload["choices"][0]["message"]["content"])
            tokens = int(payload.get("usage", {}).get("total_tokens", 0))
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LlmError(f"malformed reply: {type(exc).__name__}") from exc
        if not isinstance(data, dict):
            raise LlmError("reply is not a JSON object")
        return Reply(data, tokens, _int_header(response, "x-ratelimit-remaining-requests"))
