"""Shared offline fakes."""

import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from support_query_router.llm.groq import GroqClient

FakeGroq = Callable[[Callable[[list[str]], Any]], tuple[GroqClient, list[dict[str, Any]]]]


def _fake_groq(answer: Callable[[list[str]], Any]) -> tuple[GroqClient, list[dict[str, Any]]]:
    """A Groq client whose replies come from `answer(texts)`; records each request body."""
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        bodies.append(body)
        lines = body["messages"][1]["content"].splitlines()
        texts = [json.loads(line.split(": ", 1)[1]) for line in lines]
        content = json.dumps(answer(texts))
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    return GroqClient("k", httpx.Client(transport=httpx.MockTransport(handler))), bodies


@pytest.fixture
def fake_groq() -> FakeGroq:
    return _fake_groq
