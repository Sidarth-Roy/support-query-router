"""Several queries per request: numbered input, a JSON-schema answer list, a per-text cache."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from support_query_router.llm.cache import DiskCache
from support_query_router.llm.groq import Reply
from support_query_router.llm.http import LlmError

NO_ANSWER = {"error": "no valid answer"}


def numbered(texts: Sequence[str]) -> str:
    """One query per line as `<id>: <JSON string>`, ids from 1. JSON quoting keeps each query
    on one line, whatever it contains."""
    return "\n".join(f"{i}: {json.dumps(t, ensure_ascii=False)}" for i, t in enumerate(texts, 1))


def answers_schema(fields: Mapping[str, Any]) -> dict[str, Any]:
    """Strict schema: {"answers": [{"id": int, **fields}]}; every field required."""
    item = {
        "type": "object",
        "properties": {"id": {"type": "integer"}, **fields},
        "required": ["id", *fields],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {"answers": {"type": "array", "items": item}},
        "required": ["answers"],
        "additionalProperties": False,
    }


def by_id(data: Mapping[str, Any], n: int) -> list[dict[str, Any] | None]:
    """Answers in input order; None where an id is missing, repeated or out of range."""
    out: list[dict[str, Any] | None] = [None] * n
    seen: set[int] = set()
    for item in data.get("answers", []):
        i = item.get("id") if isinstance(item, dict) else None
        if not isinstance(i, int) or isinstance(i, bool) or not 1 <= i <= n or i in seen:
            continue
        seen.add(i)
        out[i - 1] = {k: v for k, v in item.items() if k != "id"}
    return out


def cached_answers(
    texts: Sequence[str],
    cache: DiskCache,
    model: str,
    prompt_version: str,
    ask: Callable[[Sequence[str]], Mapping[str, Any]],
) -> list[dict[str, Any] | None]:
    """Cached answers, asking (one request) only for the texts not in the cache yet."""
    out = [cache.get(model, prompt_version, t) for t in texts]
    missing = sorted({t for t, a in zip(texts, out, strict=True) if a is None})
    if missing:
        fresh = dict(zip(missing, by_id(ask(missing), len(missing)), strict=True))
        for text, answer in fresh.items():
            if answer is not None:
                cache.put(model, prompt_version, text, answer)
        out = [a if a is not None else fresh.get(t) for t, a in zip(texts, out, strict=True)]
    return out


class BudgetExhausted(RuntimeError):
    """This run's request or token budget is used up; rerun later to resume from the cache."""


@dataclass
class Budget:
    """Caps for one offline run, kept well inside the free tier's daily limits."""

    max_requests: int = 60
    max_tokens: int = 170_000
    # Never use the last requests of the daily quota (gpt-oss-120b: 100 a day, observed via
    # Groq rate-limit headers).
    reserve_requests: int = 10
    requests: int = 0
    tokens: int = 0
    remaining_today: int | None = None

    def check(self) -> None:
        if self.requests >= self.max_requests or self.tokens >= self.max_tokens:
            raise BudgetExhausted(f"budget used: {self.requests} requests, {self.tokens} tokens")
        if self.remaining_today is not None and self.remaining_today <= self.reserve_requests:
            raise BudgetExhausted(f"only {self.remaining_today} requests left today")


def _ask(
    chunk: Sequence[str],
    ask: Callable[[Sequence[str]], Reply],
    budget: Budget,
    store: Callable[[str, dict[str, Any]], None],
) -> None:
    """One request for `chunk`. A provider answers HTTP 400 when a generation breaks the
    schema; the chunk is then split in halves, and a single query that still fails stays
    unanswered."""
    budget.check()
    budget.requests += 1
    try:
        reply = ask(chunk)
    except LlmError as exc:
        if "HTTP 400" not in str(exc):
            raise
        if len(chunk) > 1:
            half = len(chunk) // 2
            _ask(chunk[:half], ask, budget, store)
            _ask(chunk[half:], ask, budget, store)
        return
    budget.tokens += reply.total_tokens
    budget.remaining_today = reply.remaining_requests
    for text, answer in zip(chunk, by_id(reply.data, len(chunk)), strict=True):
        if answer is not None:
            store(text, answer)


def collect(
    texts: Sequence[str],
    cache: DiskCache,
    model: str,
    prompt_version: str,
    ask: Callable[[Sequence[str]], Reply],
    budget: Budget,
    batch_size: int = 50,
) -> list[dict[str, Any] | None]:
    """Offline scoring: answers for `texts`, asking only for uncached ones, `batch_size` per
    request, within `budget`. A text without an answer is cached as NO_ANSWER, so a rerun makes
    no API calls (R5.9) and a stopped run resumes where it left off."""
    todo = [t for t in dict.fromkeys(texts) if cache.get(model, prompt_version, t) is None]

    def store(text: str, answer: dict[str, Any]) -> None:
        cache.put(model, prompt_version, text, answer)

    for i in range(0, len(todo), batch_size):
        chunk = todo[i : i + batch_size]
        _ask(chunk, ask, budget, store)
        for text in chunk:
            if cache.get(model, prompt_version, text) is None:
                store(text, NO_ANSWER)
        print(
            f"{model}: {i + len(chunk)}/{len(todo)} new answers; "
            f"{budget.requests} requests, {budget.tokens} tokens",
            flush=True,
        )
    return [cache.get(model, prompt_version, t) for t in texts]
