"""POST with a total deadline, bounded retries and `retry-after` handling (SPEC 6.2)."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import httpx

RETRYABLE = {429, 500, 502, 503, 504}


class LlmError(RuntimeError):
    """No usable answer: deadline, HTTP error, rate limit or a malformed reply."""


def retry_after(response: httpx.Response) -> float | None:
    """Seconds from the `retry-after` header, when it is a number."""
    try:
        return max(0.0, float(response.headers["retry-after"]))
    except (KeyError, ValueError):
        return None


def post_json(
    client: httpx.Client,
    url: str,
    headers: dict[str, str],
    body: dict[str, Any],
    deadline_s: float,
    retries: int,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> httpx.Response:
    """POST `body`; retry on timeouts, 429 and 5xx. Everything, waits included, fits in
    `deadline_s`. A wait longer than the time left fails at once instead of sleeping."""
    start = clock()
    for attempt in range(retries + 1):
        left = deadline_s - (clock() - start)
        if left <= 0:
            break
        wait = 0.5 * 2**attempt
        try:
            response = client.post(url, headers=headers, json=body, timeout=left)
        except httpx.TimeoutException:
            error = LlmError("request timed out")
        except httpx.TransportError as exc:
            error = LlmError(f"transport error: {type(exc).__name__}")
        else:
            if response.status_code == 200:
                return response
            error = LlmError(f"HTTP {response.status_code}: {response.text[:200]}")
            if response.status_code not in RETRYABLE:
                raise error
            wait = retry_after(response) or wait
        if attempt == retries or clock() - start + wait >= deadline_s:
            raise error
        sleep(wait)
    raise LlmError(f"deadline of {deadline_s} s passed")
