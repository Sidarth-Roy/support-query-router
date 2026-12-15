"""Prometheus metrics at GET /metrics (SPEC R12.1, R12.2).

Labels come only from fixed sets (route template, status, model, topic), never from query
text. Fallback rate = predictions with routed="false" / all predictions; cache hit rate =
cache hits / predictions.
"""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable

from fastapi import FastAPI, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

from support_query_router.models.types import Prediction

HTTP_REQUESTS = Counter(
    "sqr_http_requests", "HTTP requests by route template and status", ["path", "status"]
)
LATENCY = Histogram(
    "sqr_classify_latency_seconds",
    "Server-side /v1/classify latency",
    ["model"],
    buckets=(0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.1, 0.25, 0.5, 1.0, 1.5, 2.5, 5.0),
)
CONFIDENCE = Histogram(
    "sqr_confidence",
    "Top-label confidence of answered classifications",
    ["model"],
    buckets=tuple(i / 10 for i in range(1, 11)),
)
PREDICTIONS = Counter("sqr_predictions", "Answered classifications", ["model", "topic", "routed"])
CACHE_HITS = Counter("sqr_cache_hits", "Classifications served from the cache", ["model"])


def record(request: Request, model: str, prediction: Prediction, routed: bool, hit: bool) -> None:
    """Called by /v1/classify; the middleware turns it into metrics after the response."""
    request.state.telemetry = (model, prediction, routed, hit)


def install(app: FastAPI) -> None:
    """Add GET /metrics (outside the OpenAPI schema) and the metrics middleware."""

    @app.get("/metrics", include_in_schema=False)
    def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.middleware("http")
    async def observe(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        start = time.perf_counter()
        response = await call_next(request)
        route = request.scope.get("route")
        HTTP_REQUESTS.labels(getattr(route, "path", "other"), str(response.status_code)).inc()
        info = getattr(request.state, "telemetry", None)
        if info is not None:
            model, prediction, routed, hit = info
            LATENCY.labels(model).observe(time.perf_counter() - start)
            CONFIDENCE.labels(model).observe(prediction.confidence)
            PREDICTIONS.labels(model, prediction.topic.value, str(routed).lower()).inc()
            if hit:
                CACHE_HITS.labels(model).inc()
        return response
