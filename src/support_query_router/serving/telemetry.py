"""Prometheus metrics at GET /metrics (SPEC R12.1, R12.2).

Each app gets its own registry holding only the sqr_* metrics (no process or Python
metrics). Labels come only from fixed sets (route template, status, model, topic), never
from query text. Fallback rate = predictions with routed="false" / all predictions; cache
hit rate = cache hits / predictions.
"""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable

from fastapi import FastAPI, Request, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Histogram,
    generate_latest,
)

from support_query_router.models.types import Prediction

LATENCY_BUCKETS = (0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.1, 0.25, 0.5, 1.0, 1.5, 2.5, 5.0)


class Metrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        r = self.registry
        self.http_requests = Counter(
            "sqr_http_requests", "HTTP requests by route and status", ["path", "status"], registry=r
        )
        self.latency = Histogram(
            "sqr_classify_latency_seconds",
            "Server-side /v1/classify latency",
            ["model"],
            buckets=LATENCY_BUCKETS,
            registry=r,
        )
        self.confidence = Histogram(
            "sqr_confidence",
            "Top-label confidence of answered classifications",
            ["model"],
            buckets=tuple(i / 10 for i in range(1, 11)),
            registry=r,
        )
        self.predictions = Counter(
            "sqr_predictions", "Answered classifications", ["model", "topic", "routed"], registry=r
        )
        self.cache_hits = Counter(
            "sqr_cache_hits", "Classifications served from the cache", ["model"], registry=r
        )


def record(request: Request, model: str, prediction: Prediction, routed: bool, hit: bool) -> None:
    """Called by /v1/classify; the middleware turns it into metrics after the response."""
    request.state.telemetry = (model, prediction, routed, hit)


def install(app: FastAPI, enabled: bool = True) -> None:
    """Add GET /metrics (outside the OpenAPI schema) and the metrics middleware.

    When disabled nothing is added, so /metrics is a 404.
    """
    if not enabled:
        return
    m = Metrics()
    app.state.metrics = m

    @app.get("/metrics", include_in_schema=False)
    def metrics() -> Response:
        return Response(generate_latest(m.registry), media_type=CONTENT_TYPE_LATEST)

    @app.middleware("http")
    async def observe(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        start = time.perf_counter()
        response = await call_next(request)
        route = request.scope.get("route")
        m.http_requests.labels(getattr(route, "path", "other"), str(response.status_code)).inc()
        info = getattr(request.state, "telemetry", None)
        if info is not None:
            model, prediction, routed, hit = info
            m.latency.labels(model).observe(time.perf_counter() - start)
            m.confidence.labels(model).observe(prediction.confidence)
            m.predictions.labels(model, prediction.topic.value, str(routed).lower()).inc()
            if hit:
                m.cache_hits.labels(model).inc()
        return response
