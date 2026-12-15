"""FastAPI app: /healthz, /readyz, /metrics, POST /v1/classify and /v1/search (SPEC section 8)."""

from __future__ import annotations

import logging
import re
import secrets
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager
from http import HTTPStatus
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from starlette.exceptions import HTTPException as StarletteHTTPException

from support_query_router import __version__
from support_query_router.models.logreg import LogregClassifier
from support_query_router.models.types import Label, ModelName, Prediction, is_routed
from support_query_router.retrieval.index import search as search_index
from support_query_router.serving import telemetry
from support_query_router.serving.bundle import BUNDLE_FILE, ServedModel, load_logreg
from support_query_router.serving.kb_index import KbIndex, load_index
from support_query_router.serving.limits import RateLimiter, TTLCache
from support_query_router.serving.settings import Settings

logger = logging.getLogger(__name__)

PROBLEM_JSON = "application/problem+json"
MAX_BODY_BYTES = 16_384  # a 512-char query is far smaller, even fully \u-escaped
REQUEST_ID = re.compile(r"[A-Za-z0-9._:-]{1,128}")

Query = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=512)]


class ClassifyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: Query
    model: ModelName | None = None


class ClassifyResponse(BaseModel):
    topic: Label
    confidence: float
    routed: bool
    threshold: float
    model: ModelName
    model_version: str
    request_id: str
    latency_ms: float


class SearchRequest(ClassifyRequest):
    k: int = Field(default=5, ge=1, le=20)


class SearchResult(BaseModel):
    chunk_id: str
    topic: str
    title: str
    score: float
    text: str


class SearchResponse(BaseModel):
    classification: ClassifyResponse | None  # None when the classifier gave no answer (R8.2)
    filter_applied: bool
    results: list[SearchResult]


class Problem(BaseModel):
    """RFC 9457 error body."""

    type: str = "about:blank"
    title: str
    status: int
    detail: str


def problem(status: int, detail: str, headers: Mapping[str, str] | None = None) -> JSONResponse:
    body = Problem(title=HTTPStatus(status).phrase, status=status, detail=detail)
    return JSONResponse(
        body.model_dump(), status_code=status, media_type=PROBLEM_JSON, headers=headers
    )


def load_models(settings: Settings) -> dict[str, ServedModel]:
    """Load the exported logreg; without a model file the API starts but cannot classify."""
    if not (settings.model_dir / BUNDLE_FILE).exists():
        logger.warning("no model file in %s; /v1/classify will return 503", settings.model_dir)
        return {}
    return {"logreg": load_logreg(settings.model_dir, settings.thresholds_path)}


def index_for(settings: Settings, models: dict[str, ServedModel]) -> KbIndex | None:
    """The KB index, embedded with the logreg's own embedder (one model in memory, R7.3)."""
    served = models.get("logreg")
    if served is None or not isinstance(served.classifier, LogregClassifier):
        logger.warning("no logreg embedder; /v1/search will return 503")
        return None
    return load_index(settings, served.classifier.embedder)


api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


async def require_key(
    request: Request, key: Annotated[str | None, Depends(api_key_header)]
) -> None:
    """401 without a valid key (an unset server key rejects everything), then 429 per key."""
    expected = request.app.state.settings.api_key
    if (
        expected is None
        or key is None
        or not secrets.compare_digest(key.encode(), expected.get_secret_value().encode())
    ):
        raise HTTPException(401, "missing or invalid X-API-Key")
    wait = request.app.state.limiter.hit(key)
    if wait:
        raise HTTPException(429, "rate limit exceeded", headers={"Retry-After": str(wait)})


ERRORS: dict[int | str, dict[str, Any]] = {
    code: {"model": Problem, "content": {PROBLEM_JSON: {}}} for code in (401, 422, 429, 503, 504)
}


def create_app(
    settings: Settings | None = None,
    models: dict[str, ServedModel] | None = None,
    index: KbIndex | None = None,
) -> FastAPI:
    """Build the application. `models` and `index` replace loading from disk (tests)."""
    resolved = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if models is None:
            app.state.models = load_models(resolved)
            app.state.index = index_for(resolved, app.state.models)
        for served in app.state.models.values():
            served.classifier.predict(["warm up"])  # load the embedding model now
        yield

    app = FastAPI(title="support-query-router", version=__version__, lifespan=lifespan)
    app.state.settings = resolved
    app.state.models = models or {}
    app.state.index = index
    app.state.cache = TTLCache[Prediction](resolved.cache_size, resolved.cache_ttl_s)
    app.state.limiter = RateLimiter(resolved.rate_limit_per_minute)

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        return problem(exc.status_code, str(exc.detail), exc.headers)

    @app.exception_handler(RequestValidationError)
    async def invalid(request: Request, exc: RequestValidationError) -> JSONResponse:
        # Field locations and messages only: never echo the input back.
        detail = "; ".join(
            f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()
        )
        return problem(422, detail)

    @app.middleware("http")
    async def request_id(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        rid = request.headers.get("X-Request-ID", "")
        if not REQUEST_ID.fullmatch(rid):
            rid = uuid.uuid4().hex
        request.state.request_id = rid
        length = request.headers.get("Content-Length")
        response: Response
        if request.method == "POST" and length is None:
            response = problem(411, "Content-Length is required")
        elif length is not None and (not length.isdigit() or int(length) > MAX_BODY_BYTES):
            response = problem(413, f"body larger than {MAX_BODY_BYTES} bytes")
        else:
            try:
                response = await call_next(request)
            except Exception:
                logger.exception("unhandled error, request %s", rid)
                response = problem(500, "internal error")
        response.headers["X-Request-ID"] = rid
        return response

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz", responses={503: ERRORS[503]})
    def readyz(request: Request) -> dict[str, str]:
        # SPEC asks for every configured model; only logreg is served, so check the default one.
        if resolved.default_model not in request.app.state.models:
            raise HTTPException(503, f"model {resolved.default_model!r} is not loaded")
        kb: KbIndex | None = request.app.state.index
        if kb is None or not kb.ready():
            raise HTTPException(503, "the KB index is not loaded")
        return {"status": "ready"}

    def run_classifier(
        body: ClassifyRequest, request: Request, start: float
    ) -> ClassifyResponse | None:
        """Classify with the cache (R8.4); None when the model gives no prediction."""
        name = body.model or resolved.default_model
        served: ServedModel | None = request.app.state.models.get(name)
        if served is None:
            raise HTTPException(503, f"model {name!r} is not loaded")
        text = " ".join(body.query.split())
        key = (text, name, served.version, served.thresholds_hash)
        cache: TTLCache[Prediction] = request.app.state.cache
        cached = prediction = cache.get(key)
        if prediction is None:
            predictions = served.classifier.predict([text])
            if not predictions:
                return None
            prediction = predictions[0]
            cache.put(key, prediction)
        routed = served.qualified and is_routed(prediction, served.threshold)
        telemetry.record(request, name, prediction, routed, hit=cached is not None)
        return ClassifyResponse(
            topic=prediction.topic,
            confidence=prediction.confidence,
            routed=routed,
            threshold=served.threshold,
            model=name,
            model_version=prediction.model_version,
            request_id=request.state.request_id,
            latency_ms=round((time.perf_counter() - start) * 1000, 3),
        )

    @app.post(
        "/v1/classify",
        dependencies=[Depends(require_key)],
        responses=ERRORS,
    )
    def classify(body: ClassifyRequest, request: Request) -> ClassifyResponse:
        result = run_classifier(body, request, time.perf_counter())
        if result is None:
            name = body.model or resolved.default_model
            raise HTTPException(504, f"model {name!r} returned no prediction")
        return result

    @app.post("/v1/search", dependencies=[Depends(require_key)], responses=ERRORS)
    def search(body: SearchRequest, request: Request) -> SearchResponse:
        start = time.perf_counter()
        kb: KbIndex | None = request.app.state.index
        if kb is None:
            raise HTTPException(503, "the KB index is not loaded")
        try:
            classification = run_classifier(body, request, start)
        except HTTPException:
            raise
        except Exception as exc:  # R8.2: no classification means an unfiltered search
            logger.error("classifier failed on /v1/search: %s", type(exc).__name__)  # no query
            classification = None
        topic = classification.topic if classification and classification.routed else None
        hits = search_index(kb.client, kb.embedder, " ".join(body.query.split()), topic, body.k)
        return SearchResponse(
            classification=classification,
            filter_applied=topic is not None,
            results=[
                SearchResult(
                    chunk_id=h.chunk_id,
                    topic=h.topic,
                    title=h.title,
                    score=h.score,
                    text=kb.chunks[h.chunk_id].body,
                )
                for h in hits
            ],
        )

    telemetry.install(app, enabled=resolved.metrics_enabled)
    return app


app = create_app()
