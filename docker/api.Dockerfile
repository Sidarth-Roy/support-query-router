# syntax=docker/dockerfile:1
# Build from the repo root:  docker build -f docker/api.Dockerfile -t support-query-router-api .
# Put models/serving/logreg.json in place first (task export, or the release pinned in
# docker/model.lock, see README); without it the image still builds and /readyz returns 503.

ARG PYTHON_IMAGE=python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

FROM ghcr.io/astral-sh/uv:0.14.0@sha256:63f073253f2826c7776cfd6072c08003422c4ada0ed87c7edc734ad2358f2c7f AS uv

FROM ${PYTHON_IMAGE} AS builder
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/app/.venv
WORKDIR /app

# Dependencies first so this layer is cached until the lock file changes.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

# Then the project itself, installed non-editable into the venv.
COPY src ./src
RUN uv sync --frozen --no-dev --no-editable

# Bake the embedding model in: the runtime downloads nothing (SPEC R6.2).
ARG EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
RUN /app/.venv/bin/python -c "import sys; from fastembed import TextEmbedding; \
TextEmbedding(sys.argv[1], cache_dir='/app/models/fastembed')" "$EMBEDDING_MODEL"

# Embed the KB once here, so the API only loads the vectors at startup (decision 0023).
COPY kb ./kb
RUN /app/.venv/bin/python -m support_query_router.serving.kb_index kb /app/models/kb_vectors.npz \
    --cache-dir /app/models/fastembed

FROM ${PYTHON_IMAGE} AS runtime
LABEL org.opencontainers.image.source=https://github.com/Sidarth-Roy/support-query-router
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HUB_OFFLINE=1 \
    MODEL_DIR=/app/models/serving \
    THRESHOLDS_PATH=/app/models/serving/thresholds.yaml \
    KB_DIR=/app/kb \
    KB_VECTORS=/app/models/serving/kb_vectors.npz \
    PORT=8000
# Apply Debian security fixes: the pinned base can lag behind (Trivy gate, SPEC N-security).
# APT_DAY (the build date) makes this layer rebuild daily, so a cached layer never hides a fix.
ARG APT_DAY=unset
RUN echo "apt refresh: $APT_DAY" \
    && apt-get update \
    && apt-get upgrade -y --no-install-recommends \
    && rm -rf /var/lib/apt/lists/*
RUN groupadd --system --gid 10001 app \
    && useradd --system --uid 10001 --gid app --no-create-home --shell /usr/sbin/nologin app
WORKDIR /app
COPY --from=builder --chown=app:app /app/.venv /app/.venv
# Model files stay root-owned and read-only for the app user.
COPY --from=builder /app/models/fastembed /app/models/fastembed
# The [s] and [n] globs make the model file optional (a glob may match nothing).
COPY configs/thresholds.yaml model[s]/serving/logreg.jso[n] /app/models/serving/
# The KB chunks and their vectors: without QDRANT_URL the API indexes them in process.
COPY --from=builder /app/models/kb_vectors.npz /app/models/serving/
COPY kb /app/kb
USER 10001:10001
EXPOSE 8000

# No curl in the slim image: use the standard library.
HEALTHCHECK --interval=15s --timeout=10s --start-period=60s --retries=3 \
    CMD ["python", "-c", "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/healthz' % os.environ.get('PORT', '8000'), timeout=2)"]

# Shell form via sh -c so $PORT (set by Render) is honoured; exec keeps uvicorn as PID 1.
CMD ["sh", "-c", "exec uvicorn support_query_router.serving.app:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
