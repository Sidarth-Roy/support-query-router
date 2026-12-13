# T-104: Docker Compose, hardened Dockerfile and an API stub

- Phase: P1
- Lane: serving
- Owner: agent
- Depends on: T-101
- Model: sonnet
- Status: done locally (image 193 MB compressed, API 39 MB idle, Trivy clean); GitHub run pending T-002

## Goal
`docker compose up` runs a stub API with Qdrant, and CI builds and scans the image.

## Files
src/support_query_router/serving/{app.py,settings.py}, docker/api.Dockerfile, docker/compose.yaml, .dockerignore,
.github/workflows/image.yml, tests/unit/test_health.py

## Requirements
- FastAPI app with `/healthz` only (SPEC §8); settings via pydantic-settings.
- Dockerfile: multi-stage, `python:3.12-slim` pinned by digest, uv for the install, non-root user, HEALTHCHECK, one uvicorn worker.
- compose.yaml: `api` and `qdrant` by default (Redis removed in T-108); Prometheus and Grafana only under `profiles: [observability]`. Every image pinned to a version.
- image.yml (owned by this ticket, not ci.yml): build, hadolint, Trivy (fail on HIGH or CRITICAL), a memory check (start the container, call `/healthz`, read memory from `docker stats`, fail above 450 MB, SPEC N2) and an image-size check (fail above 400 MB compressed, SPEC N3).
- Do not change `pyproject.toml` or `uv.lock`: T-101 already added fastapi, uvicorn, pydantic-settings and httpx.

## Acceptance tests
- `tests/unit/test_health.py` with FastAPI TestClient.
- `docker compose -f docker/compose.yaml up -d` then `curl localhost:8000/healthz` returns `{"status":"ok"}`.

## Done when
- [ ] Compose output and the curl response shown
- [ ] image.yml green on the PR, with the memory figure in the log
- [ ] `security-reviewer` ran on the PR
