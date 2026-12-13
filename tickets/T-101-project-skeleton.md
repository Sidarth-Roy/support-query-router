# T-101: uv project skeleton, Taskfile, pre-commit

- Phase: P1
- Lane: shared
- Owner: agent (lead session; everything after depends on it)
- Depends on: T-001
- Model: sonnet
- Status: done

## Goal
An installable, empty `support_query_router` package with all quality tooling configured, and the commands in CLAUDE.md working.

## Files
pyproject.toml, uv.lock, .python-version (3.12), Taskfile.yml, .pre-commit-config.yaml, .env.example,
src/support_query_router/__init__.py (with `__version__`), src/support_query_router/{data,features,models,training,evaluation,retrieval,serving,monitoring}/__init__.py,
tests/unit/test_smoke.py, tests/unit/test_check_env.py, scripts/check_env.py

## Requirements
- `uv init --package`, Python 3.12. Pin dev tools exactly: ruff, mypy, pytest, pytest-cov, hypothesis, pre-commit. Check the current versions on PyPI; don't guess.
- Add **every dependency P1 needs now**, so the parallel P1 tickets never touch `pyproject.toml` or `uv.lock`: runtime `fastapi`, `uvicorn`, `pydantic`, `pydantic-settings`; dev `httpx`; a `docs` dependency group with `mkdocs-material`. Ask the owner before adding anything beyond these (CLAUDE.md rule 8).
- ruff: format plus lint rules E, F, I, B, UP, S, SIM, RUF. mypy `--strict` on `src/`. pytest with coverage threshold 85% on `src/` (SPEC N5).
- Taskfile tasks: `install` (`uv sync --frozen`), `test`, `lint`, `format`, `typecheck`, `check-env`, `all` (lint + typecheck + test).
- `.env.example`: every variable the project will need, placeholders only: GROQ_API_KEY, GEMINI_API_KEY, DAGSHUB_USER, DAGSHUB_TOKEN, MLFLOW_TRACKING_URI, QDRANT_URL, QDRANT_API_KEY, UPSTASH_REDIS_URL, RENDER_API_KEY, GRAFANA_OTLP_ENDPOINT, GRAFANA_OTLP_TOKEN, TF_API_TOKEN, API_KEY.
- `scripts/check_env.py`: reads `.env.example` for the names, and reports set or missing for each. It MUST NOT print any value. It must not read `.env` itself; it checks `os.environ` after Task loads the dotenv file.

## Acceptance tests
- `task install && task all` passes on a fresh clone.
- `tests/unit/test_check_env.py`: with a fake environment, a missing variable is reported and a set variable's value never appears in the output.

## Done when
- [ ] Fresh clone → `task install && task all` green (show the output)
- [ ] `pre-commit run --all-files` green
- [ ] The CLAUDE.md commands tagged [T-101] (install, test, one test file, lint, typecheck, check-env) all work as written
