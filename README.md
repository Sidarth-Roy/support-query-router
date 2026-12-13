# support-query-router

[![CI](https://github.com/<github-user>/support-query-router/actions/workflows/ci.yml/badge.svg)](https://github.com/<github-user>/support-query-router/actions/workflows/ci.yml)
[![Docs](https://github.com/<github-user>/support-query-router/actions/workflows/docs.yml/badge.svg)](https://github.com/<github-user>/support-query-router/actions/workflows/docs.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

> Badge URLs use the placeholder `<github-user>` until the repo owner's GitHub username is set (SPEC D1, resolved in T-002). The CI workflow arrives with T-102.

Routes customer-support questions for a retail bank (Banking77, real customer queries) to the right help documents before RAG retrieval. A classifier labels each question with one of 11 topics (card payments, transfers, top-ups and so on) or OUT_OF_SCOPE. Vector search is filtered to that topic only when the classifier is confident; otherwise it searches everything, so a wrong guess cannot hide the right document.

The project compares three classifiers behind one FastAPI service (logistic regression on embeddings, an int8 ONNX DistilBERT, and a Groq LLM) on accuracy, calibration, latency and cost, and measures whether routing improves retrieval. It is built by Claude Code agents under owner-approved gates, and runs on free tiers only (no credit card).

## Results so far

logreg on embeddings, with an `OUT_OF_SCOPE` class, on Banking77 + CLINC150 out-of-scope. Source: [reports/eval/logreg-v3.md](reports/eval/logreg-v3.md), eval run `b8717f4d0117470fa72f19455a5bd0d3` (local MLflow). Train and test come from the same distribution, so real traffic will likely score lower.

| SPEC 10.1 target | v3 [95% CI] | |
|---|---|---|
| Macro F1 >= 0.80 | 0.948 [0.940, 0.956] | met |
| ECE after calibration <= 0.05 | 0.008 [0.006, 0.017] | met |
| Routed precision >= 0.97 | 0.967 [0.960, 0.974] | **not met** |
| Fallback rate <= 20% | 8.2% | met |
| Out-of-scope sent to fallback >= 80% | 96.9% | met |

v3 tuned its threshold on a dev set with a realistic out-of-scope share (ADR 0017, decided after seeing v2's test result). Precision did not move; v2 is kept in [reports/eval/logreg-v2.md](reports/eval/logreg-v2.md). Encoder, LLM and retrieval results come later.

## Architecture

```mermaid
flowchart LR
    U[Customer question] --> API[FastAPI /v1/classify]
    API --> C{Classifier<br/>LR / ONNX encoder / LLM}
    C -->|confidence >= threshold| F[Filtered vector search<br/>topic = predicted]
    C -->|confidence < threshold| N[Unfiltered vector search]
    F --> A[Answer step]
    N --> A
    API -.cache.-> R[(Redis)]
    API -.traces, metrics.-> O[OpenTelemetry -> Grafana Cloud]
    API -.low-confidence queries.-> Q[(Relabel queue)] --> T[Retrain pipeline]
```

## Quickstart

Prerequisites: [uv](https://docs.astral.sh/uv/), [Task](https://taskfile.dev) and Docker. Python 3.12 is installed by uv.

```bash
task install                          # uv sync --frozen --all-groups (first run takes a few minutes)
task all                              # lint, typecheck, tests
cp .env.example .env                  # then fill in your own keys
task check-env                        # lists which keys are set, prints no values;
                                      # exits 1 until every key is filled (expected before T-002)
uv run uvicorn support_query_router.serving.app:app --port 8000   # API without Docker
docker compose -f docker/compose.yaml up -d                    # or the full local stack
```

Then open http://localhost:8000/healthz or http://localhost:8000/docs. Ports are bound to 127.0.0.1 only.

Keys are only needed for the later phases; see [docs/setup.md](docs/setup.md). Preview the docs site with `uv run --group docs mkdocs serve`.

## Project status

| Phase | What | Status |
|---|---|---|
| P0 | Spec, CLAUDE.md, ADRs, tickets | Done, except owner setup (T-002) |
| P1 | Repo skeleton, tooling, CI, docs site | Built locally; first GitHub run pending T-002 |
| P2 | Data pipeline, test sets, knowledge base | Not started |
| P3 | Logistic-regression baseline and eval harness | Not started |
| P4 | LLM classifier and labelling quality | Not started |
| P5 | Fine-tuned DistilBERT with ONNX int8 | Not started |
| P6 | Serving API and containers | Not started |
| P7 | RAG routing evaluation (headline result) | Not started |
| P8 | Free-tier deploy, IaC and CD | Not started |
| P9 | Monitoring, drift and retraining loop | Not started |
| P10 | Docs, demo and portfolio polish | Not started |

Phase definitions and "done when" checks: [PLAN.md section 5](PLAN.md).

## Where to look

- [SPEC.md](SPEC.md): requirements, the source of truth
- [Architecture decision records](docs/adr/README.md): why each choice was made
- [tickets/](tickets/README.md): the unit of work, one per branch
- [Docs site](https://<github-user>.github.io/support-query-router/): spec, decisions, setup, costs, learning notes (live after the owner enables Pages)
- [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md)

Licensed under the [MIT License](LICENSE). Datasets keep their own licences and are never committed (see SPEC section 5).
