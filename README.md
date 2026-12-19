# support-query-router

[![CI](https://github.com/Sidarth-Roy/support-query-router/actions/workflows/ci.yml/badge.svg)](https://github.com/Sidarth-Roy/support-query-router/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Routes retail-bank support questions (Banking77) to one of 11 topics, or `OUT_OF_SCOPE`, before RAG retrieval. Search is filtered to the topic only when the classifier is confident; otherwise it searches everything. Three classifiers (logreg on embeddings, int8 ONNX DistilBERT, Groq LLM) sit behind one FastAPI service. Free tiers only.

## Results

All numbers come from committed reports, each written by one command and logged to local MLflow.
Test splits were never used for training, tuning, calibration or thresholds.
Model cards: [logreg](docs/model-cards/logreg.md) · [DistilBERT](docs/model-cards/distilbert.md) · [LLM](docs/model-cards/llm.md) · [learning notes](docs/learning.md).

### Classifiers (Banking77 test + CLINC150 out-of-scope, 95% CIs)

| SPEC 10.1 target | logreg v3 (served) | DistilBERT int8 | LLM (25% sample) |
|---|---|---|---|
| Macro F1 >= 0.80 | **0.948** [0.940, 0.956] | 0.939 [0.930, 0.947] | 0.940 [0.923, 0.954] |
| ECE after calibration <= 0.05 | 0.008 | 0.007 | 0.032 |
| Routed precision >= 0.97 | 0.967 (not met) | **0.975** [0.970, 0.981] | none routed |
| Fallback rate <= 20% | 8.2% | 8.9% | 100% |
| Out-of-scope sent to fallback >= 80% | 96.9% | 99.5% | 100% |
| Report | [logreg-v3](reports/eval/logreg-v3.md) | [distilbert-v1](reports/eval/distilbert-v1.md) | [llm-v1](reports/eval/llm-v1.md) |
| Eval run | `b8717f4d0117…` | `8f0aef451d31…` | `9ad9ee3787ff…` |

- **logreg stays the served model.** DistilBERT does not beat it by the +0.03 macro F1 SPEC
  asks for (it is 0.010 lower; the CIs overlap) and would not fit beside it in the free
  server's memory ([model card](docs/model-cards/distilbert.md), decision 0024). It is the
  safer router: it is the only model that meets the routed-precision target.
- **The LLM always falls back.** Its self-reported confidence could not reach 0.97 routed
  precision on dev, so its threshold is unqualified (R6.5). On the same 769 sampled rows logreg
  scores 0.960 macro F1.
- Train and test share a distribution, so real traffic will likely score lower.

### Retrieval: does routing help search? (headline result)

Recall@5 on 1,224 knowledge-base questions (306 chunks), cluster-bootstrap CIs.
Source: [retrieval-v1](reports/eval/retrieval-v1.md), MLflow run `4d80538402f04d7b9d925fecc575b4f2`.

| Search strategy | Recall@5 | Change vs no filter |
|---|---|---|
| No topic filter | 0.754 [0.723, 0.782] | - |
| Filter by the correct topic (ceiling) | 0.846 [0.818, 0.872] | +0.092 |
| logreg routing with fallback (served) | 0.690 [0.659, 0.720] | -0.064 |
| logreg routing, no fallback | 0.622 [0.590, 0.654] | -0.132 |

**Routing lowers recall here.** A correct filter would add 9 points, but logreg picks the
knowledge base's topic for only 74.5% of these questions: they were written in the knowledge
base's style, and many cross Banking77's topic boundaries. A wrong filter hides the right
article completely, and fallback halves that damage. SPEC's target is defined on real customer
questions (`realworld_test`), which needs relevance labels that are not built yet (R7.4b).

### Known gaps

- **Retraining loop not run.** It is designed step by step in [docs/retraining.md](docs/retraining.md),
  but needs real traffic and query logging first (decision 0025).

## Local quickstart

Needs [uv](https://docs.astral.sh/uv/), [Task](https://taskfile.dev) and Docker.

```bash
task install                          # 1. exact locked dependencies
cp .env.example .env                  # 2. then set API_KEY (Groq/Gemini keys only for the LLM)
task repro && task train              # 3. public datasets (no account needed) and the logreg model
task export                           # 4. copy the trained model to models/serving/
task up                               # 5. API + Qdrant in Docker, waits until healthy
task index                            # 6. load kb/ into the local Qdrant (once, and after editing kb/)
curl http://127.0.0.1:8000/readyz     # 7. {"status":"ready"}
```

`task down` stops the stack. Without Docker: `uv run uvicorn support_query_router.serving.app:app --port 8000`. A fresh clone with no `.env` or model already answers `/healthz`; `/readyz` and `/v1/*` return 503 until steps 4 and 6. Checks: `task all` (lint, types, tests). Commit hooks: run `uv run pre-commit install` once. How this setup works: [learning notes](docs/learning.md).

## Run the API

1. Build the model file. `task export` copies the registered logreg (the version in `configs/thresholds.yaml`) to `models/serving/logreg.json`. Without it the API starts, but `/readyz`, `/v1/classify` and `/v1/search` return 503.
2. Set `API_KEY` in `.env`. If it is empty or `changeme`, every `/v1/*` call gets 401.
3. The KB index. With `QDRANT_URL` set (Compose sets it), the API searches that server's `kb` collection: build it once with `task index`. Without it, the API loads `kb/` into an in-memory index at startup (Qdrant local mode, as on Render), using vectors the image build embeds into `kb_vectors.npz`; without that file it embeds the KB itself, which is slow. `/readyz` is 200 only when the model is loaded and the index has one point per chunk and was built from the current `kb/` text and embedding model (stored as collection metadata by `task index`; rebuild after editing `kb/`).
4. Start it: `task up` (Docker Compose, bakes the model file into the image; `task down` stops it), or `uv run uvicorn support_query_router.serving.app:app --port 8000`.

```bash
curl -X POST http://127.0.0.1:8000/v1/classify \
  -H "X-API-Key: <your-api-key>" -H "Content-Type: application/json" \
  -d '{"query": "My card was charged twice"}'
```

The response has `topic`, `confidence`, `routed`, `threshold`, `model`, `model_version`, `request_id` and `latency_ms`. Send `X-Request-ID` to set your own request ID. The schema is at `/docs` while the API runs.

`POST /v1/search` takes the same body plus `k` (1-20, default 5). It searches only the predicted topic when the query is routed, otherwise all chunks, and returns `classification`, `filter_applied` and `results` (`chunk_id`, `topic`, `title`, `score`, `text`).

Settings (environment variables or `.env`):

| Variable | Default | Meaning |
|---|---|---|
| `API_KEY` | unset | Key clients send in `X-API-Key` |
| `DEFAULT_MODEL` | `logreg` | Model used when the request names none |
| `MODEL_DIR` | `models/serving` | Folder with `logreg.json` |
| `THRESHOLDS_PATH` | `configs/thresholds.yaml` | Routing thresholds and calibration |
| `RATE_LIMIT_PER_MINUTE` | `30` | Requests per minute per key |
| `CACHE_SIZE` | `1000` | Cached answers (0 turns the cache off) |
| `CACHE_TTL_S` | `86400` | Seconds a cached answer lives |
| `KB_DIR` | `kb` | Knowledge base chunks |
| `KB_VECTORS` | `models/serving/kb_vectors.npz` | KB vectors from `python -m support_query_router.serving.kb_index kb <file>` |
| `QDRANT_URL` | unset | Qdrant server with the `kb` collection; unset builds the index in process |
| `QDRANT_API_KEY` | unset | Key for that server |
| `LOG_LEVEL` | `INFO` | Log level |
| `METRICS_ENABLED` | `true` | Serve Prometheus metrics at `/metrics` (`false` on Render) |
| `API_PORT` | `8000` | Host port (Compose only) |

The image sets `MODEL_DIR`, `THRESHOLDS_PATH`, `KB_DIR` and `KB_VECTORS` itself; leave them out of `.env` when using Docker.

Errors use [RFC 9457](https://www.rfc-editor.org/rfc/rfc9457) `application/problem+json` bodies:

| Code | When |
|---|---|
| 401 | `X-API-Key` missing or wrong |
| 411 | POST without `Content-Length` |
| 413 | Body over 16 KB |
| 422 | Invalid body (empty `query`, over 512 characters, unknown field or model) |
| 429 | Rate limit hit; wait `Retry-After` seconds |
| 503 | Requested model or the KB index not loaded |

## Release model and image

The model file is not in git. The owner publishes it as a GitHub Release asset, and `docker/model.lock` pins the release tag and the file's sha256:

```bash
task export
gh release create model-logreg-v3 models/serving/logreg.json --title "Model: logreg v3" --notes "logreg v3, see reports/eval/logreg-v3.md"
```

CI (`image.yml`) downloads that asset, fails if the sha256 differs, bakes it in and checks `/readyz` returns 200. PRs build only (if the release is missing, a PR builds without the model and warns; `main` fails). Each push to `main` publishes `ghcr.io/sidarth-roy/support-query-router-api:<git sha>`.

New model: run `task export`, publish it under a new tag (e.g. `model-logreg-v4`), then put the new tag and `sha256sum models/serving/logreg.json` in `docker/model.lock` in a PR.

Changed the API? Refresh the OpenAPI snapshot in the same PR: `UPDATE_OPENAPI_SNAPSHOT=1 uv run pytest tests/unit/test_serving_openapi.py`.

## Links

[SPEC.md](SPEC.md) (requirements) · [decisions](docs/decisions.md) · [issues](https://github.com/Sidarth-Roy/support-query-router/issues) · [dataset card](docs/dataset-card.md) · [learning notes](docs/learning.md) · [setup and costs](docs/setup.md) · [CONTRIBUTING](CONTRIBUTING.md) · [SECURITY](SECURITY.md)

MIT licence. Datasets keep their own licences and are never committed.
