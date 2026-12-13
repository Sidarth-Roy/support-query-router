# support-query-router

[![CI](https://github.com/Sidarth-Roy/support-query-router/actions/workflows/ci.yml/badge.svg)](https://github.com/Sidarth-Roy/support-query-router/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Routes retail-bank support questions (Banking77) to one of 11 topics, or `OUT_OF_SCOPE`, before RAG retrieval. Search is filtered to the topic only when the classifier is confident; otherwise it searches everything. Three classifiers (logreg on embeddings, int8 ONNX DistilBERT, Groq LLM) sit behind one FastAPI service. Free tiers only.

## Results so far

logreg v3 on Banking77 + CLINC150 out-of-scope. Source: [reports/eval/logreg-v3.md](reports/eval/logreg-v3.md), eval run `b8717f4d0117470fa72f19455a5bd0d3` (local MLflow).
Details: [model card](docs/model-cards/logreg.md) · [learning notes](docs/learning.md).

| SPEC 10.1 target | v3 [95% CI] | |
|---|---|---|
| Macro F1 >= 0.80 | 0.948 [0.940, 0.956] | met |
| ECE after calibration <= 0.05 | 0.008 [0.006, 0.017] | met |
| Routed precision >= 0.97 | 0.967 [0.960, 0.974] | **not met** |
| Fallback rate <= 20% | 8.2% | met |
| Out-of-scope sent to fallback >= 80% | 96.9% | met |

Train and test share a distribution, so real traffic will likely score lower. Encoder, LLM and retrieval results come later.

## Local quickstart

Needs [uv](https://docs.astral.sh/uv/), [Task](https://taskfile.dev) and Docker.

```bash
task install                          # 1. exact locked dependencies
cp .env.example .env                  # 2. then fill in your own keys
task repro && task train              # 3. data (DVC) and the logreg model (local MLflow)
task up                               # 4. API + Qdrant in Docker, waits until healthy
curl http://127.0.0.1:8000/healthz    # 5. {"status":"ok"}
```

`task down` stops the stack. Without Docker: `uv run uvicorn support_query_router.serving.app:app --port 8000`. Checks: `task all` (lint, types, tests). Commit hooks: run `uv run pre-commit install` once. How this setup works: [learning notes](docs/learning.md).

## Links

[SPEC.md](SPEC.md) (requirements) · [decisions](docs/decisions.md) · [issues](https://github.com/Sidarth-Roy/support-query-router/issues) · [dataset card](docs/dataset-card.md) · [learning notes](docs/learning.md) · [setup and costs](docs/setup.md) · [CONTRIBUTING](CONTRIBUTING.md) · [SECURITY](SECURITY.md)

MIT licence. Datasets keep their own licences and are never committed.
