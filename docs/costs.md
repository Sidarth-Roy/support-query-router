# Costs

Target: **$0 a month, no service that needs a credit card** (SPEC N4). Limits checked 2026-12-13; re-check before the deploy phase.

| Service | Used for | Free limit |
|---|---|---|
| GitHub (public repo) | Code, Actions CI, GHCR images, CodeQL, Dependabot | Free for public repos |
| Render free web service | API hosting (deploy phase) | 512 MB RAM, 0.1 CPU; sleeps after 15 min idle, about 1 min to wake; 750 instance-hours a month |
| Qdrant Cloud free cluster | Vector store for the live demo (local Qdrant in Compose otherwise) | 1 GB RAM, 0.5 vCPU, 4 GB disk; suspended after 1 week of inactivity, deleted after 4 weeks. A weekly keep-alive job and a rebuild-index script are planned |
| Groq free tier | LLM classifier and jury | Per-model rate limits (requests and tokens per minute and per day), shown in the Groq console |
| Google AI Studio (Gemini API) free tier | Second jury model | Per-model rate limits (requests per minute and per day), shown in AI Studio |
| Kaggle Notebooks | GPU fine-tuning of DistilBERT | Weekly GPU quota |

Everything else runs locally: MLflow (SQLite), DVC cache, Docker Compose (API, Qdrant, optional Prometheus + Grafana).

## Fallbacks

| Service | Fallback |
|---|---|
| Render | Run locally and record the demo |
| Qdrant Cloud | Index baked into the image |
| Groq | Gemini API |
| Kaggle | Colab, or CPU training on a subset |
