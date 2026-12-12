# Costs

Target: **$0 a month, no service that needs a credit card** (SPEC N4). Reviewed each phase.

The "Free limit" column is copied from PLAN.md section 3 (checked 2026-12-12) and is a starting point, not a verified fact. Ticket T-002 re-checks each service on signup and fills in "Verified on" with the date. Until then it reads "pending T-002". Where PLAN.md gives no figure the cell says so rather than guessing.

| Service | Used for | Free limit | Needs card? | Verified on | Link |
|---|---|---|---|---|---|
| GitHub (public repo): Actions, GHCR, Pages, CodeQL, Dependabot | Code, CI/CD, images, docs site | Unlimited Actions minutes on public repos | No | pending T-002 | [github.com](https://github.com/pricing) |
| Render free web service | API hosting (staging and prod) | 512 MB RAM, 0.1 vCPU, 750 instance-hours a month per workspace, sleeps after 15 min idle, about 1 min wake-up | Disputed: Render's Docker page says no; one 2026 roundup mentions a $1 hold. Confirm in T-002 | pending T-002 | [Render Docker hosting](https://render.com/hosting/docker) |
| DagsHub (Individual plan) | MLflow tracking, model registry, DVC remote | Free for non-commercial use; storage quoted as 20-200 GB | No | pending T-002 | [dagshub.com/plans](https://dagshub.com/plans) |
| Kaggle Notebooks | GPU fine-tuning of DistilBERT (Colab as backup) | Weekly GPU quota (exact hours not stated in PLAN.md) | No | pending T-002 | [kaggle.com](https://www.kaggle.com/) |
| Groq free tier | LLM classifier and jury | Per-model rate limits (not stated in PLAN.md) | No | pending T-002 | [groq.com](https://groq.com/) |
| Google AI Studio (Gemini API) free tier | Second jury model; LLM fallback | Free tier; limits not stated in PLAN.md | No | pending T-002 | [ai.google.dev](https://ai.google.dev/) |
| Qdrant Cloud free cluster | Vector store | 1 GB | No | pending T-002 | [qdrant.tech](https://qdrant.tech/) |
| Upstash Redis free | Classification cache | Monthly command quota (size not stated in PLAN.md) | No | pending T-002 | [upstash.com](https://upstash.com/) |
| Grafana Cloud Free | OpenTelemetry metrics, logs, traces; alerts | 10k metric series, 50 GB logs and traces a month, 14-day retention | No | pending T-002 | [Grafana free tier](https://grafana.com/products/cloud/free-tier/) |
| Terraform Cloud (free) | Terraform state for Render services | Not stated in PLAN.md | No | pending T-002 | [app.terraform.io](https://app.terraform.io/) |
| Static demo page at `/ui` | Demo UI | Same as the Render service; no extra service | No | not applicable | none |

## Fallbacks if a free tier changes

| Service | Fallback |
|---|---|
| Render | SnapDeploy or Koyeb free; or run locally and record the demo |
| DagsHub | Local MLflow in Docker |
| Kaggle | Colab, or CPU training on a subset |
| Groq | Gemini API free tier |
| Qdrant Cloud | Embedded index built into the image |
| Upstash Redis | In-process LRU cache |
| Grafana Cloud | Local Prometheus and Grafana profile |
