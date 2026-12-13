# 0018: Slim down the stack

- Status: accepted
- Date: 2026-12-13

## Context
The plan had grown past what the project needs (CLAUDE.md rule 0). The owner cannot sign up for DagsHub, and several services (Upstash, Grafana Cloud, Terraform Cloud) add accounts and keys for little value at demo scale.

## Decision
- **Keep:** logreg, DistilBERT (Kaggle), Groq LLM classifier, LLM jury (Groq + Gemini), local MLflow, DVC, FastAPI, Docker and Compose, Qdrant (local in Compose; Qdrant Cloud free for the live demo), release-please, CI, CodeQL, image scan, optional local Prometheus + Grafana profile, Render free.
- **Replace:** Redis cache with a small in-process cache; Terraform + Terraform Cloud with one `render.yaml` Blueprint (deploy phase).
- **Drop:** DagsHub (MLflow stays local; reports in git carry numbers and run IDs), Upstash, Grafana Cloud, Terraform, the MkDocs site, the nightly workflow, PLAN.md, and the legacy airline v1 pipeline (`reports/eval/logreg-v1.md` stays as history).

## Alternatives considered
- Keep everything: more accounts, keys and docs to maintain, no gain for a single-instance demo.
- Hosted MLflow elsewhere: needs another account; local MLflow plus committed reports is enough.

## Consequences
Fewer accounts (GitHub, Groq, Gemini, Kaggle, Render, Qdrant Cloud). The cache is per process and lost on restart. Run history lives only on the owner's machine, so every number in git must cite its run ID. Qdrant Cloud suspends idle free clusters, so the deploy phase adds a weekly keep-alive job and a rebuild-index script. Supersedes 0008 and the Terraform part of 0010.
