# 0008: DagsHub for MLflow tracking, registry and DVC remote

- Status: superseded by 0018
- Date: 2026-12-12

## Context
Experiments, a model registry and a data remote are needed without running servers on a 14 GB laptop and without a credit card (SPEC R6.1, R6.2, N4).

## Decision
**DagsHub** free plan: hosted MLflow tracking server, MLflow Model Registry and DVC remote under one account. Models are addressed by registry **aliases** (`@challenger`, `@champion`), not the deprecated stages.

## Alternatives considered
- Self-hosted MLflow in Docker: uses laptop RAM, and is not reachable from Kaggle or CI.
- Weights & Biases: good tracking, but no DVC remote.
- S3, GCS or R2 for DVC: need a card.

## Consequences
One account for all three needs. Free-plan limits are recorded in docs/costs.md (T-002). Fallback: local MLflow plus another remote.
