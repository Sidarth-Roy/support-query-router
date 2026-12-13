# T-301: Embeddings and logistic-regression baseline

- Phase: P3
- Lane: models
- Owner: agent
- Depends on: T-201, T-202 (airline tickets, removed in T-108)
- Model: opus
- Status: todo

## Goal
A `logreg` classifier implementing the SPEC §6.1 `Classifier` protocol, trained on Bitext train, `C` tuned on `bitext_val`, logged to MLflow.

## Requirements
- `Topic` enum, `Prediction` model and `Classifier` protocol exactly as SPEC §6.1.
- FastEmbed `BAAI/bge-small-en-v1.5`; cache embeddings per data hash under data/ (DVC-tracked).
- MLflow tracking: use `MLFLOW_TRACKING_URI` when set; default to a local SQLite store at `sqlite:///mlruns.db` (git-ignored). Log git SHA, DVC data hash, params, metrics and the model artefact (R6.1). Check the current MLflow docs for the local backend and the registry alias API before writing code.
- Register as `support-router-logreg` with alias `@challenger` in the local registry.
- Runtime dependencies (fastembed, scikit-learn, numpy) go in the default group; MLflow goes in the `pipeline` group. The lead session adds them.

## Done when
- [ ] Training command and MLflow run ID shown
- [ ] `task all` green; `ml-auditor` review
