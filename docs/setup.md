# Setup (owner steps)

One-off steps only the repo owner can do.

1. **Accounts** (free, no card): Groq, Google AI Studio (Gemini), Kaggle, Render. No Qdrant Cloud: it asks for a card (decision 0023). See [costs](#costs) below.
2. **Keys.** Copy `.env.example` to `.env` (git-ignored) and fill in the values. Add the same names as GitHub secrets when a workflow needs them. Never paste a key into a chat, issue or commit.
3. **Kaggle.** Save the API token as `%USERPROFILE%\.kaggle\access_token`.
4. **Protect `main`.** Ruleset: require a PR, passing checks and linear history; block force pushes. Allow squash merge only.
5. **Environments.** `staging` (branch `main`) and `production` (tags `support-query-router-v*`, owner approval). Release tags look like `support-query-router-v0.2.0`.
6. **Check.** `task check-env` lists which keys are set without printing any value.

## Train DistilBERT on Kaggle (P5)

Free Kaggle GPU; no card. Guide: [HF fine-tuning](https://huggingface.co/docs/transformers/training).

1. **Account.** Free Kaggle account. Settings > Phone verification: needed for GPUs and for internet in notebooks.
2. **Data.** Run `task repro`, then in Kaggle: Datasets > New Dataset, upload `data/processed/b77_train.parquet`, `oos_train.parquet` and `b77_val.parquet`, and keep it **Private** (Banking77 and CLINC150 rows; never make it public). Upload no `*_dev` or `*_test` file.
3. **Notebook.** Code > New Notebook. Add Input > your dataset. Settings: Accelerator **GPU T4 x2** or **P100**, Internet **on**.
4. **Run.** Paste all of `notebooks/distilbert_kaggle.py` into one cell and run it. Expected runtime about 15–25 minutes (estimate: pip install, up to 8 epochs with early stopping on about 9,500 rows, export). It prints the b77_val macro F1 for fp32 and int8.
5. **Download.** Output > `/kaggle/working/distilbert/`: `model.onnx`, `tokenizer.json`, `labels.json`, `manifest.json`. Put them in `models/distilbert/` (git-ignored).
6. **Evaluate.** `task eval MODEL=models/distilbert` writes `reports/eval/distilbert-v1.{md,json}` and the `encoder` entry of `configs/thresholds.yaml`. It refuses files whose sha256 does not match `manifest.json`.

## Deploy to Render (P8)

Free plan only: stop if Render asks for a card. Guides: [Blueprints](https://render.com/docs/blueprint-spec), [deploy hooks](https://render.com/docs/deploy-hooks).

1. **Image.** Wait for `image.yml` to push a first image from `main`. In GitHub (Packages > `support-query-router-api` > Package settings) set the visibility to **Public**, so Render pulls it without credentials.
2. **Pin the first image.** Put that image's full SHA tag in both `image.url` lines of `render.yaml` (one small PR). Render checks the image exists when the service is created.
3. **Connect.** In Render, connect your GitHub account (only this repo is needed).
4. **Blueprint.** New > Blueprint, pick this repo. Render reads `render.yaml` and creates `support-query-router-staging` and `support-query-router-prod`.
5. **Secrets.** Render asks once for the `sync: false` values of each service: `API_KEY`, `GROQ_API_KEY`, `QDRANT_URL`, `QDRANT_API_KEY`. Leave both `QDRANT_*` values empty: the API then builds the KB index in process (decision 0023; Qdrant Cloud needs a card). Use a different `API_KEY` per service. Later Blueprint syncs never change them; edit them in the service's Environment page.
6. **Deploy hooks.** For each service, copy Settings > Deploy Hook into the secret `RENDER_DEPLOY_HOOK` of the matching GitHub environment (`staging` or `production`). Store it as an environment secret only, never a repository secret, and keep the environment rules: `staging` deploys only from `main`; `production` only from `support-query-router-v*` tags, with you as required reviewer. These rules are what stop a modified workflow on another branch from reading the hook. The hook URL is a secret: regenerate it in Render if it leaks.
7. **Staging** then deploys itself after each green `image.yml` run on `main` (workflow `deploy`).
8. **Production.** Merging a release PR makes release-please start the `deploy` workflow for the new tag (a tag made with the default token would not trigger it). Approve the `production` environment in the run. To redeploy a release by hand: `gh workflow run deploy.yml --ref support-query-router-vX.Y.Z`.
9. **Check.** `curl https://<service>.onrender.com/readyz` returns `{"status":"ready"}`. Free services sleep after 15 minutes idle; the first request takes about a minute.

### Rollback (SPEC R11.4, N10)

1. Pick the last good SHA: `gh run list -w image.yml -e push -s success --json headSha,createdAt` (each of these SHAs is an image tag).
2. Staging: `gh workflow run rollback.yml --ref main -f environment=staging -f sha=<sha>`. Production: the same with `--ref support-query-router-vX.Y.Z -f environment=production` (the environment only allows release tags; use one made after `rollback.yml` merged), then approve it.
3. Check `curl https://<service>.onrender.com/readyz`, and note the time from start to ready (target 5 minutes). Then fix forward on `main`.

## Costs

Target: **$0 a month, no service that needs a credit card** (SPEC N4). Limits checked 2026-12-13; re-check before the deploy phase.

| Service | Used for | Free limit |
|---|---|---|
| GitHub (public repo) | Code, Actions CI, GHCR images, CodeQL, Dependabot | Free for public repos |
| Render free web service | API hosting (deploy phase) | 512 MB RAM, 0.1 CPU; sleeps after 15 min idle, about 1 min to wake; 750 instance-hours a month |
| Qdrant (no cloud) | Vector store: local Qdrant in Compose; in process (qdrant-client local mode) on Render | Free; Qdrant Cloud is not used because it asks for a card (decision 0023) |
| Groq free tier | LLM classifier and jury | Per-model rate limits (requests and tokens per minute and per day), shown in the Groq console |
| Google AI Studio (Gemini API) free tier | Second jury model | Per-model rate limits (requests per minute and per day), shown in AI Studio |
| Kaggle Notebooks | GPU fine-tuning of DistilBERT | Weekly GPU quota |

Everything else runs locally: MLflow (SQLite), DVC cache, Docker Compose (API, Qdrant, optional Prometheus + Grafana).

### Fallbacks

| Service | Fallback |
|---|---|
| Render | Run locally and record the demo |
| Groq | Gemini API |
| Kaggle | Colab, or CPU training on a subset |
