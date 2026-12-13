# Project plan: support-query-router

As of 2026-12-12. Source: *Project Ideas* doc, Idea 1. Build process: *Claude Code build playbook*.

> **Status:** background document. [SPEC.md](SPEC.md) is the source of truth and wins where they differ (for example: dev splits for calibration, the static demo page, ticket numbers).

**Name:** `support-query-router` (Python package `support_query_router`). It says what the project is in three words: a travel-domain **RAG** system with a **router** in front of retrieval. Licence: **MIT** for the code. The dataset keeps its own licence and is never committed to the repo (section 2, ADR 0002).

**One-line pitch for the portfolio:** "I compared three classifiers that route airline support questions to the right policy documents. I shipped the cheapest one that met the bar and gated every deploy on evals. Routing raised retrieval recall@5 by N points, and the whole system runs on a $0 budget."

This file is the input for Stage 1. Once you agree with it, Claude turns it into `SPEC.md`, `CLAUDE.md`, ADRs and tickets (section 9).

### Decisions so far

| Question | Decision |
|---|---|
| Cloud account | Free services that need **no credit card** first (section 3). Azure Container Apps is an optional later phase (P11) if you decide to add a card |
| Repo name, licence | `support-query-router`, MIT |
| Domain | Airline and travel. The Bitext travel dataset has 11 ready-made categories that map almost 1:1 onto policy topics (baggage, refunds, check-in…), which fits the routing objective better than Banking77 |
| Who builds it | **Claude Code agents and subagents** write all code, data, tests and docs. You set direction and approve at five gates (section 5) |
| Hand labelling | **None.** Test labels come from the datasets' own human labels, mapped to topics, with a two-model LLM jury for ambiguous rows (ADR 0003) |

---

## 1. What we are building

An airline customer asks a question such as "can I bring a second carry-on?". A small, fast model labels it with a **topic** (for example *baggage*, *refund* or *check-in*) before retrieval runs. Vector search then only looks at policy chunks tagged with that topic. When the classifier is unsure (confidence below a calibrated threshold), search runs **unfiltered**, so a wrong guess can never hide the right document.

```mermaid
flowchart LR
    U[Traveller question] --> API[FastAPI /v1/classify]
    API --> C{Classifier<br/>LR / ONNX encoder / LLM}
    C -->|confidence >= threshold| F[Filtered vector search<br/>topic = predicted]
    C -->|confidence < threshold| N[Unfiltered vector search]
    F --> A[Answer step]
    N --> A
    API -.cache.-> R[(Redis)]
    API -.traces, metrics.-> O[OpenTelemetry -> Grafana Cloud]
    API -.low-confidence queries.-> Q[(Relabel queue)] --> T[Retrain pipeline]
```

### Goals

1. Three classifiers behind one API, compared on the same held-out sets: accuracy, macro F1, calibration (ECE), p95 latency, cost per 1,000 queries.
2. A measured downstream benefit: retrieval recall@5 and MRR, with and without the topic filter.
3. The full MLOps lifecycle: versioned data → tracked experiments → registry → eval-gated CI/CD → cloud deploy → monitoring → drift → retraining loop.
4. A public GitHub repo that a reviewer can clone and run with one command, plus a live demo URL.

### Non-goals

- No company or private data. Public datasets and LLM-drafted, hand-reviewed policy documents only.
- No GPU serving, no Kubernetes, and no Triton or TorchServe. An ADR describes what you would do at scale; it is not built.
- No user accounts or multi-tenant auth. One API key is enough.
- No optimisation of the RAG generator's answer quality. The answer step is a thin demo.

---

## 2. Key design decisions (they become ADRs 0001–0010)

| # | Decision | Choice | Why (and what was rejected) |
|---|---|---|---|
| 0001 | Language, packaging | Python 3.12, **uv** with `uv.lock`, `src/` layout | uv is the current standard: one fast tool with a real lock file, replacing Poetry and pip-tools. Pin 3.12, not your installed 3.14, because torch and onnxruntime wheels lag behind new Python releases |
| 0002 | Training data | **[Bitext travel](https://huggingface.co/datasets/bitext/Bitext-travel-llm-chatbot-training-dataset)**: 31,658 queries, 33 intents, 11 categories, CDLA-Sharing 1.0. The 11 categories are the routing topics. Data is pulled by DVC and never committed; attribution goes in the dataset card | It is the only sizeable, openly licensed airline support set. ATIS was rejected: it covers flight search rather than support, has ~5k utterances with one dominant intent, and carries murky LDC licensing |
| 0003 | Honest evaluation, no hand labelling | Bitext is **synthetic and templated**, so scores on its own test split will be inflated. Three test sets, none hand-labelled: (a) the Bitext held-out split; (b) a **real-world set of human-written text**: [CLINC150](https://archive.ics.uci.edu/dataset/570/clinc150) travel-domain queries (crowdsourced, CC BY) and [Twitter US Airline Sentiment](https://huggingface.co/datasets/osanseviero/twitter-airline-sentiment) tweets (real customers, CC BY-NC-SA 4.0). Each dataset's own labels map to topics through a fixed table in `configs/label_maps/` (for example `carry_on` → BAGGAGE, "Lost Luggage" → BAGGAGE); (c) an **out-of-scope set**: CLINC150 `oos`, plus travel intents with no matching topic (visas, plug types). Rows whose mapping is ambiguous (for example "Late Flight", "Customer Service Issue") go to an **LLM jury**: two models from different families (Groq Llama, Gemini). Only rows both models agree on are kept. Every row records its label source | Real human wording is what tests generalisation. Dataset-native labels plus a consensus filter replace hand labelling. Label noise is measured, not ignored: the jury agreement rate and an audit of 200 sampled rows by the `ml-auditor` subagent go in the dataset card |
| 0004 | Knowledge base for RAG | ~300 policy chunks across the 11 topics of a **fictional airline** ("Northwind Air"), drafted by an LLM from the Bitext response column and public-style policy outlines. Automated review instead of manual: an LLM judge checks each chunk (exactly one topic, no contradictions with other chunks, no real airline names), and the `reviewer` subagent reads the flagged ones. Stored as Markdown with `topic` front matter | No public airline policy corpus exists with topic tags. A fictional airline avoids misrepresenting a real one |
| 0005 | Embeddings | `BAAI/bge-small-en-v1.5` (33M params) via **FastEmbed** (ONNX, no torch) | Runs on your CPU. The same embedding serves search and the LR classifier, and it keeps the serving image small |
| 0006 | Vector store | **Qdrant**: local mode in unit tests, Docker locally, Qdrant Cloud free cluster in the deploy, with the embedded index as a fallback | Payload filters are first-class, and filtering is the whole point of the project |
| 0007 | LLM provider | **Groq** free tier (you already use it), structured output with a JSON schema, 3 s timeout, fallback to unfiltered search | Free and fast. The provider sits behind an interface, so Gemini is a config swap |
| 0008 | Tracking, registry, data remote | **DagsHub** free plan: hosted MLflow tracking, MLflow Model Registry and a DVC remote. Registry **aliases** (`@champion`, `@challenger`) instead of the deprecated stages | One free account covers all three, and nothing heavy runs on your laptop |
| 0009 | Fine-tuning GPU and serving | Train DistilBERT on **Kaggle Notebooks** (free weekly GPU quota). The agent pushes and runs the notebook with the [Kaggle CLI](https://raw.githubusercontent.com/Kaggle/kaggle-api/main/docs/kernels.md) (`kaggle kernels push`), then pulls the output. Export to **ONNX** with **int8** quantisation and serve with onnxruntime on CPU | Your laptop has an AMD iGPU with no CUDA. Quantisation is what makes the model fit a 512 MB free container |
| 0010 | Hosting | **Render** free web service (Docker image from GHCR), managed with Terraform (Render provider). Two services: `staging` and `prod`. GitHub Actions drives deploys through Render's API, with the key stored as a GitHub secret | The free tier needs no card. The trade-off: 512 MB RAM, 0.1 vCPU, and the service sleeps after 15 minutes idle. Azure Container Apps (OIDC, scale to zero) moves to optional P11 |

---

## 3. Free-tier stack with no credit card

Free tiers change. Ticket T-002 re-checks each one on signup and records it in `docs/costs.md`. Sources disagree on Render's card requirement (see the note under the table), so T-002 confirms it first.

| Layer | Service | Free limit (checked 2026-12-12) | Fallback |
|---|---|---|---|
| Code, CI/CD, images, docs | GitHub public repo: Actions, GHCR, Pages, CodeQL, Dependabot | Unlimited Actions minutes on public repos | — |
| API hosting | [Render](https://render.com/hosting/docker) free web service | 512 MB, 0.1 vCPU, 750 instance-hours a month per workspace, sleeps after 15 min idle, ~1 min wake-up | SnapDeploy or Koyeb free; or run locally and record the demo |
| Tracking, registry, data | [DagsHub](https://dagshub.com/plans) Individual | Free for non-commercial use; storage is quoted as 20–200 GB | Local MLflow in Docker |
| Training GPU | Kaggle Notebooks, with Colab as backup | Weekly GPU quota | CPU training on a subset |
| LLM | Groq free tier | Per-model rate limits | Gemini API free tier |
| Vector DB | Qdrant Cloud free cluster | 1 GB | Embedded index built into the image |
| Cache | Upstash Redis free | Monthly command quota | In-process LRU cache |
| Observability | [Grafana Cloud Free](https://grafana.com/products/cloud/free-tier/) | 10k metric series, 50 GB logs and traces a month, 14-day retention | Local Prometheus and Grafana profile |
| Demo UI | Static HTML + JS page at `/ui` on the same Render service (no Gradio, to save memory) | Same as the API | — |

**Render card requirement:** Render's own Docker page says the free web service needs no card. A 2026 roundup says a card is verified with a $1 hold that is released immediately. Either way, nothing is ever charged on the free plan.

**What the free hosting means for the results:**
- **Two latency numbers.** 0.1 vCPU is slow, so the README reports latency twice: *benchmark latency*, measured in CI on a fixed runner (this is what the SPEC targets apply to), and *demo latency* on Render, labelled as free-tier.
- **Memory budget.** The API image must fit in 512 MB: Python, FastEmbed int8, the LR model and the DistilBERT int8 model, about 350–420 MB. The LLM classifier costs no memory. A CI check fails the build if resident memory after warm-up exceeds 450 MB.
- **Cold starts.** The first request after sleep takes about a minute. The demo page says so, and the smoke test in CD wakes the service first.

**Your laptop (Ryzen 5 3450U, 14 GB RAM, no CUDA):** good for coding, unit tests, LR training, ONNX inference and a slim Docker Compose (API, Redis, Qdrant). Prometheus, Grafana and MLflow sit in an optional `observability` profile; by default you use the hosted ones.

---

## 4. Repository layout and engineering standards

```
support-query-router/
├── src/support_query_router/
│   ├── data/          # ingest, taxonomy, split, validation (Pandera), real-world set builder
│   ├── features/      # embedding wrapper (FastEmbed)
│   ├── models/        # Classifier protocol + logreg, encoder_onnx, llm
│   ├── training/      # train_logreg.py, train_encoder.py (Kaggle entrypoint), calibrate.py
│   ├── evaluation/    # metrics, calibration, latency bench, retrieval eval, report
│   ├── retrieval/     # Qdrant indexing, filtered and unfiltered search
│   ├── serving/       # FastAPI app, routers, settings, cache, telemetry, static demo page
│   └── monitoring/    # drift job (Evidently), low-confidence export
├── tests/             # unit/, integration/, contract/, fixtures/
├── configs/           # taxonomy.yaml, train_*.yaml, eval.yaml, thresholds.yaml
├── data/              # DVC-tracked only (never in git)
├── kb/                # Northwind Air policy chunks (Markdown, in git)
├── notebooks/         # kaggle_train_encoder.ipynb only; logic lives in src/
├── infra/terraform/   # Render services, env vars (P8); azure/ module (optional P11)
├── docker/            # api.Dockerfile (multi-stage, non-root), compose.yaml
├── docs/              # MkDocs site: adr/, runbooks/, model-cards/, dataset-card.md, costs.md, learning-log.md
├── tickets/           # T-NNN-slug.md
├── .claude/           # settings.json, skills/, agents/
├── .github/           # workflows/, ISSUE_TEMPLATE/, PULL_REQUEST_TEMPLATE.md, dependabot.yml
├── dvc.yaml  dvc.lock  pyproject.toml  uv.lock  Taskfile.yml
└── CLAUDE.md  SPEC.md  README.md  LICENSE  SECURITY.md  CONTRIBUTING.md  CHANGELOG.md
```

**Golden-standard checklist.** Every row is enforced by a tool, not just written down.

| Area | Standard | Enforced by |
|---|---|---|
| Formatting, linting | ruff format and ruff lint, including bugbear and the security (`S`) rules | pre-commit, Claude `PostToolUse` hook, CI |
| Types | mypy `--strict` on `src/`, with Pydantic v2 models at every boundary | CI |
| Tests | pytest with ≥ 85% line coverage on `src/`; Hypothesis for data transforms; `respx` to mock the LLM | CI, Claude `Stop` hook |
| Test pyramid | unit (fast, no network) → integration (Docker: Qdrant, Redis) → contract (OpenAPI schema snapshot) → smoke (deployed URL) | Separate CI jobs |
| Dependencies | Exact pins in `uv.lock`, weekly Dependabot updates, `pip-audit` | CI |
| Security | gitleaks, CodeQL, Trivy image scan (fails on HIGH or CRITICAL), hadolint, non-root container, base image pinned by digest, `SECURITY.md` | CI, branch protection |
| Git | Trunk-based development: short `ticket/T-NNN-slug` branches, Conventional Commits, squash merges, protected `main` (PR, green CI, linear history) | GitHub settings |
| Releases | SemVer tags via release-please, a generated `CHANGELOG.md`, images tagged with the git SHA, `vX.Y.Z` and a model-version label | CI |
| Config | 12-factor: `pydantic-settings`, every variable listed in `.env.example`, no secrets in code | Review, gitleaks |
| API | Versioned (`/v1/...`), OpenAPI docs, request IDs, structured JSON logs, 512-character input limit, timeouts, rate limit, API key, `/healthz` and `/readyz` | Tests |
| Resource budget | Image under 400 MB; resident memory after warm-up under 450 MB | CI check |
| Reproducibility | Fixed seeds and DVC data hashes; every MLflow run logs the git SHA, data hash and config | Done-when checks |
| Docs | MkDocs Material on GitHub Pages: ADRs, runbooks, model cards, dataset card, API reference | CI deploys on merge |

---

## 5. How the agents build it

Claude Code agents write everything: code, data pipelines, tests, infrastructure and docs. You approve at five gates. Pace is set by your Claude plan's usage limits, Kaggle GPU runs and how fast you review PRs, not by your hours.

### Who does what

| Role | Model | Does |
|---|---|---|
| **Lead session** (you + Claude, plan mode) | Opus | One per phase. Reads SPEC.md, proposes that phase's tickets and splits them into lanes that touch separate files. Afterwards reviews the builders' summaries |
| **Builder sessions** | Sonnet; Opus for the tricky ML tickets (calibration, eval harness, RAG ablation) | One ticket each on its own branch: a local worktree (`claude -w T-012`) or a cloud session (`claude --cloud "Implement tickets/T-012.md"`). Writes the failing test first, then the code, then opens a PR with what changed, what was tested and the risks |
| **Agent team** (experimental) | Sonnet | Only for phases with 3 independent lanes (after P1, and P3–P5). Each teammate owns its own directories |
| `reviewer` subagent | Sonnet, read-only | Every PR: the diff against SPEC.md and the ticket; correctness gaps only |
| `ml-auditor` subagent | Opus, read-only | Every data or model PR: leakage, tuning on the test set, unseeded randomness, numbers without run IDs, label-audit samples |
| `security-reviewer` subagent | Sonnet, read-only | PRs touching serving, infra or CI: secrets, auth, container and dependency risks |
| `test-runner` subagent | Haiku | Runs the long test suites and returns only the failures, keeping builder context small |
| `fresh-clone-checker` subagent | Sonnet | End of P1, P6 and P10: clones the repo into a temp folder and follows the README literally |

### The five human gates (only you can do these)

1. **Approve the spec and each phase's ticket list.** About 15 minutes per phase.
2. **Accounts and keys, once, about 1–2 hours.** Create the free accounts (GitHub, DagsHub, Groq, Gemini, Kaggle, Render, Qdrant Cloud, Upstash, Grafana Cloud, Terraform Cloud). Put the keys into GitHub secrets and your local `.env` yourself. Agents never create accounts or handle credentials, and deny rules block them from reading `.env` and `~/.kaggle/`.
3. **Merge PRs.** Each PR arrives with green CI, a reviewer report and a summary. Skim the summary and the diff, then merge. Claude never merges.
4. **Approve production deploys** in the GitHub `production` environment.
5. **Read each phase's learning note** (section 7), so you can explain what was built.

Expect roughly **2–4 hours a week** of your time, mostly at gate 3.

### Build order and parallel lanes

```mermaid
flowchart LR
    P0[P0 Spec, tickets] --> P1[P1 Skeleton, CI, hooks]
    P1 --> P2[P2 Data + eval sets]
    P1 --> KB[KB lane: Northwind policies]
    P1 --> INF[Infra lane: Terraform, CD on a stub API]
    P1 --> OBS[Obs lane: OTel skeleton, dashboards]
    P2 --> P3[P3 LR baseline + harness]
    P2 --> P4[P4 LLM classifier]
    P2 --> P5[P5 DistilBERT on Kaggle]
    P3 --> P6[P6 Serving API]
    P4 --> P6
    P5 --> P6
    KB --> P7[P7 RAG routing eval]
    P6 --> P7
    P6 --> P8[P8 Deploy real API]
    INF --> P8
    OBS --> P9[P9 Monitoring, drift, retraining]
    P8 --> P9
    P7 --> P10[P10 Docs, demo]
    P9 --> P10
```

Up to three lanes run at once after P1, and P3, P4 and P5 run side by side because each one only needs the P2 data. The infra lane deploys a stub API early, so the CD pipeline is proven before there is a model to ship.

**Rough size:** about 50 tickets of half a session to one session each. With 2–3 lanes, expect **about 3–5 weeks** of elapsed time. That is an estimate: the real limits are your plan's usage and your review turnaround.

**Usage discipline:**
- Check `/usage` before starting an agent team. Each teammate is a full Claude instance and draws on the same plan limits.
- Use Haiku for `test-runner`, Sonnet for routine tickets and Opus only where judgement matters.
- Cap unattended runs with `--max-turns`.
- GitHub Actions `@claude` needs API billing or a plan token. Skip it unless your plan covers it; local and cloud sessions are enough.

### Phases

Each phase ends with its "done when" checks passing and its PRs merged.

### P0: Spec, CLAUDE.md, tickets *(playbook Stage 1, plan mode)*
- **Do:** In this folder, run `claude --permission-mode plan` and ask: "Read PLAN.md, interview me on anything open, then write SPEC.md." Paste playbook section 2 into `CLAUDE.md`, adapted as in section 8 below. Write ADRs 0001–0010 from section 2, then split the work into tickets.
- **Learn:** writing a spec with measurable targets, ADRs, scoping.
- **Done when:** SPEC.md has goals, non-goals, target metrics and budgets (section 6); every ticket fits one session; CLAUDE.md is under 200 lines and you have read all of it.

### P1: Repo skeleton, tooling, CI *(Stage 2)*
- **Do:**
    - Scaffold: `uv init --package`, the layout from section 4, pre-commit, and a `Taskfile.yml` (go-task, works on Windows and Linux) (`task install/test/lint/typecheck/run/eval`).
    - Local stack: `compose.yaml` with api, redis and qdrant, plus the `observability` profile.
    - CI: lint → typecheck → unit tests → image build → Trivy → memory check.
    - Repo settings: branch protection, Dependabot, CodeQL, gitleaks.
    - Claude Code: `.claude/settings.json` deny rules and hooks; GitHub MCP and the Context7 docs MCP at project scope.
    - Accounts (human gate 2): you create the free accounts and add the keys. The agent then records each service's limits in `docs/costs.md` and writes a `task check-env` target that confirms every key is set without printing any of them.
- **Learn:** uv, pre-commit, GitHub Actions, branch protection, Claude Code hooks and permissions.
- **Done when:** a fresh clone passes `task install && task test`; a PR with a failing test is blocked; Claude cannot finish a turn while tests fail; `docker compose up` serves a stub `/healthz`.

### P2: Data pipeline, test sets and knowledge base *(Stage 3)*
- **Do:**
    - DVC stages: `ingest → map_taxonomy → dedupe → validate → split`. The split is stratified by intent, 70/15/15. **The test split is frozen and never tuned on.**
    - Taxonomy: `configs/taxonomy.yaml` takes the 11 Bitext categories as routing topics. One intent, `check_trip_prices`, appears under both PRICES and TRIP; decide its topic in an ADR.
    - Pandera checks: non-empty text, labels within the taxonomy, no near-duplicates across splits (templated data leaks easily, so dedupe on normalised text), a class-balance report. FLIGHT and TRIP hold about two thirds of the rows, so balance matters for macro F1.
    - Real-world and out-of-scope test sets (ADR 0003), built by a DVC stage `build_eval_sets`: apply the label maps, send ambiguous rows to the LLM jury (responses cached on disk so reruns cost nothing), keep consensus rows, write a jury-agreement report.
    - Knowledge base: draft the Northwind Air policy chunks with Groq (`scripts/draft_kb.py`), tag each with its topic, run the LLM-judge checks, and send flagged chunks back for a rewrite.
    - Dataset card covering the licences and attribution of all three sources, the synthetic-data caveat, the language-variation tags (typos, colloquial, offensive and so on), the jury agreement rate and the `ml-auditor` audit result.
- **Learn:** DVC, data validation, leakage in templated data, stratification, licences (ShareAlike).
- **Done when:** `dvc repro` on a fresh clone gives the same data hash; injected bad rows fail with a clear message; all three test sets and the dataset card exist; jury agreement on the ambiguous rows is reported, and the audit finds under 5% wrong labels in the 200 sampled rows.

### P3: Logistic-regression baseline and eval harness *(Stage 4)*
- **Do:**
    - A `Classifier` protocol: `predict(texts) -> list[Prediction(topic, confidence, model_version)]`.
    - Training: embed with bge-small, train scikit-learn `LogisticRegression` (class-weighted), tune `C` on the validation split, then calibrate (compare isotonic and sigmoid).
    - Eval harness, run on **all three test sets**: accuracy, macro F1, per-class report, confusion matrix (watch FLIGHT vs TRIP), ECE with a reliability diagram, and a latency bench (p50 and p95, single and batch).
    - Threshold selection: the lowest confidence at which filtered-route precision meets the target, fitted on `realworld_dev` + `oos_dev` (SPEC R6.5), never on a test set.
    - Log every run to MLflow on DagsHub and register the model as `support-router-logreg@challenger`.
- **Learn:** embeddings as features, calibration, the precision/coverage trade-off, experiment tracking, registry aliases.
- **Done when:** baseline numbers are in MLflow; one command produces the eval report (Markdown and plots); model card v1 exists.

### P4: LLM classifier and labelling quality *(Stage 4)*
- **Do:**
    - A Groq classifier: zero-shot, then few-shot, returning a JSON schema (`topic` from an enum, plus `confidence`).
    - Robustness: retries with backoff, a timeout, rate-limit handling, and the prompt stored as a versioned file.
    - Measure it both as a classifier and as a labeller: agreement with the Bitext gold labels and with the dataset-native labels on the real-world set (accuracy, Cohen's kappa). Because Groq is also on the jury, report its score only on rows the jury never saw, so it is not marking its own homework.
    - Cost and latency per 1,000 queries.
- **Learn:** structured outputs, prompt versioning, the limits of an LLM as labeller, rate limits, cost accounting.
- **Done when:** the comparison table has an LLM column; kappa is reported; a prompt change runs the golden-set regression test.

### P5: Fine-tuned DistilBERT with ONNX int8 *(Stage 4)*
- **Do:**
    - Write `train_encoder.py` in `src/`: Hugging Face Trainer, early stopping, fixed seeds.
    - Run a CPU smoke test locally on 200 examples first.
    - Run the full training on Kaggle through a thin notebook that installs the repo at a fixed git SHA and logs to DagsHub MLflow. The agent pushes it with `kaggle kernels push`, polls `kaggle kernels status`, and downloads the output with `kaggle kernels output`. The Kaggle token lives in `~/.kaggle/kaggle.json`, which the CLI reads itself; a deny rule stops the agent from reading it.
    - Export to ONNX with Optimum and apply int8 quantisation. Check that accuracy drops by less than 1 point against fp32, and measure size, memory and latency.
    - Also report 33-intent accuracy as a sanity check.
- **Learn:** fine-tuning, reproducible notebook runs, ONNX, the trade-offs of quantisation.
- **Done when:** the comparison table has all three models on all three test sets; the quantised model is registered with an eval report and a model card.

### P6: Serving API and containers *(Stage 5)*
- **Do:**
    - Endpoints:
        - `POST /v1/classify`, with the model chosen by config or `?model=`
        - `POST /v1/search`: classify, then search with or without the filter
        - `/healthz`, `/readyz` (models loaded) and `/metrics`
        - the static demo page at `/ui`
    - Loading: models are **resolved by registry alias at image build time** and baked into the image. Runtime never downloads anything, so a cold start does not depend on DagsHub.
    - Redis cache keyed on the normalised query and the model version.
    - Dockerfile: multi-stage `python:3.12-slim` pinned by digest, non-root, with a healthcheck. Single worker to stay inside 512 MB.
    - Load test with Locust at a target RPS on the CI runner.
- **Learn:** async APIs, dependency injection, caching, container hardening, memory budgeting, load testing.
- **Done when:** benchmark p95 is inside budget; the contract test pins the OpenAPI schema; the image passes Trivy and the memory check.

### P7: RAG routing evaluation *(the headline result)*
- **Do:**
    - Index the knowledge base in Qdrant with a `topic` payload.
    - Gold set, built without hand labelling in two ways. *By construction:* for each knowledge-base chunk, an LLM writes 3–5 questions that chunk answers, so the gold chunk is known. *Real-world:* for real-world queries, the LLM jury marks which of the top 20 retrieved chunks are relevant, and only unanimous judgements are kept.
    - Compare recall@5 and MRR for five setups:
        - unfiltered search
        - filtering by the gold topic (the upper bound)
        - each classifier with the fallback
        - each classifier without the fallback, to show why the fallback matters
        - a pure-LLM router
    - Optional thin answer step with Groq for the demo.
- **Learn:** retrieval metrics, ablation design, the cost of a wrong filter.
- **Done when:** the README has a results table and chart, with every number linked to an MLflow run.

### P8: Free-tier deploy, IaC and CD *(Stage 5)*
- **Do:**
    - Terraform with the Render provider: `staging` and `prod` web services pulling from GHCR, plus their env vars. State lives in Terraform Cloud's free tier (no card).
    - CD on merge to `main`: build → push to GHCR, tagged with the SHA → deploy that tag to **staging** → wake it, then run smoke tests and the eval subset → **manual approval** through a GitHub Environment named `production` → deploy the same tag to prod.
    - Rollback: redeploy the previous image tag with one workflow (`workflow_dispatch`). Rehearse it and time it.
- **Learn:** Terraform, immutable image promotion, environments with approvals, rollback.
- **Done when:** a merge reaches staging with no manual step; prod deploys only after your approval; rollback is rehearsed within the SPEC time.

### P9: Monitoring, drift and the retraining loop *(Stage 6)*
- **Do:**
    - OpenTelemetry SDK sending traces, metrics and logs to Grafana Cloud.
    - Metrics: requests, errors, p50 and p95 latency per model, a confidence histogram, the **fallback rate**, cache hit rate, LLM tokens and cost.
    - Dashboards stored as JSON in the repo.
    - Alerts on error rate, p95 latency and spikes in the fallback rate, each linked to a runbook.
    - A weekly GitHub Actions job: an Evidently drift report on logged queries (length, embedding distribution, predicted-topic mix) against the training reference, published to GitHub Pages.
    - **Retraining loop:** export low-confidence queries (PII redacted) → LLM jury labels them and keeps consensus rows → `ml-auditor` samples and checks them → append to the data → `dvc repro` → retrain → eval gate → `@challenger` → promote to `@champion` through the same CD path.
- **Learn:** observability, SLOs, drift detection, human-in-the-loop, closing the MLOps loop.
- **Done when:** injected synthetic drift fires the alert; one full retraining cycle is completed end to end and documented.

### P10: Docs, demo and portfolio polish *(Stage 7)*
- **Do:**
    - README: the problem, the diagram, a quickstart, results tables, decisions linked to ADRs, costs, limits and next steps.
    - MkDocs site.
    - A 2–3 minute demo video: question → routing → data change → retrain → the eval gate blocks a bad model → deploy → dashboard → rollback.
    - The `/ui` demo page showing the three classifiers side by side, with their confidence and the retrieved chunks.
    - Pin the repo on your GitHub profile and publish a short write-up.
- **Done when:** a fresh-clone subagent reaches a working demo using only the README, and every README number traces to a run.

### P11 (optional, later): Azure Container Apps
Add a card only if you want the Azure line on your CV:
- Reuse the same image with a second Terraform module: Container Apps Consumption with scale to zero, plus revisions and traffic splitting.
- Use GitHub OIDC so no secrets are stored, and set a $1 budget alert.
- The free grant (180,000 vCPU-seconds and 2M requests a month) covers a demo.
- This phase adds an ADR comparing it with Render.

---

## 6. Targets for SPEC.md (starting values; reset after the P3 baseline)

| Metric | Target | Notes |
|---|---|---|
| Topic macro F1, Bitext test | LR ≥ 0.95 | Synthetic data, so expected to be high |
| Topic macro F1, real-world set | LR ≥ 0.80, encoder ≥ LR + 3 pts | **This is the number that matters** |
| Calibration (ECE) | ≤ 0.05 after calibration | On the real-world set |
| Filtered-route precision | ≥ 0.97 above the threshold | Sets the fallback threshold |
| Fallback rate, in-domain | ≤ 20% on the real-world set | Trades off against the row above |
| Out-of-scope queries routed to fallback | ≥ 80% | |
| Recall@5 gain vs unfiltered | ≥ +5 pts (a hypothesis to test) | Report it honestly if it is smaller |
| Benchmark p95 (CI runner, 1 worker, cache off) | LR ≤ 30 ms, ONNX int8 ≤ 80 ms, LLM ≤ 1,500 ms | Render demo latency is reported separately |
| Container memory after warm-up | ≤ 450 MB | Render free tier is 512 MB |
| Eval gate | Block the deploy if macro F1 on the real-world set is below champion − 1 pt, or any class F1 drops more than 5 pts | |
| Rollback time | ≤ 5 minutes | |
| Monthly cost | $0 | |

---

## 7. Learning path

Agents build it, so the learning comes from reading and questioning what they built. Each phase has one concept you should be able to explain at a whiteboard.

**How you learn in agent-built mode:**
- **Phase learning note.** The last ticket of every phase writes `docs/learning/Pn-<topic>.md`, one page long. It covers the concept in plain words, where it lives in the code (file and line links), the decision taken and its alternatives, and 3 interview questions with answers. This is gate 5.
- **"Teach me" PR section.** Every PR description has a short "Concept" paragraph linking the docs page the agent used, which is also the playbook's anti-hallucination rule.
- **Quiz before close.** At the end of each phase, ask the lead session: "Quiz me on this phase, 5 questions, then grade my answers against the code." It takes 10 minutes and is optional, but it is what makes this your project in an interview.
- **Your log.** Append 3–5 lines to `docs/learning-log.md`: what surprised you, and what you would do differently. That file becomes your interview prep.

| Phase | Interview-grade concept | Learn from (official docs first) |
|---|---|---|
| P1 | CI as a contract; why lock files; hooks vs instructions | uv docs, GitHub Actions docs, Claude Code hooks guide |
| P2 | Data versioning, leakage in synthetic data, stratified splits | DVC "Get started", Pandera docs, Bitext dataset card |
| P3 | Calibration and choosing a confidence threshold | scikit-learn "Probability calibration" guide; Guo et al. 2017, "On Calibration of Modern Neural Networks" |
| P4 | LLMs as labellers: agreement, cost, bias | Groq structured-output docs; Cohen's kappa |
| P5 | Fine-tuning vs feature extraction; quantisation | Hugging Face course (chapter 3); Optimum ONNX and quantisation docs |
| P6 | Serving: latency and memory budgets, caching, container hardening | FastAPI docs, Docker best-practices guide |
| P7 | Retrieval metrics and ablations | Qdrant filtering docs; recall@k and MRR definitions |
| P8 | IaC, immutable promotion, approvals, rollback | Terraform docs, Render provider docs, GitHub Environments docs |
| P9 | Observability vs monitoring; types of drift | OpenTelemetry Python docs, Evidently docs, Google SRE book chapter 4 (SLOs) |
| P10 | Telling the story with numbers | — |

**Optional deeper path:** for any phase where you want hands-on practice, ask the builder to leave the core function as a stub with failing tests, write it yourself, and let the agent review. Good candidates are threshold selection in P3 and the retrieval ablation in P7.

---

## 8. Claude Code setup (from the playbook, adapted)

**`CLAUDE.md` Project section.** It replaces the playbook's LLM-platform text; keep the playbook's 12 rules unchanged.

```markdown
## Project
support-query-router: classifies airline support questions into 11 topics before
RAG retrieval, with a confidence fallback to unfiltered search. Three classifiers
(LR on embeddings, ONNX int8 DistilBERT, Groq LLM) behind one FastAPI service.
SPEC.md is the source of truth. Tickets live in tickets/. Python 3.12, uv.
Free tiers only, no credit card: never add a paid service without asking.
The API must fit in 512 MB RAM. Never commit dataset files (CDLA-Sharing).

## Commands
- Install: task install            (uv sync --frozen)
- All tests: task test             (uv run pytest)
- One file: uv run pytest tests/unit/test_x.py -q
- Lint + types: task lint typecheck
- Run locally: docker compose -f docker/compose.yaml up
- Eval: task eval MODEL=<registry-uri>
```

**`.claude/settings.json`:**
- Deny rules from the playbook (`.env`, secrets).
- `ask` before `git push`, `terraform apply` and `terraform destroy`.
- `PostToolUse`: run `uv run ruff format` and `uv run ruff check --fix` on edited Python files.
- `Stop`: run `task test`.

**Skills to create once an agent has done the procedure twice** (the lead session turns the second run into the SKILL.md) (`.claude/skills/<name>/SKILL.md`):

| Skill | Phase | Notes |
|---|---|---|
| `write-ticket`, `write-adr` | P0 | |
| `start-ticket`, `open-pr` | P1 | |
| `refresh-dataset` | P2 | pull → repro → validate → push → commit `dvc.lock` |
| `run-experiment` | P3–P5 | config → smoke run → full run → MLflow |
| `evaluate-model` | P3–P5 | harness against the champion, writes the report |
| `register-model` | P3–P5 | register, set the alias, write the model card |
| `deploy-model-version`, `rollback` | P8 | `disable-model-invocation: true` |
| `add-metric`, `investigate-alert` | P9 | read-only subagent for alerts |
| `update-docs`, `fresh-clone-check` | P10 | |

**Subagents** (`.claude/agents/<name>.md`): the five in section 5. `reviewer`, `ml-auditor` and `security-reviewer` get `tools: Read, Grep, Glob` so they cannot edit. `test-runner` gets `model: haiku` and Bash limited to the test commands.

**Extra deny rules for agent-built mode:** `Read(~/.kaggle/**)`, `Read(./.env*)`, `Bash(terraform destroy*)`, `Bash(gh pr merge*)`, plus `ask` on `git push` and `terraform apply`.

**Lane ownership** (stops parallel agents from overwriting each other): `src/.../data/` and `data/` → data lane; `kb/` → KB lane; `infra/` and `.github/workflows/deploy*` → infra lane; `src/.../serving/telemetry*` and `docs/dashboards/` → obs lane. A ticket that needs files from another lane waits until that lane's PR has merged.

**Habits** (playbook section 3): one ticket per session; `/clear` between tickets; plan mode for anything touching more than one module; read every diff; `/code-review` and the hallucination checklist before each merge; Sonnet or Haiku for routine tickets to save usage.

---

## 9. First tickets (P0–P1)

The P0–P1 tickets are written as files in [tickets/](tickets/README.md), numbered `T-<phase><nn>`: T-001–T-003 for P0 and T-101–T-106 for P1. The ticket index is the live status. Later phases' tickets are proposed by the lead session at the start of each phase.

---

## 10. Risks and fallbacks

| Risk | Likelihood | Fallback |
|---|---|---|
| A free tier is removed, tightened or starts asking for a card | Medium | Each service sits behind config; see the fallback column in section 3 |
| Synthetic training data does not generalise to real-style questions | High (and expected) | It becomes a finding. Fix it with augmentation (LLM paraphrases, typos) and the retraining loop, then report before and after |
| The model set does not fit in 512 MB | Medium | Drop the encoder from the Render image (LR + LLM only) and serve the encoder in local and CI benchmarks |
| LLM-jury labels are noisy or biased toward one model family | Medium | Only unanimous rows are kept; jury agreement and the 200-row audit are published; Groq's LLM-classifier score is reported only on rows the jury never saw |
| Twitter or CLINC text maps poorly onto the 11 topics | Medium | Drop unmappable classes into the out-of-scope set, and report coverage per source |
| Parallel agents conflict, or usage limits stall a lane | Medium | Lane ownership rules; one writer per directory; pause a lane rather than run on a cheaper model for judgement-heavy tickets |
| Agent-written code you can't explain in an interview | Medium | Phase learning notes, the quiz before close, and the optional hands-on stubs (section 7) |
| Kaggle or Colab GPU quota runs out | Low | DistilBERT on CPU on a subset, or a smaller encoder (MiniLM) |
| Groq rate limits slow LLM labelling | Medium | Batch with backoff over several days; cache responses on disk |
| Laptop RAM pressure with Docker | Medium | Slim compose by default; hosted MLflow and Grafana |
| The recall@5 gain is small | Medium | Still a valid result: report it and explain why (knowledge-base size, topic granularity) |

---

## 11. Open questions

None block the start. The P0 interview settles the rest, for example the exact topic for `check_trip_prices`, and whether "Late Flight" tweets count as TIME or go to the jury.

**Next step:** run P0. In a new Claude Code session in this folder, in plan mode: "Read PLAN.md and the playbook rules in section 8. Interview me on anything open, then write SPEC.md, CLAUDE.md, ADRs 0001–0010 and the P0–P1 tickets."

---

## Sources (checked 2026-12-12)

- [Bitext travel dataset card](https://huggingface.co/datasets/bitext/Bitext-travel-llm-chatbot-training-dataset): CDLA-Sharing 1.0, 31,658 rows, 33 intents, 11 categories, hybrid synthetic
- [CLINC150 on UCI](https://archive.ics.uci.edu/dataset/570/clinc150) (CC BY 4.0; the [Hugging Face card](https://huggingface.co/datasets/clinc_oos) says CC BY 3.0) and [Twitter US Airline Sentiment](https://huggingface.co/datasets/osanseviero/twitter-airline-sentiment) (CC BY-NC-SA 4.0, mirrored from Kaggle)
- [Kaggle CLI kernels docs](https://raw.githubusercontent.com/Kaggle/kaggle-api/main/docs/kernels.md): `kaggle kernels push` uploads and runs a notebook
- [LDC ATIS catalog entry](https://catalog.ldc.upenn.edu/LDC2021T04): LDC licence (reason ATIS was rejected)
- [Render Docker hosting](https://render.com/hosting/docker); free-tier comparisons on [flaviocopes.com](https://flaviocopes.com/hosting-free-tiers/) and [snapdeploy.dev](https://snapdeploy.dev/state-of-free-hosting)
- [DagsHub plans](https://dagshub.com/plans), [Grafana Cloud free tier](https://grafana.com/products/cloud/free-tier/), [Azure Container Apps billing](https://learn.microsoft.com/azure/container-apps/billing)
