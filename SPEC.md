# SPEC: support-query-router

| | |
|---|---|
| Version | 1.0 |
| Date | 2026-12-12 |
| Owner | Sidarth Roy |
| Status | Approved (gate 1, 2026-12-13) |
| Background and rationale | [PLAN.md](PLAN.md) and [docs/adr/](docs/adr/) |

This file is the **source of truth** for requirements. If PLAN.md, a ticket or an ADR disagrees with it, this file wins until it is changed in a reviewed PR. Words in **MUST / SHOULD / MAY** follow RFC 2119.

---

## 1. Purpose

Airline support questions are routed to the right policy documents before retrieval. A classifier assigns each query one of 11 topics. Vector search is filtered to that topic only when the classifier is confident; otherwise it searches everything. The project shows the full ML lifecycle on free infrastructure and is built by Claude Code agents.

## 2. Scope

### Goals
- **G1.** Three interchangeable classifiers behind one API: logistic regression on embeddings (`logreg`), int8 ONNX DistilBERT (`encoder`) and a Groq LLM (`llm`).
- **G2.** A measured comparison of the three on accuracy, macro F1, calibration, latency and cost, on three test sets (section 5.3).
- **G3.** A measured retrieval benefit: recall@5 and MRR with and without topic filtering (section 7).
- **G4.** An MLOps lifecycle: versioned data, tracked experiments, model registry, eval-gated CI/CD, deploy, monitoring, drift detection and a retraining loop.
- **G5.** A public repo that runs from a fresh clone with documented commands, plus a live demo.

### Non-goals
- Private or company data. Hand labelling by the owner.
- GPU serving, Kubernetes, Triton, TorchServe.
- User accounts or multi-tenant auth.
- Optimising the answer quality of the generation step.
- Any paid service or any service that needs a credit card (until optional phase P11).

## 3. Users and use cases

| Actor | Use case |
|---|---|
| Traveller (via a RAG app) | Asks a question; gets an answer grounded in the right policy chunks |
| RAG service | Calls `/v1/search` (or `/v1/classify` then its own search) |
| Reviewer / interviewer | Opens the demo UI, reads the README results, clones and runs it |
| Owner | Approves gates; promotes models; reads dashboards and learning notes |

## 4. Topic taxonomy

The routing label is one of 11 topics, taken from the Bitext travel categories. Topics are assigned **per intent** in `configs/taxonomy.yaml`, never from the dataset's category column, so every intent has exactly one topic (ADR 0011).

| Topic | Bitext intents |
|---|---|
| BAGGAGE | check_baggage_allowance |
| BOARDING_PASS | get_boarding_pass, print_boarding_pass |
| CANCELLATION_FEE | check_cancellation_fee |
| CHECK_IN | check_in |
| CONTACT | human_agent |
| FLIGHT | book_flight, cancel_flight, change_flight, check_flight_insurance_coverage, check_flight_offers, check_flight_prices, check_flight_reservation, check_flight_status, purchase_flight_insurance, search_flight, search_flight_insurance |
| PRICES | check_trip_prices |
| REFUND | get_refund |
| SEAT | change_seat, choose_seat |
| TIME | check_arrival_time, check_departure_time |
| TRIP | book_trip, cancel_trip, change_trip, check_trip_details, check_trip_insurance_coverage, check_trip_offers, check_trip_plan, purchase_trip_insurance, search_trip, search_trip_insurance |

- **R4.1** The taxonomy file MUST be validated in CI: 33 intents, 11 topics, every intent mapped exactly once.
- **R4.2** There is no out-of-scope class at training time. Out-of-scope handling is done by the confidence threshold (section 6.4).
- **R4.3** The intent lists above MUST be checked against the downloaded dataset in T-201 (P2). If they differ, the dataset wins and this table is updated in the same PR.

## 5. Data

### 5.1 Sources

| Source | Use | Licence | In git? |
|---|---|---|---|
| [Bitext travel](https://huggingface.co/datasets/bitext/Bitext-travel-llm-chatbot-training-dataset) (31,658 rows, synthetic) | Train / val / test | CDLA-Sharing 1.0 | No, pulled by DVC |
| [CLINC150](https://archive.ics.uci.edu/dataset/570/clinc150) travel domain + `oos` | Real-world and out-of-scope test sets | CC BY (3.0 or 4.0; confirm in T-201) | No |
| [Twitter US Airline Sentiment](https://huggingface.co/datasets/osanseviero/twitter-airline-sentiment) | Real-world test set | CC BY-NC-SA 4.0 | No |
| Northwind Air knowledge base (LLM-drafted, fictional airline) | Retrieval corpus | MIT (ours) | Yes, `kb/` |

- **R5.1** No raw or processed dataset file MAY be committed to git. CI MUST fail if a file under `data/` is tracked by git.
- **R5.2** Every source MUST be pinned to an exact revision (Hugging Face commit hash or file checksum) in `params.yaml`.
- **R5.3** The dataset card MUST give the licence and attribution for each source.

### 5.2 Pipeline (DVC)
`ingest → map_taxonomy → dedupe → validate → split → build_eval_sets`

- **R5.4** `dvc repro` on a fresh clone MUST reproduce identical output hashes. Fixed seed: `42`.
- **R5.5** Bitext split: 70 / 15 / 15 (train / val / test), stratified by intent, **grouped** by near-duplicate cluster (R5.6) so a cluster never spans two splits. All `*_test` sets are **frozen**: they MUST NOT be used for training, tuning, calibration, threshold selection or model selection.
- **R5.6** Dedupe exact duplicates on normalised text (lowercase, collapse whitespace, strip punctuation). Then cluster near-duplicates with MinHash LSH (Jaccard ≥ 0.9 on word 3-shingles) and use the cluster ID as the split group. Done when no near-duplicate pair spans two splits (checked by the same LSH index).
- **R5.7** Pandera schemas at every stage boundary: non-empty text ≤ 512 characters, label in taxonomy, unique IDs. A violation MUST fail the stage with a message naming the rule and the offending row IDs.

### 5.3 Evaluation sets (no hand labelling)

| Set | Content | Label source |
|---|---|---|
| `bitext_val`, `bitext_test` | Bitext splits (R5.5) | Dataset labels → taxonomy |
| `realworld_dev`, `realworld_test` | CLINC150 travel queries + airline tweets | Dataset labels → `configs/label_maps/*.yaml`; ambiguous mappings → LLM jury |
| `oos_dev`, `oos_test` | CLINC150 `oos` + travel intents with no topic (e.g. visa, plug type) | By construction: expected outcome is fallback |

The real-world and out-of-scope data is split **dev / test**: CLINC150 rows follow CLINC's own val / test splits, and tweets are split 40 / 60, stratified by topic and grouped by near-duplicate cluster. `*_dev` sets exist so calibration and thresholds are fitted on real-style text without touching a test set (R6.5). CLINC150's train split is not used.

- **R5.8** The LLM jury uses two models from different families (Groq-hosted Llama and Google Gemini), temperature 0, a fixed versioned prompt and a JSON schema. A row is kept only if both models return the same topic. Every row stores `label_source ∈ {dataset_map, jury_consensus}`.
- **R5.9** Jury responses MUST be cached on disk keyed by (model, prompt version, text hash), so reruns make no API calls.
- **R5.10** The dataset card MUST report jury agreement rate, rows kept per source and per topic, and the result of an `ml-auditor` audit of 200 randomly sampled `realworld` rows. Target: fewer than 5% judged wrong.
- **R5.11** `realworld_test` MUST contain at least 300 rows and `realworld_dev` at least 200. Per-topic counts are reported; topics with fewer than 10 test rows are listed in the dataset card as "not measured".
- **R5.12** Fair comparison: the primary comparison table (G2) uses only `label_source = dataset_map` rows, so all three classifiers, including `llm`, are scored on identical rows that no juror labelled. Jury-labelled rows are reported in a second table for `logreg` and `encoder` only.

## 6. Models

### 6.1 Common interface
```python
class Prediction(BaseModel):
    topic: Topic                # enum of the 11 topics
    confidence: float           # calibrated, 0..1
    model_name: Literal["logreg", "encoder", "llm"]
    model_version: str          # registry version or prompt version

class Classifier(Protocol):
    def predict(self, texts: Sequence[str]) -> list[Prediction]: ...
```

### 6.2 The three classifiers

| Name | Spec |
|---|---|
| `logreg` | `BAAI/bge-small-en-v1.5` embeddings via FastEmbed → scikit-learn `LogisticRegression` (class-weighted), `C` tuned on `bitext_val`. Serialised with skops or joblib plus a hash check |
| `encoder` | `distilbert-base-uncased` fine-tuned with HF Trainer on Kaggle GPU, early stopping on `bitext_val` macro F1, exported to ONNX and dynamically quantised to int8 |
| `llm` | Groq chat model with JSON-schema output `{topic, confidence}` (self-reported, 0–1), few-shot prompt in `prompts/classify_vN.md`. **Total deadline 3 s** per request, including one retry with backoff. On error or deadline it returns no prediction (R8.2 says what the endpoints do then) |

**Calibration (all three models):** fitted on `realworld_dev` + `oos_dev`, never on a test set. For `logreg` and `encoder`, choose between temperature scaling, sigmoid and isotonic by 5-fold cross-validated ECE within the dev set. For `llm`, map its self-reported confidence through isotonic regression fitted the same way. Calibration needs no extra LLM calls beyond scoring the dev set (about 500 rows; cached, R5.9).

- **R6.1** Every training run MUST log to MLflow (DagsHub): git SHA, DVC data hash, config, metrics on val and all three test sets, and artifacts.
- **R6.2** Models are registered as `support-router-<name>` and addressed by alias: `@challenger` after a passing eval, `@champion` after promotion. Serving resolves aliases at image build time.
- **R6.3** Every registered version MUST have a model card in `docs/model-cards/` (data, config, metrics vs champion and baseline, limits, intended use).

### 6.3 Out-of-scope behaviour
- **R6.4** No classifier is trained on out-of-scope data. Out-of-scope queries are expected to get low confidence and fall back.

### 6.4 Confidence threshold
- **R6.5** Each model has its own threshold `t` in `configs/thresholds.yaml`, chosen on `realworld_dev` + `oos_dev` (out-of-scope rows count as wrong when routed). `t` is the smallest value such that, for every `t' ≥ t` with at least 50 routed rows, precision of routed predictions is ≥ 0.97. If no `t` qualifies, `t = 1.0` (always fall back) and the model fails the routed-precision target. The threshold is then reported on the test sets, never re-tuned.
- **R6.6** `routed = confidence >= threshold`. If not routed, search runs unfiltered.

## 7. Retrieval

- **R7.1** Knowledge base: ~300 Markdown chunks in `kb/<TOPIC>/*.md` with front matter `id, topic, title, version`. Each chunk 80–250 words, one topic, about the fictional airline "Northwind Air". No real airline names.
- **R7.2** KB quality checks (automated, in CI): front matter valid, topic in taxonomy, length bounds, no duplicate IDs, a banned-names list. The LLM-judge review (one topic, no contradictions) runs in the KB pipeline and its report is committed.
- **R7.3** Index: Qdrant collection `kb`, 384-d cosine vectors from the same embedding model, payload `{topic, chunk_id, title}`, payload index on `topic`.
- **R7.4** Gold relevance: (a) *by construction*, an LLM writes 3–5 questions per chunk (`kb_questions` set); (b) for `realworld_test`, the LLM jury marks relevant chunks among the top 20 unfiltered results, keeping unanimous judgements only.
- **R7.5** The retrieval eval reports recall@5 and MRR@10 for: unfiltered; gold-topic filter (upper bound); each classifier with fallback; each classifier without fallback.

## 8. API contract (v1)

Base path `/v1`. JSON only. Auth: header `X-API-Key` on `/v1/*`; health and metrics endpoints are open. Errors use `application/problem+json` (RFC 9457).

| Method, path | Request | Response 200 |
|---|---|---|
| `POST /v1/classify` | `{"query": str (1–512 chars), "model": "logreg" \| "encoder" \| "llm" (optional, default from config)}` | `{"topic", "confidence", "routed": bool, "threshold", "model", "model_version", "request_id", "latency_ms"}` |
| `POST /v1/search` | `{"query", "model"?, "k": int 1–20 (default 5)}` | `{"classification": {...as above}, "filter_applied": bool, "results": [{"chunk_id", "topic", "title", "score", "text"}]}` |
| `GET /healthz` | — | `{"status": "ok"}` (process is up) |
| `GET /readyz` | — | 200 only when all configured models and the index are loaded; else 503 |
| `GET /metrics` | — | Prometheus text format |
| `GET /ui` | — | Static demo page (HTML + vanilla JS calling the API). No Gradio, which keeps it out of the 512 MB budget |

- **R8.1** Every response carries `X-Request-ID` (echoed if the client sent one) and the model version.
- **R8.2** Limits: 422 on invalid input; 401 without a valid key; 429 above the rate limit (default 30 requests/minute per key). If a classifier returns no prediction (`llm` deadline or error): `/v1/classify` returns 504; `/v1/search` still returns 200 with an unfiltered search and `classification: null`.
- **R8.3** The OpenAPI schema is snapshot-tested; any change to it fails CI unless the snapshot is updated in the same PR.
- **R8.4** Only the classification (`topic`, `confidence`, `model_version`) is cached in Redis, keyed by `(normalised query, model, model_version, thresholds_hash)`, with a 24 h TTL. `routed`, `request_id` and `latency_ms` are computed per request. A Redis outage MUST NOT fail requests.

## 9. Non-functional requirements

| ID | Requirement | Target | How it is measured |
|---|---|---|---|
| N1 | Benchmark p95 latency, server-side, 1 worker, cache off | `logreg` ≤ 30 ms, `encoder` ≤ 80 ms in PR CI; `llm` ≤ 1,500 ms in the nightly live job | Locust on `ubuntu-latest` |
| N2 | Resident memory after warm-up, all models loaded | ≤ 450 MB | CI container check (`image.yml`) |
| N3 | Image size | ≤ 400 MB compressed | CI (`image.yml`) |
| N4 | Monthly cost | $0; no service needing a card | `docs/costs.md`, reviewed each phase |
| N5 | Test coverage on `src/` | ≥ 85% lines | pytest-cov in CI |
| N6 | Types | mypy `--strict` clean on `src/` | CI |
| N7 | Security | No HIGH/CRITICAL in Trivy; no secrets (gitleaks); CodeQL clean; non-root container | CI |
| N8 | Reproducibility | Any registered model rebuildable from git SHA + data hash + config | `ml-auditor` check in P5 |
| N9 | Availability (demo) | Best effort; free tier sleeps. Cold start documented | — |
| N10 | Rollback | ≤ 5 minutes to previous image | Rehearsed in P8 |
| N11 | Privacy | Logged queries are PII-redacted (emails, phone numbers, booking refs) before storage | Unit tests on the redactor |

## 10. Evaluation and quality gates

### 10.1 Metric targets (initial; revisit after the P3 baseline via a SPEC PR)

| Metric | Target |
|---|---|
| Macro F1, `bitext_test` | `logreg` ≥ 0.95 |
| Macro F1, `realworld_test` | `logreg` ≥ 0.80; `encoder` ≥ `logreg` + 0.03 |
| ECE, `realworld_test`, after calibration | ≤ 0.05 |
| Routed precision at threshold, `realworld_test` + `oos_test` | ≥ 0.97 (fitted on dev, R6.5; reported on test) |
| Fallback rate, `realworld_test` | ≤ 20% |
| `oos_test` routed to fallback | ≥ 80% |
| Recall@5 gain vs unfiltered, `realworld_test` | ≥ +5 pts (hypothesis; report whatever is measured) |
| int8 vs fp32 encoder macro F1 drop | < 1 pt |

All metrics on `realworld_test` are reported with 95% bootstrap confidence intervals (1,000 resamples).

### 10.2 Gates
- **E1. CI gate (every PR):** lint, types, tests, coverage, security scans, OpenAPI snapshot, taxonomy and KB checks, no data files in git. PR CI never calls a live LLM API: LLM calls are replayed from recorded responses committed under `tests/cassettes/` (no secrets in them). Live LLM checks run nightly and on push to `main`.
- **E2. Eval gate (any PR that changes a model, prompt, threshold or data):** the candidate is blocked if (a) macro F1 on `realworld_test` is below champion − 0.01, or (b) for any topic with **≥ 50** test rows, its F1 drops by more than 0.05, or (c) ECE rises above 0.05. Topics with fewer rows are reported but do not block.
- **E3. Prompt regression:** a golden set of 50 queries runs on every change under `prompts/`. They are drawn from `bitext_val` and `realworld_dev` rows with `label_source = dataset_map` (no hand labels, no test rows). In PR CI it replays recorded responses for unchanged prompts; a changed prompt is run live by the nightly job before merge. Any regression blocks the merge.
- **E4. Deploy gate:** staging smoke tests and an eval subset pass, then the owner approves the `production` environment.

## 11. Deployment and operations

- **R11.1** Images: built once per merge, pushed to GHCR, tagged with the git SHA, and promoted unchanged from staging to prod.
- **R11.2** Hosting: Render free web services `support-query-router-staging` and `support-query-router-prod`, defined in Terraform; Terraform state in Terraform Cloud free.
- **R11.3** Secrets live only in GitHub secrets, Render env vars and the local `.env`. `.env.example` lists every variable with a placeholder.
- **R11.4** Rollback is a `workflow_dispatch` workflow that redeploys a given previous SHA.
- **R11.5** Runbooks in `docs/runbooks/` for every alert and for rollback.

## 12. Monitoring

- **R12.1** OpenTelemetry traces, metrics and logs to Grafana Cloud free.
- **R12.2** Metrics: request count, error count, latency histogram per model, confidence histogram per model, fallback rate, cache hit rate, LLM tokens and estimated cost.
- **R12.3** SLOs (prod, 7-day window): error rate < 1%; p95 latency within N1 × 3 (free-tier CPU allowance).
- **R12.4** Alerts: error rate, p95, fallback rate > 2× its 7-day baseline. Each alert links its runbook.
- **R12.5** Weekly drift job (GitHub Actions + Evidently) on logged queries vs the training reference: query length, embedding distribution, predicted-topic mix. Report published to GitHub Pages.
- **R12.6** Retraining loop: low-confidence queries → jury consensus labels → `ml-auditor` sample check → appended as a new data version → retrain → E2 → `@challenger` → promotion through E4.

## 13. Delivery process

Built by Claude Code agents following [CLAUDE.md](CLAUDE.md) and the playbook, with five owner gates:

1. Approve this SPEC and each phase's ticket list.
2. Create accounts and add keys (agents never handle credentials).
3. Merge PRs (agents never merge).
4. Approve production deploys.
5. Read each phase's learning note in `docs/learning/`.

Phases P0–P10 (P11 optional) and their "done when" checks are defined in [PLAN.md §5](PLAN.md). Tickets live in `tickets/`.

## 14. Open decisions

| # | Question | Default until decided |
|---|---|---|
| D1 | GitHub username / org for the repo and GHCR image name | `<github-user>` placeholder; set in T-002 |
| D2 | Which Groq and Gemini model IDs form the jury | Chosen in T-203 from the providers' current free model lists; recorded in an ADR |
| D3 | Mapping of ambiguous tweet reasons ("Late Flight", "Customer Service Issue", "longlines") | Sent to the jury; decided by data in P2 |
| D4 | How a changed prompt gets a live E3 run before merge (a manual `workflow_dispatch` on the PR branch vs waiting for nightly) | `workflow_dispatch` on the PR branch, run by the owner |
