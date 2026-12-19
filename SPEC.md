# SPEC: support-query-router

| | |
|---|---|
| Version | 1.3 |
| Date | 2026-12-13 |
| Owner | Sidarth Roy |
| Status | Approved (gate 1, 2026-12-13); v1.1 domain switch approved by owner 2026-12-13 (ADR 0014); v1.2 held-out out-of-scope dev intents (ADR 0017); v1.3 slim-down (ADR 0018); all approved by owner 2026-12-13 |
| Rationale | [docs/decisions.md](docs/decisions.md) |

This file is the **source of truth** for requirements. If a ticket or an ADR disagrees with it, this file wins until it is changed in a reviewed PR. Words in **MUST / SHOULD / MAY** follow RFC 2119.

---

## 1. Purpose

Customer-support questions to a retail bank are routed to the right help documents before retrieval. A classifier assigns each query one of 11 topics, or `OUT_OF_SCOPE`. Vector search is filtered to that topic only when the classifier is confident; otherwise it searches everything. The project shows the ML lifecycle on free infrastructure, kept to the bare minimum.

## 2. Scope

### Goals
- **G1.** Three interchangeable classifiers behind one API: logistic regression on embeddings (`logreg`), int8 ONNX DistilBERT (`encoder`) and a Groq LLM (`llm`).
- **G2.** A measured comparison of the three on accuracy, macro F1, calibration, latency and cost, on three test sets (section 5.3).
- **G3.** A measured retrieval benefit: recall@5 and MRR with and without topic filtering (section 7).
- **G4.** An MLOps lifecycle: versioned data (DVC), tracked experiments and registry (local MLflow), eval-gated CI, deploy, basic monitoring, drift check and a retraining loop.
- **G5.** A public repo that runs from a fresh clone with documented commands, plus a live demo.

### Non-goals
- Private or company data. Hand labelling by the owner.
- GPU serving, Kubernetes, Triton, TorchServe.
- User accounts or multi-tenant auth.
- Optimising the answer quality of the generation step.
- Any paid service or any service that needs a credit card.

## 3. Users and use cases

| Actor | Use case |
|---|---|
| Bank customer (via a RAG app) | Asks a question; gets an answer grounded in the right help-centre chunks |
| RAG service | Calls `/v1/search` (or `/v1/classify` then its own search) |
| Reviewer / interviewer | Opens the demo UI, reads the README results, clones and runs it |
| Owner | Approves gates; promotes models; reads learning notes |

## 4. Topic taxonomy

The routing label is one of 11 topics grouping the 77 Banking77 intents. Topics are assigned **per intent** in `configs/taxonomy.yaml`, so every intent has exactly one topic (ADR 0011, ADR 0014). Intent names are written exactly as in the dataset (including `Refund_not_showing_up` and `reverted_card_payment?`).

| Topic | Banking77 intents |
|---|---|
| ACCOUNT | balance_not_updated_after_cheque_or_cash_deposit, country_support, edit_personal_details, terminate_account |
| CARD_ORDER | activate_my_card, card_about_to_expire, card_arrival, card_delivery_estimate, card_linking, disposable_card_limits, get_disposable_virtual_card, get_physical_card, getting_spare_card, getting_virtual_card, order_physical_card, visa_or_mastercard |
| CARD_PAYMENTS | apple_pay_or_google_pay, card_payment_not_recognised, declined_card_payment, direct_debit_payment_not_recognised, pending_card_payment, reverted_card_payment?, transaction_charged_twice |
| CARD_PROBLEMS | card_acceptance, card_not_working, card_swallowed, contactless_not_working, virtual_card_not_working |
| CASH_ATM | atm_support, cash_withdrawal_charge, cash_withdrawal_not_recognised, declined_cash_withdrawal, pending_cash_withdrawal, wrong_amount_of_cash_received, wrong_exchange_rate_for_cash_withdrawal |
| FEES_EXCHANGE | card_payment_fee_charged, card_payment_wrong_exchange_rate, exchange_charge, exchange_rate, exchange_via_app, extra_charge_on_statement, fiat_currency_support, supported_cards_and_currencies |
| IDENTITY | age_limit, unable_to_verify_identity, verify_my_identity, verify_source_of_funds, why_verify_identity |
| REFUNDS | Refund_not_showing_up, request_refund |
| SECURITY | change_pin, compromised_card, lost_or_stolen_card, lost_or_stolen_phone, passcode_forgotten, pin_blocked |
| TOP_UP | automatic_top_up, pending_top_up, top_up_by_bank_transfer_charge, top_up_by_card_charge, top_up_by_cash_or_cheque, top_up_failed, top_up_limits, top_up_reverted, topping_up_by_card, verify_top_up |
| TRANSFERS | balance_not_updated_after_bank_transfer, beneficiary_not_allowed, cancel_transfer, declined_transfer, failed_transfer, pending_transfer, receiving_money, transfer_fee_charged, transfer_into_account, transfer_not_received_by_recipient, transfer_timing |

- **R4.1** The taxonomy file MUST be validated in CI: 77 intents, 11 topics, every intent mapped exactly once, plus the reserved label `OUT_OF_SCOPE`.
- **R4.2** Classifiers MAY have an explicit `OUT_OF_SCOPE` class trained on out-of-scope examples (R6.4). A prediction of `OUT_OF_SCOPE` always falls back, whatever its confidence. The confidence threshold (section 6.4) still applies to the 11 topics.
- **R4.3** The intent lists above MUST be checked against the downloaded dataset in the data ticket. If they differ, the dataset wins and this table is updated in the same PR.

## 5. Data

### 5.1 Sources

| Source | Use | Licence | In git? |
|---|---|---|---|
| [Banking77](https://huggingface.co/datasets/PolyAI/banking77) (13,083 real customer queries, 77 intents) | Train / val / dev from its train split; `realworld_test` = its test split | CC BY 4.0 | No, pulled by DVC |
| [CLINC150](https://huggingface.co/datasets/clinc/clinc_oos) `plus` | `oos` rows: out-of-scope dev/test sets and `OUT_OF_SCOPE` training examples; in-domain intents from non-banking domains: extra `OUT_OF_SCOPE` training examples | CC BY 3.0 | No |
| Northwind Bank knowledge base (LLM-drafted, fictional bank) | Retrieval corpus | MIT (ours) | Yes, `kb/` |

- **R5.1** No raw or processed dataset file MAY be committed to git. CI MUST fail if a file under `data/` is tracked by git.
- **R5.2** Every source MUST be pinned to an exact revision (Hugging Face commit hash or file checksum) in `params.yaml`.
- **R5.3** The dataset card MUST give the licence and attribution for each source.

### 5.2 Pipeline (DVC)
`ingest → map_taxonomy → dedupe → validate → split → build_eval_sets`

- **R5.4** `dvc repro` on a fresh clone MUST reproduce identical output hashes. Fixed seed: `42`.
- **R5.5** Banking77's train split is split 70 / 15 / 15 into `b77_train` / `b77_val` / `realworld_dev`, stratified by intent and **grouped** by near-duplicate cluster (R5.6). Banking77's own test split is `realworld_test`. Rows of the train split that are near-duplicates of any test row are dropped, so no cluster spans train and test. All `*_test` sets are **frozen**: they MUST NOT be used for training, tuning, calibration, threshold selection or model selection.
- **R5.6** Dedupe exact duplicates on normalised text (lowercase, collapse whitespace, strip punctuation). Then cluster near-duplicates with MinHash LSH (Jaccard ≥ 0.9 on word 3-shingles) and use the cluster ID as the split group. Done when no near-duplicate pair spans two splits (checked by the same LSH index).
- **R5.7** Pandera schemas at every stage boundary: non-empty text ≤ 512 characters, label in taxonomy, unique IDs. A violation MUST fail the stage with a message naming the rule and the offending row IDs.

### 5.3 Evaluation sets (no hand labelling)

| Set | Content | Label source |
|---|---|---|
| `b77_val` | Banking77 train split, 15% (R5.5) | Dataset labels → taxonomy |
| `realworld_dev` | Banking77 train split, 15% (R5.5) | Dataset labels → taxonomy |
| `realworld_test` | Banking77 test split (3,080 source rows, 3,076 after exact-duplicate removal; all 77 intents) | Dataset labels → taxonomy |
| `oos_dev` | CLINC150 `oos` rows from CLINC's val split + rows of the held-out non-banking intents (R5.13) | By construction: expected outcome is fallback |
| `oos_test` | CLINC150 `oos` rows from CLINC's test split | By construction: expected outcome is fallback |
| `oos_train` | CLINC150 `oos` train rows + in-domain train rows of non-banking CLINC domains (a fixed list in `configs/label_maps/clinc_oos.yaml`), minus the held-out intents (R5.13) | By construction: `OUT_OF_SCOPE` |

`b77_val` is for model selection (e.g. `C`, early stopping); `realworld_dev` + `oos_dev` are for calibration and threshold selection (R6.5, ADR 0012). CLINC150 intents from the banking and credit-card domains are never used as out-of-scope examples, because they overlap the topics.

- **R5.8** The LLM jury uses two models from different families (Groq `openai/gpt-oss-120b` and Google `gemini-3.5-flash-lite`), temperature 0, a fixed versioned prompt and a JSON schema; a judgement counts only if both models agree. In v1.1 the jury is used for (a) a label-noise audit of a sample of Banking77 rows, reported in the dataset card, and (b) labelling low-confidence production queries in the retraining loop (R12.6). Every row stores `label_source ∈ {dataset_map, jury_consensus}`.
- **R5.9** Jury responses MUST be cached on disk keyed by (model, prompt version, text hash), so reruns make no API calls.
- **R5.10** The dataset card MUST report rows per split and per topic, the jury audit result, and an `ml-auditor` audit of 200 randomly sampled `realworld_test` rows. Target: fewer than 5% judged wrong.
- **R5.11** `realworld_test` MUST contain at least 300 rows and `realworld_dev` at least 200, and every topic MUST have at least 50 `realworld_test` rows. Per-topic counts are reported in the dataset card.
- **R5.12** Fair comparison: the primary comparison table (G2) uses only `label_source = dataset_map` rows, so all three classifiers, including `llm`, are scored on identical rows that no juror labelled. Any jury-labelled rows are reported in a second table for `logreg` and `encoder` only.
- **R5.13** (v1.2, ADR 0017) `oos_dev` MUST reflect the out-of-scope share of the test mixture. A seeded draw (`params.yaml` `oos.dev_heldout`) picks whole intents from the `included` CLINC list, at least one per domain; none of their rows go to `oos_train`. Rows are added to `oos_dev` (CLINC val rows first, then a seeded sample of train rows) until `oos_dev / (realworld_dev + oos_dev)` is within ±1 point of `oos_test / (realworld_test + oos_test)`. Only row counts of the test sets are read, never their text, labels or predictions. A held-out intent never appears in `oos_train`, and the leakage check covers it.

## 6. Models

### 6.1 Common interface
```python
class Prediction(BaseModel):
    topic: Label                # one of the 11 topics, or OUT_OF_SCOPE (R4.2)
    confidence: float           # calibrated, 0..1
    model_name: Literal["logreg", "encoder", "llm"]
    model_version: str          # registry version or prompt version

class Classifier(Protocol):
    def predict(self, texts: Sequence[str]) -> list[Prediction]: ...
```

### 6.2 The three classifiers

| Name | Spec |
|---|---|
| `logreg` | `BAAI/bge-small-en-v1.5` embeddings via FastEmbed → scikit-learn `LogisticRegression` (class-weighted), `C` tuned on `b77_val`; trained on `b77_train` + `oos_train` with an `OUT_OF_SCOPE` class. Serialised with skops or joblib plus a hash check |
| `encoder` | `distilbert-base-uncased` fine-tuned with HF Trainer on Kaggle GPU, early stopping on `b77_val` macro F1, same training data and `OUT_OF_SCOPE` class as `logreg`, exported to ONNX and dynamically quantised to int8 |
| `llm` | Groq chat model with JSON-schema output `{topic, confidence}` (self-reported, 0–1), few-shot prompt in `prompts/classify_vN.md`. **Total deadline 3 s** per request, including one retry with backoff. On error or deadline it returns no prediction (R8.2 says what the endpoints do then) |

**Calibration (all three models):** fitted on `realworld_dev` + `oos_dev`, never on a test set. For `logreg` and `encoder`, choose between temperature scaling, sigmoid and isotonic by 5-fold cross-validated ECE within the dev set. For `llm`, map its self-reported confidence through isotonic regression fitted the same way. Calibration needs no extra LLM calls beyond scoring the dev set (about 500 rows; cached, R5.9).

- **R6.1** Every training run MUST log to MLflow (local SQLite store, ADR 0018): git SHA, DVC data hash, config, metrics on val and all three test sets, and artifacts.
- **R6.2** Models are registered as `support-router-<name>` and addressed by alias: `@challenger` after a passing eval, `@champion` after promotion. The served model files are exported from the registry and baked into the image; runtime downloads nothing.
- **R6.3** Every registered version MUST have a model card in `docs/model-cards/` (data, config, metrics vs champion and baseline, limits, intended use).

### 6.3 Out-of-scope behaviour
- **R6.4** `logreg` and `encoder` are trained with an explicit `OUT_OF_SCOPE` class on `oos_train` (ADR 0015). The `llm` prompt lists `OUT_OF_SCOPE` as an allowed answer. A query is routed only if the predicted label is a topic and its confidence meets the threshold; `oos_dev` / `oos_test` rows are never used for training.

### 6.4 Confidence threshold
- **R6.5** Each model has its own threshold `t` in `configs/thresholds.yaml`, chosen on `realworld_dev` + `oos_dev` (out-of-scope rows count as wrong when routed; rows predicted `OUT_OF_SCOPE` are never routed). The chosen `t` itself MUST route at least 50 dev rows. `t` is the smallest value such that, for every `t' ≥ t` with at least 50 routed rows, precision of routed predictions is ≥ 0.97. If no `t` qualifies, `t = 1.0` (always fall back) and the model fails the routed-precision target. The threshold is then reported on the test sets, never re-tuned.
- **R6.6** `routed = (label != OUT_OF_SCOPE) and (confidence >= threshold)`. If not routed, search runs unfiltered.

## 7. Retrieval

- **R7.1** Knowledge base: ~300 Markdown chunks in `kb/<TOPIC>/*.md` with front matter `id, topic, title, version`. Each chunk 80–250 words, one topic, about the fictional bank "Northwind Bank". No real bank names.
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
- **R8.4** Only the classification (`topic`, `confidence`, `model_version`) is cached, in a small in-process LRU cache (default 1,000 entries, 24 h TTL) keyed by `(normalised query, model, model_version, thresholds_hash)`. `routed`, `request_id` and `latency_ms` are computed per request. The cache is per process and empty after a restart.

## 9. Non-functional requirements

| ID | Requirement | Target | How it is measured |
|---|---|---|---|
| N1 | Benchmark p95 latency, server-side, 1 worker, cache off | `logreg` ≤ 30 ms, `encoder` ≤ 80 ms in PR CI; `llm` ≤ 1,500 ms in a manual live run | Locust on `ubuntu-latest` |
| N2 | Resident memory after warm-up, all models loaded | ≤ 450 MB | CI container check (`image.yml`) |
| N3 | Image size | ≤ 400 MB compressed | CI (`image.yml`) |
| N4 | Monthly cost | $0; no service needing a card | `docs/setup.md`, reviewed each phase |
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
| Macro F1, `realworld_test` | `logreg` ≥ 0.80; `encoder` ≥ `logreg` + 0.03 |
| ECE, `realworld_test`, after calibration | ≤ 0.05 |
| Routed precision at threshold, `realworld_test` + `oos_test` | ≥ 0.97 (fitted on dev, R6.5; reported on test) |
| Fallback rate, `realworld_test` | ≤ 20% |
| `oos_test` routed to fallback | ≥ 80% |
| Recall@5 gain vs unfiltered, `realworld_test` | ≥ +5 pts (hypothesis; report whatever is measured) |
| int8 vs fp32 encoder macro F1 drop | < 1 pt |

All metrics on `realworld_test` are reported with 95% bootstrap confidence intervals (1,000 resamples).

### 10.2 Gates
- **E1. CI gate (every PR):** lint, types, tests, coverage, security scans, OpenAPI snapshot, taxonomy and KB checks, no data files in git. PR CI never calls a live LLM API: LLM calls are replayed from recorded responses committed under `tests/cassettes/` (no secrets in them). Live LLM checks run manually (`workflow_dispatch`) when a prompt or LLM model changes.
- **E2. Eval gate (any PR that changes a model, prompt, threshold or data):** the candidate is blocked if (a) macro F1 on `realworld_test` is below champion − 0.01, or (b) for any topic with **≥ 50** test rows, its F1 drops by more than 0.05, or (c) ECE rises above 0.05. Topics with fewer rows are reported but do not block.
- **E3. Prompt regression:** a golden set of short written queries (`tests/cassettes/classify_v1.json`, every topic plus out-of-scope) runs on every change under `prompts/`. They are written for the test, not copied from dataset rows, because dataset rows are never committed. In PR CI it replays recorded responses for unchanged prompts; a changed prompt is run live (`workflow_dispatch` on the PR branch, started by the owner) before merge. Any regression blocks the merge.
- **E4. Deploy gate:** staging smoke tests and an eval subset pass, then the owner approves the `production` environment.

## 11. Deployment and operations

- **R11.1** Images: built once per merge, pushed to GHCR, tagged with the git SHA, and promoted unchanged from staging to prod.
- **R11.2** Hosting: Render free web services `support-query-router-staging` and `support-query-router-prod`, defined in one `render.yaml` Blueprint. The deployed API runs Qdrant in local (in-process) mode on vectors built into the image, so no Qdrant account is needed (decision 0023; Qdrant Cloud asks for a card).
- **R11.3** Secrets live only in GitHub secrets, Render env vars and the local `.env`. `.env.example` lists every variable with a placeholder.
- **R11.4** Rollback is a `workflow_dispatch` workflow that redeploys a given previous SHA.
- **R11.5** Runbooks in `docs/runbooks/` for every alert and for rollback.

## 12. Monitoring

- **R12.1** The API exposes Prometheus metrics at `/metrics`; an optional local Prometheus + Grafana Compose profile (off by default) shows them.
- **R12.2** Metrics: request count, error count, latency histogram per model, confidence histogram per model, fallback rate, cache hit rate, LLM tokens and estimated cost.
- **R12.3** SLOs (prod, 7-day window): error rate < 1%; p95 latency within N1 × 3 (free-tier CPU allowance).
- **R12.4** No hosted alerting (ADR 0018). The weekly job (R12.5) fails, linking the runbook, when an SLO is missed or the fallback rate exceeds 2× its 7-day baseline.
- **R12.5** Weekly drift job (GitHub Actions + a population stability index (PSI) computed with numpy) on logged queries vs the training reference: query length, embedding distribution, predicted-topic mix. Report committed under `reports/drift/`.
- **R12.6** Retraining loop: low-confidence queries → jury consensus labels → manual sample audit → appended as a new data version → retrain → E2 → `@challenger` → promotion through E4.

## 13. Delivery process

Built in small GitHub Issues and PRs following [CONTRIBUTING.md](CONTRIBUTING.md), with five owner gates:

1. Approve this SPEC and each phase's ticket list.
2. Create accounts and add keys.
3. Merge PRs.
4. Approve production deploys.
5. Read each phase's learning note in `docs/learning/`.

Phases (each GitHub Issue lists its own "done when" checks):

| Phase | What | Done when |
|---|---|---|
| P0–P1 | Spec, ADRs, skeleton, CI, local Compose | Fresh clone passes `task install && task all`; `task up` serves `/healthz` |
| P2 | Data pipeline, eval sets, knowledge base | `dvc repro` reproduces identical hashes; dataset card exists |
| P3 | logreg baseline, eval harness, calibration, threshold | One command writes the eval report; model card exists |
| P4 | LLM classifier and jury | Comparison table has an LLM column; prompt regression runs |
| P5 | DistilBERT on Kaggle, ONNX int8 | All three models compared on all test sets |
| P6 | Serving API and image | N1–N3 met; OpenAPI snapshot test |
| P7 | RAG routing eval (headline result) | README results table cites run IDs |
| P8 | Render deploy (`render.yaml`), Qdrant local mode, rollback | Staging and prod live; rollback rehearsed |
| P9 | Monitoring, drift, retraining loop | Drift report and one retrain cycle committed |
| P10 | README, demo, polish | Fresh-clone check passes |

## 14. Open decisions

| # | Question | Default until decided |
|---|---|---|
| D1 | GitHub username / org for the repo and GHCR image name | Resolved: `Sidarth-Roy` (repo `support-query-router`) |
| D2 | Which Groq and Gemini model IDs form the jury | Chosen in T-203 from the providers' current free model lists; recorded in an ADR |
| D4 | How a changed prompt gets a live E3 run before merge | Resolved: `workflow_dispatch` on the PR branch, run by the owner |
