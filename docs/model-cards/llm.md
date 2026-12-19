# Model card: llm

Groq `openai/gpt-oss-20b` as a zero-training classifier, prompt `classify_v1` (SPEC 6.2). Every number below is from [reports/eval/llm-v1.md](../../reports/eval/llm-v1.md) and [reports/eval/llm-v1.json](../../reports/eval/llm-v1.json) (MLflow eval run `9ad9ee3787ff44c1acf0fdcb083a004d`).

## Intended use

Same job as [logreg](logreg.md): pick one of 11 bank-support topics, or `OUT_OF_SCOPE`, for an English customer question before knowledge-base search, and route only when calibrated confidence >= threshold (SPEC R6.6). With the current threshold it never routes (see Limits), so in the API it only ever sends queries to unfiltered search. Not for decisions about a customer.

## Config

- Model `openai/gpt-oss-20b` on Groq (ADR 0007), temperature 0, reasoning effort low, strict JSON schema `{topic, confidence}`.
- Prompt version `classify_v1-9cdecc74c560`: `prompts/classify_v1.md` filled with the taxonomy and 33 seeded `b77_train` examples. The filled prompt holds dataset rows, so it is logged to MLflow, not committed.
- Offline scoring sends 50 queries per request; the API sends one query with a 3 s deadline. Answers are cached under `data/cache/llm`.
- Calibration: isotonic on the self-reported confidence. Threshold rule as for logreg (SPEC R6.5), stored in `configs/thresholds.yaml`.

## Data and sampling

The free tier cannot score every row, so each split is a seeded (42), topic-stratified **25% sample**: `realworld_dev` 371, `oos_dev` 121, `realworld_test` 769, `oos_test` 250 rows. Calibration and threshold were fitted on the dev samples only; no test row was used for prompt design, calibration or threshold selection. CIs are wider than for a full-set run.

## Metrics (sampled test rows, 95% bootstrap CI, 1000 resamples)

| SPEC 10.1 target | llm | logreg-v3, same rows | result (llm) |
|---|---|---|---|
| Macro F1, `realworld_test` >= 0.80 | 0.940 [0.923, 0.954] | 0.960 [0.945, 0.972] | met |
| ECE after calibration <= 0.05 | 0.032 [0.016, 0.053] | 0.009 [0.007, 0.025] | met (CI crosses 0.05) |
| Routed precision, `realworld_test` + `oos_test` >= 0.97 | - (nothing routed) | 0.967 [0.954, 0.979] | **not met** |
| Fallback rate, `realworld_test` <= 20% | 1.000 [1.000, 1.000] | 0.068 [0.049, 0.087] | **not met** |
| `oos_test` sent to fallback >= 80% | 1.000 [1.000, 1.000] | 0.968 [0.944, 0.988] | met (only because all rows fall back) |

Accuracy on `realworld_test` is 0.909 [0.889, 0.928]. Per-topic F1 ranges from 0.880 (TOP_UP) to 0.987 (ACCOUNT). 4.4% of in-scope rows are answered `OUT_OF_SCOPE`.

## Why it always falls back

The threshold is `t = 1.0000`, marked not qualified: no threshold routes at least 50 dev rows at precision >= 0.97 (SPEC R6.5). Two causes:

- On a 25% dev sample, 50 routed rows is like asking for 200 on the full dev set.
- The model reports only 7 distinct confidence values on dev, so there are few cut points to choose from.

So the result is partly the sample size and coarse confidences, not only accuracy. The API never routes on an unqualified threshold, even at confidence 1.0.

## Limits

- **No routing.** Today it is a comparison point, not a router.
- **Batch vs single.** Calibration was fitted on 50-query batch answers; served answers are single-query and may be calibrated differently.
- **Sampled.** All numbers are on 25% samples; read the CIs, not the point estimates.
- **Same distribution.** Few-shot examples and test rows are both Banking77, so scores are optimistic for real traffic.
- **External service.** Depends on Groq's free tier: rate limits, latency and the hosted model can change.

## Licence notes

Few-shot examples and evaluation rows come from Banking77 (CC BY 4.0) and CLINC150 (CC BY 3.0); see the [dataset card](../dataset-card.md). The filled prompt is not committed because it contains those rows. Use of the model is subject to Groq's terms.

## Runs

| what | ID |
|---|---|
| eval run (llm-v1) | `9ad9ee3787ff44c1acf0fdcb083a004d` |
| logreg-v3 eval run (full test comparison) | `b8717f4d0117470fa72f19455a5bd0d3` |

Reproduce: `uv run --group pipeline python -m support_query_router.evaluation.llm_eval --logreg-model-dir models/logreg-v3` (reads the cache; new calls need `GROQ_API_KEY`).
