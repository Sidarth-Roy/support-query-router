# Model card: logreg

`support-router-logreg` version 1, alias `@candidate`. Logistic regression on sentence embeddings; the baseline of the three classifiers (SPEC 6.2). Every number below is from [reports/eval/logreg-v3.md](../../reports/eval/logreg-v3.md) (MLflow eval run `b8717f4d0117470fa72f19455a5bd0d3`, training run `f3d7e1f186f441a98b53c6c770114edc`) unless another file is named. There is no champion yet; v2 is the comparison point.

## Intended use

Pick one of 11 bank-support topics, or `OUT_OF_SCOPE`, for an English customer question before knowledge-base search. The search is filtered to the topic only when the query is routed (label is a topic and calibrated confidence >= threshold); otherwise it searches everything (SPEC R6.6). A wrong route costs recall, so the model is tuned for precision on routed queries, not for full coverage. Not for decisions about a customer, and not for other banks' products without re-evaluation.

## Data

Splits and row counts: [reports/data/eval_sets_report.md](../../reports/data/eval_sets_report.md). Trained on `b77_train` + `oos_train` (Banking77 and CLINC150). `C` chosen on `b77_val`. Calibration and threshold fitted on `realworld_dev` + `oos_dev` only (ADR 0012). Reported on the frozen `realworld_test` (3076 rows) and `oos_test` (998 rows); no test row was used for any choice.

## Config

`configs/train_logreg.yaml`: embeddings `BAAI/bge-small-en-v1.5` (FastEmbed, ADR 0005), `class_weight: balanced`, `C` grid 0.1 / 1 / 10 / 100 by macro F1 on `b77_val` (chose 100), seed 42. 12 classes: 11 topics plus `OUT_OF_SCOPE` (ADR 0015).

## Metrics (95% bootstrap CI, 1000 resamples)

| SPEC 10.1 target | v2 | v3 (this version) | result |
|---|---|---|---|
| Macro F1, `realworld_test` >= 0.80 | 0.947 [0.938, 0.955] | 0.948 [0.940, 0.956] | met |
| ECE after calibration <= 0.05 | 0.012 [0.008, 0.019] | 0.008 [0.006, 0.017] | met |
| Routed precision, `realworld_test` + `oos_test` >= 0.97 | 0.967 [0.960, 0.973] | 0.967 [0.960, 0.974] | **not met** |
| Fallback rate, `realworld_test` <= 20% | 0.085 [0.075, 0.094] | 0.082 [0.072, 0.091] | met |
| `oos_test` sent to fallback >= 80% | 0.971 [0.958, 0.980] | 0.969 [0.957, 0.979] | met |

v2 numbers: [reports/eval/logreg-v2.md](../../reports/eval/logreg-v2.md) (eval run `02974d30b6ac4acb9b6a9896d0f3c10e`), as copied into the v3 comparison table. Per-topic F1 on `realworld_test` ranges from 0.907 (CARD_PROBLEMS) to 0.988 (IDENTITY, REFUNDS). Latency: 30.3 ms p95 for a single query on a CPU-only laptop, in process; SPEC N1 is measured in CI later.

## Threshold and calibration

- Calibration: isotonic, chosen by 5-fold cross-validated ECE on dev (none 0.009, temperature 0.010, sigmoid 0.012, isotonic 0.008).
- Threshold `t = 0.7547` (`configs/thresholds.yaml`), the smallest `t` where every `t' >= t` routing at least 50 dev rows has precision >= 0.97 (SPEC R6.5). On dev it routes 1381 of 1975 rows at precision 0.979.
- On test it routes 2854 of 4074 rows at 0.967; `realworld_test` alone is 0.978 at 8.2% fallback.

## Limits

- **Routed-precision miss.** In-scope routed precision is 0.978, so the miss comes from out-of-scope rows: 31 of 998 `oos_test` rows (3.1%) are routed, against 1.0% of `oos_dev` rows. `oos_dev` is mostly in-domain CLINC intents (calendar, time, ...), which are easy to reject; `oos_test` is CLINC's `oos` rows, which are more varied and likely closer to banking at times. The CI [0.960, 0.974] includes 0.97, so the gap is within noise, but the target is judged on the point estimate. The dev set was already changed once after a test result (ADR 0017, disclosed in the report); it is not changed again. The encoder or the LLM must close the gap.
- **Same distribution.** Train and test are both Banking77, so these scores are optimistic for real traffic (ADR 0014). Out-of-scope examples are all CLINC150 (ADR 0015).
- **Label noise** in Banking77 is not yet audited (issue #14).
- **Not promoted.** Not every measurable target was met, so `@challenger` stays unset (SPEC R6.2).

## Runs

| what | ID |
|---|---|
| training run (v3) | `f3d7e1f186f441a98b53c6c770114edc` |
| eval run (v3) | `b8717f4d0117470fa72f19455a5bd0d3` |
| training run (v2) | `cc4f4ac7bb2b421c8f82699f4ee0b709` |
| eval run (v2) | `02974d30b6ac4acb9b6a9896d0f3c10e` |

Local MLflow (SQLite, ADR 0018). Reproduce: `task repro && task train && task eval MODEL=models:/support-router-logreg@candidate`.
