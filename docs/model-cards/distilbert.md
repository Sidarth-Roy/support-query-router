# Model card: distilbert

`distilbert-v1`, the `encoder` classifier: DistilBERT fine-tuned on Kaggle and run as int8 ONNX (SPEC 6.2, ADR 0009). Every number below is from [reports/eval/distilbert-v1.md](../../reports/eval/distilbert-v1.md) and [reports/eval/distilbert-v1.json](../../reports/eval/distilbert-v1.json) (MLflow eval run `8f0aef451d314b27a7a1032b2beae3b8`) unless another source is named. Not in the MLflow registry (trained on Kaggle) and **not served** (see Serving).

## Intended use

Same job as [logreg](logreg.md): pick one of 11 bank-support topics, or `OUT_OF_SCOPE`, for an English customer question before knowledge-base search, and route only when calibrated confidence >= threshold (SPEC R6.6). Not for decisions about a customer, and not for other banks' products without re-evaluation.

## Data

Trained on `b77_train` + `oos_train` (9291 rows, 2330 `OUT_OF_SCOPE`), early stopping on `b77_val` macro F1 (4 epochs run). Calibration and threshold fitted on `realworld_dev` + `oos_dev` only (ADR 0012). Reported on the frozen `realworld_test` (3076 rows) and `oos_test` (998 rows); no test row was used for any choice.

## Config

- Base `distilbert/distilbert-base-uncased` at revision `12040accade4e8a0f71eabdb258fecc2e7e948be`, seed 42, Tesla T4 on Kaggle. Training settings are in `models/distilbert/manifest.json`, written by `notebooks/distilbert_kaggle.py`.
- Exported to ONNX and dynamically quantised to int8. The int8 model loses 0.003 macro F1 on `b77_val` against fp32 (target < 0.01, met).
- **One query at a time.** Dynamic int8 quantises activations per batch, padding included, so a few predictions change with batch size (6 of 1492 `b77_val` rows, PR #70). The eval scores one query at a time, as serving would.
- Calibration: isotonic, chosen by 5-fold CV ECE on dev. Threshold `t = 0.7143`, qualified under SPEC R6.5, stored in `configs/thresholds.yaml`.

## Metrics (95% bootstrap CI, 1000 resamples)

| SPEC 10.1 target | distilbert-v1 | logreg-v3 (baseline) | result (distilbert) |
|---|---|---|---|
| Macro F1, `realworld_test` >= 0.80 | 0.939 [0.930, 0.947] | 0.948 [0.940, 0.956] | met |
| ECE after calibration <= 0.05 | 0.007 [0.006, 0.017] | 0.008 [0.006, 0.017] | met |
| Routed precision, `realworld_test` + `oos_test` >= 0.97 | 0.975 [0.970, 0.981] | 0.967 [0.960, 0.974] | met |
| Fallback rate, `realworld_test` <= 20% | 0.089 [0.080, 0.099] | 0.082 [0.072, 0.091] | met |
| `oos_test` sent to fallback >= 80% | 0.995 [0.990, 0.999] | 0.969 [0.957, 0.979] | met |
| Encoder macro F1 >= logreg + 0.03 | -0.010 | - | **not met** |

logreg-v3 numbers are copied from [reports/eval/logreg-v3.json](../../reports/eval/logreg-v3.json) (eval run `b8717f4d0117470fa72f19455a5bd0d3`). There is no champion yet. The two macro F1 CIs overlap, so the encoder is not clearly worse, but it is not 0.03 better.

Per-topic F1 on `realworld_test` ranges from 0.889 (CARD_PROBLEMS) to 0.963 (CARD_ORDER). Only 0.4% of in-scope rows are predicted `OUT_OF_SCOPE`. Latency in process on a CPU-only laptop: 20.4 ms p50, 37.7 ms p95 for a single query.

## What it does better

The routed-precision gain comes from out-of-scope rows: it routes 5 of 998 `oos_test` rows (0.5%), against 3.1% for logreg. On in-scope rows alone the two are equal (routed precision 0.977 vs 0.978).

## Serving

Not loaded by the API. The live API (logreg + KB index, after one search) uses 332 MiB (348 MB) in the CI container check (`image.yml` run `50502532235` on main), against the 450 MB budget (SPEC N2; Render free tier is 512 MB). Loading this model in the same process adds about 85-105 MB (command in PR #62), which would leave little or no headroom. It cannot replace logreg either: `/v1/search` still needs logreg's `bge-small` embeddings, so the encoder would be additive.

## Limits

- **Misses the encoder target.** Macro F1 is 0.010 below logreg, not 0.03 above.
- **Not versioned.** The model files in `models/distilbert/` are git-ignored and not yet tracked by DVC or MLflow; only their sha256 values (in the report and `manifest.json`) pin them.
- **Same distribution.** Train and test are both Banking77, so scores are optimistic for real traffic (ADR 0014). Out-of-scope rows are all CLINC150 (ADR 0015).
- **Batch size.** Scoring in batches gives slightly different int8 predictions; keep batch size 1.

## Licence notes

Fine-tuned from `distilbert-base-uncased` (Apache 2.0) on Banking77 (CC BY 4.0) and CLINC150 (CC BY 3.0); see the [dataset card](../dataset-card.md).

## Runs

| what | ID |
|---|---|
| eval run (distilbert-v1) | `8f0aef451d314b27a7a1032b2beae3b8` |
| logreg-v3 eval run (comparison) | `b8717f4d0117470fa72f19455a5bd0d3` |
| CI memory check (`image.yml`, main) | `50502532235` |

Reproduce: train with `notebooks/distilbert_kaggle.py` ([setup](../setup.md#train-distilbert-on-kaggle-p5)), put the files in `models/distilbert/`, then `task eval MODEL=models/distilbert`.
