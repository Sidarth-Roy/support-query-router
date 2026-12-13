# 0015: Train an explicit OUT_OF_SCOPE class

- Status: accepted
- Date: 2026-12-13

## Context
SPEC v1.0 R4.2 / R6.4 handled out-of-scope queries only through low confidence. In the Banking77 feasibility run, a threshold-only model reached routed precision 0.933 on `realworld_test` + `oos_test`, below the 0.97 target, because some out-of-scope queries get confident topic predictions. The airline baseline showed the same failure (travel-adjacent out-of-scope rows had higher confidence than in-scope ones).

## Decision
`logreg` and `encoder` get a 12th class, `OUT_OF_SCOPE`, trained on `oos_train`: CLINC150 `oos` train rows plus a capped sample of in-domain rows from CLINC domains unrelated to banking. A query routes only if the predicted label is a topic and its confidence meets the R6.5 threshold. `oos_dev` / `oos_test` (CLINC's val / test `oos` rows) are never trained on.

## Alternatives considered
- Threshold only (v1.0): fails routed precision (0.933 in the scratch run).
- Separate out-of-distribution detector (e.g. Mahalanobis distance on embeddings): another model to version, calibrate and serve, for a gain the extra class already gives.
- Energy or max-logit scores: same weakness as confidence thresholds on near-domain queries.

## Consequences
- Scratch run: routed precision 0.972, OOS fallback 97.9%, fallback rate on in-scope test 9.0%. To be re-measured in the pipeline.
- `oos_train` must exclude CLINC's banking and credit-card intents, which overlap the topics.
- The OOS test set comes from the same CLINC distribution as `oos_train`, so OOS performance on very different out-of-scope traffic may be lower; production monitoring tracks the fallback rate (R12.2, R12.4).
