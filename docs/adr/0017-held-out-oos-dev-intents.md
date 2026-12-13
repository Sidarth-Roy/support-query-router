# 0017: Hold out whole non-banking intents for the out-of-scope dev set

- Status: accepted
- Date: 2026-12-13

## Context
SPEC R6.5 picks each model's routing threshold on `realworld_dev` + `oos_dev`. In v1.1, `oos_dev` was only CLINC150's 100 `oos` validation rows: 6% of the dev mixture. The test mixture (`realworld_test` + `oos_test`) is 24.5% out of scope. logreg v2 (eval run `02974d30b6ac4acb9b6a9896d0f3c10e`, `reports/eval/logreg-v2.md`) reached routed precision 0.977 on in-scope rows in both dev and test, but 0.967 overall on test against the 0.97 target, because 29 out-of-scope test rows were routed. The threshold was tuned on a dev set with too few out-of-scope rows to see that error.

**This change was made after seeing the v2 test result.** It is a fix to the dev set's design, not a tuning step on test data: only the row counts of the test sets are used, never their text, labels or predictions. Reports for v3 and later state this.

## Decision
Draw whole intents from the `included` non-banking CLINC list with a fixed seed, at least one per domain. All their rows leave `oos_train`, and enough of them go to `oos_dev` that its share of the dev mixture matches the test mixture's out-of-scope share within ±1 point (SPEC R5.13). The threshold rule R6.5 and the 0.97 target are unchanged.

## Alternatives considered
- Keep 0.967 as a documented miss and wait for the encoder: honest, but the dev set would stay unrepresentative for every model.
- Reweight `oos_dev` rows by 24.5 / 6 in the precision calculation: a weight from 100 rows is noisy, and reweighting hides how few distinct examples there are.
- Use CLINC `oos` train rows in `oos_dev`: only 100 exist, so this barely moves the share and removes training data.
- Lower the target to 0.965: changes the goal to fit the result.

## Consequences
- `oos_dev` contains unseen kinds of out-of-scope question (held-out intents), so threshold selection sees generalisation error, as on test.
- `oos_train` loses a few intents (seeded, recorded in the data report).
- v2 numbers stay in `reports/eval/logreg-v2.md` as the record; v3 is a new report.
- The out-of-scope share of the test mixture becomes an explicit assumption about production traffic. Monitoring (P8) should check it.
