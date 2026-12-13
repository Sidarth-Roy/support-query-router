# T-207: Held-out out-of-scope dev intents, then retrain and re-evaluate

- Phase: P3
- Lane: data, then models
- Owner: agent
- Depends on: T-206, T-304, SPEC v1.2
- Model: opus
- Status: todo

## Goal
`oos_dev` matches the test mixture's out-of-scope share (SPEC R5.13, ADR 0017). logreg is retrained and re-evaluated as v3, with its threshold fitted on the new dev set.

## Files
- Data: `params.yaml` (`oos.dev_heldout`: seed, per-domain count, tolerance), `src/support_query_router/data/oos.py`, `data/cli.py` if needed, `dvc.yaml`, data reports, data tests.
- Models: `configs/thresholds.yaml`, `reports/eval/logreg-v3.*`, eval/report code only if needed.

## Acceptance tests
- The held-out intent draw is seeded and reproducible; at least one intent per `included` domain.
- No held-out intent has a row in `oos_train`; the leakage check passes over all splits.
- `oos_dev / (realworld_dev + oos_dev)` is within ±1 point of `oos_test / (realworld_test + oos_test)`.
- The share computation reads only row counts of the test splits (test asserts this).
- `dvc repro` twice gives the same `dvc.lock`.
- `task all` passes; no test removed or weakened.

## Done when
- [ ] Data report lists held-out intents and the dev and test out-of-scope shares.
- [ ] `task train`, then `task eval ... --report-name logreg-v3`; report cites MLflow run IDs, has 95% CIs, and states that ADR 0017 was made after seeing the v2 test result.
- [ ] `@challenger` set only if every measurable SPEC 10.1 target passes.

## Notes
SPEC R5.13, R6.5; ADR 0015, 0017; `reports/eval/logreg-v2.md`.
