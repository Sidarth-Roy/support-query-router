# T-304: Retrain logreg on Banking77 with an OUT_OF_SCOPE class

- Phase: P3
- Lane: models
- Owner: agent
- Depends on: T-206, ADR 0015
- Model: opus
- Status: done (routed precision 0.967 < 0.97 target; @challenger not set)

## Goal
A registered `support-router-logreg` version trained on `b77_train` + `oos_train`, calibrated and thresholded on `realworld_dev` + `oos_dev`, evaluated on `realworld_test` + `oos_test` against every SPEC 10.1 target, with a report citing MLflow run IDs.

## Files
src/support_query_router/{features,models,training,evaluation}/, configs/train_logreg.yaml, configs/thresholds.yaml, reports/eval/logreg-v2.*, tests/unit/test_{models,features,training,evaluation}_*.py.

## Acceptance tests
- OUT_OF_SCOPE handling: a prediction of `OUT_OF_SCOPE` is never routed (R4.2, R6.6); routed precision counts OOS rows as wrong when routed (R6.5).
- Threshold: the chosen `t` routes ≥ 50 dev rows and satisfies R6.5; unit-tested on synthetic scores.
- Alias rule (R6.2): training sets alias `candidate`; only an eval that meets all SPEC 10.1 targets moves `@challenger` to the version. A failing eval leaves `@challenger` unchanged and says so in the report.
- No `*_test` split read by training or calibration code (test asserts the loader is never called with a test split).

## Done when
- [ ] Report `reports/eval/logreg-v2.md` with targets table, 95% bootstrap CIs, per-topic F1 for all 11 topics, OOS fallback, ECE before/after, latency
- [ ] Existing v1 tests kept (update fixtures to v1.1 split names where needed; never delete or weaken an assertion; list every changed test in the PR)
- [ ] `task all` green; `ml-auditor` and `reviewer` subagents run; findings fixed or listed
- [ ] `task train` and `task eval` added to Taskfile.yml by the lead (shared lane)

## Notes
SPEC 6, 10; ADR 0012, 0015. Scratch feasibility numbers in ADR 0014 are not citable; this ticket produces the citable ones.
