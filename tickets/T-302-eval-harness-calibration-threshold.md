# T-302: Eval harness, calibration and threshold selection

- Phase: P3
- Lane: models
- Owner: agent
- Depends on: T-301
- Model: opus
- Status: todo

## Goal
One command (`task eval MODEL=<uri>`) produces the eval report for any classifier on all test sets, with calibration and the threshold fitted on dev sets only.

## Requirements
- Metrics: accuracy, macro F1, per-topic report, confusion matrix (PNG), ECE + reliability diagram, 95% bootstrap CIs (1,000 resamples) on `realworld_test` (SPEC §10.1).
- Calibration per SPEC §6.2 (choose by 5-fold CV ECE on `realworld_dev` + `oos_dev`).
- Threshold per SPEC R6.5 written to `configs/thresholds.yaml` with its hash.
- Routing metrics: routed precision, fallback rate, oos routed-to-fallback.
- Latency bench: p50/p95 single and batch of 32.
- Report: `reports/eval/<model>-<version>.md` plus plots, every number tagged with the MLflow run ID (CLAUDE.md rule 15). The primary table uses `dataset_map` rows only (R5.12).
- Unit tests for ECE, threshold selection (including the "no t qualifies" case and minimum support), and the bootstrap.

## Done when
- [ ] Report generated and shown; targets in SPEC §10.1 marked met or not met, honestly
- [ ] `task all` green; `ml-auditor` review (no test-set tuning)
