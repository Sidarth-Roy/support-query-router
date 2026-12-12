# 0012: Real-world dev splits for calibration and thresholds

- Status: accepted
- Date: 2026-12-12

## Context
The fallback threshold and calibration decide routing on real traffic, but the training data is synthetic. A threshold fitted on synthetic Bitext val would sit near zero, because the models are over-confident on templated text, and it would not transfer to real-style queries. Fitting it on the real-world test set would leak the test set (SPEC R5.5).

## Decision
Split the real-world and out-of-scope data into `*_dev` and `*_test` (SPEC §5.3). Calibration and thresholds are fitted on `realworld_dev` + `oos_dev`. Bitext val is used only for `C` and early stopping. Test sets stay frozen. The threshold rule is precise and needs ≥ 50 routed rows (SPEC R6.5).

## Alternatives considered
- Fit on Bitext val: does not transfer (above).
- Fit on the test sets: leakage; reported numbers would be optimistic.
- Cross-validate on the test sets: still tunes on test data.

## Consequences
The real-world test sets are smaller, because about 40% of the tweets go to dev. Metrics on `realworld_test` are reported with bootstrap confidence intervals.
