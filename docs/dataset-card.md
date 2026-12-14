# Dataset card

Data for training and evaluating the topic router (SPEC section 5). No dataset file is in git; `task repro` (DVC) downloads the pinned sources and rebuilds every split with seed 42. All text is English.

## Sources

| source | use | revision (Hugging Face commit) | licence | attribution |
|---|---|---|---|---|
| [PolyAI/banking77](https://huggingface.co/datasets/PolyAI/banking77) | in-scope train, val, dev, test | `1846984189f2bc0ac51c6fc3a600fa9e1714e0c6` | CC BY 4.0 | Casanueva et al., 2020, "Efficient Intent Detection with Dual Sentence Encoders" |
| [clinc/clinc_oos](https://huggingface.co/datasets/clinc/clinc_oos) (`plus`) | out-of-scope train, dev, test | `155b9c710419136e17307b80d0a13e68cd46b4ec` | CC BY 3.0 | Larson et al., 2019, "An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction" |

Each downloaded file is also pinned by SHA-256 in `params.yaml` (SPEC R5.2); a mismatch fails ingest. Banking77 is real customer queries to one bank, so there is no synthetic data in the default pipeline (ADR 0014).

## How the splits are built

1. Banking77's 77 intents map to 11 topics (`configs/taxonomy.yaml`, ADR 0011).
2. Exact duplicates on normalised text are dropped; Banking77 test rows are kept first, so the frozen test split never loses a row to a training row (ADR 0016).
3. Near-duplicates (MinHash LSH, Jaccard >= 0.9 on word 3-shingles) form clusters. Train rows that nearly match a test row are dropped.
4. Banking77's train split is cut 70 / 15 / 15 into `b77_train` / `b77_val` / `realworld_dev`: 20 folds, grouped by cluster and stratified by intent, so a near-duplicate pair never spans two splits. Banking77's own test split is `realworld_test`.
5. Out-of-scope sets come from CLINC150. The banking and credit-card domains and finance-like intents are excluded (`configs/label_maps/clinc_oos.yaml`). `oos_test` is CLINC's test `oos` rows. `oos_train` is CLINC's train `oos` rows plus at most 20 rows per included intent.
6. Held-out intents (SPEC R5.13, ADR 0017): one whole CLINC intent per included domain is drawn with seed 42 and kept out of `oos_train`. `oos_dev` gets CLINC's validation `oos` rows, then these intents' rows, until its out-of-scope share matches the test mixture (0.2451 dev vs 0.2450 test, [eval_sets_report.md](../reports/data/eval_sets_report.md)). Only test row counts are read.
7. A final leakage check over all seven splits finds no cluster across two splits.

Use of each split: `b77_train` + `oos_train` train the model; `b77_val` picks hyperparameters; `realworld_dev` + `oos_dev` fit calibration and the threshold; `realworld_test` + `oos_test` are frozen and only reported.

Dedupe counts (source: [reports/data/b77_split_report.md](../reports/data/b77_split_report.md)): 10003 train and 3080 test rows in; 4 test exact duplicates, 26 train rows equal to a test row, 30 train exact duplicates and 3 train near-duplicates of a test row dropped; 9944 train and 3076 test rows out.

## Rows per split and topic

Source: [reports/data/eval_sets_report.md](../reports/data/eval_sets_report.md) (same counts for the Banking77 splits in [b77_split_report.md](../reports/data/b77_split_report.md)).

| label | b77_train | b77_val | realworld_dev | realworld_test | oos_train | oos_dev | oos_test |
|---|---|---|---|---|---|---|---|
| ACCOUNT | 373 | 80 | 84 | 160 | 0 | 0 | 0 |
| CARD_ORDER | 1049 | 225 | 223 | 480 | 0 | 0 | 0 |
| CARD_PAYMENTS | 784 | 168 | 165 | 280 | 0 | 0 | 0 |
| CARD_PROBLEMS | 215 | 45 | 45 | 200 | 0 | 0 | 0 |
| CASH_ATM | 755 | 162 | 163 | 279 | 0 | 0 | 0 |
| FEES_EXCHANGE | 784 | 169 | 173 | 320 | 0 | 0 | 0 |
| IDENTITY | 385 | 84 | 81 | 200 | 0 | 0 | 0 |
| REFUNDS | 231 | 50 | 50 | 80 | 0 | 0 | 0 |
| SECURITY | 441 | 92 | 92 | 240 | 0 | 0 | 0 |
| TOP_UP | 837 | 181 | 181 | 397 | 0 | 0 | 0 |
| TRANSFERS | 1107 | 236 | 234 | 440 | 0 | 0 | 0 |
| OUT_OF_SCOPE | 0 | 0 | 0 | 0 | 2330 | 484 | 998 |
| **all** | 6961 | 1492 | 1491 | 3076 | 2330 | 484 | 998 |

SPEC R5.11 minimums pass: `realworld_test` 3076 rows (min 300), `realworld_dev` 1491 (min 200), smallest test topic 80 rows (REFUNDS, min 50). Every row has `label_source = dataset_map`.

## Known limits

- **Same distribution.** Train, dev and test all come from Banking77, one bank's customers, so test scores are more optimistic than on new traffic (ADR 0014).
- **Out-of-scope from one source.** All out-of-scope rows are CLINC150; results may not transfer to very different off-topic traffic (ADR 0015). `oos_test` is only CLINC `oos` rows while most `oos_dev` rows are in-domain CLINC intents, and some held-out intents have close relatives in `oos_train` (e.g. calendar / calendar_update).
- **Label noise.** Banking77 has known confusion between near-synonym intents; grouping into topics reduces it. LLM jury audit (SPEC R5.8) of 500 seeded `b77_train` rows: the two models agree on 473; 45 of those differ from the dataset topic, 0.095 [0.072, 0.125] (95% Wilson CI, sampling error only). These are candidate errors, clustered in a few intents, so they point at mapping choices in `configs/taxonomy.yaml` more than at wrong labels on single rows. See [the report](../reports/data/jury_audit_v1.md). The 200-row `realworld_test` audit (R5.10) is still to do.
- **Coverage.** Only the 77 Banking77 intents; no loans, mortgages or branch questions. Those should fall back.
- **Near-duplicate check.** LSH can miss a pair with low probability, and the leakage check uses the same index (ADR 0016).
