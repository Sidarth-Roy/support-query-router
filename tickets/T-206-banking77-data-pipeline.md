# T-206: Banking77 data pipeline (SPEC v1.1)

- Phase: P2
- Lane: data
- Owner: agent
- Depends on: SPEC v1.1, ADR 0014, ADR 0016
- Model: opus
- Status: done

## Goal
`dvc repro` builds the v1.1 splits from Banking77 and CLINC150: `b77_train`, `b77_val`, `realworld_dev`, `realworld_test`, `oos_train`, `oos_dev`, `oos_test`, with the taxonomy of SPEC section 4.

## Files
src/support_query_router/data/ (new Banking77 ingest, taxonomy, OOS builder; reuse dedupe, schemas, split, reports), configs/taxonomy.yaml (77 intents → 11 topics + OUT_OF_SCOPE), configs/label_maps/clinc_oos.yaml (non-banking CLINC domains used for `oos_train`), params.yaml, dvc.yaml, dvc.lock, reports/data/*.md, tests/unit/test_data_*.py.

## Acceptance tests
- Taxonomy test: 77 intents, 11 topics, each intent once, names exactly as in the dataset (R4.1, R4.3).
- Split test: 70 / 15 / 15 of Banking77 train, stratified by intent, grouped by near-duplicate cluster; no near-duplicate pair spans two splits, **including Banking77 train vs test** (R5.5, ADR 0016).
- `oos_train` contains no CLINC banking or credit-card intents; `oos_dev` / `oos_test` are only CLINC val / test `oos` rows.
- R5.11 counts: `realworld_test` ≥ 300, `realworld_dev` ≥ 200, every topic ≥ 50 test rows.
- Pandera schemas at stage boundaries (R5.7). `dvc repro --force` twice gives a byte-identical `dvc.lock`.

## Done when
- [ ] `dvc repro` passes; `dvc status` up to date; `task all` green; no data files tracked
- [ ] The v1.0 airline stages stay runnable but are not in the default pipeline (e.g. a separate `dvc.yaml` under `pipelines/airline_v1/`), and none of their tests are deleted (the airline pipeline was later removed in T-108, ADR 0018)
- [ ] Split and coverage reports regenerated under reports/data/
- [ ] `ml-auditor` subagent run on the diff; findings fixed or listed

## Notes
SPEC 4, 5; ADR 0011, 0012, 0014, 0015, 0016. Pin Banking77 revision 1846984189f2bc0ac51c6fc3a600fa9e1714e0c6 and CLINC revision 155b9c710419136e17307b80d0a13e68cd46b4ec with SHA-256 in params.yaml.
