# T-201: Bitext ingest, taxonomy, dedupe, validation and grouped split

- Phase: P2
- Lane: data
- Owner: agent
- Depends on: P1 merged
- Model: opus
- Status: todo

## Goal
`dvc repro` downloads Bitext at a pinned revision, maps intents to topics, removes duplicates, validates, and writes grouped, stratified train/val/test splits.

## Files
params.yaml, dvc.yaml, configs/taxonomy.yaml, src/support_query_router/data/{sources.py,taxonomy.py,normalise.py,dedupe.py,schemas.py,split.py,cli.py},
tests/unit/test_data_*.py, tests/fixtures/data/

## Facts checked on 2026-12-13
- Bitext file: `bitext-travel-llm-chatbot-training-dataset.csv` at HF revision `acd6b7f0c81081ab6f2d2e284eba5c73f0342b08`; columns instruction, intent, category, tags, response; 31,658 rows; 33 intents match SPEC §4; `check_trip_prices` appears under both PRICES (942) and TRIP (932); 1,032 exact duplicate instructions after lowercase+strip; max length 117 characters.

## Requirements
- SPEC R4.1–R4.3, R5.1–R5.7, ADR 0011. Download with a pinned revision URL and verify a SHA-256 recorded in params.yaml (compute it once, then pin it).
- Stage outputs as Parquet under data/ (DVC-tracked, git-ignored). Local DVC cache only until DagsHub exists (T-002).
- MinHash LSH near-duplicate clustering; the split is grouped by cluster and stratified by intent (70/15/15, seed 42).
- Pandera schemas at stage boundaries with clear error messages naming the rule and row IDs.
- New dependencies go in a non-default `pipeline` dependency group, so the serving image stays small. The lead session adds them.

## Acceptance tests
- Unit tests on tiny fixtures: taxonomy validation (33 intents, 11 topics, each once), normalisation, exact dedupe, LSH grouping keeps near-duplicates together, no group spans splits, schema violations raise with row IDs.
- `dvc repro` twice gives identical `dvc.lock` hashes.

## Done when
- [ ] `dvc repro` output and split sizes shown
- [ ] Zero near-duplicate pairs across splits (check output shown)
- [ ] `task all` green; `ml-auditor` review of leakage
