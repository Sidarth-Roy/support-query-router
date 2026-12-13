# T-202: Real-world and out-of-scope eval sets (dataset_map rows)

- Phase: P2
- Lane: data
- Owner: agent
- Depends on: T-201
- Model: opus
- Status: todo

## Goal
`realworld_dev`, `realworld_test`, `oos_dev` and `oos_test` exist, built from human-written public text with dataset-native labels mapped to topics.

## Files
configs/label_maps/{clinc.yaml,tweets.yaml}, src/support_query_router/data/{realworld.py,text_clean.py}, dvc.yaml (new stage), tests/unit/test_data_realworld*.py

## Facts checked on 2026-12-13
- CLINC150 `plus` config, HF `clinc/clinc_oos` revision `155b9c710419136e17307b80d0a13e68cd46b4ec`, Parquet with columns text, intent (int label; names in the dataset card); licence tag cc-by-3.0. Splits: train 15,250, validation 3,100, test 5,500.
- Tweets: HF `osanseviero/twitter-airline-sentiment` revision `dec17e9391b767791e3808a655654467605a9d49`, `Tweets.csv`, 14,640 rows; licence tag cc-by-nc-sa-4.0. `negativereason` counts: NaN 5,462; Customer Service Issue 2,910; Late Flight 1,665; Can't Tell 1,190; Cancelled Flight 847; Lost Luggage 724; Bad Flight 580; Flight Booking Problems 529; Flight Attendant Complaints 481; longlines 178; Damaged Luggage 74.

## Requirements
- Label maps (SPEC §5.3, R5.8): CLINC `book_flight`, `flight_status` → FLIGHT; `lost_luggage`, `carry_on` → BAGGAGE. Other CLINC travel-domain intents (visa, plug type, exchange rate, timezone, vaccines, hotel, car rental, translate, travel suggestion/alert/notification) plus CLINC `oos` → oos set. Tweets: Lost Luggage, Damaged Luggage → BAGGAGE; Flight Booking Problems → FLIGHT; Cancelled Flight, Late Flight, Customer Service Issue, longlines → `ambiguous` (for the jury, T-203); Bad Flight, Flight Attendant Complaints, Can't Tell, NaN → excluded.
- CLINC val → `*_dev`, CLINC test → `*_test`; tweets split 40/60 dev/test, stratified by topic, grouped by near-duplicate cluster.
- Tweet cleaning: remove @handles and URLs, unescape HTML entities, collapse whitespace, truncate to 512 characters, drop rows under 3 words. Record `label_source = dataset_map`.
- Write a coverage report (rows per source × topic × split) to `reports/data/realworld_coverage.md` (committed; small).
- Ambiguous rows are written to `data/interim/jury_queue.parquet` for T-203; this ticket does not call any LLM.

## Done when
- [ ] Set sizes and coverage report shown; R5.11 minimums checked and any gaps listed
- [ ] `task all` green; `ml-auditor` review
