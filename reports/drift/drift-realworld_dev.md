# Drift report

Written by `python -m support_query_router.monitoring.drift`. Only aggregates; no query text.

- Reference: data/processed/b77_train.parquet (sample 3000)
- Current: data/processed/realworld_dev.parquet (sample 500, seed 42)
- Model: logreg version 1

PSI: < 0.1 stable, < 0.25 moderate, otherwise major.

| Feature | PSI | Status |
|---|---|---|
| query_length | 0.0141 | stable |
| embedding_centroid_similarity | 0.0130 | stable |
| predicted_topic_mix | 0.0312 | stable |
| confidence | 0.0213 | stable |

| | Reference | Current |
|---|---|---|
| mean_query_length | 12.1 | 12.02 |
| mean_confidence | 0.9649 | 0.9458 |
| fallback_rate | 0.047 | 0.09 |
| share ACCOUNT | 0.0523 | 0.058 |
| share CARD_ORDER | 0.16 | 0.128 |
| share CARD_PAYMENTS | 0.1107 | 0.11 |
| share CARD_PROBLEMS | 0.0293 | 0.03 |
| share CASH_ATM | 0.1057 | 0.108 |
| share FEES_EXCHANGE | 0.111 | 0.11 |
| share IDENTITY | 0.0557 | 0.058 |
| share REFUNDS | 0.034 | 0.038 |
| share SECURITY | 0.065 | 0.052 |
| share TOP_UP | 0.117 | 0.138 |
| share TRANSFERS | 0.159 | 0.164 |
| share OUT_OF_SCOPE | 0.0003 | 0.006 |
