# 0002: Bitext travel as training data

- Status: superseded by 0014
- Date: 2026-12-12

## Context
The project needs an airline support dataset with an open licence and labels that map onto retrieval topics (SPEC §4, §5).

## Decision
Train on **Bitext travel** (31,658 rows, 33 intents, 11 categories, CDLA-Sharing 1.0). Its 11 categories become the routing topics. Data is pulled by DVC at a pinned revision and never committed; attribution is in the dataset card.

## Alternatives considered
- ATIS: flight-search queries, not support; ~5k rows dominated by one intent; LDC licensing.
- Banking77: real queries, but the owner prefers the airline domain.
- Generating a dataset with an LLM: less credible than a public dataset.

## Consequences
The data is synthetic and templated, so in-distribution scores will be inflated. ADR 0003 adds human-written test sets to measure real generalisation. CDLA-Sharing requires derivatives of the data to be shared under the same terms, which is another reason to keep data out of the repo.
