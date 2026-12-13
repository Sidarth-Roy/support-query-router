# 0014: Switch the domain from airline to retail banking (Banking77)

- Status: accepted
- Date: 2026-12-13

## Context
The P3 baseline (`reports/eval/logreg-v1.md`, MLflow eval run `9dd64ec4794f4a67a3816ab032f56272`) scored macro F1 0.997 on synthetic Bitext travel data but 0.448 on real-world text, and no confidence threshold met R6.5, so the router always fell back. Two causes were data, not modelling: the real-world sets covered only 2 of 11 topics (BAGGAGE, FLIGHT), and the synthetic training intents did not cover what real customers asked (lost or damaged bags were filed under TRIP). No free, licence-compatible airline dataset has real labelled queries for all topics. The owner set the goal as technical, not domain-specific: use the best-rated available dataset for intent routing with out-of-scope fallback.

## Decision
Use Banking77 (PolyAI, CC BY 4.0, 13,083 real customer queries, 77 intents) grouped into 11 topics, with CLINC150 `oos` rows for out-of-scope evaluation (SPEC v1.1, sections 4 and 5). The knowledge base becomes the fictional "Northwind Bank". The repo is renamed `support-query-router`. The v1.0 airline pipeline stays in the repo, outside the default DVC pipeline, so the v1 report remains reproducible; its tests are kept.

A scratch feasibility run (not a citable result; to be re-measured in the pipeline with MLflow) gave, with an `OUT_OF_SCOPE` class (ADR 0015): macro F1 0.943 on the Banking77 test split, ECE 0.027 after calibration, routed precision 0.972, fallback 9.0%, OOS fallback 97.9%.

## Alternatives considered
- Stay airline, accept 2 of 11 topics measured: the headline real-world claim would cover two topics; reviewers would discount it.
- Stay airline, LLM-jury labelling of more tweets: the tweet sources contain no rows for the 9 missing topics, so labelling adds no coverage.
- Hand-write about 20 questions per missing topic: the owner declined hand labelling (SPEC non-goal).
- CLINC150 travel domain only: crowd-sourced, 15 intents that do not match a support taxonomy, 30 test rows per intent.
- Bitext retail banking (synthetic): its intents (loans, mortgages, branch finder, passwords) do not match Banking77's, so synthetic and real data would not share topics; dropped, which also removes the CDLA-Sharing obligation from the default pipeline.

## Consequences
- Every topic has 80 to 480 real test rows, so E2's per-topic rule (topics with at least 50 rows) applies to all 11 topics.
- The "synthetic vs real" comparison and the `bitext_test` target are gone; train and test now come from the same real distribution, which makes test scores more optimistic than an unseen-domain test. The README must say so.
- New data and model tickets replace the airline ones; the KB is drafted for a bank (needs Groq keys, T-002).
- Banking77 has known label noise between near-synonym intents; grouping into topics reduces it, and the jury audit (R5.8) reports it.
