# 0004: Fictional-airline knowledge base

- Status: superseded by 0014
- Date: 2026-12-12

## Context
Retrieval needs a policy corpus tagged by topic (SPEC §7). No public airline policy corpus with topic tags exists, and copying a real airline's policies raises copyright and misrepresentation issues.

## Decision
About 300 chunks for a fictional airline, **Northwind Air**, drafted by an LLM per topic and checked automatically: schema and length checks in CI, plus an LLM-judge review (one topic per chunk, no contradictions), with flagged chunks read by the `reviewer` subagent.

## Alternatives considered
- Scrape real airline sites: copyright, terms of service, misrepresentation.
- Use Bitext `response` texts directly: templated, full of placeholders, not policy-like.

## Consequences
Retrieval results are on synthetic documents and are reported as such. A banned-names list in CI keeps real airline names out.
