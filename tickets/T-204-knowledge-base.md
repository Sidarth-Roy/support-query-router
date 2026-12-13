# T-204: Northwind Bank knowledge base (blocked on T-002 keys)

- Phase: P2
- Lane: kb
- Owner: agent
- Depends on: T-002 (GROQ_API_KEY)
- Model: sonnet
- Status: blocked

> **SPEC v1.1 (ADR 0014):** the domain is now retail banking (Banking77). Re-scope this ticket against SPEC v1.1 before starting: the KB covers the fictional "Northwind Bank" across the 11 banking topics (R7.1).

## Goal
About 300 policy chunks in `kb/<TOPIC>/` that pass the CI checks and the LLM-judge review (SPEC R7.1, R7.2, ADR 0004).
