# T-203: LLM jury for ambiguous rows (blocked on T-002 keys)

- Phase: P2
- Lane: data (jury runner) + models (LLM client)
- Owner: agent
- Depends on: T-202, T-002 (GROQ_API_KEY, GEMINI_API_KEY)
- Model: opus
- Status: blocked

> **SPEC v1.1 (ADR 0014):** the domain is now retail banking (Banking77). Re-scope this ticket against SPEC v1.1 before starting: the jury audits a sample of Banking77 labels and labels low-confidence production queries (R5.8).

## Goal
Ambiguous rows get `jury_consensus` labels from two model families, cached on disk (SPEC R5.8–R5.10, D2).

## Done when
- [ ] Model IDs chosen from current free lists and recorded in an ADR
- [ ] Agreement rate and kept rows reported; 200-row `ml-auditor` audit < 5% wrong
