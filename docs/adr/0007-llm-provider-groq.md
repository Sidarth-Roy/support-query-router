# 0007: Groq for the LLM classifier, behind an interface

- Status: accepted
- Date: 2026-12-12

## Context
The `llm` classifier and the jury need a free LLM API with structured output (SPEC §6.2, R5.8).

## Decision
**Groq** free tier for the `llm` classifier and as juror 1; **Google Gemini** free tier as juror 2. Both sit behind an `LLMClient` interface with JSON-schema output, timeouts, retries and an on-disk cache. The exact model IDs are chosen in T-203 (SPEC D2).

## Alternatives considered
- OpenAI or Azure OpenAI: no free tier.
- Local models with Ollama: too slow on the dev laptop, and not available in CI or on Render.

## Consequences
Free-tier rate limits make labelling a batch job with backoff, possibly spread over several days. Provider changes are a config swap.
