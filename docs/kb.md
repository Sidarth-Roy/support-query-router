# Knowledge base

`kb/<TOPIC>/*.md` holds about 300 help articles ("chunks") for the fictional Northwind Bank,
one topic each (SPEC R7.1). `kb/questions.jsonl` holds 3-5 customer questions per chunk, the
`kb_questions` gold set for the retrieval eval (R7.4a). Both are our own generated text (MIT).

## How it was made

`scripts/draft_kb.py` makes one Groq call (`openai/gpt-oss-120b`, JSON schema output) per
Banking77 intent. Each call returns a few chunks for that intent plus their questions. Chunks per
topic follow the topic's share of intents, with at least 15. A fixed fact sheet in the prompt
keeps fees, limits and timings consistent across chunks.

Responses are cached in `kb/.cache/` (git-ignored), keyed by model, prompt version, topic and
index. Since the judge review, chunks are edited by hand and the committed `kb/` is the source
of truth: `draft_kb.py` refuses to run once any chunk has `version` above 1, because a redraft
would overwrite those edits.

```sh
uv run --env-file .env python scripts/draft_kb.py   # needs GROQ_API_KEY
uv run python scripts/check_kb.py                    # R7.2 checks
```

## Checks

`scripts/check_kb.py` (and `tests/unit/test_retrieval_kb_content.py`) fail on: bad front
matter (`id, topic, title, version`), a topic not in `configs/taxonomy.yaml` or not matching
its folder, fewer than 80 or more than 250 words, duplicate ids, real bank names, and chunks
without 3-5 questions.

## LLM-judge review

`task kb-judge` (`src/support_query_router/retrieval/judge.py`) asks Groq `openai/gpt-oss-120b`
(temperature 0, prompt `prompts/kb_judge_v1.md`, strict JSON schema) two questions per chunk:
does it stay within its topic, and does it contradict the fact sheet
(`src/support_query_router/retrieval/facts.py`, the same one `draft_kb.py` uses)? Ten chunks go
in one request, inside a request and token budget for the free tier. Answers are cached under
`data/cache/llm/` by chunk text, so after a hand edit only the changed chunks are judged again.
The report is `reports/data/kb_judge_v1.md` (counts, flagged chunk ids, the judge's notes).
Each report records `kb_sha256`, a sha256 over the sorted chunk texts it judged. Fix flagged
chunks by editing their Markdown (and set `version: 2`), then rerun `task kb-judge` and
`task kb-check`.

Limits: the judge is one model and reads each chunk on its own against the fact sheet; it does
not compare chunks with each other, so two chunks can still disagree on a detail the fact sheet
leaves open. 0 flags means "no contradiction found by one model", not a verified KB.

History: the first run flagged 36 of 306 chunks (`reports/data/kb_judge_v1-initial.json`,
commit d52619d). Review then found more problems, and the rules used to fix them were written
into the fact sheet (decision 0019), and 50 chunks were edited by hand. A full re-run on that
explicit fact sheet flagged 34 more (issue #47). All were fixed by hand, and 12 questions were
reworded. Code review then found a false negative the judge missed: fees_exchange-023 tied the
weekend markup to the settlement day. It was fixed too, and the committed
`reports/data/kb_judge_v1.md` now shows 0 flagged. Edited chunks have `version` above 1.
A second review made the over-limit fee wording consistent across fees_exchange-010/011/026/027
(issue #65).

Known limit: the judge only checks for contradictions, so chunks still contain small everyday
details that are not in the fact sheet but do not contradict it (screen names, "UK and SEPA
transfers are free"). They are accepted for a fictional bank; a fact that matters for an answer
belongs in the fact sheet first.

Gold questions (R7.4a deviation): 38 questions (26, then 12) in `kb/questions.jsonl` were reworded by hand
where a chunk edit moved their answer, before any retrieval eval. From the first retrieval eval
on, `kb/` and `kb/questions.jsonl` are frozen; a later change needs a new eval baseline.

## Index

`task index` (`scripts/index_kb.py`) rebuilds the Qdrant collection `kb` (SPEC R7.3): one 384-d
cosine vector per chunk (title + body, `BAAI/bge-small-en-v1.5`, the classifier's embedding
model), payload `{topic, chunk_id, title}`, a keyword payload index on `topic`, and collection
metadata `{model, chunks_sha256}` that the API checks before it reports ready. Point ids are
UUIDs derived from the chunk id, so a rebuild is repeatable. It reads `QDRANT_URL` (default
`http://localhost:6333`) and `QDRANT_API_KEY`. A remote Qdrant (such as Qdrant Cloud) must
use an `https://` URL, so the API key is never sent in clear text. `retrieval.index.search(client, embedder, query,
topic=None, k=5)` returns the top chunks, filtered to one topic when given. Unit tests use
qdrant-client's in-memory mode, so CI needs no server. The API uses the same mode when
`QDRANT_URL` is unset (as on Render): it loads `kb/` at startup with vectors embedded at image build (decision 0023).
