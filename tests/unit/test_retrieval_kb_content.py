from pathlib import Path

from support_query_router.data.taxonomy import load_taxonomy
from support_query_router.retrieval.kb import check_chunks, check_questions, chunk_paths


def test_real_kb_passes_the_checks() -> None:
    root = Path("kb")
    chunks, errors = check_chunks(chunk_paths(root), load_taxonomy().topics)
    errors += check_questions(root / "questions.jsonl", (c.id for c in chunks))
    assert errors == []
    assert len(chunks) >= 250
    topics = {c.topic for c in chunks}
    assert topics == set(load_taxonomy().topics)
    assert all(sum(c.topic == t for c in chunks) >= 15 for t in topics)
