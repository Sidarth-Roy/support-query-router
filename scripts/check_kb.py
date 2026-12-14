"""Run the knowledge-base quality checks (SPEC R7.2) and the kb_questions check (R7.4a).

Usage: uv run python scripts/check_kb.py [KB_DIR]
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

from support_query_router.data.taxonomy import load_taxonomy
from support_query_router.retrieval.kb import check_chunks, check_questions, chunk_paths


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    root = Path(args[0]) if args else Path("kb")
    chunks, errors = check_chunks(chunk_paths(root), load_taxonomy().topics)
    questions = root / "questions.jsonl"
    if questions.is_file():
        errors += check_questions(questions, (c.id for c in chunks))
    else:
        errors.append(f"{questions} not found")
    for error in errors:
        print(error)
    per_topic = Counter(c.topic for c in chunks)
    print(", ".join(f"{t}={n}" for t, n in sorted(per_topic.items())))
    print(f"{len(chunks)} chunks, {len(errors)} problems")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
