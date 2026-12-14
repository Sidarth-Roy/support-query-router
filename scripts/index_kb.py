"""Rebuild the Qdrant collection `kb` from kb/<TOPIC>/*.md (SPEC R7.3).

Usage: task index   (or: uv run python scripts/index_kb.py [KB_DIR])
Reads QDRANT_URL (default http://localhost:6333) and QDRANT_API_KEY from the environment.
"""

from __future__ import annotations

import sys
from pathlib import Path

from support_query_router.features.embeddings import DEFAULT_MODEL, FastEmbedEmbedder
from support_query_router.retrieval.index import COLLECTION, build_index, client_from_env
from support_query_router.retrieval.kb import chunk_paths, parse_chunk


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    root = Path(args[0]) if args else Path("kb")
    chunks = [parse_chunk(p) for p in chunk_paths(root)]
    count = build_index(client_from_env(), chunks, FastEmbedEmbedder(DEFAULT_MODEL))
    print(f"indexed {len(chunks)} chunks; collection '{COLLECTION}' has {count} points")
    return 0 if count == len(chunks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
