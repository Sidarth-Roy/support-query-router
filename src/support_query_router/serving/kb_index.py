"""The knowledge-base index the API searches (SPEC section 8, R7.3).

With QDRANT_URL set, the API uses that server's `kb` collection (built by `task index`).
Without it, the index is built in process at startup with qdrant-client's local mode from the
kb/ files in the image (ADR 0023: Qdrant Cloud needs a card).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from qdrant_client import QdrantClient

from support_query_router.features.embeddings import Embedder
from support_query_router.retrieval.index import COLLECTION, build_index
from support_query_router.retrieval.kb import Chunk, chunk_paths, parse_chunk
from support_query_router.serving.settings import Settings

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class KbIndex:
    client: QdrantClient
    embedder: Embedder
    chunks: dict[str, Chunk]

    def ready(self) -> bool:
        """True when the collection holds one point per chunk."""
        try:
            return self.client.count(COLLECTION, exact=True).count == len(self.chunks)
        except Exception:  # server down or collection missing
            logger.warning("Qdrant collection %r is not available", COLLECTION, exc_info=True)
            return False


def load_index(settings: Settings, embedder: Embedder) -> KbIndex | None:
    """Read kb/ and connect to (or build) the index; None when there are no KB files."""
    chunks = [parse_chunk(p) for p in chunk_paths(settings.kb_dir)]
    if not chunks:
        logger.warning("no KB files in %s; /v1/search will return 503", settings.kb_dir)
        return None
    if settings.qdrant_url:
        key = settings.qdrant_api_key
        client = QdrantClient(
            url=settings.qdrant_url, api_key=key.get_secret_value() if key else None
        )
    else:
        client = QdrantClient(location=":memory:")
        build_index(client, chunks, embedder)
    return KbIndex(client, embedder, {c.id: c for c in chunks})
