"""The knowledge-base index the API searches (SPEC section 8, R7.3).

With QDRANT_URL set, the API uses that server's `kb` collection (built by `task index`) and is
ready only when the collection's metadata matches kb/ and the embedding model. Without it, the
API loads the chunks into qdrant-client's local mode at startup (decision 0023: Qdrant Cloud
needs a card). Their vectors are embedded once when the image is built, so startup does not
have to embed the whole KB:

    python -m support_query_router.serving.kb_index <kb dir> <out .npz>
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from qdrant_client import QdrantClient

from support_query_router.features.embeddings import (
    DEFAULT_MODEL,
    Embedder,
    FastEmbedEmbedder,
    FloatArray,
)
from support_query_router.retrieval.index import (
    COLLECTION,
    build_index,
    chunk_text,
    digest,
    index_metadata,
)
from support_query_router.retrieval.kb import Chunk, chunk_paths, parse_chunk
from support_query_router.serving.settings import Settings

logger = logging.getLogger(__name__)


def save_vectors(chunks: Sequence[Chunk], embedder: Embedder, path: Path) -> None:
    """Embed the chunks and save the vectors with the model name and a digest of the texts."""
    texts = [chunk_text(c) for c in chunks]
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        vectors=embedder.embed(texts),
        model=np.array(embedder.model_name),
        digest=np.array(digest(texts)),
    )


class SavedVectors:
    """An Embedder that returns the saved vectors, and only for exactly the texts they came from."""

    def __init__(self, path: Path) -> None:
        with np.load(path) as data:
            self.model_name = str(data["model"])
            self.digest = str(data["digest"])
            self.vectors: FloatArray = data["vectors"]

    def embed(self, texts: Sequence[str]) -> FloatArray:
        if digest(texts) != self.digest:
            raise ValueError("saved KB vectors do not match kb/; rebuild the image")
        return self.vectors


@dataclass(frozen=True)
class KbIndex:
    client: QdrantClient
    embedder: Embedder  # embeds queries
    chunks: dict[str, Chunk]
    metadata: dict[str, str]  # index_metadata() of kb/ and the query embedder

    def ready(self) -> bool:
        """True when the collection has one point per chunk and was built from this KB and model."""
        try:
            count = self.client.count(COLLECTION, exact=True).count
            stored = self.client.get_collection(COLLECTION).config.metadata or {}
        except Exception as exc:  # server down or collection missing; no traceback per poll
            logger.warning(
                "Qdrant collection %r is not available: %s", COLLECTION, type(exc).__name__
            )
            return False
        if count != len(self.chunks) or any(stored.get(k) != v for k, v in self.metadata.items()):
            logger.warning("Qdrant collection %r is stale; run `task index`", COLLECTION)
            return False
        return True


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
        source: Embedder = embedder
        if settings.kb_vectors.exists():
            source = SavedVectors(settings.kb_vectors)
            if source.model_name != embedder.model_name:
                raise ValueError(f"KB vectors are from {source.model_name}, not the model's")
        else:
            logger.warning("no %s; embedding the KB now (slow)", settings.kb_vectors)
        client = QdrantClient(location=":memory:")
        build_index(client, chunks, source)
    meta = index_metadata(chunks, embedder.model_name)
    return KbIndex(client, embedder, {c.id: c for c in chunks}, meta)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Embed kb/ chunks for the API image.")
    parser.add_argument("kb_dir", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--cache-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    chunks = [parse_chunk(p) for p in chunk_paths(args.kb_dir)]
    save_vectors(chunks, FastEmbedEmbedder(DEFAULT_MODEL, cache_dir=args.cache_dir), args.out)
    print(f"kb_index: {len(chunks)} chunks -> {args.out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
