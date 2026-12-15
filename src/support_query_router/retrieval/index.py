"""Qdrant index of the knowledge base (SPEC R7.3) and a small search helper.

Collection `kb`: one 384-d cosine vector per chunk (title + body, embedded with the classifier's
model), payload {topic, chunk_id, title}, a keyword payload index on `topic` for filtering, and
collection metadata {model, chunks_sha256} so a reader can tell a stale collection.
"""

from __future__ import annotations

import hashlib
import os
import uuid
from collections.abc import Sequence
from dataclasses import dataclass

from qdrant_client import QdrantClient, models

from support_query_router.features.embeddings import Embedder
from support_query_router.retrieval.kb import Chunk

COLLECTION = "kb"
DIM = 384
DEFAULT_URL = "http://localhost:6333"
_PLACEHOLDERS = {"", "changeme"}


@dataclass(frozen=True)
class Hit:
    chunk_id: str
    topic: str
    title: str
    score: float


def point_id(chunk_id: str) -> str:
    """A stable UUID per chunk id, so a rebuild overwrites the same points."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"kb/{chunk_id}"))


def chunk_text(chunk: Chunk) -> str:
    return f"{chunk.title}\n\n{chunk.body}"


def digest(texts: Sequence[str]) -> str:
    return hashlib.sha256("\0".join(texts).encode("utf-8")).hexdigest()


def index_metadata(chunks: Sequence[Chunk], model_name: str) -> dict[str, str]:
    """What the collection was built from: the embedding model and a digest of the chunk texts."""
    return {"model": model_name, "chunks_sha256": digest([chunk_text(c) for c in chunks])}


def client_from_env() -> QdrantClient:
    """Client for QDRANT_URL (default local Qdrant), with QDRANT_API_KEY when it is set."""
    url = os.environ.get("QDRANT_URL", "").strip() or DEFAULT_URL
    key = os.environ.get("QDRANT_API_KEY", "").strip()
    return QdrantClient(url=url, api_key=None if key in _PLACEHOLDERS else key)


def build_index(
    client: QdrantClient,
    chunks: Sequence[Chunk],
    embedder: Embedder,
    collection: str = COLLECTION,
) -> int:
    """Recreate `collection` from `chunks` and return its point count."""
    if not chunks:
        raise ValueError("no chunks to index; check the kb/ path")
    vectors = embedder.embed([chunk_text(c) for c in chunks])
    if vectors.shape != (len(chunks), DIM):
        raise ValueError(f"expected {len(chunks)} vectors of size {DIM}, got {vectors.shape}")
    if client.collection_exists(collection):
        client.delete_collection(collection)
    client.create_collection(
        collection,
        vectors_config=models.VectorParams(size=DIM, distance=models.Distance.COSINE),
        metadata=index_metadata(chunks, embedder.model_name),
    )
    client.create_payload_index(collection, "topic", models.PayloadSchemaType.KEYWORD)
    points = [
        models.PointStruct(
            id=point_id(c.id),
            vector=v.tolist(),
            payload={"topic": c.topic, "chunk_id": c.id, "title": c.title},
        )
        for c, v in zip(chunks, vectors, strict=True)
    ]
    client.upsert(collection, points=points, wait=True)
    return client.count(collection, exact=True).count


def search(
    client: QdrantClient,
    embedder: Embedder,
    query: str,
    topic: str | None = None,
    k: int = 5,
    collection: str = COLLECTION,
) -> list[Hit]:
    """Top-k chunks for `query`, only from `topic` when one is given."""
    flt = None
    if topic is not None:
        match = models.MatchValue(value=topic)
        flt = models.Filter(must=[models.FieldCondition(key="topic", match=match)])
    vector = embedder.embed([query])[0].tolist()
    result = client.query_points(collection, query=vector, query_filter=flt, limit=k)
    hits = []
    for p in result.points:
        payload = p.payload or {}
        hits.append(Hit(payload["chunk_id"], payload["topic"], payload["title"], p.score))
    return hits
