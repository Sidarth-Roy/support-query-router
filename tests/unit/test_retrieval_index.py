import hashlib
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
from qdrant_client import QdrantClient, models

from support_query_router.features.embeddings import FloatArray
from support_query_router.retrieval import index
from support_query_router.retrieval.index import (
    COLLECTION,
    DIM,
    build_index,
    client_from_env,
    point_id,
    search,
)
from support_query_router.retrieval.kb import Chunk


class BagOfWords:
    """Deterministic stand-in for the ONNX model: each word adds 1 to one hashed dimension."""

    model_name = "fake"

    def embed(self, texts: Sequence[str]) -> FloatArray:
        out = np.zeros((len(texts), DIM), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in text.lower().split():
                out[row, int(hashlib.sha256(word.encode()).hexdigest(), 16) % DIM] += 1
        return out


def chunk(chunk_id: str, topic: str, title: str, body: str) -> Chunk:
    return Chunk(chunk_id, topic, title, 1, body, Path(f"{chunk_id}.md"))


CHUNKS = [
    chunk("refunds-001", "REFUNDS", "Refund timing", "merchant refund shows in days"),
    chunk("refunds-002", "REFUNDS", "Refund missing", "refund not arrived contact merchant"),
    chunk("top_up-001", "TOP_UP", "Top up by card", "top up with a debit card instantly"),
]


@pytest.fixture
def client() -> QdrantClient:
    qc = QdrantClient(":memory:")
    assert build_index(qc, CHUNKS, BagOfWords()) == 3
    return qc


@pytest.mark.filterwarnings("ignore:Payload indexes have no effect")
def test_topic_gets_a_keyword_payload_index(monkeypatch: pytest.MonkeyPatch) -> None:
    # Local mode keeps no payload schema, so record the call instead.
    qc = QdrantClient(":memory:")
    calls: list[tuple[str, ...]] = []
    original = qc.create_payload_index

    def spy(collection: str, field: str, schema: models.PayloadSchemaType) -> object:
        calls.append((collection, field, schema))
        return original(collection, field, schema)

    monkeypatch.setattr(qc, "create_payload_index", spy)
    build_index(qc, CHUNKS, BagOfWords())
    assert calls == [(COLLECTION, "topic", models.PayloadSchemaType.KEYWORD)]


def test_collection_metadata_names_the_model_and_the_texts(client: QdrantClient) -> None:
    meta = client.get_collection(COLLECTION).config.metadata
    texts = [index.chunk_text(c) for c in CHUNKS]
    assert meta == {"model": "fake", "chunks_sha256": index.digest(texts)}
    assert meta == index.index_metadata(CHUNKS, "fake")


def test_point_ids_are_stable_and_distinct() -> None:
    assert point_id("refunds-001") == point_id("refunds-001")
    assert point_id("refunds-001") != point_id("refunds-002")


def test_collection_has_cosine_vectors_and_payload(client: QdrantClient) -> None:
    info = client.get_collection(COLLECTION)
    params = info.config.params.vectors
    assert params is not None and not isinstance(params, dict)
    assert (params.size, params.distance) == (DIM, "Cosine")
    record = client.retrieve(COLLECTION, [point_id("top_up-001")])[0]
    assert record.payload == {
        "topic": "TOP_UP",
        "chunk_id": "top_up-001",
        "title": "Top up by card",
    }


def test_rebuild_replaces_the_collection(client: QdrantClient) -> None:
    assert build_index(client, CHUNKS[:2], BagOfWords()) == 2


def test_search_ranks_and_filters_by_topic(client: QdrantClient) -> None:
    hits = search(client, BagOfWords(), "top up with a debit card", k=3)
    assert hits[0].chunk_id == "top_up-001"
    assert hits[0].score > hits[1].score
    filtered = search(client, BagOfWords(), "top up with a debit card", topic="REFUNDS", k=3)
    assert {h.topic for h in filtered} == {"REFUNDS"}
    assert len(filtered) == 2


def test_empty_kb_is_rejected() -> None:
    with pytest.raises(ValueError, match="no chunks"):
        build_index(QdrantClient(":memory:"), [], BagOfWords())


def test_wrong_vector_size_is_rejected() -> None:
    class Small(BagOfWords):
        def embed(self, texts: Sequence[str]) -> FloatArray:
            return np.ones((len(texts), 8), dtype=np.float32)

    with pytest.raises(ValueError, match="384"):
        build_index(QdrantClient(":memory:"), CHUNKS, Small())


def test_client_from_env_treats_placeholder_key_as_none(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, object] = {}
    monkeypatch.setattr(index, "QdrantClient", lambda **kw: seen.update(kw))
    monkeypatch.setenv("QDRANT_URL", "https://cluster.example")
    monkeypatch.setenv("QDRANT_API_KEY", "changeme")
    client_from_env()
    assert seen == {"url": "https://cluster.example", "api_key": None}
    monkeypatch.delenv("QDRANT_URL")
    monkeypatch.setenv("QDRANT_API_KEY", "test-key")
    client_from_env()
    assert seen == {"url": "http://localhost:6333", "api_key": "test-key"}
