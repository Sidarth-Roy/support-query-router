import sys
import types
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from support_query_router.features.embeddings import FastEmbedEmbedder, cached_embed, texts_hash


class CountingEmbedder:
    model_name = "fake/model"

    def __init__(self) -> None:
        self.calls = 0

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        self.calls += 1
        return np.array([[len(t), 1.0] for t in texts], dtype=np.float32)


def test_texts_hash_depends_on_model_texts_and_order() -> None:
    base = texts_hash("m", ["a", "b"])
    assert base == texts_hash("m", ["a", "b"])
    assert base != texts_hash("m2", ["a", "b"])
    assert base != texts_hash("m", ["b", "a"])
    assert base != texts_hash("m", ["ab"])


def test_cached_embed_reuses_disk_cache(tmp_path: Path) -> None:
    emb = CountingEmbedder()
    first = cached_embed(emb, ["hello", "hi"], "split", tmp_path)
    second = cached_embed(emb, ["hello", "hi"], "split", tmp_path)
    assert emb.calls == 1
    np.testing.assert_array_equal(first, second)
    cached_embed(emb, ["changed"], "split", tmp_path)
    assert emb.calls == 2
    assert len(list(tmp_path.glob("split-*.npy"))) == 2


def test_fastembed_embedder_loads_lazily_and_batches(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    class FakeTextEmbedding:
        def __init__(self, model_name: str, cache_dir: str | None, threads: int | None) -> None:
            seen["init"] = (model_name, cache_dir, threads)

        def embed(self, docs: list[str], batch_size: int) -> Iterator[np.ndarray]:
            seen["batch_size"] = batch_size
            return iter(np.ones(3, dtype=np.float32) * i for i, _ in enumerate(docs))

    module = types.ModuleType("fastembed")
    module.TextEmbedding = FakeTextEmbedding  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fastembed", module)
    emb = FastEmbedEmbedder("some/model", batch_size=8, cache_dir=Path("x"))
    assert emb.embed([]).shape == (0, 0)
    assert "init" not in seen
    out = emb.embed(["a", "b"])
    assert out.shape == (2, 3) and out.dtype == np.float32
    assert seen["init"] == ("some/model", "x", None) and seen["batch_size"] == 8
    emb.embed(["c"])  # model reused, not reloaded
