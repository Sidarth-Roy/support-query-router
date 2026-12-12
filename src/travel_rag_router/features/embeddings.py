"""Sentence embeddings with FastEmbed (ADR 0005) and an on-disk cache keyed by data hash."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_CACHE_DIR = Path("data/cache/embeddings")
DEFAULT_MODEL_DIR = Path("models/fastembed")

FloatArray = npt.NDArray[np.float32]


class Embedder(Protocol):
    model_name: str

    def embed(self, texts: Sequence[str]) -> FloatArray: ...


class FastEmbedEmbedder:
    """Wraps fastembed.TextEmbedding; the ONNX model loads on first use."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        *,
        batch_size: int = 64,
        threads: int | None = None,
        cache_dir: Path | None = DEFAULT_MODEL_DIR,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.threads = threads
        self.cache_dir = cache_dir
        self._model: Any = None

    def _load(self) -> Any:
        if self._model is None:
            from fastembed import TextEmbedding

            self._model = TextEmbedding(
                model_name=self.model_name,
                cache_dir=str(self.cache_dir) if self.cache_dir else None,
                threads=self.threads,
            )
        return self._model

    def embed(self, texts: Sequence[str]) -> FloatArray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        vectors = list(self._load().embed(list(texts), batch_size=self.batch_size))
        return np.asarray(vectors, dtype=np.float32)


def texts_hash(model_name: str, texts: Sequence[str]) -> str:
    """SHA-256 over the model name and every text, so any data change gives a new key."""
    digest = hashlib.sha256(model_name.encode("utf-8"))
    for text in texts:
        digest.update(b"\x00")
        digest.update(text.encode("utf-8"))
    return digest.hexdigest()


def cached_embed(
    embedder: Embedder,
    texts: Sequence[str],
    name: str,
    cache_dir: Path = DEFAULT_CACHE_DIR,
) -> FloatArray:
    """Embed `texts`, reusing data/cache/embeddings/<name>-<hash>.npy when it exists."""
    key = texts_hash(embedder.model_name, texts)[:16]
    path = cache_dir / f"{name}-{key}.npy"
    if path.exists():
        cached: FloatArray = np.load(path)
        if cached.shape[0] == len(texts):
            return cached
    vectors = embedder.embed(texts)
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, vectors)
    tmp.replace(path)
    return vectors
