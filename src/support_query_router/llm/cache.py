"""Disk cache for LLM answers keyed by (model, prompt version, text hash) (SPEC R5.9).

One small JSON file per key, so an interrupted run resumes where it stopped. The query text
itself is not stored, only its sha256.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

DEFAULT_CACHE_DIR = Path("data/cache/llm")


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class DiskCache:
    def __init__(self, root: Path = DEFAULT_CACHE_DIR) -> None:
        self.root = root

    def _path(self, model: str, prompt_version: str, text: str) -> Path:
        key = hashlib.sha256(f"{model}\n{prompt_version}\n{text_hash(text)}".encode()).hexdigest()
        return self.root / key[:2] / f"{key}.json"

    def get(self, model: str, prompt_version: str, text: str) -> dict[str, Any] | None:
        path = self._path(model, prompt_version, text)
        if not path.is_file():
            return None
        try:
            answer = json.loads(path.read_text(encoding="utf-8"))["answer"]
        except (ValueError, KeyError, TypeError):
            return None  # a half-written file from an interrupted run counts as a miss
        return answer if isinstance(answer, dict) else None

    def put(self, model: str, prompt_version: str, text: str, answer: dict[str, Any]) -> None:
        path = self._path(model, prompt_version, text)
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "model": model,
            "prompt_version": prompt_version,
            "text_sha256": text_hash(text),
            "answer": answer,
        }
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
        os.replace(tmp, path)  # atomic, so readers never see a partial file

    def size(self) -> int:
        return sum(1 for _ in self.root.glob("*/*.json")) if self.root.is_dir() else 0
