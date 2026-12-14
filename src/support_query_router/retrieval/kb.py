"""Load the Northwind Bank knowledge base and run the automated quality checks (SPEC R7.1, R7.2)."""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import yaml  # type: ignore[import-untyped]

KB_DIR = Path("kb")
QUESTIONS_PATH = KB_DIR / "questions.jsonl"
MIN_WORDS, MAX_WORDS = 80, 250
MIN_QUESTIONS, MAX_QUESTIONS = 3, 5
FRONT_MATTER_KEYS = {"id", "topic", "title", "version"}

# Real banks and money apps that must never appear: the KB is about a fictional bank.
# Matched case-sensitively as whole words, so "purchase" or "otherwise" do not trip it.
BANNED_NAMES = (
    "American Express",
    "Bank of America",
    "Barclays",
    "Capital One",
    "Chase",
    "Citi",
    "Citibank",
    "Goldman Sachs",
    "HSBC",
    "Halifax",
    "Lloyds",
    "Metro Bank",
    "Monzo",
    "N26",
    "NatWest",
    "Nationwide",
    "Revolut",
    "Santander",
    "Starling",
    "TransferWise",
    "Wells Fargo",
    "Wise",
)
_BANNED = re.compile(r"\b(" + "|".join(re.escape(n) for n in BANNED_NAMES) + r")\b")


class KbError(ValueError):
    """A KB file cannot be parsed."""


@dataclass(frozen=True)
class Chunk:
    id: str
    topic: str
    title: str
    version: int
    body: str
    path: Path

    @property
    def words(self) -> int:
        return len(self.body.split())


def parse_chunk(path: Path) -> Chunk:
    """Read one Markdown chunk: a `---` YAML front matter block, then the body."""
    text = path.read_text(encoding="utf-8")
    parts = text.split("---\n", 2)
    if len(parts) != 3 or parts[0]:
        raise KbError(f"{path}: missing '---' front matter block")
    try:
        meta = yaml.safe_load(parts[1])
    except yaml.YAMLError as exc:
        raise KbError(f"{path}: front matter is not valid YAML") from exc
    if not isinstance(meta, dict) or set(meta) != FRONT_MATTER_KEYS:
        raise KbError(f"{path}: front matter must have exactly {sorted(FRONT_MATTER_KEYS)}")
    for key in ("id", "topic", "title"):
        if not isinstance(meta[key], str) or not meta[key].strip():
            raise KbError(f"{path}: '{key}' must be a non-empty string")
    if not isinstance(meta["version"], int) or meta["version"] < 1:
        raise KbError(f"{path}: 'version' must be a positive integer")
    return Chunk(meta["id"], meta["topic"], meta["title"], meta["version"], parts[2].strip(), path)


def chunk_paths(root: Path = KB_DIR) -> list[Path]:
    return sorted(root.glob("*/*.md"))


def check_chunks(paths: Iterable[Path], topics: Iterable[str]) -> tuple[list[Chunk], list[str]]:
    """Return the parsed chunks and a list of R7.2 rule breaks (empty when the KB is clean)."""
    known = set(topics)
    chunks: list[Chunk] = []
    errors: list[str] = []
    for path in paths:
        try:
            chunk = parse_chunk(path)
        except KbError as exc:
            errors.append(str(exc))
            continue
        chunks.append(chunk)
        if chunk.topic not in known:
            errors.append(f"{path}: topic {chunk.topic!r} is not in the taxonomy")
        elif path.parent.name != chunk.topic:
            errors.append(f"{path}: topic {chunk.topic} does not match folder {path.parent.name}")
        if not MIN_WORDS <= chunk.words <= MAX_WORDS:
            errors.append(f"{path}: {chunk.words} words, expected {MIN_WORDS}-{MAX_WORDS}")
        names = sorted(set(_BANNED.findall(f"{chunk.title}\n{chunk.body}")))
        if names:
            errors.append(f"{path}: banned names {names}")
    duplicates = sorted(i for i, n in Counter(c.id for c in chunks).items() if n > 1)
    if duplicates:
        errors.append(f"duplicate chunk ids: {duplicates}")
    return chunks, errors


def check_questions(path: Path, chunk_ids: Iterable[str]) -> list[str]:
    """Every question names a known chunk, and every chunk has 3-5 questions (R7.4a)."""
    ids = set(chunk_ids)
    counts: Counter[str] = Counter()
    errors: list[str] = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        row = json.loads(line)
        if row.get("chunk_id") not in ids or not str(row.get("question", "")).strip():
            errors.append(f"{path}:{n}: unknown chunk id or empty question")
        counts[row.get("chunk_id")] += 1
    for chunk_id in sorted(ids):
        if not MIN_QUESTIONS <= counts[chunk_id] <= MAX_QUESTIONS:
            errors.append(f"{chunk_id}: {counts[chunk_id]} questions, expected 3-5")
    return errors
