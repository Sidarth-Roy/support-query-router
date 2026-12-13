"""Load and validate the routing taxonomy (SPEC section 4, R4.1, ADR 0011).

The default pipeline expects 11 topics over the 77 Banking77 intents plus the reserved label
`OUT_OF_SCOPE`; the legacy airline taxonomy passes its own counts (33 intents, no reserved label).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from support_query_router.data.config import TAXONOMY_PATH, read_yaml

EXPECTED_TOPICS = 11
EXPECTED_INTENTS = 77
OUT_OF_SCOPE = "OUT_OF_SCOPE"


class TaxonomyError(ValueError):
    """The taxonomy file or the dataset's intents break SPEC R4.1 / R4.3."""


@dataclass(frozen=True)
class Taxonomy:
    topics: tuple[str, ...]
    intent_to_topic: dict[str, str]
    out_of_scope: str | None = None  # reserved non-topic label (SPEC R4.1, R4.2)

    @property
    def labels(self) -> tuple[str, ...]:
        """Every label a classifier may output: the topics, then the reserved label if any."""
        return self.topics + ((self.out_of_scope,) if self.out_of_scope else ())

    @property
    def intents(self) -> tuple[str, ...]:
        return tuple(sorted(self.intent_to_topic))

    def topic_of(self, intent: str) -> str:
        try:
            return self.intent_to_topic[intent]
        except KeyError:
            raise TaxonomyError(f"intent {intent!r} is not in the taxonomy") from None

    def check_dataset_intents(self, observed: Iterable[str]) -> None:
        """Fail if the dataset's intents differ from the taxonomy (SPEC R4.3)."""
        seen = set(observed)
        known = set(self.intent_to_topic)
        if seen != known:
            raise TaxonomyError(
                "dataset intents differ from configs/taxonomy.yaml: "
                f"only in dataset {sorted(seen - known)}, only in taxonomy {sorted(known - seen)}"
            )


def parse_taxonomy(
    raw: Any,
    expected_topics: int = EXPECTED_TOPICS,
    expected_intents: int = EXPECTED_INTENTS,
) -> Taxonomy:
    """Build a Taxonomy from parsed YAML, failing loudly on any rule break."""
    if not isinstance(raw, dict) or not isinstance(raw.get("topics"), list):
        raise TaxonomyError("taxonomy must be a mapping with a 'topics' list")
    reserved = raw.get("out_of_scope")
    if reserved is not None and (not isinstance(reserved, str) or not reserved):
        raise TaxonomyError(f"out_of_scope must be a non-empty string: {reserved!r}")
    topics: list[str] = []
    pairs: list[tuple[str, str]] = []
    for entry in raw["topics"]:
        if not isinstance(entry, dict) or set(entry) != {"name", "intents"}:
            raise TaxonomyError(f"each topic needs exactly 'name' and 'intents': {entry!r}")
        name, intents = entry["name"], entry["intents"]
        if not isinstance(name, str) or not name:
            raise TaxonomyError(f"topic name must be a non-empty string: {name!r}")
        if not isinstance(intents, list) or not intents:
            raise TaxonomyError(f"topic {name} has no intents")
        if not all(isinstance(intent, str) and intent for intent in intents):
            raise TaxonomyError(f"topic {name} has a non-string or empty intent")
        topics.append(name)
        pairs.extend((intent, name) for intent in intents)

    duplicate_topics = sorted(t for t, n in Counter(topics).items() if n > 1)
    if duplicate_topics:
        raise TaxonomyError(f"topics listed more than once: {duplicate_topics}")
    duplicate_intents = sorted(i for i, n in Counter(i for i, _ in pairs).items() if n > 1)
    if duplicate_intents:
        raise TaxonomyError(f"intents mapped more than once: {duplicate_intents}")
    if len(topics) != expected_topics:
        raise TaxonomyError(f"expected {expected_topics} topics, found {len(topics)}")
    if len(pairs) != expected_intents:
        raise TaxonomyError(f"expected {expected_intents} intents, found {len(pairs)}")
    if reserved is not None and (reserved in topics or reserved in dict(pairs)):
        raise TaxonomyError(f"reserved label {reserved!r} is also a topic or an intent")
    return Taxonomy(topics=tuple(topics), intent_to_topic=dict(pairs), out_of_scope=reserved)


def load_taxonomy(
    path: Path = TAXONOMY_PATH,
    expected_topics: int = EXPECTED_TOPICS,
    expected_intents: int = EXPECTED_INTENTS,
) -> Taxonomy:
    return parse_taxonomy(read_yaml(path), expected_topics, expected_intents)
