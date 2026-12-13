from pathlib import Path
from typing import Any

import pytest

from support_query_router.data.taxonomy import (
    TaxonomyError,
    load_taxonomy,
    parse_taxonomy,
)

REPO = Path(__file__).resolve().parents[2]


def _small() -> dict[str, Any]:
    return {
        "topics": [
            {"name": "A", "intents": ["a1", "a2"]},
            {"name": "B", "intents": ["b1"]},
        ]
    }


def test_repo_taxonomy_has_11_topics_and_33_intents() -> None:
    """The legacy airline taxonomy (moved to pipelines/airline_v1/ in SPEC v1.1)."""
    taxonomy = load_taxonomy(REPO / "pipelines/airline_v1/taxonomy.yaml", expected_intents=33)
    assert len(taxonomy.topics) == 11
    assert len(taxonomy.intents) == 33
    assert taxonomy.topic_of("check_trip_prices") == "PRICES"
    assert taxonomy.topic_of("human_agent") == "CONTACT"


def test_small_taxonomy_parses_with_custom_counts() -> None:
    taxonomy = parse_taxonomy(_small(), expected_topics=2, expected_intents=3)
    assert taxonomy.topics == ("A", "B")
    assert taxonomy.intents == ("a1", "a2", "b1")


def test_wrong_topic_count_fails() -> None:
    with pytest.raises(TaxonomyError, match="expected 11 topics, found 2"):
        parse_taxonomy(_small())


def test_wrong_intent_count_fails() -> None:
    with pytest.raises(TaxonomyError, match="expected 4 intents, found 3"):
        parse_taxonomy(_small(), expected_topics=2, expected_intents=4)


def test_intent_mapped_twice_fails() -> None:
    raw = _small()
    raw["topics"][1]["intents"].append("a1")
    with pytest.raises(TaxonomyError, match=r"intents mapped more than once: \['a1'\]"):
        parse_taxonomy(raw, expected_topics=2, expected_intents=4)


def test_duplicate_topic_fails() -> None:
    raw = _small()
    raw["topics"].append({"name": "A", "intents": ["c1"]})
    with pytest.raises(TaxonomyError, match="topics listed more than once"):
        parse_taxonomy(raw, expected_topics=3, expected_intents=4)


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        (None, "mapping with a 'topics' list"),
        ({"topics": [{"name": "A"}]}, "exactly 'name' and 'intents'"),
        ({"topics": [{"name": "", "intents": ["x"]}]}, "non-empty string"),
        ({"topics": [{"name": "A", "intents": []}]}, "has no intents"),
        ({"topics": [{"name": "A", "intents": ["", 3]}]}, "non-string or empty intent"),
    ],
)
def test_malformed_taxonomy_fails(raw: Any, message: str) -> None:
    with pytest.raises(TaxonomyError, match=message):
        parse_taxonomy(raw, expected_topics=1, expected_intents=1)


def test_unknown_intent_and_dataset_mismatch() -> None:
    taxonomy = parse_taxonomy(_small(), expected_topics=2, expected_intents=3)
    with pytest.raises(TaxonomyError, match="not in the taxonomy"):
        taxonomy.topic_of("zzz")
    taxonomy.check_dataset_intents(["a1", "a2", "b1", "a1"])
    with pytest.raises(
        TaxonomyError, match=r"only in dataset \['new'\], only in taxonomy \['b1'\]"
    ):
        taxonomy.check_dataset_intents(["a1", "a2", "new"])


def _spec_section_4_table() -> dict[str, list[str]]:
    """Topic -> intents, parsed from the SPEC.md section 4 table (the source of truth)."""
    text = (REPO / "SPEC.md").read_text(encoding="utf-8")
    section = text.split("## 4. Topic taxonomy", 1)[1].split("## 5.", 1)[0]
    table: dict[str, list[str]] = {}
    for line in section.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 2 and cells[0].isupper() and cells[0] != "TOPIC":
            table[cells[0]] = [i.strip() for i in cells[1].split(",")]
    return table


def test_repo_taxonomy_is_spec_v11_banking77() -> None:
    """R4.1: 77 intents, 11 topics, each intent once, plus the reserved OUT_OF_SCOPE label."""
    taxonomy = load_taxonomy(REPO / "configs" / "taxonomy.yaml")
    assert len(taxonomy.topics) == 11
    assert len(taxonomy.intents) == 77
    assert taxonomy.out_of_scope == "OUT_OF_SCOPE"
    assert taxonomy.labels == (*taxonomy.topics, "OUT_OF_SCOPE")
    assert taxonomy.topic_of("topping_up_by_card") == "TOP_UP"
    assert taxonomy.topic_of("transaction_charged_twice") == "CARD_PAYMENTS"
    assert taxonomy.topic_of("Refund_not_showing_up") == "REFUNDS"
    assert taxonomy.topic_of("reverted_card_payment?") == "CARD_PAYMENTS"


def test_repo_taxonomy_matches_the_spec_table_exactly() -> None:
    spec = _spec_section_4_table()
    taxonomy = load_taxonomy(REPO / "configs" / "taxonomy.yaml")
    assert sorted(spec) == sorted(taxonomy.topics)
    for topic, intents in spec.items():
        assert sorted(intents) == sorted(
            i for i, t in taxonomy.intent_to_topic.items() if t == topic
        ), topic


def test_reserved_label_rules() -> None:
    raw = _small() | {"out_of_scope": "NONE"}
    taxonomy = parse_taxonomy(raw, expected_topics=2, expected_intents=3)
    assert taxonomy.labels == ("A", "B", "NONE")
    assert parse_taxonomy(_small(), 2, 3).labels == ("A", "B")
    with pytest.raises(TaxonomyError, match="also a topic or an intent"):
        parse_taxonomy(_small() | {"out_of_scope": "A"}, 2, 3)
    with pytest.raises(TaxonomyError, match="non-empty string"):
        parse_taxonomy(_small() | {"out_of_scope": ""}, 2, 3)
