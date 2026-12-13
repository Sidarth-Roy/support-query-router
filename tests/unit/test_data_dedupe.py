import pandas as pd

from support_query_router.data.config import DedupeParams
from support_query_router.data.dedupe import (
    build_index,
    cluster_labels,
    cross_group_pairs,
    drop_label_conflicts,
    exact_dedupe,
    word_shingles,
)

PARAMS = DedupeParams(lsh_threshold=0.9, num_perm=128, shingle_size=3)


def test_word_shingles_and_short_text_fallback() -> None:
    assert word_shingles("a b c d", 3) == {"a b c", "b c d"}
    assert word_shingles("hi there", 3) == {"hi", "there"}
    assert word_shingles("", 3) == {""}


def test_exact_dedupe_keeps_first_in_order() -> None:
    df = pd.DataFrame({"id": ["x", "y", "z", "w"], "text_norm": ["a", "b", "a", "a"]})
    out, dropped = exact_dedupe(df)
    assert dropped == 2
    assert out["id"].tolist() == ["x", "y"]


LONG = (
    "i would like to know my checked baggage allowance for the flight to madrid next week "
    "because i am travelling with my family and we have two large suitcases and a pram"
)


def test_near_duplicates_share_a_cluster() -> None:
    texts = [
        LONG,
        "where can i print my boarding pass for tomorrow",
        LONG + " thanks",  # near-duplicate of row 0 (Jaccard ~0.94)
        "how do i talk to a human agent",
        LONG + " thanks a lot",  # chained to rows 0 and 2
    ]
    ids = ["r0", "r1", "r2", "r3", "r4"]
    index = build_index(texts, PARAMS, seed=42)
    labels = cluster_labels(index, ids)
    assert labels == ["r0", "r1", "r0", "r3", "r0"]
    assert (0, 2) in index.pairs()
    assert index.neighbours(1) == []
    assert cross_group_pairs(index, ["a", "a", "a", "b", "a"]) == []
    assert (0, 2) in cross_group_pairs(index, ["a", "a", "b", "b", "a"])


def test_index_is_deterministic() -> None:
    texts = [LONG, LONG + " now", "completely different words in this one sentence"]
    first = build_index(texts, PARAMS, seed=42)
    second = build_index(texts, PARAMS, seed=42)
    assert first.pairs() == second.pairs()
    assert all(
        (a.hashvalues == b.hashvalues).all()
        for a, b in zip(first.minhashes, second.minhashes, strict=True)
    )


def test_drop_label_conflicts_drops_whole_group() -> None:
    df = pd.DataFrame(
        {
            "text_norm": ["the original instruction", "x", "the original instruction", "x"],
            "topic": ["FLIGHT", "SEAT", "TRIP", "SEAT"],
        }
    )
    out, dropped = drop_label_conflicts(df)
    assert dropped == 2
    assert out["text_norm"].tolist() == ["x", "x"]
