from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from support_query_router.data.config import read_yaml
from support_query_router.data.realworld import (
    ClincLabelMap,
    LabelMapError,
    TweetLabelMap,
    clinc_rows,
    parse_class_label_names,
    tweet_candidates,
)
from support_query_router.data.taxonomy import load_taxonomy

REPO = Path(__file__).resolve().parents[2]
FIXTURES = REPO / "tests" / "fixtures" / "data"
AIRLINE = REPO / "pipelines" / "airline_v1"
TAXONOMY = load_taxonomy(AIRLINE / "taxonomy.yaml", expected_intents=33)
README = (FIXTURES / "clinc_readme.md").read_text(encoding="utf-8")
NAMES = parse_class_label_names(README, "plus")


def _clinc_map() -> ClincLabelMap:
    return ClincLabelMap.parse(read_yaml(AIRLINE / "label_maps/clinc.yaml"), TAXONOMY, NAMES)


def _tweet_map() -> TweetLabelMap:
    return TweetLabelMap.parse(read_yaml(AIRLINE / "label_maps/tweets.yaml"), TAXONOMY)


def test_parse_class_label_names_reads_the_requested_config() -> None:
    assert NAMES[0] == "book_flight"
    assert NAMES[4] == "oos"
    assert len(NAMES) == 17
    assert parse_class_label_names(README, "small") == ["weather"]


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("no front matter", "no YAML front matter"),
        ("---\ndataset_info: []\n---\n", "no class_label feature"),
        (
            "---\ndataset_info:\n  config_name: plus\n  features:\n  - name: intent\n"
            "    dtype:\n      class_label:\n        names:\n          '1': x\n---\n",
            "not 0..n-1",
        ),
    ],
)
def test_parse_class_label_names_failures(text: str, message: str) -> None:
    with pytest.raises(LabelMapError, match=message):
        parse_class_label_names(text, "plus")


def test_repo_label_maps_are_valid() -> None:
    clinc = _clinc_map()
    assert clinc.to_topic["lost_luggage"] == "BAGGAGE"
    assert "oos" in clinc.oos
    tweets = _tweet_map()
    assert tweets.bucket("Lost Luggage") == "map"
    assert tweets.bucket("Late Flight") == "ambiguous"
    assert tweets.bucket(None) == "excluded"
    with pytest.raises(LabelMapError, match="in no bucket"):
        tweets.bucket("Rude Pilot")


def _raw_clinc() -> dict[str, Any]:
    return {"source": "clinc150", "map": {"book_flight": "FLIGHT"}, "oos": ["oos"]}


def test_clinc_label_map_rejections() -> None:
    raw = _raw_clinc()
    raw["map"]["book_flight"] = "NOT_A_TOPIC"
    with pytest.raises(LabelMapError, match="topics not in the taxonomy"):
        ClincLabelMap.parse(raw, TAXONOMY, NAMES)
    raw = _raw_clinc()
    raw["oos"].append("book_flight")
    with pytest.raises(LabelMapError, match="both mapped and oos"):
        ClincLabelMap.parse(raw, TAXONOMY, NAMES)
    raw = _raw_clinc()
    raw["oos"].append("typo_intent")
    with pytest.raises(LabelMapError, match=r"not in the dataset card: \['typo_intent'\]"):
        ClincLabelMap.parse(raw, TAXONOMY, NAMES)
    with pytest.raises(LabelMapError, match="exactly"):
        ClincLabelMap.parse({"map": {}}, TAXONOMY, NAMES)


def test_tweet_label_map_rejections() -> None:
    raw = {"source": "t", "map": {"A": "BAGGAGE"}, "ambiguous": ["A"], "excluded": [None]}
    with pytest.raises(LabelMapError, match="more than one bucket"):
        TweetLabelMap.parse(raw, TAXONOMY)
    with pytest.raises(LabelMapError, match="exactly"):
        TweetLabelMap.parse({"map": {}}, TAXONOMY)


def test_clinc_rows_routes_mapped_oos_and_excluded() -> None:
    df = pd.DataFrame(
        {
            "text": [
                "book me a flight",
                "is my  flight late",
                "what plug in uk",
                "weather?",
                "zzz",
            ],
            "intent": [0, 1, 6, 16, 4],
        }
    )
    out = clinc_rows(df, NAMES, _clinc_map(), "validation")
    assert out["id"].tolist() == [
        "clinc-validation-00000",
        "clinc-validation-00001",
        "clinc-validation-00002",
        "clinc-validation-00004",
    ]
    assert out["split"].tolist() == ["realworld_dev", "realworld_dev", "oos_dev", "oos_dev"]
    assert out["topic"].tolist()[:2] == ["FLIGHT", "FLIGHT"]
    assert out["topic"].isna().tolist()[2:] == [True, True]
    assert out["text"][1] == "is my flight late"
    assert set(out["label_source"]) == {"dataset_map"}
    test = clinc_rows(df.head(1), NAMES, _clinc_map(), "test")
    assert test["split"].tolist() == ["realworld_test"]


def test_tweet_candidates_cleans_deconflicts_and_buckets() -> None:
    nan = float("nan")
    df = pd.DataFrame(
        {
            "tweet_id": ["1", "2", "2", "3", "3", "4", "5", "6", "7"],
            "negativereason": [
                "Lost Luggage",
                "Late Flight",
                "Lost Luggage",  # same id, different reason -> both dropped
                "Flight Booking Problems",
                "Flight Booking Problems",  # repeated row -> second dropped
                nan,  # excluded
                "Damaged Luggage",
                "Cancelled Flight",
                "Lost Luggage",
            ],
            "text": [
                "@united where is my bag &amp; suitcase http://t.co/x",
                "late again",
                "late again",
                "@delta cannot book my seat online",
                "@delta cannot book my seat online",
                "thanks!",
                "@jetblue broken",  # under 3 words after cleaning
                "my flight got cancelled today",
                "lost   my bag",
            ],
        }
    )
    cand = tweet_candidates(df, _tweet_map(), max_chars=512, min_words=3)
    rows = cand.rows
    assert rows["id"].tolist() == ["tweet-1", "tweet-3", "tweet-6", "tweet-7"]
    assert rows["text"].tolist()[0] == "where is my bag & suitcase"
    assert rows["topic"].tolist()[:2] == ["BAGGAGE", "FLIGHT"]
    assert rows["topic"].isna().tolist()[2] is True
    assert rows["bucket"].tolist() == ["map", "map", "ambiguous", "map"]
    assert cand.stats == {
        "tweets_in_file": 9,
        "tweets_ids_with_conflicting_reasons_dropped": 1,
        "tweets_repeated_rows_dropped": 1,
        "tweets_excluded_by_label_map": 1,
        "tweets_under_3_words_dropped": 1,
    }
