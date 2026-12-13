"""End-to-end run of every legacy airline pipeline stage on small synthetic fixtures (no network).

The airline pipeline moved to pipelines/airline_v1/ in SPEC v1.1 (ADR 0014); these tests keep
it runnable. The default Banking77 pipeline is tested in test_data_cli_b77.py.
"""

import hashlib
import shutil
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import yaml

from support_query_router.data import sources
from support_query_router.data.airline_v1 import cli
from support_query_router.data.normalise import normalise_text
from support_query_router.data.schemas import SchemaViolation
from support_query_router.data.taxonomy import load_taxonomy

REPO = Path(__file__).resolve().parents[2]
FIXTURES = REPO / "tests" / "fixtures" / "data"
AIRLINE = REPO / "pipelines" / "airline_v1"
AIRLINE_INTENTS = 33
WORDS = [
    "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india",
    "juliet", "kilo", "lima", "mike", "november", "oscar", "papa", "quebec", "romeo",
]  # fmt: skip
TAIL = " for my upcoming journey to the coast next week"
N_PER_INTENT = 22  # StratifiedGroupKFold needs at least 20 groups per intent


def _code(k: int) -> str:
    return f"{WORDS[k % 18]} {k} with ref {WORDS[(k * 5) % 18]}"


def _bitext() -> pd.DataFrame:
    taxonomy = load_taxonomy(AIRLINE / "taxonomy.yaml", expected_intents=AIRLINE_INTENTS)
    rows: list[dict[str, str]] = []
    for intent in taxonomy.intents:
        words = intent.replace("_", " ")
        for k in range(N_PER_INTENT):
            text = f"please help me {words} code {_code(k)}{TAIL}"
            rows.append({"instruction": text, "intent": intent})
        base = f"please help me {words} code {_code(0)}{TAIL}"
        rows.append({"instruction": base.title() + "!", "intent": intent})  # exact duplicate
        rows.append({"instruction": base + " ok", "intent": intent})  # near-duplicate
    rows.append({"instruction": "The original instruction", "intent": "book_trip"})
    rows.append({"instruction": "The original instruction", "intent": "choose_seat"})
    rows.append({"instruction": "check_trip_prices", "intent": "check_trip_prices"})
    df = pd.DataFrame(rows)
    df["category"] = df["intent"].map(taxonomy.intent_to_topic)
    df["tags"] = "B"
    df["response"] = "ok"
    return df


def _clinc(split: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for label in range(17):
        for k in range(4):
            rows.append(
                {
                    "text": f"{split} clinc question {label} variant {WORDS[k]} {WORDS[label]}",
                    "intent": label,
                }
            )
    for k in range(N_PER_INTENT):  # copies of Bitext check_in texts; train copies are removed
        text = f"please help me check in code {_code(k)}{TAIL}"
        rows.append({"text": text, "intent": 0})
    return pd.DataFrame(rows)


def _tweets() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    reasons = ["Lost Luggage", "Flight Booking Problems", "Late Flight", None, "Bad Flight"]
    for i in range(100):
        reason = reasons[i % len(reasons)]
        text = f"@air my issue {WORDS[i % 18]} {WORDS[(i // 18) % 18]} number {i} http://t.co/{i}"
        rows.append(
            {"tweet_id": str(1000 + i), "negativereason": reason, "text": text, "airline": "x"}
        )
    return pd.DataFrame(rows)


def _write_sources(raw: Path) -> dict[str, Path]:
    raw.mkdir(parents=True)
    paths = {
        "bitext": raw / "bitext.csv",
        "clinc_readme": raw / "clinc_readme.md",
        "clinc_validation": raw / "clinc_validation.parquet",
        "clinc_test": raw / "clinc_test.parquet",
        "tweets": raw / "tweets.csv",
    }
    _bitext().to_csv(paths["bitext"], index=False)
    shutil.copy(FIXTURES / "clinc_readme.md", paths["clinc_readme"])
    _clinc("validation").to_parquet(paths["clinc_validation"], index=False)
    _clinc("test").to_parquet(paths["clinc_test"], index=False)
    _tweets().to_csv(paths["tweets"], index=False)
    return paths


def _params(paths: dict[str, Path]) -> dict[str, Any]:
    params: dict[str, Any] = yaml.safe_load((AIRLINE / "params.yaml").read_text(encoding="utf-8"))
    files = {
        "bitext": "b.csv",
        "clinc_readme": "README.md",
        "clinc_validation": "v.parquet",
        "clinc_test": "t.parquet",
        "tweets": "Tweets.csv",
    }
    params["sources"] = {
        key: {
            "repo": "fixture/ds",
            "revision": "0" * 40,
            "file": files[key],
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "licence": "fixture",
        }
        for key, path in paths.items()
    }
    params["eval_sets"]["realworld_test_min_rows"] = 1000  # forces a FAIL line in the report
    return params


@pytest.fixture
def workdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    shutil.copytree(AIRLINE, tmp_path / "pipelines" / "airline_v1")
    paths = _write_sources(tmp_path / "data" / "airline_v1" / "raw")
    params_path = tmp_path / "pipelines" / "airline_v1" / "params.yaml"
    params_path.write_text(yaml.safe_dump(_params(paths)), encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    def no_network(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("unit tests must not touch the network")

    monkeypatch.setattr(sources.urllib.request, "urlopen", no_network)
    return tmp_path


def _run_all() -> None:
    for stage in cli.STAGES:
        assert cli.main([stage]) == 0


def test_pipeline_end_to_end(workdir: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _run_all()
    out = capsys.readouterr().out
    assert "leakage check passed" in out

    stats = pd.read_json(workdir / "data/airline_v1/interim/bitext_dedupe_stats.json", typ="series")
    assert stats["exact_duplicates_dropped"] == 33
    assert stats["label_conflict_rows_dropped"] == 2
    assert stats["intent_name_texts_dropped"] == 1

    parts = {
        name: pd.read_parquet(workdir / f"data/airline_v1/processed/{name}.parquet")
        for name in ("bitext_train", "bitext_val", "bitext_test")
    }
    every = pd.concat(parts.values())
    assert every["id"].is_unique
    airline = load_taxonomy(AIRLINE / "taxonomy.yaml", expected_intents=AIRLINE_INTENTS)
    assert set(every["topic"]) == set(airline.topics)
    assert every.groupby("cluster_id")["split"].nunique().max() == 1
    near_dup = every[every["text"].str.endswith("ok")]
    assert all(c in set(every["id"]) for c in near_dup["cluster_id"])  # clustered with a kept row

    rw_test = pd.read_parquet(workdir / "data/airline_v1/processed/realworld_test.parquet")
    rw_dev = pd.read_parquet(workdir / "data/airline_v1/processed/realworld_dev.parquet")
    oos_dev = pd.read_parquet(workdir / "data/airline_v1/processed/oos_dev.parquet")
    jury = pd.read_parquet(workdir / "data/airline_v1/interim/jury_queue.parquet")
    assert list(rw_test.columns) == cli.EVAL_COLUMNS
    assert set(rw_test["source"]) == {"clinc150", "tweets"}
    assert set(rw_dev["topic"]) == {"BAGGAGE", "FLIGHT"}
    assert oos_dev["topic"].isna().all()
    assert set(jury["original_label"]) == {"Late Flight"}
    assert set(jury["split"]) == {"realworld_dev", "realworld_test"}
    all_eval = pd.concat([rw_test, rw_dev, oos_dev])
    assert not set(all_eval["text"].map(normalise_text)) & set(parts["bitext_train"]["text_norm"])

    split_report = (workdir / "reports/data/airline_v1/bitext_split_report.md").read_text(
        encoding="utf-8"
    )
    assert "leakage check passed" in split_report
    coverage = (workdir / "reports/data/airline_v1/realworld_coverage.md").read_text(
        encoding="utf-8"
    )
    assert "| realworld_test |" in coverage and "FAIL" in coverage and "PASS" in coverage
    assert "CONTACT (0)" in coverage  # topic listed as not measured
    dropped = next(line for line in coverage.splitlines() if "clinc rows equal to bitext" in line)
    assert int(dropped.split("|")[2]) > 0


def test_pipeline_is_deterministic(workdir: Path) -> None:
    _run_all()
    outputs = sorted((workdir / "data").rglob("*.parquet")) + sorted(
        (workdir / "reports").rglob("*.md")
    )
    first = {p: p.read_bytes() for p in outputs}
    _run_all()
    assert {p: p.read_bytes() for p in outputs} == first


def test_map_taxonomy_fails_on_unknown_intent(workdir: Path) -> None:
    raw = pd.read_csv(workdir / "data/airline_v1/raw/bitext.csv")
    raw.loc[0, "intent"] = "teleport"
    raw.to_csv(workdir / "data/airline_v1/raw/bitext.csv", index=False)
    with pytest.raises(ValueError, match="only in dataset \\['teleport'\\]"):
        cli.main(["map_taxonomy"])


def test_map_taxonomy_fails_with_row_ids_on_long_text(workdir: Path) -> None:
    raw = pd.read_csv(workdir / "data/airline_v1/raw/bitext.csv")
    raw.loc[3, "instruction"] = "x" * 600
    raw.to_csv(workdir / "data/airline_v1/raw/bitext.csv", index=False)
    with pytest.raises(SchemaViolation, match=r"text_max_512_chars.*bitext-00003"):
        cli.main(["map_taxonomy"])
