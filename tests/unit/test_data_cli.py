"""End-to-end run of every pipeline stage on small synthetic fixtures (no network)."""

import hashlib
import shutil
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import yaml

from travel_rag_router.data import cli, sources
from travel_rag_router.data.schemas import SchemaViolation
from travel_rag_router.data.taxonomy import load_taxonomy

REPO = Path(__file__).resolve().parents[2]
WORDS = [
    "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india",
    "juliet", "kilo", "lima", "mike", "november", "oscar", "papa", "quebec", "romeo",
]  # fmt: skip
TAIL = " for my upcoming journey to the coast next week"
N_PER_INTENT = 22  # StratifiedGroupKFold needs at least 20 groups per intent


def _code(k: int) -> str:
    return f"{WORDS[k % 18]} {k} with ref {WORDS[(k * 5) % 18]}"


def _bitext() -> pd.DataFrame:
    taxonomy = load_taxonomy(REPO / "configs" / "taxonomy.yaml")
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


def _write_sources(raw: Path) -> dict[str, Path]:
    raw.mkdir(parents=True)
    paths = {
        "bitext": raw / "bitext.csv",
    }
    _bitext().to_csv(paths["bitext"], index=False)
    return paths


def _params(paths: dict[str, Path]) -> dict[str, Any]:
    params: dict[str, Any] = yaml.safe_load((REPO / "params.yaml").read_text(encoding="utf-8"))
    files = {
        "bitext": "b.csv",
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
    return params


@pytest.fixture
def workdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    shutil.copytree(REPO / "configs", tmp_path / "configs")
    paths = _write_sources(tmp_path / "data" / "raw")
    (tmp_path / "params.yaml").write_text(yaml.safe_dump(_params(paths)), encoding="utf-8")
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

    stats = pd.read_json(workdir / "data/interim/bitext_dedupe_stats.json", typ="series")
    assert stats["exact_duplicates_dropped"] == 33
    assert stats["label_conflict_rows_dropped"] == 2
    assert stats["intent_name_texts_dropped"] == 1

    parts = {
        name: pd.read_parquet(workdir / f"data/processed/{name}.parquet")
        for name in ("bitext_train", "bitext_val", "bitext_test")
    }
    every = pd.concat(parts.values())
    assert every["id"].is_unique
    assert set(every["topic"]) == set(load_taxonomy().topics)
    assert every.groupby("cluster_id")["split"].nunique().max() == 1
    near_dup = every[every["text"].str.endswith("ok")]
    assert all(c in set(every["id"]) for c in near_dup["cluster_id"])  # clustered with a kept row

    split_report = (workdir / "reports/data/bitext_split_report.md").read_text(encoding="utf-8")
    assert "leakage check passed" in split_report


def test_pipeline_is_deterministic(workdir: Path) -> None:
    _run_all()
    outputs = sorted((workdir / "data").rglob("*.parquet")) + sorted(
        (workdir / "reports").rglob("*.md")
    )
    first = {p: p.read_bytes() for p in outputs}
    _run_all()
    assert {p: p.read_bytes() for p in outputs} == first


def test_map_taxonomy_fails_on_unknown_intent(workdir: Path) -> None:
    raw = pd.read_csv(workdir / "data/raw/bitext.csv")
    raw.loc[0, "intent"] = "teleport"
    raw.to_csv(workdir / "data/raw/bitext.csv", index=False)
    with pytest.raises(ValueError, match="only in dataset \\['teleport'\\]"):
        cli.main(["map_taxonomy"])


def test_map_taxonomy_fails_with_row_ids_on_long_text(workdir: Path) -> None:
    raw = pd.read_csv(workdir / "data/raw/bitext.csv")
    raw.loc[3, "instruction"] = "x" * 600
    raw.to_csv(workdir / "data/raw/bitext.csv", index=False)
    with pytest.raises(SchemaViolation, match=r"text_max_512_chars.*bitext-00003"):
        cli.main(["map_taxonomy"])
