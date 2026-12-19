"""The LLM eval harness end to end on synthetic data, with a fake Groq API and a temp MLflow."""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
import pytest

from support_query_router.evaluation import llm_eval
from support_query_router.evaluation.thresholds import load_threshold_entry
from support_query_router.llm.cache import DiskCache
from support_query_router.models import llm
from support_query_router.models.types import OUT_OF_SCOPE, TOPICS
from support_query_router.training.config import FrozenSplitError

FakeGroq = Any  # the fake_groq fixture, see conftest.py


def keyword_answers(texts: list[str]) -> dict[str, Any]:
    """Right with high confidence when the text names its topic, else a confident-ish guess."""
    out = []
    for i, text in enumerate(texts, 1):
        if "skip" in text:
            continue  # the model leaves one id out
        topic = next((t for t in TOPICS if t.lower() in text), None)
        if "weather" in text:
            out.append({"id": i, "topic": OUT_OF_SCOPE, "confidence": 0.9})
        elif topic:
            out.append({"id": i, "topic": topic, "confidence": 0.95})
        else:
            out.append({"id": i, "topic": "TRANSFERS", "confidence": 0.5})
    return {"answers": out}


def _rows(split: str, n: int, oos: bool = False) -> pd.DataFrame:
    if oos:
        rows = [
            {"id": f"{split}-{k}", "text": f"weather {k}", "topic": OUT_OF_SCOPE} for k in range(n)
        ]
    else:
        rows = [
            {"id": f"{split}-{t}-{k}", "text": f"{t.lower()} {split} {k}", "topic": t}
            for t in ("CARD_ORDER", "TOP_UP")
            for k in range(n)
        ]
        rows.append({"id": f"{split}-hard", "text": f"vague {split}", "topic": "REFUNDS"})
    return pd.DataFrame(rows).assign(label_source="dataset_map", source="x")


@pytest.fixture
def data(tmp_path: Path) -> Iterator[Path]:
    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"sqlite:///{(tmp_path / 'mlruns.db').as_posix()}")
    d = tmp_path / "processed"
    d.mkdir()
    _rows("b77_train", 5).to_parquet(d / "b77_train.parquet")
    _rows("realworld_dev", 40).to_parquet(d / "realworld_dev.parquet")
    _rows("realworld_test", 30).to_parquet(d / "realworld_test.parquet")
    _rows("oos_dev", 20, oos=True).to_parquet(d / "oos_dev.parquet")
    _rows("oos_test", 20, oos=True).to_parquet(d / "oos_test.parquet")
    yield tmp_path
    mlflow.set_tracking_uri(previous)


def _opts(tmp: Path, **kw: Any) -> llm_eval.Options:
    return llm_eval.Options(
        data_dir=tmp / "processed",
        cache_dir=tmp / "cache",
        out_dir=tmp / "eval",
        thresholds_path=tmp / "thresholds.yaml",
        artifact_root=tmp / "art",
        fraction=1.0,
        n_bootstrap=20,
        command="llm_eval test",
        **kw,
    )


def test_run_writes_report_threshold_and_mlflow(data: Path, fake_groq: FakeGroq) -> None:
    client, bodies = fake_groq(keyword_answers)
    res = llm_eval.run(_opts(data), client)

    assert res["realworld_test"]["n"] == 61
    assert res["threshold"]["qualified"]
    assert res["routing_test"]["oos"]["routed"] == 0
    assert res["realworld_test"]["routing"]["routed_correct"] == 60
    assert res["meta"]["api_requests"] == len(bodies) > 0
    assert "logreg_v3_full" not in json.loads((data / "eval/llm-v1.json").read_text())
    entry = load_threshold_entry("llm", data / "thresholds.yaml")
    assert entry["calibration"]["method"] == "isotonic"
    assert entry["fitted_on"] == ["realworld_dev", "oos_dev"]
    report = (data / "eval/llm-v1.md").read_text(encoding="utf-8")
    assert res["meta"]["eval_run_id"] in report and "logreg-v3 (full test)" in report
    run = mlflow.get_run(res["meta"]["eval_run_id"])
    assert run.data.params["model"] == llm.MODEL_ID

    llm_eval.run(_opts(data), client)  # rerun: everything comes from the cache
    assert len(bodies) == res["meta"]["api_requests"]


def test_collect_stops_at_budget_and_resumes(data: Path, fake_groq: FakeGroq) -> None:
    client, bodies = fake_groq(keyword_answers)
    clf = llm.LlmClassifier(client, "system", DiskCache(data / "cache"))
    texts = [f"top_up {k}" for k in range(5)] + ["skip me"]
    with pytest.raises(llm_eval.BudgetExhausted):
        llm_eval.collect(clf, texts, llm_eval.Budget(max_requests=1), batch_size=4)
    assert len(bodies) == 1
    out = llm_eval.collect(clf, texts, llm_eval.Budget(), batch_size=4)
    assert len(bodies) == 2
    assert out[-1] == {"error": "no valid answer"}  # skipped id, cached as unanswered
    assert llm_eval.collect(clf, texts, llm_eval.Budget()) == out and len(bodies) == 2


def test_budget_keeps_a_daily_reserve() -> None:
    with pytest.raises(llm_eval.BudgetExhausted, match="left today"):
        llm_eval.Budget(remaining_today=10).check()
    llm_eval.Budget(remaining_today=11).check()  # one above the reserve still runs
    with pytest.raises(llm_eval.BudgetExhausted, match="tokens"):
        llm_eval.Budget(max_tokens=5, tokens=5).check()


def test_collect_needs_a_cache(fake_groq: FakeGroq) -> None:
    client, _ = fake_groq(keyword_answers)
    with pytest.raises(ValueError, match="cache"):
        llm_eval.collect(llm.LlmClassifier(client, "s"), ["a"], llm_eval.Budget())


def test_sample_is_seeded_stratified_and_order_free() -> None:
    df = pd.DataFrame({"id": [f"r{i}" for i in range(40)], "topic": ["A", "B"] * 20})
    a = llm_eval.sample(df, 0.25, 42)
    assert a["topic"].value_counts().to_dict() == {"A": 5, "B": 5}
    assert a.equals(llm_eval.sample(df.iloc[::-1], 0.25, 42))
    assert not a.equals(llm_eval.sample(df, 0.25, 1))


def test_fit_routing_refuses_test_splits() -> None:
    s = llm_eval.score([{"topic": "TOP_UP", "confidence": 0.9}], ["TOP_UP"])
    with pytest.raises(FrozenSplitError):
        llm_eval.fit_routing({"realworld_dev": s, "realworld_test": s}, 2, 42)


def test_score_marks_missing_answers() -> None:
    s = llm_eval.score([None, {"topic": OUT_OF_SCOPE, "confidence": 0.7}], ["TOP_UP", OUT_OF_SCOPE])
    assert s.pred == [llm_eval.NO_ANSWER, OUT_OF_SCOPE]
    assert s.correct.tolist() == [False, True]
    assert s.routable.tolist() == [False, False]
    assert s.answered.tolist() == [False, True]
    assert np.array_equal(s.raw, [0.0, 0.7])


def test_main_records_cassette_offline(
    data: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path, fake_groq: FakeGroq
) -> None:
    client, _ = fake_groq(keyword_answers)
    monkeypatch.setattr(llm_eval, "GroqClient", lambda key, http: client)
    monkeypatch.setenv("GROQ_API_KEY", "fake")
    cassette = tmp_path / "c.json"
    cassette.write_text(json.dumps({"queries": [{"text": "top_up?", "label": "TOP_UP"}]}))
    args = ["--data-dir", str(data / "processed"), "--record-cassette", str(cassette)]
    assert llm_eval.main(args) == 0
    stored = json.loads(cassette.read_text())
    assert stored["reply"]["answers"][0]["topic"] == "TOP_UP"
    assert stored["model"] == llm.MODEL_ID


def test_main_stops_cleanly_when_budget_is_used(
    data: Path, monkeypatch: pytest.MonkeyPatch, fake_groq: FakeGroq
) -> None:
    client, _ = fake_groq(keyword_answers)
    monkeypatch.setattr(llm_eval, "GroqClient", lambda key, http: client)
    monkeypatch.setenv("GROQ_API_KEY", "fake")
    monkeypatch.setattr(llm_eval, "resolve_tracking_uri", mlflow.get_tracking_uri)
    args = ["--data-dir", str(data / "processed"), "--cache-dir", str(data / "c")]
    assert llm_eval.main([*args, "--max-requests", "0"]) == 3


def test_collect_splits_a_batch_that_breaks_the_schema(tmp_path: Path) -> None:
    import httpx

    from support_query_router.llm.groq import GroqClient

    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        lines = json.loads(request.content)["messages"][1]["content"].splitlines()
        calls.append(len(lines))
        if any("bad" in line for line in lines):
            return httpx.Response(400, text="Generated JSON does not match the expected schema")
        answers = [
            {"id": i, "topic": "TOP_UP", "confidence": 0.9} for i in range(1, len(lines) + 1)
        ]
        content = json.dumps({"answers": answers})
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    client = GroqClient("k", httpx.Client(transport=httpx.MockTransport(handler)))
    clf = llm.LlmClassifier(client, "system", DiskCache(tmp_path))
    budget = llm_eval.Budget()
    out = llm_eval.collect(clf, ["a", "b", "bad", "c"], budget)
    assert calls == [4, 2, 2, 1, 1]
    assert out[2] == {"error": "no valid answer"}
    assert [a["topic"] for a in (out[0], out[1], out[3])] == ["TOP_UP"] * 3
    assert budget.requests == 5
