import hashlib
import json
from collections.abc import Iterator, Sequence
from pathlib import Path
from types import SimpleNamespace

import mlflow
import numpy as np
import pytest

from support_query_router.evaluation import retrieval_eval as re_
from support_query_router.evaluation.retrieval_eval import (
    LookupEmbedder,
    Question,
    RetrievalConfig,
    Strategy,
    gold_ranks,
    load_questions,
    score,
    strategies,
)
from support_query_router.evaluation.thresholds import write_threshold_entry
from support_query_router.features.embeddings import FloatArray
from support_query_router.models.types import Label, Prediction
from support_query_router.retrieval.index import DIM
from support_query_router.serving.bundle import BUNDLE_FILE, ServedModel, write_bundle

CFG = RetrievalConfig(seed=1, n_bootstrap=50, recall_k=5, mrr_k=10)
URI = "models:/support-router-logreg/3"
TOPICS = {"REFUNDS": "refund", "TOP_UP": "topup", "SECURITY": "fraud"}


def _dim(word: str) -> int:
    return int(hashlib.sha256(word.encode()).hexdigest(), 16) % DIM


class BagOfWords:
    """Deterministic stand-in for bge-small: each word adds 1 to one hashed dimension."""

    model_name = "fake/bow"

    def __init__(self) -> None:
        self.calls = 0

    def embed(self, texts: Sequence[str]) -> FloatArray:
        self.calls += 1
        out = np.zeros((len(texts), DIM), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in text.lower().split():
                out[row, _dim(word)] += 1
        return out


def pred(topic: str, conf: float) -> Prediction:
    return Prediction(topic=Label(topic), confidence=conf, model_name="logreg", model_version="3")


class FixedClassifier:
    def __init__(self, preds: list[Prediction]) -> None:
        self.preds = preds

    def predict(self, texts: Sequence[str]) -> list[Prediction]:
        return self.preds[: len(texts)]


def served(preds: list[Prediction], qualified: bool = True) -> ServedModel:
    return ServedModel(FixedClassifier(preds), "3", 0.6, qualified, "abc")


QS = [
    Question("refunds-001", "REFUNDS", "q1"),
    Question("top_up-001", "TOP_UP", "q2"),
    Question("security-001", "SECURITY", "q3"),
]


def test_strategies_follow_the_routing_rule() -> None:
    model = served([pred("REFUNDS", 0.9), pred("TOP_UP", 0.3), pred("OUT_OF_SCOPE", 0.99)])
    strats, stats, notes = strategies(QS, model, {"qualified": False})
    by = {s.name: s.topics for s in strats}
    assert by["unfiltered"] == [None, None, None]
    assert by["gold_topic"] == ["REFUNDS", "TOP_UP", "SECURITY"]
    assert by["logreg_fallback"] == ["REFUNDS", None, None]  # low confidence falls back
    assert by["logreg_no_fallback"] == ["REFUNDS", "TOP_UP", None]  # OUT_OF_SCOPE: unfiltered
    assert by["llm_fallback"] == [None, None, None]  # unqualified threshold never routes
    assert stats["routed_share"] == pytest.approx(1 / 3)
    assert stats["topic_accuracy"] == pytest.approx(2 / 3)
    assert stats["out_of_scope_share"] == pytest.approx(1 / 3)
    assert any("llm without fallback" in n for n in notes)


def test_unqualified_logreg_never_filters_with_fallback() -> None:
    model = served([pred("REFUNDS", 1.0)] * 3, qualified=False)
    strats, _, _ = strategies(QS, model, None)
    by = {s.name: s.topics for s in strats}
    assert by["logreg_fallback"] == [None, None, None]
    assert "llm_fallback" not in by  # no llm entry: listed as not run instead


def test_gold_ranks_and_scores() -> None:
    results = {
        ("q1", None): ["refunds-001", "x"],
        ("q2", None): ["a", "b", "c", "d", "e", "top_up-001"],
        ("q3", None): ["a"],
        ("q1", "REFUNDS"): ["refunds-001"],
        ("q2", "TOP_UP"): ["a", "top_up-001"],
        ("q3", "SECURITY"): ["a"] * 10 + ["security-001"],
    }
    calls: list[tuple[str, str | None]] = []

    def fake_search(text: str, topic: str | None) -> list[str]:
        calls.append((text, topic))
        return results[(text, topic)]

    strats = [
        Strategy("unfiltered", "", [None, None, None]),
        Strategy("gold_topic", "", ["REFUNDS", "TOP_UP", "SECURITY"]),
        Strategy("same_as_unfiltered", "", [None, None, None]),
    ]
    ranks = gold_ranks(QS, strats, fake_search)
    assert ranks["unfiltered"].tolist() == [1, 6, 0]
    assert ranks["gold_topic"].tolist() == [1, 2, 11]
    assert len(calls) == 6  # repeated filters reuse earlier searches

    out = score(ranks, strats, CFG)
    assert out["unfiltered"]["recall_at_5"]["estimate"] == pytest.approx(1 / 3)
    assert out["unfiltered"]["mrr_at_10"]["estimate"] == pytest.approx((1 + 1 / 6) / 3)
    assert out["gold_topic"]["recall_at_5"]["estimate"] == pytest.approx(2 / 3)
    assert out["gold_topic"]["mrr_at_10"]["estimate"] == pytest.approx(1.5 / 3)  # rank 11 = 0
    assert out["gold_topic"]["recall_at_5_gain"]["estimate"] == pytest.approx(1 / 3)
    assert out["gold_topic"]["filtered_share"] == 1.0
    iv = out["gold_topic"]["recall_at_5"]
    assert iv["lower"] <= iv["estimate"] <= iv["upper"]


def test_load_questions_rejects_unknown_chunks(tmp_path: Path) -> None:
    path = tmp_path / "questions.jsonl"
    path.write_text('{"chunk_id": "gone-001", "topic": "REFUNDS", "question": "q"}\n')
    with pytest.raises(ValueError, match="not in the KB"):
        load_questions(path, ["refunds-001"])
    path.write_text("")
    with pytest.raises(ValueError, match="no questions"):
        load_questions(path, ["refunds-001"])


def test_lookup_embedder_serves_precomputed_vectors() -> None:
    lookup = LookupEmbedder("m", ["a", "b"], [[1.0, 0.0], [0.0, 1.0]])
    assert lookup.embed(["b", "a"]).tolist() == [[0.0, 1.0], [1.0, 0.0]]


# --- end to end on a tiny fake KB ------------------------------------------------------------


def write_kb(root: Path) -> None:
    rows = []
    for topic, word in TOPICS.items():
        folder = root / topic
        folder.mkdir(parents=True)
        for n, extra in enumerate(("timing days", "missing help"), start=1):
            chunk_id = f"{topic.lower()}-00{n}"
            body = f"{word} {extra} shared words about the bank"
            (folder / f"{chunk_id}.md").write_text(
                f"---\nid: {chunk_id}\ntopic: {topic}\ntitle: {word} {extra}\nversion: 1\n---\n"
                f"{body}\n",
                encoding="utf-8",
            )
            rows.append({"chunk_id": chunk_id, "topic": topic, "question": f"{word} {extra}?"})
            rows.append({"chunk_id": chunk_id, "topic": topic, "question": f"{extra} {word}"})
    (root / "questions.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def write_model(model_dir: Path, qualified: bool) -> None:
    """A linear model whose topic logit counts its keyword; OUT_OF_SCOPE wins otherwise."""
    classes = ["OUT_OF_SCOPE", *TOPICS]
    coef = np.zeros((len(classes), DIM))
    for row, word in enumerate(TOPICS.values(), start=1):
        coef[row, _dim(word)] = 1.0
    clf = SimpleNamespace(classes_=classes, coef_=coef, intercept_=np.full(len(classes), 0.0))
    clf.intercept_[0] = 0.5
    write_bundle(
        model_dir / BUNDLE_FILE,
        clf,
        name="logreg",
        version="3",
        registry_uri=URI,
        run_id="run",
        source_sha256="abc",
        embedding_model="fake/bow",
    )
    entry = {"threshold": 0.5, "qualified": qualified, "calibration": {"method": "none"}}
    write_threshold_entry("logreg", {**entry, "model_uri": URI}, model_dir / "thresholds.yaml")
    write_threshold_entry(
        "llm", {"threshold": 1.0, "qualified": False}, model_dir / "thresholds.yaml"
    )


@pytest.fixture
def tracking(tmp_path: Path) -> Iterator[Path]:
    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"sqlite:///{(tmp_path / 'mlruns.db').as_posix()}")
    yield tmp_path
    mlflow.set_tracking_uri(previous)


def test_run_writes_report_and_mlflow(tracking: Path) -> None:
    kb, model_dir, out = tracking / "kb", tracking / "model", tracking / "out"
    write_kb(kb)
    write_model(model_dir, qualified=True)
    embedder = BagOfWords()
    res = re_.run(
        CFG,
        kb_dir=kb,
        questions_path=kb / "questions.jsonl",
        model_dir=model_dir,
        thresholds_path=model_dir / "thresholds.yaml",
        out_dir=out,
        report_name="retrieval-test",
        embedder=embedder,
        command="python -m x",
        artifact_root=tracking / "art",
    )
    assert embedder.calls == 2  # chunks once, questions once
    names = list(res["strategies"])
    assert names == [
        "unfiltered",
        "gold_topic",
        "logreg_fallback",
        "logreg_no_fallback",
        "llm_fallback",
    ]
    s = res["strategies"]
    assert s["gold_topic"]["recall_at_5"]["estimate"] >= s["unfiltered"]["recall_at_5"]["estimate"]
    assert res["classifier"]["topic_accuracy"] == 1.0
    assert res["kb"]["chunks"] == 6 and res["kb"]["questions"] == 12

    md = (out / "retrieval-test.md").read_text(encoding="utf-8")
    saved = json.loads((out / "retrieval-test.json").read_text(encoding="utf-8"))
    assert saved["run_id"] == res["run_id"]
    assert res["run_id"] in md and res["kb"]["kb_sha256"] in md
    assert "R7.4(b)" in md and "| logreg_no_fallback |" in md

    run = mlflow.get_run(res["run_id"])
    assert run.data.tags["kb_sha256"] == res["kb"]["kb_sha256"]
    assert run.data.metrics["gold_topic.recall_at_5"] == pytest.approx(
        s["gold_topic"]["recall_at_5"]["estimate"]
    )


def test_main_reads_config(tracking: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, object] = {}
    monkeypatch.setattr(re_.mlflow, "set_tracking_uri", lambda uri: seen.update(uri=uri))
    monkeypatch.setattr(re_, "run", lambda cfg, **kw: seen.update(cfg=cfg, **kw))
    config = tracking / "c.yaml"
    config.write_text("seed: 7\nn_bootstrap: 10\nrecall_k: 5\nmrr_k: 10\n")
    assert re_.main(["--config", str(config), "--kb-dir", "kbx"]) == 0
    assert seen["cfg"] == RetrievalConfig(seed=7, n_bootstrap=10, recall_k=5, mrr_k=10)
    assert seen["questions_path"] == Path("kbx/questions.jsonl")
    assert str(seen["command"]).startswith("python -m support_query_router.evaluation")
