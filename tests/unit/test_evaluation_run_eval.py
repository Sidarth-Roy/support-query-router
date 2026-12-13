"""End to end: train on synthetic data, then run the eval harness (fake embedder, temp MLflow).

Fixtures follow the SPEC v1.1 split names: b77_* + oos_train for training, realworld_dev +
oos_dev for calibration and thresholds, realworld_test + oos_test for the report.
"""

import dataclasses
import hashlib
import json
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
import pytest
from mlflow.tracking import MlflowClient

from support_query_router.evaluation import run_eval
from support_query_router.evaluation.report import (
    ComparisonError,
    comparison,
    comparison_section,
    fmt,
    render_report,
)
from support_query_router.evaluation.thresholds import load_threshold_entry
from support_query_router.models.types import OUT_OF_SCOPE, TOPICS
from support_query_router.training import train_logreg
from support_query_router.training.config import FrozenSplitError, TrainConfig
from support_query_router.training.registry import ResolvedModel


class KeywordEmbedder:
    def __init__(self, model_name: str = "fake/keyword") -> None:
        self.model_name = model_name

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        rows = []
        for text in texts:
            seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:4], "little")
            v = np.random.default_rng(seed).normal(0, 0.5, len(TOPICS) + 1)
            for i, topic in enumerate(TOPICS):
                if topic.lower() in text.lower():
                    v[i] += 3.0
            if "weather" in text:  # the out-of-scope direction
                v[-1] += 3.0
            rows.append(v)
        return np.asarray(rows, dtype=np.float32)


def _b77(n: int, tag: str) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"id": f"{tag}-{t}-{k}", "text": f"{t.lower()} {tag} {k}", "topic": t}
            for t in TOPICS
            for k in range(n)
        ]
    )


def _realworld(n: int, split: str, jury: int = 0) -> pd.DataFrame:
    rows = [
        {
            "id": f"{split}-{t}-{k}",
            "text": f"real {t.lower()} question {split} {k}",
            "topic": t,
            "source": "banking77",
            "label_source": "jury_consensus" if k < jury else "dataset_map",
            "split": split,
            "original_label": "x",
        }
        for t in ("CARD_ORDER", "TOP_UP")
        for k in range(n)
    ]
    return pd.DataFrame(rows)


def _oos(n: int, split: str) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "id": f"{split}-{k}",
                "text": f"what is the weather like {k} {split}",
                "topic": OUT_OF_SCOPE,
                "source": "clinc150",
                "label_source": "dataset_map",
                "split": split,
                "original_label": "oos",
            }
            for k in range(n)
        ]
    )


@pytest.fixture
def trained(tmp_path: Path) -> Iterator[tuple[Path, str]]:
    previous = mlflow.get_tracking_uri()
    mlflow.set_tracking_uri(f"sqlite:///{(tmp_path / 'mlruns.db').as_posix()}")
    data = tmp_path / "processed"
    data.mkdir()
    _b77(10, "train").to_parquet(data / "b77_train.parquet")
    _oos(60, "oos_train").to_parquet(data / "oos_train.parquet")
    _b77(3, "val").to_parquet(data / "b77_val.parquet")
    _realworld(60, "realworld_dev").to_parquet(data / "realworld_dev.parquet")
    _realworld(30, "realworld_test", jury=3).to_parquet(data / "realworld_test.parquet")
    _oos(40, "oos_dev").to_parquet(data / "oos_dev.parquet")
    _oos(40, "oos_test").to_parquet(data / "oos_test.parquet")
    cfg = TrainConfig.model_validate(
        {
            "seed": 42,
            "registered_name": "support-router-logreg",
            "alias": "candidate",
            "experiment": "support-router",
            "embedding": {"model_name": "fake/keyword", "batch_size": 8},
            "logreg": {"c_grid": [1.0], "class_weight": "balanced", "max_iter": 500},
            "data": {
                "train": [str(data / "b77_train.parquet"), str(data / "oos_train.parquet")],
                "val": str(data / "b77_val.parquet"),
            },
        }
    )
    cfg_path = tmp_path / "train.yaml"
    cfg_path.write_text("seed: 42\n", encoding="utf-8")
    result = train_logreg.train(
        cfg, KeywordEmbedder(), cfg_path, tmp_path / "cache", tmp_path / "art"
    )
    yield tmp_path, result.run_id
    mlflow.set_tracking_uri(previous)


def test_evaluate_writes_report_thresholds_and_mlflow(trained: tuple[Path, str]) -> None:
    tmp, train_run = trained
    opts = run_eval.EvalOptions(
        data_dir=tmp / "processed",
        out_dir=tmp / "eval",
        thresholds_path=tmp / "thresholds.yaml",
        cache_dir=tmp / "cache",
        n_bootstrap=30,
        latency_single=5,
        latency_batches=2,
        artifact_root=tmp / "art",
    )
    res = run_eval.evaluate("models:/support-router-logreg@candidate", opts, KeywordEmbedder)

    rw = res["realworld_test"]
    assert rw["topics_measured"] == "2/11" and rw["macro_f1_labels"] == ["CARD_ORDER", "TOP_UP"]
    assert rw["n"] == 54  # 6 jury rows excluded from the primary table (R5.12)
    assert res["realworld_test_jury"]["n"] == 6
    assert res["calibration"]["fitted_on"] == ["realworld_dev", "oos_dev"]
    assert res["threshold"]["qualified"]
    assert res["threshold"]["dev"]["precision"] >= 0.97
    assert res["routing_test"]["oos_fallback_rate"] > 0.5
    assert {t["metric"] for t in res["targets"]} >= {"Macro F1, realworld_test"}
    assert res["routing_test"]["oos_predicted_out_of_scope"] > 0.5  # the OUT_OF_SCOPE class
    assert set(res["splits"]) == set(run_eval.SPLITS)  # oos_train is never scored
    alias = res["alias"]
    assert alias["all_measurable_targets_met"] == run_eval.all_measurable_met(res["targets"])
    assert alias["after"] == ("1" if alias["all_measurable_targets_met"] else alias["before"])

    entry = load_threshold_entry("logreg", tmp / "thresholds.yaml")
    assert entry["threshold"] == res["threshold"]["value"]
    assert entry["eval_run_id"] == res["meta"]["eval_run_id"]
    assert entry["train_run_id"] == train_run == res["meta"]["train_run_id"]
    assert set(res["meta"]["train_data_md5"]) == {
        "data.b77_train.md5", "data.oos_train.md5", "data.b77_val.md5"
    }  # fmt: skip
    assert set(entry["data_md5"]) == {"data.realworld_dev.md5", "data.oos_dev.md5"}

    md = (tmp / "eval" / "logreg-v1.md").read_text(encoding="utf-8")
    assert res["meta"]["eval_run_id"] in md and "Topics measured: 2/11" in md
    assert "ADR 0014" in md and "Registry alias rule (R6.2)" in md
    assert json.loads((tmp / "eval" / "logreg-v1.json").read_text(encoding="utf-8"))["meta"]
    assert len(list((tmp / "eval" / "logreg-v1").glob("*.png"))) == 3  # no bitext confusion

    client = MlflowClient()
    run = client.get_run(res["meta"]["eval_run_id"])
    assert run.data.tags["train_run_id"] == train_run
    assert "realworld_test_macro_f1" in run.data.metrics
    assert "realworld_test_f1_TOP_UP" in run.data.metrics
    train = client.get_run(train_run)
    assert "eval.b77_val_macro_f1" in train.data.metrics
    assert train.data.tags["last_eval_run_id"] == res["meta"]["eval_run_id"]


def test_load_model_rejects_non_logreg() -> None:
    resolved = ResolvedModel("models:/x@a", "support-router-encoder", "1", "r", {}, {})
    with pytest.raises(NotImplementedError):
        run_eval.load_model(resolved, KeywordEmbedder())


def test_report_handles_unqualified_threshold() -> None:
    assert fmt(None) == "-" and fmt(True) == "yes" and fmt(float("nan")) == "n/a"
    thr: dict[str, Any] = {
        "value": 1.0,
        "qualified": False,
        "reason": "none",
        "target_precision": 0.97,
        "min_routed": 50,
        "dev": {"n": 1, "routed": 0, "precision": None, "coverage": 0.0, "fallback_rate": 1.0},
        "dev_best_supported": None,
    }
    from support_query_router.evaluation.report import _best_line

    assert "no threshold routes" in _best_line(thr)
    assert callable(render_report)


def test_main_wires_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}
    monkeypatch.setattr(run_eval, "evaluate", lambda uri, opts: seen.update(uri=uri, opts=opts))
    monkeypatch.setattr(run_eval.mlflow, "set_tracking_uri", lambda uri: seen.update(t=uri))
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    args = ["--model", "models:/m@a", "--no-latency", "--bootstrap", "5"]
    assert run_eval.main([*args, "--report-name", "logreg-v2", "--no-promote"]) == 0
    assert seen["uri"] == "models:/m@a" and seen["t"] == "sqlite:///mlruns.db"
    assert seen["opts"].latency is False and seen["opts"].n_bootstrap == 5
    assert seen["opts"].report_name == "logreg-v2" and seen["opts"].promote is False
    assert seen["opts"].compare_to is None
    assert run_eval.main([*args, "--compare-to", "reports/eval/logreg-v2.json"]) == 0
    assert seen["opts"].compare_to == Path("reports/eval/logreg-v2.json")


def test_train_main_wires_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}
    monkeypatch.setattr(train_logreg, "train", lambda cfg, emb, path, cache: seen.update(c=cfg))
    monkeypatch.setattr(train_logreg.mlflow, "set_tracking_uri", lambda uri: None)
    repo = Path(__file__).resolve().parents[2]
    assert train_logreg.main(["--config", str(repo / "configs" / "train_logreg.yaml")]) == 0
    assert seen["c"].registered_name == "support-router-logreg"


def test_alias_rule_and_report_guard(trained: tuple[Path, str]) -> None:
    tmp, train_run = trained
    client = MlflowClient()
    resolved = run_eval.resolve_model("models:/support-router-logreg@candidate", client)
    failed = run_eval.apply_alias_rule(client, resolved, passed=False, promote=True)
    assert failed["before"] is None and failed["after"] is None  # @challenger left unchanged
    assert "unchanged" in failed["action"]
    held = run_eval.apply_alias_rule(client, resolved, passed=True, promote=False)
    assert held["after"] is None
    passed = run_eval.apply_alias_rule(client, resolved, passed=True, promote=True)
    assert passed["after"] == resolved.version
    again = run_eval.apply_alias_rule(client, resolved, passed=False, promote=True)
    assert again["before"] == again["after"] == resolved.version  # a fail never moves it

    report = tmp / "logreg-v1.json"
    report.write_text(json.dumps({"meta": {"train_run_id": "someone-else"}}), encoding="utf-8")
    with pytest.raises(run_eval.ReportExists, match="--report-name"):
        run_eval._guard_report(report, train_run, force=False)
    run_eval._guard_report(report, train_run, force=True)
    report.write_text(json.dumps({"meta": {"train_run_id": train_run}}), encoding="utf-8")
    run_eval._guard_report(report, train_run, force=False)


def test_fit_routing_refuses_test_splits() -> None:
    logits = np.zeros((2, 3))
    s = run_eval.Scored(pd.DataFrame({"x": [1, 2]}), logits, ["A", "B"], ["A", "A"],
                        np.array([True, False]))  # fmt: skip
    with pytest.raises(FrozenSplitError, match="realworld_test"):
        run_eval.fit_routing({"realworld_dev": s, "realworld_test": s}, folds=2, seed=0)
    with pytest.raises(FrozenSplitError, match="oos_test"):
        run_eval.fit_routing({"oos_test": s}, folds=2, seed=0)


def test_targets_cover_spec_10_1_and_gate_on_measurable_ones() -> None:
    res: dict[str, Any] = {
        "realworld_test": {"macro_f1": 0.9, "ece_calibrated": 0.02, "topics_measured": "11/11"},
        "routing_test": {
            "realworld_plus_oos": {"precision": 0.98},
            "realworld_fallback_rate": 0.1,
            "oos_fallback_rate": 0.95,
        },
    }
    rows = run_eval.targets(res)
    assert len(rows) == 8 and sum(r["met"] is None for r in rows) == 3
    assert run_eval.all_measurable_met(rows)
    res["routing_test"]["realworld_plus_oos"]["precision"] = 0.96
    assert not run_eval.all_measurable_met(run_eval.targets(res))
    res["routing_test"]["realworld_plus_oos"]["precision"] = float("nan")
    assert not run_eval.all_measurable_met(run_eval.targets(res))
    assert not run_eval.all_measurable_met([])
    assert run_eval.truth_labels(pd.DataFrame({"topic": [None]}), "oos_dev") == [OUT_OF_SCOPE]


def test_evaluate_compares_with_an_earlier_report(trained: tuple[Path, str]) -> None:
    tmp, _ = trained
    opts = run_eval.EvalOptions(
        data_dir=tmp / "processed",
        out_dir=tmp / "eval",
        thresholds_path=tmp / "thresholds.yaml",
        cache_dir=tmp / "cache",
        n_bootstrap=30,
        latency=False,
        artifact_root=tmp / "art",
        report_name="first",
        promote=False,
    )
    first = run_eval.evaluate("models:/support-router-logreg@candidate", opts, KeywordEmbedder)
    assert "comparison" not in first
    prev = json.loads((tmp / "eval" / "first.json").read_text(encoding="utf-8"))
    prev["meta"]["data_md5"]["data.oos_dev.md5"] = "0" * 32  # as if oos_dev was rebuilt
    prev["realworld_test"]["ci95"]["macro_f1"] = {"estimate": 0.5, "lower": 0.4, "upper": 0.6}
    prev["meta"]["train_data_md5"]["data.oos_train.md5"] = "1" * 32  # as if oos_train changed
    (tmp / "eval" / "older.json").write_text(json.dumps(prev), encoding="utf-8")
    opts = dataclasses.replace(opts, report_name="second", compare_to=tmp / "eval" / "older.json")
    res = run_eval.evaluate("models:/support-router-logreg@candidate", opts, KeywordEmbedder)

    cmp = res["comparison"]
    assert cmp["name"] == "older" and cmp["eval_run_id"] == first["meta"]["eval_run_id"]
    assert cmp["changed_eval_data"] == ["`data.oos_dev.md5`"] and cmp["oos_dev_changed"]
    assert cmp["changed_train_data"] == ["`data.oos_train.md5`"]
    assert set(cmp["routed_precision_met"]) == {"previous", "current"}
    rows = {r["metric"]: r for r in cmp["rows"]}
    assert rows["Macro F1, realworld_test"]["previous"]["estimate"] == 0.5
    assert rows["Macro F1, realworld_test"]["current"] == res["realworld_test"]["ci95"]["macro_f1"]
    assert rows["Threshold t (fitted on dev)"]["current"] == res["threshold"]["value"]
    md = (tmp / "eval" / "second.md").read_text(encoding="utf-8")
    assert "## Comparison with older" in md and "0.500 [0.400, 0.600]" in md
    assert first["meta"]["eval_run_id"] in md and "after the `older` test result" in md
    assert "cannot be put down to the dev-set change alone" in md
    assert "Training data (training-run tags) changed since `older`: `data.oos_train.md5`." in md
    assert "Routed-precision target on realworld_test + oos_test: older " in md
    assert json.loads((tmp / "eval" / "second.json").read_text(encoding="utf-8"))["comparison"]

    same = dict(prev, meta=dict(prev["meta"], data_md5=res["meta"]["data_md5"]))
    plain = comparison_section(comparison(res, same, "x"), "(tag)")
    assert not any("Disclosure" in line for line in plain)
    assert "Evaluation data changed since `x`: none." in plain
    legacy = dict(same, meta={k: v for k, v in same["meta"].items() if k != "train_data_md5"})
    assert comparison(res, legacy, "v")["changed_train_data"][0].endswith("(not recorded in `v`)")


def test_compare_to_fails_before_scoring_on_an_incomplete_report(
    trained: tuple[Path, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    tmp, _ = trained
    (tmp / "bad.json").write_text(json.dumps({"meta": {"eval_run_id": "r"}}), encoding="utf-8")
    monkeypatch.setattr(run_eval, "score_split", lambda *a, **k: pytest.fail("scored"))
    opts = run_eval.EvalOptions(
        data_dir=tmp / "processed",
        out_dir=tmp / "eval",
        thresholds_path=tmp / "thresholds.yaml",
        cache_dir=tmp / "cache",
        latency=False,
        artifact_root=tmp / "art",
        compare_to=tmp / "bad.json",
    )
    with pytest.raises(
        ComparisonError, match=r"bad: cannot compare, missing \[.*meta.train_run_id"
    ):
        run_eval.evaluate("models:/support-router-logreg@candidate", opts, KeywordEmbedder)
