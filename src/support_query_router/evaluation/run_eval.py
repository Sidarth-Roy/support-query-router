"""Eval harness (T-302, T-304): one command scores a registered model on every v1.1 set.

Usage:
  uv run --group pipeline python -m support_query_router.evaluation.run_eval \
      --model models:/support-router-logreg@candidate [--report-name logreg-v2]

Calibration and threshold are fitted on realworld_dev + oos_dev only (R6.5; `fit_routing`
refuses any *_test split). Writes reports/eval/<name>.{md,json,png}, configs/thresholds.yaml and
an MLflow eval run. `@challenger` moves only if every SPEC 10.1 target is met (R6.2).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import numpy.typing as npt
import pandas as pd  # type: ignore[import-untyped]
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from support_query_router.evaluation import metrics as m
from support_query_router.evaluation.calibration_select import CalibrationChoice, choose_calibrator
from support_query_router.evaluation.latency import LatencyResult, bench
from support_query_router.evaluation.plots import confusion_png, reliability_png
from support_query_router.evaluation.report import (
    check_comparable,
    comparison,
    render_report,
)
from support_query_router.evaluation.thresholds import THRESHOLDS_PATH, write_threshold_entry
from support_query_router.features.embeddings import Embedder, FastEmbedEmbedder, cached_embed
from support_query_router.models.calibration import Calibrator, raw_confidence
from support_query_router.models.logreg import LogregClassifier
from support_query_router.models.types import LABELS, OUT_OF_SCOPE, TOPICS
from support_query_router.training.config import FrozenSplitError, is_test_split
from support_query_router.training.registry import (
    ResolvedModel,
    ensure_experiment,
    load_sklearn_checked,
    resolve_model,
)
from support_query_router.training.tracking import data_hashes, git_sha, resolve_tracking_uri

SPLITS = ("b77_val", "realworld_dev", "realworld_test", "oos_dev", "oos_test")
DEV_SPLITS = ("realworld_dev", "oos_dev")
PRIMARY_LABEL_SOURCE = "dataset_map"
EXPERIMENT = "support-router"
CHALLENGER = "challenger"
NOT_MEASURABLE = (
    ("Macro F1, realworld_test: encoder >= logreg + 0.03", "needs the encoder (T-40x)"),
    ("Recall@5 gain vs unfiltered, realworld_test", "needs the KB and retrieval eval (P4)"),
    ("int8 vs fp32 encoder macro F1 drop", "needs the encoder (T-40x)"),
)


@dataclass
class EvalOptions:
    data_dir: Path = Path("data/processed")
    out_dir: Path = Path("reports/eval")
    thresholds_path: Path = THRESHOLDS_PATH
    cache_dir: Path = Path("data/cache/embeddings")
    seed: int = 42
    n_bootstrap: int = 1000
    cv_folds: int = 5
    latency: bool = True
    latency_single: int = 200
    latency_batches: int = 30
    artifact_root: Path | None = None
    report_name: str | None = None
    force: bool = False
    promote: bool = True
    compare_to: Path | None = None
    command: str = field(default="")


class ReportExists(RuntimeError):
    """The report file belongs to another training run; refuse to overwrite it."""


@dataclass(frozen=True)
class Scored:
    """Model outputs for one split. `truth` is OUT_OF_SCOPE for every oos_* row."""

    frame: pd.DataFrame
    logits: npt.NDArray[np.float64]
    pred: list[str]
    truth: list[str]
    correct: npt.NDArray[np.bool_]

    @property
    def routable(self) -> npt.NDArray[np.bool_]:
        """R4.2: a prediction of OUT_OF_SCOPE is never routed."""
        return np.array([p != OUT_OF_SCOPE for p in self.pred], dtype=bool)


@dataclass(frozen=True)
class RoutingFit:
    choice: CalibrationChoice
    threshold: m.ThresholdChoice
    dev: Scored
    dev_conf: npt.NDArray[np.float64]

    @property
    def calibrator(self) -> Calibrator:
        return self.choice.calibrator

    @property
    def route_threshold(self) -> float:
        """The threshold applied to test rows: no t qualified means always fall back."""
        return self.threshold.threshold if self.threshold.qualified else math.inf


def load_splits(data_dir: Path, names: Sequence[str] = SPLITS) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    for name in names:
        df = pd.read_parquet(data_dir / f"{name}.parquet")
        if "label_source" not in df.columns:
            df = df.assign(label_source=PRIMARY_LABEL_SOURCE)
        if "source" not in df.columns:
            df = df.assign(source="unknown")
        out[name] = df.reset_index(drop=True)
    return out


def truth_labels(df: pd.DataFrame, name: str) -> list[str]:
    if name.startswith("oos_"):
        return [OUT_OF_SCOPE] * len(df)
    return [str(t) for t in df["topic"]]


def score_split(
    model: LogregClassifier, embedder: Embedder, df: pd.DataFrame, name: str, cache_dir: Path
) -> Scored:
    vectors = cached_embed(embedder, df["text"].tolist(), name, cache_dir)
    return scored_from_logits(model.logits_from_embeddings(vectors), model.classes, df, name)


def scored_from_logits(
    logits: npt.NDArray[np.float64], classes: Sequence[str], df: pd.DataFrame, name: str
) -> Scored:
    pred = [str(classes[i]) for i in logits.argmax(axis=1)]
    truth = truth_labels(df, name)
    correct = np.array([t == p for t, p in zip(truth, pred, strict=True)], dtype=bool)
    return Scored(df, logits, pred, truth, correct)


def _subset(s: Scored, mask: npt.NDArray[np.bool_]) -> Scored:
    idx = np.flatnonzero(mask)
    return Scored(
        s.frame.iloc[idx].reset_index(drop=True),
        s.logits[idx],
        [s.pred[i] for i in idx],
        [s.truth[i] for i in idx],
        s.correct[idx],
    )


def _concat(parts: Sequence[Scored]) -> Scored:
    return Scored(
        pd.concat([p.frame for p in parts], ignore_index=True),
        np.concatenate([p.logits for p in parts]),
        [x for p in parts for x in p.pred],
        [x for p in parts for x in p.truth],
        np.concatenate([p.correct for p in parts]),
    )


def fit_routing(dev_parts: Mapping[str, Scored], folds: int, seed: int) -> RoutingFit:
    """Choose the calibrator (CV ECE) and the R6.5 threshold on dev splits only."""
    frozen = sorted(n for n in dev_parts if is_test_split(Path(f"{n}.parquet")))
    if frozen:
        raise FrozenSplitError(f"calibration and thresholds never see test splits: {frozen}")
    dev = _concat([dev_parts[n] for n in sorted(dev_parts)])
    choice = choose_calibrator(dev.logits, dev.correct, folds=folds, seed=seed)
    dev_conf = choice.calibrator.confidence(dev.logits)
    thr = m.select_threshold(dev_conf, dev.correct, routable=dev.routable)
    return RoutingFit(choice, thr, dev, dev_conf)


def classification_block(
    y_true: Sequence[str], y_pred: Sequence[str], all_topics: bool
) -> dict[str, Any]:
    """Accuracy and macro F1 over the topics (OUT_OF_SCOPE predictions count as errors)."""
    labels = list(TOPICS) if all_topics else m.measured_labels(y_true)
    return {
        "n": len(y_true),
        "accuracy": m.accuracy(y_true, y_pred),
        "macro_f1": m.macro_f1(y_true, y_pred, labels),
        "macro_f1_labels": labels,
        "predicted_out_of_scope": float(np.mean([p == OUT_OF_SCOPE for p in y_pred]))
        if len(y_pred)
        else 0.0,
        "per_topic": [asdict(s) for s in m.per_topic(y_true, y_pred, labels)],
    }


def routing_block(stats: m.RoutingStats) -> dict[str, Any]:
    return {
        "n": stats.n,
        "routed": stats.routed,
        "routed_correct": stats.routed_correct,
        "precision": stats.precision,
        "coverage": stats.coverage,
        "fallback_rate": stats.fallback_rate,
    }


def ci_dict(interval: m.Interval) -> dict[str, float]:
    return {"estimate": interval.estimate, "lower": interval.lower, "upper": interval.upper}


def _route(s: Scored, conf: npt.NDArray[np.float64], t: float) -> m.RoutingStats:
    return m.routing_stats(conf, s.correct, t, s.routable)


def evaluate_scores(
    scored: dict[str, Scored], opts: EvalOptions, plot_dir: Path, plot_prefix: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fit calibration + threshold on dev, then compute every metric. Returns (results, entry)."""
    fit = fit_routing({n: scored[n] for n in DEV_SPLITS}, opts.cv_folds, opts.seed)
    cal, thr, t = fit.calibrator, fit.threshold, fit.route_threshold
    conf = {n: cal.confidence(s.logits) for n, s in scored.items()}
    raw = {n: raw_confidence(s.logits) for n, s in scored.items()}

    res: dict[str, Any] = {"splits": {n: len(s.frame) for n, s in scored.items()}}
    res["calibration"] = {
        "method": fit.choice.method,
        "cv_folds": opts.cv_folds,
        "cv_ece": fit.choice.cv_ece,
        "params": cal.to_dict(),
        "fitted_on": list(DEV_SPLITS),
        "dev_ece_after_fit": m.ece(fit.dev_conf, fit.dev.correct),
    }
    res["threshold"] = {
        "value": thr.threshold,
        "qualified": thr.qualified,
        "reason": thr.reason,
        "target_precision": m.TARGET_PRECISION,
        "min_routed": m.MIN_ROUTED,
        "dev": routing_block(thr.dev),
        "dev_realworld": routing_block(_route(scored["realworld_dev"], conf["realworld_dev"], t)),
        "dev_oos": routing_block(_route(scored["oos_dev"], conf["oos_dev"], t)),
    }
    best = m.best_supported(fit.dev_conf, fit.dev.correct, routable=fit.dev.routable)
    res["threshold"]["dev_best_supported"] = (
        routing_block(best) | {"threshold": best.threshold} if best else None
    )

    # Model selection split (C was chosen here at training time).
    val = scored["b77_val"]
    res["b77_val"] = classification_block(val.truth, val.pred, all_topics=True)
    res["realworld_dev"] = classification_block(
        scored["realworld_dev"].truth, scored["realworld_dev"].pred, all_topics=False
    )

    # Real-world test. Primary table: dataset_map rows only (R5.12).
    rw = scored["realworld_test"]
    primary_mask = (rw.frame["label_source"] == PRIMARY_LABEL_SOURCE).to_numpy()
    prim = _subset(rw, primary_mask)
    jury = _subset(rw, ~primary_mask)
    y_true = prim.truth
    labels = m.measured_labels(y_true)
    prim_conf = cal.confidence(prim.logits)
    prim_raw = raw_confidence(prim.logits)
    prim_routable = prim.routable
    block = classification_block(y_true, prim.pred, all_topics=False)
    block["topics_measured"] = f"{len(labels)}/{len(TOPICS)}"
    block["ece_raw"] = m.ece(prim_raw, prim.correct)
    block["ece_calibrated"] = m.ece(prim_conf, prim.correct)
    block["routing"] = routing_block(_route(prim, prim_conf, t))

    def _stat(fn: Callable[[npt.NDArray[np.int64]], float]) -> dict[str, float]:
        return ci_dict(m.bootstrap_ci(len(y_true), fn, opts.n_bootstrap, opts.seed))

    yt = np.array(y_true, dtype=object)
    yp = np.array(prim.pred, dtype=object)
    block["ci95"] = {
        "accuracy": _stat(lambda i: m.accuracy(list(yt[i]), list(yp[i]))),
        "macro_f1": _stat(lambda i: m.macro_f1(list(yt[i]), list(yp[i]), labels)),
        "ece_raw": _stat(lambda i: m.ece(prim_raw[i], prim.correct[i])),
        "ece_calibrated": _stat(lambda i: m.ece(prim_conf[i], prim.correct[i])),
        "fallback_rate": _stat(
            lambda i: (
                m.routing_stats(prim_conf[i], prim.correct[i], t, prim_routable[i]).fallback_rate
            )
        ),
    }
    res["realworld_test"] = block
    res["realworld_test_jury"] = (
        classification_block(jury.truth, jury.pred, all_topics=False) if len(jury.frame) else None
    )
    confusion_png(
        y_true,
        prim.pred,
        LABELS,
        plot_dir / f"{plot_prefix}-confusion-realworld_test.png",
        "realworld_test confusion (row-normalised colour, counts in cells)",
    )
    reliability_png(
        {
            "uncalibrated": m.reliability_bins(prim_raw, prim.correct),
            f"calibrated ({fit.choice.method})": m.reliability_bins(prim_conf, prim.correct),
        },
        plot_dir / f"{plot_prefix}-reliability-realworld_test.png",
        "Reliability, realworld_test (dataset_map rows)",
    )
    reliability_png(
        {
            "uncalibrated": m.reliability_bins(raw_confidence(fit.dev.logits), fit.dev.correct),
            f"calibrated ({fit.choice.method}, in-sample)": m.reliability_bins(
                fit.dev_conf, fit.dev.correct
            ),
        },
        plot_dir / f"{plot_prefix}-reliability-dev.png",
        "Reliability, realworld_dev + oos_dev (fit set)",
    )

    # Routing on realworld_test + oos_test (out-of-scope rows count as wrong when routed).
    oos = scored["oos_test"]
    both = _concat([prim, oos])
    both_conf = np.concatenate([prim_conf, conf["oos_test"]])
    both_routable = both.routable
    oos_stats = _route(oos, conf["oos_test"], t)
    res["routing_test"] = {
        "realworld_plus_oos": routing_block(
            m.routing_stats(both_conf, both.correct, t, both_routable)
        ),
        "realworld_plus_oos_precision_ci95": ci_dict(
            m.bootstrap_ci(
                len(both_conf),
                lambda i: (
                    m.routing_stats(both_conf[i], both.correct[i], t, both_routable[i]).precision
                ),
                opts.n_bootstrap,
                opts.seed,
            )
        ),
        "realworld_fallback_rate": block["routing"]["fallback_rate"],
        "oos": routing_block(oos_stats),
        "oos_fallback_rate": oos_stats.fallback_rate,
        "oos_fallback_rate_ci95": ci_dict(
            m.bootstrap_ci(
                len(oos.pred),
                lambda i: (
                    m.routing_stats(
                        conf["oos_test"][i], oos.correct[i], t, oos.routable[i]
                    ).fallback_rate
                ),
                opts.n_bootstrap,
                opts.seed,
            )
        ),
        "oos_predicted_out_of_scope": float(np.mean(~oos.routable)) if len(oos.pred) else 0.0,
        "ece_realworld_plus_oos_raw": m.ece(
            np.concatenate([prim_raw, raw["oos_test"]]), both.correct
        ),
        "ece_realworld_plus_oos_calibrated": m.ece(both_conf, both.correct),
    }

    entry = {
        "threshold": float(thr.threshold),
        "qualified": bool(thr.qualified),
        "rule": "SPEC R6.5: smallest t with routed precision >= target for every t' >= t "
        "routing >= min_routed dev rows; else 1.0 (always fall back). Rows predicted "
        "OUT_OF_SCOPE are never routed (R4.2, R6.6).",
        "target_precision": m.TARGET_PRECISION,
        "min_routed": m.MIN_ROUTED,
        "fitted_on": list(DEV_SPLITS),
        "dev_precision": float(thr.dev.precision) if thr.dev.routed else None,
        "dev_coverage": float(thr.dev.coverage),
        "dev_routed": int(thr.dev.routed),
        "dev_rows": int(thr.dev.n),
        "calibration": cal.to_dict(),
    }
    return res, entry


def _check(value: float, op: str, target: float) -> bool:
    if value != value:  # NaN
        return False
    return {">=": value >= target, "<=": value <= target, "<": value < target}[op]


def targets(res: dict[str, Any]) -> list[dict[str, Any]]:
    """Every SPEC 10.1 target. `met` is None for targets that cannot be measured yet."""
    rw, rt = res["realworld_test"], res["routing_test"]
    rows = [
        ("Macro F1, realworld_test", rw["macro_f1"], ">=", 0.80,
         f"topics measured {rw['topics_measured']}"),
        ("ECE, realworld_test, after calibration", rw["ece_calibrated"], "<=", 0.05, ""),
        ("Routed precision at threshold, realworld_test + oos_test",
         rt["realworld_plus_oos"]["precision"], ">=", 0.97, "threshold fitted on dev (R6.5)"),
        ("Fallback rate, realworld_test", rt["realworld_fallback_rate"], "<=", 0.20, ""),
        ("oos_test routed to fallback", rt["oos_fallback_rate"], ">=", 0.80, ""),
    ]  # fmt: skip
    out: list[dict[str, Any]] = [
        {
            "metric": name,
            "value": value,
            "op": op,
            "target": target,
            "met": _check(value, op, target),
            "note": note,
        }
        for name, value, op, target, note in rows
    ]
    out += [
        {"metric": name, "value": None, "op": "", "target": None, "met": None, "note": note}
        for name, note in NOT_MEASURABLE
    ]
    return out


def all_measurable_met(rows: Sequence[Mapping[str, Any]]) -> bool:
    measured = [r for r in rows if r["met"] is not None]
    return bool(measured) and all(r["met"] for r in measured)


def _flat_metrics(res: dict[str, Any], latency: LatencyResult | None) -> dict[str, float]:
    rw, rt = res["realworld_test"], res["routing_test"]
    out = {
        "b77_val_macro_f1": res["b77_val"]["macro_f1"],
        "realworld_dev_macro_f1": res["realworld_dev"]["macro_f1"],
        "realworld_test_accuracy": rw["accuracy"],
        "realworld_test_macro_f1": rw["macro_f1"],
        "realworld_test_ece_raw": rw["ece_raw"],
        "realworld_test_ece_calibrated": rw["ece_calibrated"],
        "realworld_test_fallback_rate": rt["realworld_fallback_rate"],
        "routed_precision_realworld_oos_test": rt["realworld_plus_oos"]["precision"],
        "oos_test_fallback_rate": rt["oos_fallback_rate"],
        "threshold": res["threshold"]["value"],
        "dev_routed_precision": res["threshold"]["dev"]["precision"],
        "dev_coverage": res["threshold"]["dev"]["coverage"],
    }
    for s in rw["per_topic"]:
        out[f"realworld_test_f1_{s['topic']}"] = s["f1"]
    if latency is not None:
        out |= {
            "latency_single_p50_ms": latency.single_p50_ms,
            "latency_single_p95_ms": latency.single_p95_ms,
            "latency_batch32_p50_ms": latency.batch_p50_ms,
            "latency_batch32_p95_ms": latency.batch_p95_ms,
        }
    return {k: float(v) for k, v in out.items() if v == v}  # drop NaN


def _json_default(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"not JSON serialisable: {type(value)}")


def load_model(resolved: ResolvedModel, embedder: Embedder) -> LogregClassifier:
    if not resolved.name.endswith("-logreg"):
        raise NotImplementedError(f"eval harness supports logreg models only, got {resolved.name}")
    return LogregClassifier(embedder, load_sklearn_checked(resolved), resolved.version)


def _guard_report(json_path: Path, train_run_id: str, force: bool) -> None:
    """Never overwrite a committed report of another training run (e.g. logreg-v1)."""
    if force or not json_path.exists():
        return
    try:
        previous = json.loads(json_path.read_text(encoding="utf-8"))["meta"]["train_run_id"]
    except (ValueError, KeyError, TypeError):
        previous = None
    if previous != train_run_id:
        raise ReportExists(
            f"{json_path} belongs to training run {previous}; pass --report-name <new name> "
            "(or --force to overwrite)"
        )


def _current_alias(client: MlflowClient, name: str, alias: str) -> str | None:
    try:
        return str(client.get_model_version_by_alias(name, alias).version)
    except MlflowException:
        return None


def apply_alias_rule(
    client: MlflowClient, resolved: ResolvedModel, passed: bool, promote: bool
) -> dict[str, Any]:
    """R6.2: only a passing eval moves @challenger; a failing one leaves it unchanged."""
    before = _current_alias(client, resolved.name, CHALLENGER)
    if passed and promote:
        client.set_registered_model_alias(resolved.name, CHALLENGER, resolved.version)
        action = f"@{CHALLENGER} set to version {resolved.version}"
    elif passed:
        action = f"all targets met, but promotion was disabled; @{CHALLENGER} unchanged"
    else:
        action = f"not every measurable SPEC 10.1 target was met; @{CHALLENGER} unchanged"
    return {
        "alias": CHALLENGER,
        "before": before,
        "after": _current_alias(client, resolved.name, CHALLENGER),
        "all_measurable_targets_met": passed,
        "action": action,
    }


def evaluate(
    model_uri: str,
    opts: EvalOptions,
    make_embedder: Callable[[str], Embedder] = FastEmbedEmbedder,
) -> dict[str, Any]:
    client = MlflowClient()
    resolved = resolve_model(model_uri, client)
    embedder = make_embedder(resolved.params["embedding.model_name"])
    model = load_model(resolved, embedder)
    short = resolved.name.removeprefix("support-router-")
    stem = opts.report_name or f"{short}-v{resolved.version}"
    plot_dir = opts.out_dir / stem
    json_path = opts.out_dir / f"{stem}.json"
    md_path = opts.out_dir / f"{stem}.md"
    _guard_report(json_path, resolved.run_id, opts.force)
    prev: dict[str, Any] | None = None
    if opts.compare_to is not None:  # checked before any scoring
        prev = json.loads(opts.compare_to.read_text(encoding="utf-8"))
        check_comparable(prev, opts.compare_to.stem)

    frames = load_splits(opts.data_dir)
    scored = {n: score_split(model, embedder, df, n, opts.cache_dir) for n, df in frames.items()}

    ensure_experiment(EXPERIMENT, opts.artifact_root)
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=f"eval-{stem}") as run:
        run_id = run.info.run_id
        commit = git_sha()  # before this run writes its own tracked reports and plots
        res, entry = evaluate_scores(scored, opts, plot_dir, stem)
        lat: LatencyResult | None = None
        if opts.latency:
            texts = frames["realworld_dev"]["text"].tolist()
            lat = bench(model.predict, texts, opts.latency_single, opts.latency_batches)
            res["latency"] = asdict(lat) | {"batch_p50_per_query_ms": lat.batch_p50_per_query_ms}
        res["targets"] = targets(res)
        res["meta"] = {
            "model_uri": model_uri,
            "registered_name": resolved.name,
            "registered_version": resolved.version,
            "train_run_id": resolved.run_id,
            "eval_run_id": run_id,
            "git_sha": commit,
            "embedding_model": resolved.params["embedding.model_name"],
            "logreg_C": resolved.params.get("logreg.C"),
            "classes": list(dict.fromkeys(str(c) for c in model.classes)),
            "seed": opts.seed,
            "n_bootstrap": opts.n_bootstrap,
            "command": opts.command,
            "data_md5": data_hashes({n: opts.data_dir / f"{n}.parquet" for n in SPLITS}),
            "train_data_md5": {
                k: v
                for k, v in sorted(client.get_run(resolved.run_id).data.tags.items())
                if k.startswith("data.")
            },
        }
        if prev is not None and opts.compare_to is not None:
            res["comparison"] = comparison(res, prev, opts.compare_to.stem)
        res["alias"] = apply_alias_rule(
            client, resolved, all_measurable_met(res["targets"]), opts.promote
        )
        entry |= {
            "model_uri": f"models:/{resolved.name}/{resolved.version}",
            "train_run_id": resolved.run_id,
            "eval_run_id": run_id,
            "data_md5": {
                k: v
                for k, v in res["meta"]["data_md5"].items()
                if any(f".{d}." in k for d in DEV_SPLITS)
            },
        }
        res["threshold"]["sha256"] = write_threshold_entry(short, entry, opts.thresholds_path)

        opts.out_dir.mkdir(parents=True, exist_ok=True)
        json_path.write_text(
            json.dumps(res, indent=2, default=_json_default) + "\n", encoding="utf-8"
        )
        md_path.write_text(render_report(res, stem), encoding="utf-8")

        mlflow.set_tags(
            {
                "stage": "eval",
                "model": short,
                "model_uri": model_uri,
                "registered_version": resolved.version,
                "train_run_id": resolved.run_id,
                "git_sha": res["meta"]["git_sha"],
                "all_measurable_targets_met": str(res["alias"]["all_measurable_targets_met"]),
                "alias_action": res["alias"]["action"],
                **res["meta"]["data_md5"],
            }
        )
        mlflow.log_params(
            {
                "calibration": res["calibration"]["method"],
                "threshold": res["threshold"]["value"],
                "threshold_qualified": res["threshold"]["qualified"],
                "seed": opts.seed,
                "n_bootstrap": opts.n_bootstrap,
            }
        )
        flat = _flat_metrics(res, lat)
        mlflow.log_metrics(flat)
        mlflow.log_artifact(str(md_path), artifact_path="report")
        mlflow.log_artifact(str(json_path), artifact_path="report")
        mlflow.log_artifacts(str(plot_dir), artifact_path="report/plots")
        mlflow.log_artifact(str(opts.thresholds_path), artifact_path="config")
    # R6.1: the training run also carries its test metrics, tagged with the eval run.
    for key, value in flat.items():
        client.log_metric(resolved.run_id, f"eval.{key}", value)
    client.set_tag(resolved.run_id, "last_eval_run_id", run_id)
    print(
        f"run_eval: eval run {run_id}; report {md_path.as_posix()}; {res['alias']['action']}",
        flush=True,
    )
    return res


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate a registered classifier.")
    parser.add_argument(
        "--model",
        required=True,
        help="models:/<name>@<alias> or /<version>; or a DistilBERT dir such as models/distilbert",
    )
    parser.add_argument("--no-latency", action="store_true")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--report-name", default=None, help="report stem, e.g. logreg-v2")
    parser.add_argument("--force", action="store_true", help="overwrite another run's report")
    parser.add_argument(
        "--no-promote", action="store_true", help="never move @challenger, even on a pass"
    )
    parser.add_argument(
        "--compare-to",
        type=Path,
        default=None,
        help="an earlier report's JSON, e.g. reports/eval/logreg-v2.json, shown side by side",
    )
    args = parser.parse_args(argv)
    mlflow.set_tracking_uri(resolve_tracking_uri())
    opts = EvalOptions(
        n_bootstrap=args.bootstrap,
        latency=not args.no_latency,
        report_name=args.report_name,
        force=args.force,
        promote=not args.no_promote,
        compare_to=args.compare_to,
        command="python -m support_query_router.evaluation.run_eval "
        + " ".join(argv if argv is not None else sys.argv[1:]),
    )
    if args.model.startswith("models:/"):
        evaluate(args.model, opts)
    else:  # Kaggle output (T-501), not in the registry
        from support_query_router.evaluation.encoder_eval import evaluate_encoder

        evaluate_encoder(Path(args.model), opts)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
