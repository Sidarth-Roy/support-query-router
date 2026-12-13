"""Eval harness (T-302): one command scores a registered model on every set.

Usage:
  uv run --group pipeline python -m support_query_router.evaluation.run_eval \
      --model models:/support-router-logreg@challenger

Calibration and the routing threshold are fitted on realworld_dev + oos_dev only (ADR 0012,
SPEC R6.5). Test sets are scored with the frozen calibrator and threshold, never tuned on.
Outputs: reports/eval/<model>-v<version>.md, .json and PNGs, configs/thresholds.yaml, and an
MLflow eval run whose ID tags every number in the report.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import numpy.typing as npt
import pandas as pd  # type: ignore[import-untyped]
from mlflow.tracking import MlflowClient

from support_query_router.evaluation import metrics as m
from support_query_router.evaluation.calibration_select import choose_calibrator
from support_query_router.evaluation.latency import LatencyResult, bench
from support_query_router.evaluation.plots import confusion_png, reliability_png
from support_query_router.evaluation.report import render_report
from support_query_router.evaluation.thresholds import THRESHOLDS_PATH, write_threshold_entry
from support_query_router.features.embeddings import Embedder, FastEmbedEmbedder, cached_embed
from support_query_router.models.calibration import raw_confidence
from support_query_router.models.logreg import LogregClassifier
from support_query_router.models.types import TOPICS
from support_query_router.training.registry import (
    ResolvedModel,
    ensure_experiment,
    load_sklearn_checked,
    resolve_model,
)
from support_query_router.training.tracking import data_hashes, git_sha, resolve_tracking_uri

SPLITS = (
    "bitext_val",
    "bitext_test",
    "realworld_dev",
    "realworld_test",
    "oos_dev",
    "oos_test",
)
DEV_SPLITS = ("realworld_dev", "oos_dev")
PRIMARY_LABEL_SOURCE = "dataset_map"
EXPERIMENT = "support-router"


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
    command: str = field(default="")


@dataclass(frozen=True)
class Scored:
    """Model outputs for one split."""

    frame: pd.DataFrame
    logits: npt.NDArray[np.float64]
    pred: list[str]
    correct: npt.NDArray[np.bool_]


def load_splits(data_dir: Path) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    for name in SPLITS:
        df = pd.read_parquet(data_dir / f"{name}.parquet")
        if "label_source" not in df.columns:
            df = df.assign(label_source=PRIMARY_LABEL_SOURCE)
        if "source" not in df.columns:
            df = df.assign(source="unknown")
        out[name] = df.reset_index(drop=True)
    return out


def score_split(
    model: LogregClassifier, embedder: Embedder, df: pd.DataFrame, name: str, cache_dir: Path
) -> Scored:
    vectors = cached_embed(embedder, df["text"].tolist(), name, cache_dir)
    logits = model.logits_from_embeddings(vectors)
    pred = [str(model.classes[i]) for i in logits.argmax(axis=1)]
    truth = df["topic"].tolist()
    correct = np.array(
        [t is not None and t == p for t, p in zip(truth, pred, strict=True)], dtype=bool
    )
    return Scored(df, logits, pred, correct)


def classification_block(
    y_true: Sequence[str], y_pred: Sequence[str], all_topics: bool
) -> dict[str, Any]:
    labels = list(TOPICS) if all_topics else m.measured_labels(y_true)
    return {
        "n": len(y_true),
        "accuracy": m.accuracy(y_true, y_pred),
        "macro_f1": m.macro_f1(y_true, y_pred, labels),
        "macro_f1_labels": labels,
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


def _subset(s: Scored, mask: npt.NDArray[np.bool_]) -> Scored:
    idx = np.flatnonzero(mask)
    return Scored(
        s.frame.iloc[idx].reset_index(drop=True),
        s.logits[idx],
        [s.pred[i] for i in idx],
        s.correct[idx],
    )


def _concat(parts: Sequence[Scored]) -> Scored:
    return Scored(
        pd.concat([p.frame for p in parts], ignore_index=True),
        np.concatenate([p.logits for p in parts]),
        [x for p in parts for x in p.pred],
        np.concatenate([p.correct for p in parts]),
    )


def evaluate_scores(
    scored: dict[str, Scored], opts: EvalOptions, plot_dir: Path, plot_prefix: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fit calibration + threshold on dev, then compute every metric. Returns (results, entry)."""
    dev = _concat([scored[n] for n in DEV_SPLITS])
    choice = choose_calibrator(dev.logits, dev.correct, folds=opts.cv_folds, seed=opts.seed)
    cal = choice.calibrator
    conf = {n: cal.confidence(s.logits) for n, s in scored.items()}
    raw = {n: raw_confidence(s.logits) for n, s in scored.items()}
    dev_conf = cal.confidence(dev.logits)
    thr = m.select_threshold(dev_conf, dev.correct)
    t = thr.threshold

    res: dict[str, Any] = {"splits": {n: len(s.frame) for n, s in scored.items()}}
    res["calibration"] = {
        "method": choice.method,
        "cv_folds": opts.cv_folds,
        "cv_ece": choice.cv_ece,
        "params": cal.to_dict(),
        "fitted_on": list(DEV_SPLITS),
        "dev_ece_after_fit": m.ece(dev_conf, dev.correct),
    }
    res["threshold"] = {
        "value": t,
        "qualified": thr.qualified,
        "reason": thr.reason,
        "target_precision": m.TARGET_PRECISION,
        "min_routed": m.MIN_ROUTED,
        "dev": routing_block(thr.dev),
        "dev_realworld": routing_block(
            m.routing_stats(conf["realworld_dev"], scored["realworld_dev"].correct, t)
        ),
        "dev_oos": routing_block(m.routing_stats(conf["oos_dev"], scored["oos_dev"].correct, t)),
    }
    best = m.best_supported(dev_conf, dev.correct)
    res["threshold"]["dev_best_supported"] = (
        routing_block(best) | {"threshold": best.threshold} if best else None
    )

    # Bitext (synthetic): all 11 topics.
    for name in ("bitext_val", "bitext_test"):
        s = scored[name]
        res[name] = classification_block(s.frame["topic"].tolist(), s.pred, all_topics=True)
    confusion_png(
        scored["bitext_test"].frame["topic"].tolist(),
        scored["bitext_test"].pred,
        TOPICS,
        plot_dir / f"{plot_prefix}-confusion-bitext_test.png",
        "bitext_test confusion (row-normalised colour, counts in cells)",
    )

    # Real-world test. Primary table: dataset_map rows only (R5.12).
    rw = scored["realworld_test"]
    primary_mask = (rw.frame["label_source"] == PRIMARY_LABEL_SOURCE).to_numpy()
    prim = _subset(rw, primary_mask)
    jury = _subset(rw, ~primary_mask)
    y_true = prim.frame["topic"].tolist()
    labels = m.measured_labels(y_true)
    prim_conf = cal.confidence(prim.logits)
    prim_raw = raw_confidence(prim.logits)
    block = classification_block(y_true, prim.pred, all_topics=False)
    block["topics_measured"] = f"{len(labels)}/{len(TOPICS)}"
    block["ece_raw"] = m.ece(prim_raw, prim.correct)
    block["ece_calibrated"] = m.ece(prim_conf, prim.correct)
    block["routing"] = routing_block(m.routing_stats(prim_conf, prim.correct, t))
    block["by_source"] = {
        str(src): classification_block(
            [y for y, k in zip(y_true, prim.frame["source"], strict=True) if k == src],
            [p for p, k in zip(prim.pred, prim.frame["source"], strict=True) if k == src],
            all_topics=False,
        )
        for src in sorted(prim.frame["source"].unique())
    }

    def _stat(fn: Callable[[npt.NDArray[np.int64]], float]) -> dict[str, float]:
        return ci_dict(m.bootstrap_ci(len(y_true), fn, opts.n_bootstrap, opts.seed))

    yt = np.array(y_true, dtype=object)
    yp = np.array(prim.pred, dtype=object)
    block["ci95"] = {
        "accuracy": _stat(lambda i: m.accuracy(list(yt[i]), list(yp[i]))),
        "macro_f1": _stat(lambda i: m.macro_f1(list(yt[i]), list(yp[i]), labels)),
        "ece_calibrated": _stat(lambda i: m.ece(prim_conf[i], prim.correct[i])),
        "fallback_rate": _stat(
            lambda i: m.routing_stats(prim_conf[i], prim.correct[i], t).fallback_rate
        ),
    }
    res["realworld_test"] = block
    res["realworld_test_jury"] = (
        classification_block(jury.frame["topic"].tolist(), jury.pred, all_topics=False)
        if len(jury.frame)
        else None
    )
    confusion_png(
        y_true,
        prim.pred,
        TOPICS,
        plot_dir / f"{plot_prefix}-confusion-realworld_test.png",
        f"realworld_test (dataset_map rows) confusion; measured topics {', '.join(labels)}",
    )
    reliability_png(
        {
            "uncalibrated": m.reliability_bins(prim_raw, prim.correct),
            f"calibrated ({choice.method})": m.reliability_bins(prim_conf, prim.correct),
        },
        plot_dir / f"{plot_prefix}-reliability-realworld_test.png",
        "Reliability, realworld_test (dataset_map rows)",
    )
    dev_raw = raw_confidence(dev.logits)
    reliability_png(
        {
            "uncalibrated": m.reliability_bins(dev_raw, dev.correct),
            f"calibrated ({choice.method}, in-sample)": m.reliability_bins(dev_conf, dev.correct),
        },
        plot_dir / f"{plot_prefix}-reliability-dev.png",
        "Reliability, realworld_dev + oos_dev (fit set)",
    )

    # Routing on realworld_test + oos_test (out-of-scope rows count as wrong when routed).
    oos = scored["oos_test"]
    both = _concat([prim, oos])
    both_conf = np.concatenate([prim_conf, conf["oos_test"]])
    routed = m.routing_stats(both_conf, both.correct, t)
    res["routing_test"] = {
        "realworld_plus_oos": routing_block(routed),
        "realworld_plus_oos_precision_ci95": ci_dict(
            m.bootstrap_ci(
                len(both_conf),
                lambda i: m.routing_stats(both_conf[i], both.correct[i], t).precision,
                opts.n_bootstrap,
                opts.seed,
            )
        ),
        "realworld_fallback_rate": block["routing"]["fallback_rate"],
        "oos": routing_block(m.routing_stats(conf["oos_test"], oos.correct, t)),
        "oos_fallback_rate": m.routing_stats(conf["oos_test"], oos.correct, t).fallback_rate,
        "ece_realworld_plus_oos_raw": m.ece(
            np.concatenate([prim_raw, raw["oos_test"]]), both.correct
        ),
        "ece_realworld_plus_oos_calibrated": m.ece(both_conf, both.correct),
    }
    res["realworld_dev"] = classification_block(
        scored["realworld_dev"].frame["topic"].tolist(), scored["realworld_dev"].pred, False
    )

    entry = {
        "threshold": float(t),
        "qualified": bool(thr.qualified),
        "rule": "SPEC R6.5: smallest t with routed precision >= target for every t' >= t "
        "routing >= min_routed dev rows; else 1.0",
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


def targets(res: dict[str, Any], latency: LatencyResult | None) -> list[dict[str, Any]]:
    """SPEC 10.1 targets that apply to `logreg`, each marked met or not met."""
    rw = res["realworld_test"]
    rt = res["routing_test"]
    rows = [
        ("Macro F1, bitext_test", res["bitext_test"]["macro_f1"], ">=", 0.95, ""),
        (
            "Macro F1, realworld_test",
            rw["macro_f1"],
            ">=",
            0.80,
            f"measured topics only ({rw['topics_measured']})",
        ),
        ("ECE, realworld_test, after calibration", rw["ece_calibrated"], "<=", 0.05, ""),
        (
            "Routed precision at threshold, realworld_test + oos_test",
            rt["realworld_plus_oos"]["precision"],
            ">=",
            0.97,
            "",
        ),
        ("Fallback rate, realworld_test", rt["realworld_fallback_rate"], "<=", 0.20, ""),
        ("oos_test routed to fallback", rt["oos_fallback_rate"], ">=", 0.80, ""),
    ]
    if latency is not None:
        rows.append(
            (
                "p95 latency, single query (ms)",
                latency.single_p95_ms,
                "<=",
                30.0,
                "N1 is server-side on ubuntu-latest; this is in-process on the dev laptop",
            )
        )
    out = []
    for name, value, op, target, note in rows:
        ok = (
            value == value  # not NaN
            and (value >= target if op == ">=" else value <= target)
        )
        out.append(
            {"metric": name, "value": value, "op": op, "target": target, "met": ok, "note": note}
        )
    return out


def _flat_metrics(res: dict[str, Any], latency: LatencyResult | None) -> dict[str, float]:
    rw, rt = res["realworld_test"], res["routing_test"]
    out = {
        "bitext_val_macro_f1": res["bitext_val"]["macro_f1"],
        "bitext_test_accuracy": res["bitext_test"]["accuracy"],
        "bitext_test_macro_f1": res["bitext_test"]["macro_f1"],
        "realworld_test_accuracy": rw["accuracy"],
        "realworld_test_macro_f1_measured": rw["macro_f1"],
        "realworld_test_ece_raw": rw["ece_raw"],
        "realworld_test_ece_calibrated": rw["ece_calibrated"],
        "realworld_test_fallback_rate": rt["realworld_fallback_rate"],
        "routed_precision_realworld_oos_test": rt["realworld_plus_oos"]["precision"],
        "oos_test_fallback_rate": rt["oos_fallback_rate"],
        "threshold": res["threshold"]["value"],
        "dev_routed_precision": res["threshold"]["dev"]["precision"],
        "dev_coverage": res["threshold"]["dev"]["coverage"],
    }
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
    stem = f"{short}-v{resolved.version}"
    plot_dir = opts.out_dir / stem

    frames = load_splits(opts.data_dir)
    scored = {n: score_split(model, embedder, df, n, opts.cache_dir) for n, df in frames.items()}

    ensure_experiment(EXPERIMENT, opts.artifact_root)
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=f"eval-{stem}") as run:
        run_id = run.info.run_id
        res, entry = evaluate_scores(scored, opts, plot_dir, stem)
        lat: LatencyResult | None = None
        if opts.latency:
            texts = frames["realworld_dev"]["text"].tolist()
            lat = bench(model.predict, texts, opts.latency_single, opts.latency_batches)
            res["latency"] = asdict(lat) | {"batch_p50_per_query_ms": lat.batch_p50_per_query_ms}
        res["targets"] = targets(res, lat)
        res["meta"] = {
            "model_uri": model_uri,
            "registered_name": resolved.name,
            "registered_version": resolved.version,
            "train_run_id": resolved.run_id,
            "eval_run_id": run_id,
            "git_sha": git_sha(),
            "embedding_model": resolved.params["embedding.model_name"],
            "logreg_C": resolved.params.get("logreg.C"),
            "seed": opts.seed,
            "n_bootstrap": opts.n_bootstrap,
            "command": opts.command,
            "data_md5": data_hashes({n: opts.data_dir / f"{n}.parquet" for n in SPLITS}),
        }
        entry |= {
            "model_uri": f"models:/{resolved.name}/{resolved.version}",
            "eval_run_id": run_id,
            "data_md5": {
                k: v
                for k, v in res["meta"]["data_md5"].items()
                if any(f".{d}." in k for d in DEV_SPLITS)
            },
        }
        res["threshold"]["sha256"] = write_threshold_entry(short, entry, opts.thresholds_path)

        json_path = opts.out_dir / f"{stem}.json"
        md_path = opts.out_dir / f"{stem}.md"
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
    print(f"run_eval: eval run {run_id}; report {md_path.as_posix()}", flush=True)
    return res


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate a registered classifier.")
    parser.add_argument("--model", required=True, help="models:/<name>@<alias> or /<version>")
    parser.add_argument("--no-latency", action="store_true")
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args(argv)
    mlflow.set_tracking_uri(resolve_tracking_uri())
    opts = EvalOptions(
        n_bootstrap=args.bootstrap,
        latency=not args.no_latency,
        command="python -m support_query_router.evaluation.run_eval "
        + " ".join(argv or sys.argv[1:]),
    )
    evaluate(args.model, opts)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
