"""Evaluate the DistilBERT `encoder` from its Kaggle output (T-501) with the logreg harness.

Usage: task eval MODEL=models/distilbert   (writes reports/eval/distilbert-v1.{md,json})

Same metrics, calibration choice and R6.5 threshold as `run_eval.evaluate`, fitted on
realworld_dev + oos_dev only. The model is read from files with a sha256 check, not from the
MLflow registry, so no alias is moved. logreg numbers come from LOGREG_REFERENCE (or
--compare-to) for the "encoder >= logreg + 0.03" target.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

import mlflow

from support_query_router.evaluation.latency import LatencyResult, bench
from support_query_router.evaluation.report import check_comparable, comparison, render_report
from support_query_router.evaluation.run_eval import (
    DEV_SPLITS,
    EXPERIMENT,
    NOT_MEASURABLE,
    SPLITS,
    EvalOptions,
    _check,
    _flat_metrics,
    _guard_report,
    _json_default,
    evaluate_scores,
    load_splits,
    scored_from_logits,
    targets,
)
from support_query_router.evaluation.thresholds import write_threshold_entry
from support_query_router.models.distilbert import (
    NAME,
    Session,
    load_distilbert,
    ort_session,
    read_manifest,
)
from support_query_router.training.registry import ensure_experiment
from support_query_router.training.tracking import data_hashes, git_sha

LOGREG_REFERENCE = Path("reports/eval/logreg-v3.json")
F1_GAIN, INT8_DROP = 0.03, 0.01  # SPEC 10.1
F1_GAIN_ROW, INT8_ROW = NOT_MEASURABLE[0][0], NOT_MEASURABLE[2][0]
TRAIN_SPLITS = ("b77_train", "oos_train", "b77_val")


def encoder_targets(
    res: dict[str, Any], logreg: dict[str, Any] | None, manifest: dict[str, Any]
) -> list[dict[str, Any]]:
    """SPEC 10.1 targets; the two encoder rows are measured when their inputs exist."""
    measured: dict[str, dict[str, Any]] = {}
    if logreg is not None:
        gain = res["realworld_test"]["macro_f1"] - logreg["realworld_test"]["macro_f1"]
        note = (
            f"encoder minus logreg (eval run {logreg['meta']['eval_run_id']}); "
            "point estimates, the two test CIs overlap"
        )
        row = _row(F1_GAIN_ROW, gain, ">=", F1_GAIN, note)
        if logreg["meta"].get("data_md5") != res["meta"]["data_md5"]:
            row |= {"met": None, "note": note + "; NOT comparable: eval data differ"}
        measured[F1_GAIN_ROW] = row
    f1 = manifest.get("b77_val_macro_f1", {})
    if "onnx_fp32" in f1 and "onnx_int8" in f1:
        drop = f1["onnx_fp32"] - f1["onnx_int8"]
        note = (
            "b77_val, measured on Kaggle (manifest.json, batches of 64); int8 predictions shift "
            "slightly with batch size, so this eval scores one query at a time, as serving does"
        )
        measured[INT8_ROW] = _row(INT8_ROW, drop, "<", INT8_DROP, note)
    return [measured.get(t["metric"], t) for t in targets(res)]


def _row(metric: str, value: float, op: str, target: float, note: str) -> dict[str, Any]:
    return {
        "metric": metric,
        "value": value,
        "op": op,
        "target": target,
        "met": _check(value, op, target),
        "note": note,
    }


class TrainingDataMismatch(ValueError):
    """The Kaggle training files differ from the local DVC splits."""


def check_training_data(manifest: dict[str, Any], data_dir: Path) -> dict[str, str]:
    """The model must have been trained on the local b77_train, oos_train and b77_val."""
    local = data_hashes({n: data_dir / f"{n}.parquet" for n in TRAIN_SPLITS})
    if manifest.get("data_md5") != local:
        raise TrainingDataMismatch(
            f"manifest.json data_md5 {manifest.get('data_md5')} != local {local}; "
            "re-upload the current splits to Kaggle and retrain"
        )
    return local


def _model_lines(manifest: dict[str, Any], model_dir: Path, sha: str) -> list[str]:
    tr = manifest.get("train", {})
    return [
        f"- Model: `{model_dir.as_posix()}/model.onnx` ({manifest['version']}, int8 ONNX, "
        f"sha256 `{sha}`), fine-tuned from `{manifest['base_model']}` at revision "
        f"`{manifest['revision']}` on Kaggle ({manifest.get('versions', {}).get('gpu', '-')}).",
        f"- Trained on `b77_train` + `oos_train` ({tr.get('rows', '-')} rows, "
        f"{tr.get('out_of_scope_rows', '-')} OUT_OF_SCOPE), seed {manifest['seed']}, early "
        f"stopping on `b77_val` macro F1 ({tr.get('epochs_run', '-')} epochs run). Calibration "
        "and threshold fitted on `realworld_dev` + `oos_dev` only (ADR 0012). No `*_test` row "
        "was used for training, tuning, calibration, threshold or model selection.",
        "- Not in the MLflow registry (trained on Kaggle): no alias was moved.",
    ]


def evaluate_encoder(
    model_dir: Path,
    opts: EvalOptions,
    make_session: Callable[[Path], Session] = ort_session,
) -> dict[str, Any]:
    manifest = read_manifest(model_dir)
    sha = manifest["sha256"]["model.onnx"]
    model = load_distilbert(model_dir, make_session=make_session)
    train_md5 = check_training_data(manifest, opts.data_dir)
    stem = opts.report_name or str(manifest["version"])
    json_path, md_path = opts.out_dir / f"{stem}.json", opts.out_dir / f"{stem}.md"
    model_id = f"kaggle, model sha256 {sha[:12]}"  # no MLflow training run
    _guard_report(json_path, model_id, opts.force)
    ref_path = opts.compare_to or LOGREG_REFERENCE
    logreg = json.loads(ref_path.read_text(encoding="utf-8")) if ref_path.exists() else None
    if logreg is not None:
        check_comparable(logreg, ref_path.stem)

    commit = git_sha()  # before this run writes its own tracked reports and plots
    frames = load_splits(opts.data_dir)
    scored = {
        n: scored_from_logits(model.logits(df["text"].tolist()), model.classes, df, n)
        for n, df in frames.items()
    }
    ensure_experiment(EXPERIMENT, opts.artifact_root)
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=f"eval-{stem}") as run:
        res, entry = evaluate_scores(scored, opts, opts.out_dir / stem, stem)
        lat: LatencyResult | None = None
        if opts.latency:
            texts = frames["realworld_dev"]["text"].tolist()
            lat = bench(model.predict, texts, opts.latency_single, opts.latency_batches)
            res["latency"] = asdict(lat) | {"batch_p50_per_query_ms": lat.batch_p50_per_query_ms}
        res["meta"] = {
            "model_dir": model_dir.as_posix(),
            "model_version": model.version,
            "model_sha256": sha,
            "model_size_bytes": (model_dir / "model.onnx").stat().st_size,
            "train_run_id": model_id,
            "logreg_C": None,
            "eval_run_id": run.info.run_id,
            "git_sha": commit,
            "classes": [str(c) for c in model.classes],
            "seed": opts.seed,
            "n_bootstrap": opts.n_bootstrap,
            "command": opts.command,
            "data_md5": data_hashes({n: opts.data_dir / f"{n}.parquet" for n in SPLITS}),
            "train_data_md5": train_md5,
            "latency_note": "Tokenizer + int8 DistilBERT (onnxruntime)",
            "n1_p95_ms": 80,
            "kaggle_manifest": {k: v for k, v in manifest.items() if k != "labels"},
            "model_lines": _model_lines(manifest, model_dir, sha),
        }
        res["targets"] = encoder_targets(res, logreg, manifest)
        if logreg is not None:
            res["comparison"] = comparison(res, logreg, ref_path.stem)
        entry |= {
            "model_version": model.version,
            "model_sha256": sha,
            "eval_run_id": run.info.run_id,
            "data_md5": {
                k: v
                for k, v in res["meta"]["data_md5"].items()
                if any(f".{d}." in k for d in DEV_SPLITS)
            },
        }
        res["threshold"]["sha256"] = write_threshold_entry(NAME, entry, opts.thresholds_path)
        opts.out_dir.mkdir(parents=True, exist_ok=True)
        json_path.write_text(
            json.dumps(res, indent=2, default=_json_default) + "\n", encoding="utf-8", newline="\n"
        )
        md_path.write_text(render_report(res, stem), encoding="utf-8", newline="\n")

        mlflow.set_tags(
            {"stage": "eval", "model": NAME, "model_sha256": sha, "git_sha": res["meta"]["git_sha"]}
        )
        mlflow.set_tags(res["meta"]["data_md5"] | {f"train.{k}": v for k, v in train_md5.items()})
        mlflow.log_params(
            {
                "model_version": model.version,
                "base_model": manifest["base_model"],
                "revision": manifest["revision"],
                "calibration": res["calibration"]["method"],
                "threshold": res["threshold"]["value"],
                "threshold_qualified": res["threshold"]["qualified"],
                "seed": opts.seed,
            }
        )
        mlflow.log_metrics(_flat_metrics(res, lat))
        mlflow.log_dict(manifest, "model/manifest.json")
        mlflow.log_artifact(str(md_path), artifact_path="report")
        mlflow.log_artifact(str(json_path), artifact_path="report")
        mlflow.log_artifacts(str(opts.out_dir / stem), artifact_path="report/plots")
        mlflow.log_artifact(str(opts.thresholds_path), artifact_path="config")
    print(f"encoder_eval: eval run {run.info.run_id}; report {md_path.as_posix()}", flush=True)
    return res
