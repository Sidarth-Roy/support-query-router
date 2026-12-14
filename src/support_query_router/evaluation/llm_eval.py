"""Evaluate the `llm` classifier (T-401): calibrate and pick the threshold on dev, report on test.

Usage:
  uv run --group pipeline python -m support_query_router.evaluation.llm_eval \
      [--fraction 0.25] [--logreg-model-dir DIR] [--record-cassette PATH]

The free Groq tier (about 1,000 requests and 200K tokens a day) cannot score every row, so each
split is sampled: a seeded, topic-stratified fraction, the same for dev and test, so the
out-of-scope share of each mixture is kept (R5.13). Queries go 50 per request. Answers are cached
per text (R5.9): a stopped run resumes, and a rerun makes no API calls. Isotonic calibration and
the threshold are fitted on realworld_dev + oos_dev only (R6.5); test rows are only scored.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import mlflow
import numpy as np
import numpy.typing as npt
import pandas as pd  # type: ignore[import-untyped]
from sklearn.isotonic import IsotonicRegression  # type: ignore[import-untyped]
from sklearn.model_selection import StratifiedKFold  # type: ignore[import-untyped]

from support_query_router.data.taxonomy import load_taxonomy
from support_query_router.evaluation import metrics as m
from support_query_router.evaluation.run_eval import (
    PRIMARY_LABEL_SOURCE,
    ci_dict,
    classification_block,
    load_splits,
    routing_block,
    truth_labels,
)
from support_query_router.evaluation.thresholds import (
    THRESHOLDS_PATH,
    load_threshold_entry,
    write_threshold_entry,
)
from support_query_router.llm.batch import Budget, BudgetExhausted, numbered
from support_query_router.llm.batch import collect as batch_collect
from support_query_router.llm.cache import DEFAULT_CACHE_DIR, DiskCache
from support_query_router.llm.groq import GroqClient, Reply
from support_query_router.llm.http import LlmError
from support_query_router.llm.keys import api_key
from support_query_router.models import llm
from support_query_router.models.types import OUT_OF_SCOPE
from support_query_router.training.config import FrozenSplitError, is_test_split
from support_query_router.training.registry import ensure_experiment
from support_query_router.training.tracking import data_hashes, git_sha, resolve_tracking_uri

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]

DEV_SPLITS = ("realworld_dev", "oos_dev")
TEST_SPLITS = ("realworld_test", "oos_test")
EXPERIMENT = "support-router-llm"
NO_ANSWER = "NO_ANSWER"
BATCH_SIZE = 50
BATCH_DEADLINE_S = 180.0  # offline scoring waits out 429s; serving keeps 3 s (SPEC 6.2)
BATCH_RETRIES = 6
FEW_SHOT_PER_TOPIC = 3


@dataclass
class Options:
    data_dir: Path = Path("data/processed")
    cache_dir: Path = DEFAULT_CACHE_DIR
    out_dir: Path = Path("reports/eval")
    report_name: str = "llm-v1"
    thresholds_path: Path = THRESHOLDS_PATH
    compare_to: Path = Path("reports/eval/logreg-v3.json")
    logreg_model_dir: Path | None = None
    env_file: Path = Path(".env")
    artifact_root: Path | None = None
    fraction: float = 0.25
    seed: int = 42
    n_bootstrap: int = 1000
    cv_folds: int = 5
    budget: Budget = field(default_factory=Budget)
    command: str = ""


# --- sampling and scoring --------------------------------------------------------------------


def sample(df: pd.DataFrame, fraction: float, seed: int) -> pd.DataFrame:
    """round(fraction * n) rows per topic, ranked by sha256(seed:id): stable and seeded."""
    keyed = df.assign(_k=[hashlib.sha256(f"{seed}:{i}".encode()).hexdigest() for i in df["id"]])
    parts = [g.head(round(fraction * len(g))) for _, g in keyed.sort_values("_k").groupby("topic")]
    return pd.concat(parts).drop(columns="_k").sort_values("id").reset_index(drop=True)


def build_prompt(data_dir: Path, seed: int) -> str:
    """Fill prompts/classify_v1.md with the taxonomy and b77_train examples only."""
    train = pd.read_parquet(data_dir / "b77_train.parquet")
    rows = zip(train["id"], train["text"], train["topic"], strict=True)
    examples = llm.pick_examples(rows, FEW_SHOT_PER_TOPIC, seed)
    return llm.render_prompt(llm.PROMPT_PATH.read_text(encoding="utf-8"), load_taxonomy(), examples)


def collect(
    clf: llm.LlmClassifier, texts: Sequence[str], budget: Budget, batch_size: int = BATCH_SIZE
) -> list[dict[str, Any] | None]:
    """Cached answers for `texts`; only uncached ones go to the API, `batch_size` per request."""
    if clf.cache is None:
        raise ValueError("offline scoring needs a cache")

    def ask(chunk: Sequence[str]) -> Reply:
        return clf.client.chat_json(
            clf.model,
            clf.system_prompt,
            numbered(chunk),
            llm.SCHEMA,
            BATCH_DEADLINE_S,
            BATCH_RETRIES,
        )

    return batch_collect(texts, clf.cache, clf.model, clf.version, ask, budget, batch_size)


@dataclass(frozen=True)
class Scored:
    truth: list[str]
    pred: list[str]
    raw: FloatArray  # self-reported confidence; 0 when there is no answer

    @property
    def correct(self) -> BoolArray:
        return np.array([t == p for t, p in zip(self.truth, self.pred, strict=True)], dtype=bool)

    @property
    def answered(self) -> BoolArray:
        return np.array([p != NO_ANSWER for p in self.pred], dtype=bool)

    @property
    def routable(self) -> BoolArray:
        """R4.2: OUT_OF_SCOPE and missing answers are never routed."""
        return np.array([p not in (OUT_OF_SCOPE, NO_ANSWER) for p in self.pred], dtype=bool)


def score(answers: Sequence[dict[str, Any] | None], truth: Sequence[str]) -> Scored:
    parsed = [llm.raw_answer(a) for a in answers]
    pred = [p[0] if p else NO_ANSWER for p in parsed]
    raw = np.array([p[1] if p else 0.0 for p in parsed], dtype=np.float64)
    return Scored(list(truth), pred, raw)


def concat(parts: Sequence[Scored]) -> Scored:
    return Scored(
        [t for p in parts for t in p.truth],
        [x for p in parts for x in p.pred],
        np.concatenate([p.raw for p in parts]),
    )


# --- calibration and threshold (dev only) ----------------------------------------------------


def fit_isotonic(conf: FloatArray, correct: BoolArray) -> tuple[list[float], list[float]]:
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    iso.fit(conf, correct.astype(np.float64))
    return [float(v) for v in iso.X_thresholds_], [float(v) for v in iso.y_thresholds_]


def apply_map(conf: FloatArray, xy: tuple[list[float], list[float]]) -> FloatArray:
    out: FloatArray = np.interp(conf, xy[0], xy[1])
    return out


def cv_ece_isotonic(conf: FloatArray, correct: BoolArray, folds: int, seed: int) -> float:
    oof = np.zeros(len(conf), dtype=np.float64)
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    for fit_idx, held_idx in splitter.split(conf, correct.astype(int)):
        oof[held_idx] = apply_map(conf[held_idx], fit_isotonic(conf[fit_idx], correct[fit_idx]))
    return m.ece(oof, correct)


@dataclass(frozen=True)
class Routing:
    xy: tuple[list[float], list[float]]
    threshold: m.ThresholdChoice
    cv_ece: dict[str, float]

    @property
    def t(self) -> float:
        return self.threshold.threshold if self.threshold.qualified else float("inf")

    def conf(self, s: Scored) -> FloatArray:
        return np.where(s.answered, apply_map(s.raw, self.xy), 0.0)


def fit_routing(dev: dict[str, Scored], folds: int, seed: int) -> Routing:
    frozen = sorted(n for n in dev if is_test_split(Path(f"{n}.parquet")))
    if frozen:
        raise FrozenSplitError(f"calibration and thresholds never see test splits: {frozen}")
    s = concat([dev[n] for n in sorted(dev)])
    ok = s.answered
    xy = fit_isotonic(s.raw[ok], s.correct[ok])
    cv = {
        "none": m.ece(s.raw[ok], s.correct[ok]),
        "isotonic": cv_ece_isotonic(s.raw[ok], s.correct[ok], folds, seed),
    }
    conf = np.where(ok, apply_map(s.raw, xy), 0.0)
    return Routing(xy, m.select_threshold(conf, s.correct, routable=s.routable), cv)


# --- metrics ---------------------------------------------------------------------------------


def test_metrics(
    rw: Scored,
    oos: Scored,
    rw_conf: FloatArray,
    oos_conf: FloatArray,
    t: float,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    """Every SPEC 10.1 metric on the test rows, with 95% bootstrap CIs."""
    labels = m.measured_labels(rw.truth)
    yt, yp = np.array(rw.truth, dtype=object), np.array(rw.pred, dtype=object)
    rc, rr = rw.correct, rw.routable
    both_conf = np.concatenate([rw_conf, oos_conf])
    both_c = np.concatenate([rc, oos.correct])
    both_r = np.concatenate([rr, oos.routable])

    def ci(n: int, fn: Any) -> dict[str, float]:
        return ci_dict(m.bootstrap_ci(n, fn, n_boot, seed))

    block = classification_block(rw.truth, rw.pred, all_topics=False)
    block |= {
        "answered": float(rw.answered.mean()),
        "ece_raw": m.ece(rw.raw, rc),
        "ece_calibrated": m.ece(rw_conf, rc),
        "routing": routing_block(m.routing_stats(rw_conf, rc, t, rr)),
        "ci95": {
            "accuracy": ci(len(yt), lambda i: m.accuracy(list(yt[i]), list(yp[i]))),
            "macro_f1": ci(len(yt), lambda i: m.macro_f1(list(yt[i]), list(yp[i]), labels)),
            "ece_raw": ci(len(yt), lambda i: m.ece(rw.raw[i], rc[i])),
            "ece_calibrated": ci(len(yt), lambda i: m.ece(rw_conf[i], rc[i])),
            "fallback_rate": ci(
                len(yt), lambda i: m.routing_stats(rw_conf[i], rc[i], t, rr[i]).fallback_rate
            ),
        },
    }
    oos_stats = m.routing_stats(oos_conf, oos.correct, t, oos.routable)
    routing = {
        "realworld_plus_oos": routing_block(m.routing_stats(both_conf, both_c, t, both_r)),
        "realworld_plus_oos_precision_ci95": ci(
            len(both_c),
            lambda i: m.routing_stats(both_conf[i], both_c[i], t, both_r[i]).precision,
        ),
        "oos": routing_block(oos_stats),
        "oos_fallback_rate_ci95": ci(
            len(oos_conf),
            lambda i: (
                m.routing_stats(oos_conf[i], oos.correct[i], t, oos.routable[i]).fallback_rate
            ),
        ),
        "oos_predicted_out_of_scope": float(np.mean([p == OUT_OF_SCOPE for p in oos.pred])),
        "oos_answered": float(oos.answered.mean()),
    }
    return {"realworld_test": block, "routing_test": routing}


def logreg_scores(
    model_dir: Path, frames: dict[str, pd.DataFrame], thresholds_path: Path
) -> tuple[dict[str, Scored], FloatArray, FloatArray, float, str]:
    """logreg v3 on the same sampled test rows, with its stored calibrator and threshold."""
    import mlflow.sklearn

    from support_query_router.features.embeddings import FastEmbedEmbedder
    from support_query_router.models.calibration import calibrator_from_dict
    from support_query_router.models.logreg import LogregClassifier
    from support_query_router.training.tracking import file_sha256

    entry = load_threshold_entry("logreg", thresholds_path)
    sha = file_sha256(model_dir / "model.skops")
    model = LogregClassifier(
        FastEmbedEmbedder("BAAI/bge-small-en-v1.5"),
        mlflow.sklearn.load_model(str(model_dir)),
        entry["model_uri"],
        calibrator_from_dict(entry["calibration"]),
    )
    out: dict[str, Scored] = {}
    conf: list[FloatArray] = []
    for name in TEST_SPLITS:
        preds = model.predict(frames[name]["text"].tolist())
        out[name] = Scored(
            truth_labels(frames[name], name),
            [str(p.topic) for p in preds],
            np.array([p.confidence for p in preds], dtype=np.float64),
        )
        conf.append(out[name].raw)
    t = entry["threshold"] if entry["qualified"] else float("inf")
    return out, conf[0], conf[1], float(t), sha


# --- report ----------------------------------------------------------------------------------


def _f(x: Any, nd: int = 3) -> str:
    return "-" if x is None or x != x else f"{x:.{nd}f}"


def _ci(block: dict[str, float]) -> str:
    return f"{_f(block['estimate'])} [{_f(block['lower'])}, {_f(block['upper'])}]"


def _targets(res: dict[str, Any]) -> list[tuple[str, float, str, float]]:
    rw, rt = res["realworld_test"], res["routing_test"]
    return [
        ("Macro F1, realworld_test", rw["macro_f1"], ">=", 0.80),
        ("ECE, realworld_test, after calibration", rw["ece_calibrated"], "<=", 0.05),
        ("Routed precision, realworld_test + oos_test", rt["realworld_plus_oos"]["precision"],
         ">=", 0.97),
        ("Fallback rate, realworld_test", rw["routing"]["fallback_rate"], "<=", 0.20),
        ("oos_test routed to fallback", rt["oos"]["fallback_rate"], ">=", 0.80),
    ]  # fmt: skip


def _met(value: float, op: str, target: float) -> str:
    ok = value == value and (value >= target if op == ">=" else value <= target)
    return "met" if ok else "NOT met"


def render(res: dict[str, Any]) -> str:
    meta, thr, cal = res["meta"], res["threshold"], res["calibration"]
    rw, rt = res["realworld_test"], res["routing_test"]
    run = f"(MLflow run `{meta['eval_run_id']}`)"
    rows = ", ".join(f"{n} {k}" for n, k in meta["rows"].items())
    lines = [
        f"# Eval report: {meta['report_name']}",
        "",
        f"Generated by `{meta['command']}`. Do not edit by hand. Every number below comes from "
        f"`reports/eval/{meta['report_name']}.json`, written by the same command {run}.",
        "",
        f"- Model: Groq `{meta['model']}`, temperature 0, reasoning effort low, strict JSON "
        f"schema `{{topic, confidence}}`.",
        f"- Prompt: `{meta['prompt_version']}` = `prompts/classify_v1.md` filled with the "
        f"taxonomy and {meta['few_shot']} seeded `b77_train` examples (sha256 "
        f"`{meta['prompt_sha256']}`). The filled prompt contains dataset rows, so it is logged "
        "to MLflow, not committed.",
        f"- Git SHA `{meta['git_sha']}`; seed {meta['seed']}; {meta['n_bootstrap']} bootstrap "
        "resamples.",
        f"- **Sampled rows.** The free tier cannot score every row, so each split is a seeded, "
        f"topic-stratified {meta['fraction']:.0%} sample (rows: {rows}). CIs are wider "
        "than for a full-set run; read them, not the point estimates.",
        f"- **Batched scoring.** Offline, {meta['batch_size']} queries go in one request "
        "(numbered list, one answer per id); served requests carry one query with a 3 s "
        "deadline. Answers can differ slightly between the two modes.",
        "- Calibration (isotonic on self-reported confidence) and threshold fitted on "
        "`realworld_dev` + `oos_dev` samples only (R6.5). No test row was used for prompt "
        "design, calibration or threshold selection.",
        f"- API usage of this run: {meta['api_requests']} requests, {meta['api_tokens']} "
        "tokens (0 means every answer came from the cache, R5.9); "
        f"answers cached under `{meta['cache_dir']}` ({meta['cache_entries']} entries).",
        "",
        f"## SPEC 10.1 targets, sampled test rows {run}",
        "",
        "| metric | value | target | result |",
        "|---|---|---|---|",
    ]
    lines += [f"| {n} | {_f(v)} | {op} {t} | {_met(v, op, t)} |" for n, v, op, t in _targets(res)]
    lines += [
        "",
        f"## Comparison with logreg-v3 {run}",
        "",
        "`llm` and `logreg (same rows)` are scored on the identical sampled test rows (R5.12, "
        "all `dataset_map`); `logreg-v3 (full test)` is copied from "
        f"`{meta['compare_to']}` (MLflow eval run `{meta['compare_run_id']}`). "
        "95% bootstrap CIs in brackets.",
        "",
    ]
    cols = [("llm (sampled)", res)]
    if res.get("logreg_same_rows"):
        cols.append(("logreg-v3 (same rows)", res["logreg_same_rows"]))
    full = res["logreg_v3_full"]
    head = " | ".join(c for c, _ in cols)
    lines += [f"| metric | {head} | logreg-v3 (full test) |", "|---" * (len(cols) + 2) + "|"]

    def row(name: str, get: Any, get_full: Any) -> str:
        vals = " | ".join(get(r) for _, r in cols)
        return f"| {name} | {vals} | {get_full(full)} |"

    lines += [
        row(
            "realworld_test rows",
            lambda r: str(r["realworld_test"]["n"]),
            lambda f: str(f["realworld_test"]["n"]),
        ),
        row(
            "Macro F1",
            lambda r: _ci(r["realworld_test"]["ci95"]["macro_f1"]),
            lambda f: _ci(f["realworld_test"]["ci95"]["macro_f1"]),
        ),
        row(
            "Accuracy",
            lambda r: _ci(r["realworld_test"]["ci95"]["accuracy"]),
            lambda f: _ci(f["realworld_test"]["ci95"]["accuracy"]),
        ),
        row(
            "ECE after calibration",
            lambda r: _ci(r["realworld_test"]["ci95"]["ece_calibrated"]),
            lambda f: _ci(f["realworld_test"]["ci95"]["ece_calibrated"]),
        ),
        row(
            "Fallback rate, realworld_test",
            lambda r: _ci(r["realworld_test"]["ci95"]["fallback_rate"]),
            lambda f: _ci(f["realworld_test"]["ci95"]["fallback_rate"]),
        ),
        row(
            "Routed precision, realworld + oos",
            lambda r: _ci(r["routing_test"]["realworld_plus_oos_precision_ci95"]),
            lambda f: _ci(f["routing_test"]["realworld_plus_oos_precision_ci95"]),
        ),
        row(
            "oos_test routed to fallback",
            lambda r: _ci(r["routing_test"]["oos_fallback_rate_ci95"]),
            lambda f: _ci(f["routing_test"]["oos_fallback_rate_ci95"]),
        ),
        row(
            "Threshold t (fitted on dev)",
            lambda r: _f(r["threshold_value"], 4),
            lambda f: _f(f["threshold"]["value"], 4),
        ),
    ]
    if res.get("logreg_same_rows"):
        lines += [
            "",
            f"logreg-v3 on the same rows: model file sha256 `{meta['logreg_sha256']}`, "
            "calibrator and threshold read from `configs/thresholds.yaml` (fitted on dev).",
        ]
    lines += [
        "",
        f"## realworld_test per topic, llm {run}",
        "",
        f"Rows {rw['n']}; answered {_f(rw['answered'])}; in-scope rows predicted OUT_OF_SCOPE "
        f"{_f(rw['predicted_out_of_scope'])}.",
        "",
        "| topic | n | precision | recall | F1 |",
        "|---|---|---|---|---|",
    ]
    lines += [
        f"| {s['topic']} | {s['support']} | {_f(s['precision'])} | {_f(s['recall'])} "
        f"| {_f(s['f1'])} |"
        for s in rw["per_topic"]
    ]
    dev = thr["dev"]
    qualified = "qualified" if thr["qualified"] else "NOT qualified"
    lines += [
        "",
        f"## Routing and calibration {run}",
        "",
        f"Threshold t = {_f(thr['value'], 4)} ({qualified}; {thr['reason']}). "
        f"Stored in `configs/thresholds.yaml` (sha256 `{thr['sha256']}`).",
        "",
        "| set | rows | routed | routed precision | fallback rate |",
        "|---|---|---|---|---|",
        f"| dev: realworld_dev + oos_dev (fit) | {dev['n']} | {dev['routed']} "
        f"| {_f(dev['precision'])} | {_f(dev['fallback_rate'])} |",
    ]
    for name, b in (
        ("test: realworld_test + oos_test", rt["realworld_plus_oos"]),
        ("test: realworld_test", rw["routing"]),
        ("test: oos_test", rt["oos"]),
    ):
        lines.append(
            f"| {name} | {b['n']} | {b['routed']} | {_f(b['precision'])} "
            f"| {_f(b['fallback_rate'])} |"
        )
    lines += [
        "",
        f"Isotonic map on self-reported confidence; dev ECE before {_f(cal['cv_ece']['none'])}, "
        f"5-fold CV ECE after {_f(cal['cv_ece']['isotonic'])}. realworld_test ECE before "
        f"{_ci(rw['ci95']['ece_raw'])}, after {_ci(rw['ci95']['ece_calibrated'])}. "
        f"Distinct self-reported confidence values on dev: {cal['distinct_raw_values']}.",
        "",
        "## Data",
        "",
        "| file | md5 (DVC) |",
        "|---|---|",
    ]
    lines += [f"| {k} | {v} |" for k, v in meta["data_md5"].items()]
    return "\n".join(lines) + "\n"


# --- main ------------------------------------------------------------------------------------


def run(opts: Options, client: GroqClient) -> dict[str, Any]:
    frames = {
        n: sample(df, opts.fraction, opts.seed)
        for n, df in load_splits(opts.data_dir, DEV_SPLITS + TEST_SPLITS).items()
    }
    system = build_prompt(opts.data_dir, opts.seed)
    clf = llm.LlmClassifier(client, system, DiskCache(opts.cache_dir))
    scored: dict[str, Scored] = {}
    for name in DEV_SPLITS + TEST_SPLITS:  # dev first: a partial run is still useful
        answers = collect(clf, frames[name]["text"].tolist(), opts.budget)
        scored[name] = score(answers, truth_labels(frames[name], name))

    fit = fit_routing({n: scored[n] for n in DEV_SPLITS}, opts.cv_folds, opts.seed)
    rw_frame = frames["realworld_test"]
    if not (rw_frame["label_source"] == PRIMARY_LABEL_SOURCE).all():
        raise ValueError("expected dataset_map rows only in realworld_test (R5.12)")
    rw, oos = scored["realworld_test"], scored["oos_test"]
    res = test_metrics(rw, oos, fit.conf(rw), fit.conf(oos), fit.t, opts.n_bootstrap, opts.seed)
    dev_all = concat([scored[n] for n in DEV_SPLITS])
    res["threshold_value"] = fit.threshold.threshold
    res["threshold"] = {
        "value": fit.threshold.threshold,
        "qualified": fit.threshold.qualified,
        "reason": fit.threshold.reason,
        "dev": routing_block(fit.threshold.dev),
    }
    res["calibration"] = {
        "method": "isotonic",
        "cv_ece": fit.cv_ece,
        "fitted_on": list(DEV_SPLITS),
        "distinct_raw_values": len(np.unique(dev_all.raw[dev_all.answered])),
        "dev_answered": float(dev_all.answered.mean()),
    }
    res["logreg_v3_full"] = json.loads(opts.compare_to.read_text(encoding="utf-8"))
    res["logreg_v3_full"]["threshold_value"] = res["logreg_v3_full"]["threshold"]["value"]
    logreg_sha = None
    if opts.logreg_model_dir is not None:
        lr, lr_rw, lr_oos, lr_t, logreg_sha = logreg_scores(
            opts.logreg_model_dir, frames, opts.thresholds_path
        )
        same = test_metrics(
            lr["realworld_test"], lr["oos_test"], lr_rw, lr_oos, lr_t, opts.n_bootstrap, opts.seed
        )
        same["threshold_value"] = lr_t
        same["realworld_test"]["ci95"].pop("ece_raw")  # logreg scores are already calibrated
        same["realworld_test"].pop("ece_raw")
        res["logreg_same_rows"] = same

    prompt_sha = hashlib.sha256(system.encode("utf-8")).hexdigest()
    md5 = data_hashes({n: opts.data_dir / f"{n}.parquet" for n in ("b77_train", *frames)})
    ensure_experiment(EXPERIMENT, opts.artifact_root)
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=f"eval-{opts.report_name}") as mrun:
        run_id = mrun.info.run_id
        res["meta"] = {
            "report_name": opts.report_name,
            "eval_run_id": run_id,
            "model": clf.model,
            "prompt_version": clf.version,
            "prompt_sha256": prompt_sha,
            "few_shot": FEW_SHOT_PER_TOPIC * len(load_taxonomy().topics),
            "git_sha": git_sha(),
            "seed": opts.seed,
            "n_bootstrap": opts.n_bootstrap,
            "fraction": opts.fraction,
            "rows": {n: len(f) for n, f in frames.items()},
            "batch_size": BATCH_SIZE,
            "api_requests": opts.budget.requests,
            "api_tokens": opts.budget.tokens,
            "cache_dir": opts.cache_dir.as_posix(),
            "cache_entries": DiskCache(opts.cache_dir).size(),
            "command": opts.command,
            "compare_to": opts.compare_to.as_posix(),
            "compare_run_id": res["logreg_v3_full"]["meta"]["eval_run_id"],
            "logreg_sha256": logreg_sha,
            "data_md5": md5,
        }
        entry = {
            "threshold": float(fit.threshold.threshold),
            "qualified": bool(fit.threshold.qualified),
            "rule": "SPEC R6.5, as for logreg; rows predicted OUT_OF_SCOPE or unanswered are "
            "never routed.",
            "fitted_on": list(DEV_SPLITS),
            "sample_fraction": opts.fraction,
            "dev_routed": int(fit.threshold.dev.routed),
            "dev_rows": int(fit.threshold.dev.n),
            "calibration": {"method": "isotonic", "x": fit.xy[0], "y": fit.xy[1]},
            "model": clf.model,
            "prompt_version": clf.version,
            "prompt_sha256": prompt_sha,
            "eval_run_id": run_id,
            "data_md5": {k: v for k, v in md5.items() if any(f".{d}." in k for d in DEV_SPLITS)},
        }
        res["threshold"]["sha256"] = write_threshold_entry(llm.NAME, entry, opts.thresholds_path)
        opts.out_dir.mkdir(parents=True, exist_ok=True)
        json_path = opts.out_dir / f"{opts.report_name}.json"
        md_path = opts.out_dir / f"{opts.report_name}.md"
        slim = {k: v for k, v in res.items() if k != "logreg_v3_full"}
        json_path.write_text(json.dumps(slim, indent=2) + "\n", encoding="utf-8", newline="\n")
        md_path.write_text(render(res), encoding="utf-8", newline="\n")

        mlflow.set_tags({"stage": "eval", "model": llm.NAME, "git_sha": res["meta"]["git_sha"]})
        mlflow.set_tags(md5)
        mlflow.log_params(
            {
                "model": clf.model,
                "prompt_version": clf.version,
                "fraction": opts.fraction,
                "seed": opts.seed,
                "batch_size": BATCH_SIZE,
                "threshold": fit.threshold.threshold,
            }
        )
        mlflow.log_metrics(
            {
                "realworld_test_macro_f1": res["realworld_test"]["macro_f1"],
                "realworld_test_accuracy": res["realworld_test"]["accuracy"],
                "realworld_test_ece_calibrated": res["realworld_test"]["ece_calibrated"],
                "realworld_test_fallback_rate": res["realworld_test"]["routing"]["fallback_rate"],
                "oos_test_fallback_rate": res["routing_test"]["oos"]["fallback_rate"],
                "api_requests": opts.budget.requests,
                "api_tokens": opts.budget.tokens,
            }
        )
        with tempfile.TemporaryDirectory() as tmp:
            prompt_file = Path(tmp) / f"{clf.version}.md"
            prompt_file.write_text(system, encoding="utf-8")
            mlflow.log_artifact(str(prompt_file), artifact_path="prompt")
        mlflow.log_artifact(str(md_path), artifact_path="report")
        mlflow.log_artifact(str(json_path), artifact_path="report")
    print(f"llm_eval: run {run_id}; report {md_path.as_posix()}", flush=True)
    return res


def record_cassette(path: Path, opts: Options, client: GroqClient) -> None:
    """Ask the live API once for the golden queries in `path` and store the raw reply.

    The golden queries are written for this test, not dataset rows. The test replays the reply
    offline and fails when the prompt template changes, until the cassette is re-recorded."""
    cassette = json.loads(path.read_text(encoding="utf-8"))
    system = build_prompt(opts.data_dir, opts.seed)
    texts = [q["text"] for q in cassette["queries"]]
    reply = client.chat_json(
        llm.MODEL_ID, system, numbered(texts), llm.SCHEMA, BATCH_DEADLINE_S, BATCH_RETRIES
    )
    cassette |= {
        "model": llm.MODEL_ID,
        "template_sha256": hashlib.sha256(llm.PROMPT_PATH.read_bytes()).hexdigest(),
        "prompt_version": llm.prompt_version(system),
        "reply": reply.data,
    }
    path.write_text(
        json.dumps(cassette, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"llm_eval: recorded {len(texts)} answers to {path.as_posix()}", flush=True)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Evaluate the Groq LLM classifier.")
    p.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    p.add_argument("--env-file", type=Path, default=Path(".env"))
    p.add_argument("--fraction", type=float, default=0.25)
    p.add_argument("--max-requests", type=int, default=60)
    p.add_argument("--max-tokens", type=int, default=170_000)
    p.add_argument("--logreg-model-dir", type=Path, default=None)
    p.add_argument("--artifact-root", type=Path, default=None)
    p.add_argument("--record-cassette", type=Path, default=None)
    args = p.parse_args(argv)
    opts = Options(
        data_dir=args.data_dir,
        cache_dir=args.cache_dir,
        env_file=args.env_file,
        fraction=args.fraction,
        logreg_model_dir=args.logreg_model_dir,
        artifact_root=args.artifact_root,
        budget=Budget(max_requests=args.max_requests, max_tokens=args.max_tokens),
        command="python -m support_query_router.evaluation.llm_eval "
        + " ".join(argv if argv is not None else sys.argv[1:]),
    )
    client = GroqClient(api_key("GROQ_API_KEY", opts.env_file), httpx.Client())
    if args.record_cassette is not None:
        record_cassette(args.record_cassette, opts, client)
        return 0
    mlflow.set_tracking_uri(resolve_tracking_uri())
    try:
        run(opts, client)
    except (BudgetExhausted, LlmError) as exc:
        print(f"llm_eval: stopped ({exc}); answers so far are cached, rerun to resume", flush=True)
        return 3
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
