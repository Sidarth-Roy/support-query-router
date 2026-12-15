"""Offline drift report (SPEC R12.5, decision 0022): PSI of a query batch vs the training data.

Compares query length, embedding distribution (cosine similarity to the training centroid),
predicted-topic mix and confidence. Only aggregates are written, never query text.
Until query logging exists the batch is a seeded sample of realworld_dev; test splits are refused.

Run: uv run --group pipeline python -m support_query_router.monitoring.drift
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd  # type: ignore[import-untyped]

from support_query_router.models.logreg import LogregClassifier
from support_query_router.models.types import LABELS
from support_query_router.serving.bundle import BUNDLE_FILE, load_logreg
from support_query_router.training.config import refuse_test_split
from support_query_router.training.tracking import file_md5

Floats = npt.NDArray[np.float64]

EPS = 1e-4  # floor for empty bins, so PSI stays finite
MODERATE, MAJOR = 0.1, 0.25  # common PSI rule of thumb
# In-scope training rows only: realworld_dev has no out-of-scope rows, so adding oos_train
# would show drift that is only a sampling difference.
REFERENCE = (Path("data/processed/b77_train.parquet"),)
CURRENT = Path("data/processed/realworld_dev.parquet")


def psi_from_shares(ref: Floats, cur: Floats) -> float:
    ref, cur = np.maximum(ref, EPS), np.maximum(cur, EPS)
    return float(np.sum((cur - ref) * np.log(cur / ref)))


def shares(values: Floats, edges: Floats) -> Floats:
    counts = np.histogram(values, bins=edges)[0].astype(np.float64)
    return counts / max(counts.sum(), 1.0)


def numeric_psi(ref: Floats, cur: Floats, bins: int = 10) -> float:
    """PSI over quantile bins of the reference; the outer bins are open-ended."""
    inner = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)[1:-1]))
    edges = np.concatenate(([-np.inf], inner, [np.inf]))
    return psi_from_shares(shares(ref, edges), shares(cur, edges))


def label_shares(labels: Sequence[str]) -> Floats:
    counts = np.array([sum(1 for x in labels if x == lab) for lab in LABELS], dtype=np.float64)
    return counts / max(counts.sum(), 1.0)


def status(value: float) -> str:
    return "major" if value >= MAJOR else "moderate" if value >= MODERATE else "stable"


@dataclass(frozen=True)
class Batch:
    lengths: Floats
    centroid_sim: Floats
    topics: list[str]
    confidence: Floats
    routed: Floats


def score(
    texts: Sequence[str],
    model: LogregClassifier,
    threshold: float,
    qualified: bool,
    centroid: Floats | None = None,
) -> tuple[Batch, Floats]:
    """Per-query features; returns the batch and the centroid used (the reference's if None)."""
    vectors = np.asarray(model.embedder.embed(texts), dtype=np.float64)
    vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    if centroid is None:
        mean = vectors.mean(axis=0)
        centroid = mean / max(float(np.linalg.norm(mean)), 1e-12)
    preds = model.predictions_from_logits(model.logits_from_embeddings(vectors))
    batch = Batch(
        lengths=np.array([len(t.split()) for t in texts], dtype=np.float64),
        centroid_sim=vectors @ centroid,
        topics=[p.topic.value for p in preds],
        confidence=np.array([p.confidence for p in preds], dtype=np.float64),
        routed=np.array(
            [qualified and p.topic != "OUT_OF_SCOPE" and p.confidence >= threshold for p in preds],
            dtype=np.float64,
        ),
    )
    return batch, centroid


def compare(ref: Batch, cur: Batch) -> dict[str, Any]:
    psi = {
        "query_length": numeric_psi(ref.lengths, cur.lengths),
        "embedding_centroid_similarity": numeric_psi(ref.centroid_sim, cur.centroid_sim),
        "predicted_topic_mix": psi_from_shares(label_shares(ref.topics), label_shares(cur.topics)),
        "confidence": numeric_psi(ref.confidence, cur.confidence),
    }
    return {
        "psi": {k: {"value": round(v, 4), "status": status(v)} for k, v in psi.items()},
        "summary": {
            name: {
                "mean_query_length": round(float(b.lengths.mean()), 2),
                "mean_confidence": round(float(b.confidence.mean()), 4),
                "fallback_rate": round(1.0 - float(b.routed.mean()), 4),
                "topic_share": dict(
                    zip(LABELS, np.round(label_shares(b.topics), 4).tolist(), strict=True)
                ),
            }
            for name, b in (("reference", ref), ("current", cur))
        },
    }


def sample_texts(paths: Sequence[Path], n: int, seed: int) -> list[str]:
    for path in paths:
        refuse_test_split(path)
    df = pd.concat([pd.read_parquet(p, columns=["text"]) for p in paths], ignore_index=True)
    if n < len(df):
        df = df.sample(n=n, random_state=seed)
    return [str(t) for t in df["text"]]


def to_markdown(report: dict[str, Any]) -> str:
    inp, res = report["inputs"], report["result"]
    lines = [
        "# Drift report",
        "",
        f"Written by `{inp['command']}`. Only aggregates; no query text.",
        "",
        f"- Reference: {', '.join(inp['reference'])} (sample {inp['reference_n']})",
        f"- Current: {', '.join(inp['current'])} (sample {inp['current_n']}, seed {inp['seed']})",
        f"- Model: logreg version {inp['model_version']}",
        "",
        f"PSI: < {MODERATE} stable, < {MAJOR} moderate, otherwise major.",
        "",
        "| Feature | PSI | Status |",
        "|---|---|---|",
        *(f"| {k} | {v['value']:.4f} | {v['status']} |" for k, v in res["psi"].items()),
        "",
        "| | Reference | Current |",
        "|---|---|---|",
    ]
    ref, cur = res["summary"]["reference"], res["summary"]["current"]
    for key in ("mean_query_length", "mean_confidence", "fallback_rate"):
        lines.append(f"| {key} | {ref[key]} | {cur[key]} |")
    for label in LABELS:
        lines.append(
            f"| share {label} | {ref['topic_share'][label]} | {cur['topic_share'][label]} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    p.add_argument("--reference", type=Path, nargs="+", default=list(REFERENCE))
    p.add_argument("--current", type=Path, nargs="+", default=[CURRENT])
    p.add_argument("--reference-n", type=int, default=3000)
    p.add_argument("--current-n", type=int, default=500)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--model-dir", type=Path, default=Path("models/serving"))
    p.add_argument("--thresholds", type=Path, default=Path("configs/thresholds.yaml"))
    p.add_argument("--out", type=Path, default=Path("reports/drift"))
    p.add_argument("--name", default="drift-realworld_dev")
    argv = sys.argv[1:] if argv is None else list(argv)
    args = p.parse_args(argv)

    served = load_logreg(args.model_dir, args.thresholds)
    model = served.classifier
    if not isinstance(model, LogregClassifier):  # pragma: no cover - load_logreg returns one
        raise TypeError("drift needs the logreg classifier")
    ref_texts = sample_texts(args.reference, args.reference_n, args.seed)
    cur_texts = sample_texts(args.current, args.current_n, args.seed)
    ref, centroid = score(ref_texts, model, served.threshold, served.qualified)
    cur, _ = score(cur_texts, model, served.threshold, served.qualified, centroid)

    files = [*args.reference, *args.current, args.model_dir / BUNDLE_FILE]
    report = {
        "inputs": {
            "command": " ".join(["python -m support_query_router.monitoring.drift", *argv]),
            "reference": [p.as_posix() for p in args.reference],
            "current": [p.as_posix() for p in args.current],
            "reference_n": len(ref_texts),
            "current_n": len(cur_texts),
            "seed": args.seed,
            "model_version": served.version,
            "md5": {p.as_posix(): file_md5(p) for p in files},
        },
        "result": compare(ref, cur),
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.name}.json").write_text(
        json.dumps(report, indent=2) + "\n", "utf-8", newline="\n"
    )
    (args.out / f"{args.name}.md").write_text(to_markdown(report), "utf-8", newline="\n")
    majors = [k for k, v in report["result"]["psi"].items() if v["status"] == "major"]
    print(f"wrote {args.out / args.name}.md; major drift: {', '.join(majors) or 'none'}")
    return 1 if majors else 0


if __name__ == "__main__":
    raise SystemExit(main())
