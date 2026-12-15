"""Retrieval routing eval (SPEC R7.4a, R7.5, T-701): does filtering by topic help KB search?

Indexes kb/ into an in-memory Qdrant with the classifier's embedder, then scores every
kb_questions row (relevant = the chunk it was written for) on recall@5 and MRR@10, with 95%
bootstrap CIs, for each filter strategy: unfiltered; gold topic (upper bound); logreg with
fallback (filter only when routed, R6.6); logreg without fallback (always filter unless
OUT_OF_SCOPE); llm with fallback when its threshold is unqualified (never routes, so it equals
unfiltered). llm without fallback needs live API calls and is not run here.

Usage: uv run --group pipeline python -m support_query_router.evaluation.retrieval_eval
Writes reports/eval/retrieval-v1.{md,json} and an MLflow run naming the KB sha256.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import numpy.typing as npt
from pydantic import BaseModel, ConfigDict, Field
from qdrant_client import QdrantClient

from support_query_router.data.config import read_yaml
from support_query_router.evaluation.metrics import Interval, bootstrap_ci
from support_query_router.evaluation.thresholds import THRESHOLDS_PATH, read_thresholds
from support_query_router.features.embeddings import DEFAULT_MODEL, Embedder, FastEmbedEmbedder
from support_query_router.models.types import OUT_OF_SCOPE, is_routed
from support_query_router.retrieval.index import build_index, search
from support_query_router.retrieval.judge import kb_sha256
from support_query_router.retrieval.kb import (
    KB_DIR,
    QUESTIONS_PATH,
    Chunk,
    chunk_paths,
    parse_chunk,
)
from support_query_router.serving.bundle import ServedModel, load_logreg
from support_query_router.training.registry import ensure_experiment
from support_query_router.training.tracking import (
    EXPERIMENT,
    file_sha256,
    git_sha,
    resolve_tracking_uri,
)

CONFIG_PATH = Path("configs/eval_retrieval.yaml")
OUT_DIR = Path("reports/eval")
REPORT_NAME = "retrieval-v1"
MODEL_DIR = Path("models/serving")
PENDING = [
    "R7.4(b): jury relevance on realworld_test (and the SPEC 10.1 recall@5 gain target "
    "measured there) is not run yet.",
    "encoder with and without fallback: the encoder is not built yet (P5).",
]
LLM_NO_FALLBACK = (
    "llm without fallback: needs live Groq calls on every kb question (none are cached); "
    "not run here."
)


class RetrievalConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    seed: int
    n_bootstrap: int = Field(gt=0)
    recall_k: int = Field(gt=0)
    mrr_k: int = Field(gt=0)


@dataclass(frozen=True)
class Question:
    chunk_id: str
    topic: str
    text: str


@dataclass(frozen=True)
class Strategy:
    name: str
    description: str
    topics: list[str | None]  # filter per question; None searches unfiltered


def load_questions(path: Path, chunk_ids: Sequence[str]) -> list[Question]:
    """kb/questions.jsonl rows; every row must name a chunk of the indexed KB."""
    known = set(chunk_ids)
    out: list[Question] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["chunk_id"] not in known:
            raise ValueError(f"{path}: chunk {row['chunk_id']!r} is not in the KB")
        out.append(Question(row["chunk_id"], row["topic"], row["question"]))
    if not out:
        raise ValueError(f"{path}: no questions")
    return out


class LookupEmbedder:
    """Serves precomputed vectors, so each question is embedded once for both the classifier
    and the search."""

    def __init__(self, model_name: str, texts: Sequence[str], vectors: npt.ArrayLike) -> None:
        self.model_name = model_name
        self._by_text = dict(zip(texts, np.asarray(vectors, dtype=np.float32), strict=True))

    def embed(self, texts: Sequence[str]) -> npt.NDArray[np.float32]:
        return np.stack([self._by_text[t] for t in texts])


def strategies(
    questions: Sequence[Question], model: ServedModel, llm_entry: dict[str, Any] | None
) -> tuple[list[Strategy], dict[str, Any], list[str]]:
    """The R7.5 filter strategies, classifier stats and notes on strategies not run."""
    preds = model.classifier.predict([q.text for q in questions])
    routed = [is_routed(p, model.threshold, model.qualified) for p in preds]
    labels = [p.topic.value for p in preds]
    out = [
        Strategy("unfiltered", "no topic filter", [None] * len(questions)),
        Strategy(
            "gold_topic",
            "filter by the question's own topic (upper bound)",
            [q.topic for q in questions],
        ),
        Strategy(
            "logreg_fallback",
            f"logreg, filter only when routed (t = {model.threshold:.4f}), else unfiltered",
            [t if r else None for t, r in zip(labels, routed, strict=True)],
        ),
        Strategy(
            "logreg_no_fallback",
            "logreg, always filter by the predicted topic; OUT_OF_SCOPE searches unfiltered",
            [None if t == OUT_OF_SCOPE else t for t in labels],
        ),
    ]
    notes = [LLM_NO_FALLBACK]
    if llm_entry is not None and not llm_entry.get("qualified", False):
        out.append(
            Strategy(
                "llm_fallback",
                "llm with fallback: threshold unqualified (R6.5), never routes, so unfiltered",
                [None] * len(questions),
            )
        )
    else:
        notes.append("llm with fallback: needs live Groq calls; not run here.")
    stats = {
        "model": "logreg",
        "version": model.version,
        "threshold": model.threshold,
        "qualified": model.qualified,
        "thresholds_sha256": model.thresholds_hash,
        "topic_accuracy": float(
            np.mean([t == q.topic for t, q in zip(labels, questions, strict=True)])
        ),
        "routed_share": float(np.mean(routed)),
        "out_of_scope_share": float(np.mean([t == OUT_OF_SCOPE for t in labels])),
    }
    return out, stats, notes


def gold_ranks(
    questions: Sequence[Question],
    strats: Sequence[Strategy],
    run_search: Callable[[str, str | None], list[str]],
) -> dict[str, npt.NDArray[np.int64]]:
    """1-based rank of each question's chunk per strategy (0 when not retrieved).
    Searches are shared between strategies that use the same filter."""
    seen: dict[tuple[str, str | None], int] = {}
    out: dict[str, npt.NDArray[np.int64]] = {}
    for s in strats:
        ranks = []
        for q, topic in zip(questions, s.topics, strict=True):
            key = (q.text, topic)
            if key not in seen:
                ids = run_search(q.text, topic)
                seen[key] = ids.index(q.chunk_id) + 1 if q.chunk_id in ids else 0
            ranks.append(seen[key])
        out[s.name] = np.asarray(ranks, dtype=np.int64)
    return out


def _ci(values: npt.NDArray[np.float64], cfg: RetrievalConfig) -> dict[str, float]:
    iv: Interval = bootstrap_ci(
        len(values), lambda idx: float(values[idx].mean()), cfg.n_bootstrap, cfg.seed
    )
    return asdict(iv)


def score(
    ranks: dict[str, npt.NDArray[np.int64]], strats: Sequence[Strategy], cfg: RetrievalConfig
) -> dict[str, dict[str, Any]]:
    """recall@k and MRR@k per strategy, plus the paired recall gain over unfiltered."""
    hit = {n: ((r >= 1) & (r <= cfg.recall_k)).astype(np.float64) for n, r in ranks.items()}
    base = hit["unfiltered"]
    out: dict[str, dict[str, Any]] = {}
    for s in strats:
        r = ranks[s.name]
        rr = np.where((r >= 1) & (r <= cfg.mrr_k), 1.0 / np.maximum(r, 1), 0.0)
        out[s.name] = {
            "description": s.description,
            "filtered_share": float(np.mean([t is not None for t in s.topics])),
            f"recall_at_{cfg.recall_k}": _ci(hit[s.name], cfg),
            f"mrr_at_{cfg.mrr_k}": _ci(rr, cfg),
            f"recall_at_{cfg.recall_k}_gain": _ci(hit[s.name] - base, cfg),
        }
    return out


def evaluate(
    chunks: Sequence[Chunk],
    questions: Sequence[Question],
    model: ServedModel,
    llm_entry: dict[str, Any] | None,
    cfg: RetrievalConfig,
    index_embedder: Embedder,
    query_embedder: Embedder | None = None,
) -> dict[str, Any]:
    """Index `chunks` in memory and score every strategy. No files, no MLflow."""
    client = QdrantClient(":memory:")
    build_index(client, chunks, index_embedder)
    queries = query_embedder or index_embedder
    k = max(cfg.recall_k, cfg.mrr_k)

    def run_search(text: str, topic: str | None) -> list[str]:
        return [h.chunk_id for h in search(client, queries, text, topic=topic, k=k)]

    strats, stats, notes = strategies(questions, model, llm_entry)
    ranks = gold_ranks(questions, strats, run_search)
    return {
        "kb": {
            "chunks": len(chunks),
            "kb_sha256": kb_sha256(chunks),
            "questions": len(questions),
        },
        "config": cfg.model_dump(),
        "classifier": stats,
        "strategies": score(ranks, strats, cfg),
        "not_run": notes + PENDING,
    }


def _fmt(iv: dict[str, float]) -> str:
    return f"{iv['estimate']:.3f} [{iv['lower']:.3f}, {iv['upper']:.3f}]"


def render_markdown(res: dict[str, Any]) -> str:
    cfg, kb, clf, run_id = res["config"], res["kb"], res["classifier"], res["run_id"]
    rk, mk = f"recall_at_{cfg['recall_k']}", f"mrr_at_{cfg['mrr_k']}"
    lines = [
        f"# Retrieval eval: {res['report_name']}",
        "",
        f"Generated by `{res['command']}`. Do not edit by hand. Every number below comes from "
        f"`{res['report_name']}.json`, written by the same command (MLflow run `{run_id}`).",
        "",
        f"- KB: {kb['chunks']} chunks, kb_sha256 `{kb['kb_sha256']}` (sorted chunk texts, as in "
        f"the KB judge report); questions file sha256 `{kb['questions_sha256']}`. "
        "The KB may change after this run; these hashes name the KB that was scored.",
        f"- Gold set: `kb_questions` (R7.4a), {kb['questions']} questions written by an LLM from "
        "one chunk each; relevant = that chunk only.",
        f"- Index: in-memory Qdrant, `{res['embedding_model']}` vectors, cosine (same as R7.3).",
        f"- Classifier: logreg version {clf['version']} (`models/serving/logreg.json`, as served); "
        f"threshold t = {clf['threshold']:.4f} from `configs/thresholds.yaml` (fitted on dev, "
        f"entry sha256 `{clf['thresholds_sha256']}`). On these questions: topic accuracy "
        f"{clf['topic_accuracy']:.3f}, routed {clf['routed_share']:.3f}, predicted OUT_OF_SCOPE "
        f"{clf['out_of_scope_share']:.3f}.",
        f"- Git SHA `{res['git_sha']}`; seed {cfg['seed']}; {cfg['n_bootstrap']} bootstrap "
        "resamples (95% CIs in brackets; the gain is paired per question).",
        "",
        f"## Results (MLflow run `{run_id}`)",
        "",
        f"| strategy | filtered share | recall@{cfg['recall_k']} | MRR@{cfg['mrr_k']} "
        f"| recall@{cfg['recall_k']} gain vs unfiltered |",
        "|---|---|---|---|---|",
    ]
    for name, s in res["strategies"].items():
        lines.append(
            f"| {name} | {s['filtered_share']:.3f} | {_fmt(s[rk])} | {_fmt(s[mk])} "
            f"| {_fmt(s[rk + '_gain'])} |"
        )
    lines += ["", "Strategies:", ""]
    lines += [f"- `{n}`: {s['description']}." for n, s in res["strategies"].items()]
    lines += ["", "## Not run", ""] + [f"- {n}" for n in res["not_run"]] + [""]
    return "\n".join(lines)


def run(
    cfg: RetrievalConfig,
    kb_dir: Path = KB_DIR,
    questions_path: Path = QUESTIONS_PATH,
    model_dir: Path = MODEL_DIR,
    thresholds_path: Path = THRESHOLDS_PATH,
    out_dir: Path = OUT_DIR,
    report_name: str = REPORT_NAME,
    embedder: Embedder | None = None,
    command: str = "",
    artifact_root: Path | None = None,
) -> dict[str, Any]:
    chunks = [parse_chunk(p) for p in chunk_paths(kb_dir)]
    questions = load_questions(questions_path, [c.id for c in chunks])
    real = embedder or FastEmbedEmbedder(DEFAULT_MODEL)
    texts = sorted({q.text for q in questions})
    lookup = LookupEmbedder(real.model_name, texts, real.embed(texts))

    model = load_logreg(model_dir, thresholds_path, embedder=lookup)
    llm_entry = read_thresholds(thresholds_path).get("llm")
    res = evaluate(chunks, questions, model, llm_entry, cfg, real, lookup)
    res["kb"]["questions_sha256"] = file_sha256(questions_path)
    res.update(
        report_name=report_name,
        command=command,
        git_sha=git_sha(),
        embedding_model=real.model_name,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    md_path, json_path = out_dir / f"{report_name}.md", out_dir / f"{report_name}.json"
    ensure_experiment(EXPERIMENT, artifact_root)
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=f"eval-{report_name}") as active:
        res["run_id"] = active.info.run_id
        json_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8", newline="\n")
        md_path.write_text(render_markdown(res), encoding="utf-8", newline="\n")
        mlflow.set_tags(
            {
                "kind": "retrieval_eval",
                "kb_sha256": res["kb"]["kb_sha256"],
                "questions_sha256": res["kb"]["questions_sha256"],
                "git_sha": res["git_sha"],
                "model_version": model.version,
                "thresholds_sha256": model.thresholds_hash,
                "command": command,
            }
        )
        mlflow.log_params(cfg.model_dump())
        mlflow.log_metrics(
            {
                f"{name}.{metric}": float(value["estimate"])
                for name, s in res["strategies"].items()
                for metric, value in s.items()
                if isinstance(value, dict)
            }
        )
        mlflow.log_artifact(str(md_path), artifact_path="report")
        mlflow.log_artifact(str(json_path), artifact_path="report")
    print(f"retrieval_eval: run {res['run_id']}; report {md_path.as_posix()}", flush=True)
    return res


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Retrieval routing eval (SPEC R7.5).")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--kb-dir", type=Path, default=KB_DIR)
    parser.add_argument("--model-dir", type=Path, default=MODEL_DIR)
    parser.add_argument("--report-name", default=REPORT_NAME)
    args = parser.parse_args(argv)
    mlflow.set_tracking_uri(resolve_tracking_uri())
    cfg = RetrievalConfig.model_validate(read_yaml(args.config))
    command = "python -m support_query_router.evaluation.retrieval_eval " + " ".join(
        argv if argv is not None else sys.argv[1:]
    )
    run(
        cfg,
        kb_dir=args.kb_dir,
        questions_path=args.kb_dir / QUESTIONS_PATH.name,
        model_dir=args.model_dir,
        report_name=args.report_name,
        command=command.strip(),
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
