"""Retrieval routing eval (SPEC R7.4a, R7.5, T-701): does filtering by topic help KB search?

Indexes kb/ into an in-memory Qdrant with the classifier's embedder, then scores every
kb_questions row (relevant = the chunk it was written for) on recall@5 and MRR@10, with 95%
cluster-bootstrap CIs (resampling chunks), for each filter strategy: unfiltered; gold topic
(upper bound); logreg with fallback (filter only when routed, R6.6); logreg without fallback
(always filter unless OUT_OF_SCOPE); llm with fallback when its threshold is unqualified (never
routes, so it equals unfiltered). llm without fallback needs live API calls and is not run here.
Also reports how logreg routes these questions (confusions, routed precision).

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
from support_query_router.serving.bundle import BUNDLE_FILE, ServedModel, load_logreg, read_bundle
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


def load_questions(path: Path, chunks: Sequence[Chunk]) -> list[Question]:
    """kb/questions.jsonl rows; each must name a KB chunk and carry that chunk's topic."""
    topic_of = {c.id: c.topic for c in chunks}
    out: list[Question] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        chunk_id = row["chunk_id"]
        if chunk_id not in topic_of:
            raise ValueError(f"{path}: chunk {chunk_id!r} is not in the KB")
        if row["topic"] != topic_of[chunk_id]:
            raise ValueError(
                f"{path}: question topic {row['topic']} != chunk {chunk_id} topic "
                f"{topic_of[chunk_id]}"
            )
        out.append(Question(chunk_id, row["topic"], row["question"]))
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


@dataclass(frozen=True)
class Routing:
    """logreg output per question: the predicted label and whether it is routed (R6.6)."""

    labels: list[str]
    routed: list[bool]


def classify(questions: Sequence[Question], model: ServedModel) -> Routing:
    preds = model.classifier.predict([q.text for q in questions])
    return Routing(
        [p.topic.value for p in preds],
        [is_routed(p, model.threshold, model.qualified) for p in preds],
    )


def strategies(
    questions: Sequence[Question],
    routing: Routing,
    model: ServedModel,
    llm_entry: dict[str, Any] | None,
) -> tuple[list[Strategy], list[str]]:
    """The R7.5 filter strategies and notes on the strategies not run."""
    labels, routed = routing.labels, routing.routed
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
    return out, notes


def gold_ranks(
    questions: Sequence[Question],
    strats: Sequence[Strategy],
    run_search: Callable[[str, str | None], list[str]],
) -> dict[str, npt.NDArray[np.int64]]:
    """1-based rank of each question's chunk per strategy (0 when not retrieved).
    Result lists are cached per (text, filter); the rank is taken per question."""
    seen: dict[tuple[str, str | None], list[str]] = {}
    out: dict[str, npt.NDArray[np.int64]] = {}
    for s in strats:
        ranks = []
        for q, topic in zip(questions, s.topics, strict=True):
            key = (q.text, topic)
            if key not in seen:
                seen[key] = run_search(q.text, topic)
            ids = seen[key]
            ranks.append(ids.index(q.chunk_id) + 1 if q.chunk_id in ids else 0)
        out[s.name] = np.asarray(ranks, dtype=np.int64)
    return out


def clusters_of(questions: Sequence[Question]) -> npt.NDArray[np.int64]:
    """Cluster index per question: questions of the same chunk share one cluster."""
    _, inverse = np.unique([q.chunk_id for q in questions], return_inverse=True)
    return np.asarray(inverse, dtype=np.int64)


def _ci(
    values: npt.NDArray[np.float64], clusters: npt.NDArray[np.int64], cfg: RetrievalConfig
) -> dict[str, float]:
    """Cluster bootstrap: resample chunks, keeping each chunk's questions together."""
    n = int(clusters.max()) + 1
    sums = np.bincount(clusters, weights=values, minlength=n)
    counts = np.bincount(clusters, minlength=n).astype(np.float64)
    iv: Interval = bootstrap_ci(
        n, lambda idx: float(sums[idx].sum() / counts[idx].sum()), cfg.n_bootstrap, cfg.seed
    )
    return asdict(iv)


def hits(r: npt.NDArray[np.int64], k: int) -> npt.NDArray[np.float64]:
    return ((r >= 1) & (r <= k)).astype(np.float64)


def score(
    ranks: dict[str, npt.NDArray[np.int64]],
    strats: Sequence[Strategy],
    clusters: npt.NDArray[np.int64],
    cfg: RetrievalConfig,
) -> dict[str, dict[str, Any]]:
    """recall@k and MRR@k per strategy, plus the paired recall gain over unfiltered."""
    base = hits(ranks["unfiltered"], cfg.recall_k)
    out: dict[str, dict[str, Any]] = {}
    for s in strats:
        r = ranks[s.name]
        rr = np.where((r >= 1) & (r <= cfg.mrr_k), 1.0 / np.maximum(r, 1), 0.0)
        hit = hits(r, cfg.recall_k)
        out[s.name] = {
            "description": s.description,
            "filtered_share": float(np.mean([t is not None for t in s.topics])),
            f"recall_at_{cfg.recall_k}": _ci(hit, clusters, cfg),
            f"mrr_at_{cfg.mrr_k}": _ci(rr, clusters, cfg),
            f"recall_at_{cfg.recall_k}_gain": _ci(hit - base, clusters, cfg),
        }
    return out


def classifier_stats(
    questions: Sequence[Question],
    routing: Routing,
    model: ServedModel,
    ranks: dict[str, npt.NDArray[np.int64]],
    k: int,
) -> dict[str, Any]:
    """logreg on kb_questions: accuracy, confusions, routed precision, recall by routing group.
    The gold topic is the KB chunk's topic, not a Banking77 label."""
    gold = [q.topic for q in questions]
    labels, routed = routing.labels, np.asarray(routing.routed, dtype=bool)
    correct = np.asarray([g == p for g, p in zip(gold, labels, strict=True)], dtype=bool)
    confusion: dict[str, dict[str, int]] = {}
    for g, p in zip(gold, labels, strict=True):
        confusion.setdefault(g, {})
        confusion[g][p] = confusion[g].get(p, 0) + 1
    per_topic = {
        t: {"n": sum(row.values()), "accuracy": row.get(t, 0) / sum(row.values())}
        for t, row in sorted(confusion.items())
    }
    wrong = [(n, g, p) for g, row in confusion.items() for p, n in row.items() if p != g]
    top = [
        {"gold": g, "predicted": p, "n": n}
        for n, g, p in sorted(wrong, key=lambda w: (-w[0], w[1], w[2]))[:5]
    ]
    groups = {
        "routed_correct": routed & correct,
        "routed_wrong": routed & ~correct,
        "not_routed": ~routed,
    }
    fallback, unfiltered = hits(ranks["logreg_fallback"], k), hits(ranks["unfiltered"], k)
    by_group = {
        name: {
            "n": int(mask.sum()),
            f"recall_at_{k}_logreg_fallback": float(fallback[mask].mean()) if mask.any() else None,
            f"recall_at_{k}_unfiltered": float(unfiltered[mask].mean()) if mask.any() else None,
        }
        for name, mask in groups.items()
    }
    return {
        "model": "logreg",
        "version": model.version,
        "threshold": model.threshold,
        "qualified": model.qualified,
        "thresholds_sha256": model.thresholds_hash,
        "topic_accuracy": float(correct.mean()),
        "routed_share": float(routed.mean()),
        "routed_precision": float(correct[routed].mean()) if routed.any() else None,
        "out_of_scope_share": float(np.mean([t == OUT_OF_SCOPE for t in labels])),
        "per_topic": per_topic,
        "confusion": confusion,
        "top_confusions": top,
        "recall_by_routing": by_group,
    }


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

    routing = classify(questions, model)
    strats, notes = strategies(questions, routing, model, llm_entry)
    ranks = gold_ranks(questions, strats, run_search)
    return {
        "kb": {
            "chunks": len(chunks),
            "kb_sha256": kb_sha256(chunks),
            "questions": len(questions),
        },
        "config": cfg.model_dump(),
        "classifier": classifier_stats(questions, routing, model, ranks, cfg.recall_k),
        "strategies": score(ranks, strats, clusters_of(questions), cfg),
        "not_run": notes + PENDING,
    }


def _fmt(iv: dict[str, float]) -> str:
    return f"{iv['estimate']:.3f} [{iv['lower']:.3f}, {iv['upper']:.3f}]"


def _num(x: float | None) -> str:
    return "-" if x is None else f"{x:.3f}"


def _breakdown(clf: dict[str, Any], k: int) -> list[str]:
    preds = sorted({p for row in clf["confusion"].values() for p in row})
    lines = [
        "## Routing breakdown (logreg on kb_questions)",
        "",
        "The gold topic here is the topic of the KB chunk a question was written from, not a "
        "Banking77 intent label, so this accuracy is not comparable to the dev/test results. "
        "Spot checks found many questions that the Banking77 taxonomy would put under another "
        "topic (a KB/taxonomy boundary mismatch), so part of the 'wrong' routing below is "
        "disagreement about the boundary, not only classifier error.",
        "",
        f"Topic accuracy {clf['topic_accuracy']:.3f}; routed {clf['routed_share']:.3f}; "
        f"routed precision {_num(clf['routed_precision'])}; predicted OUT_OF_SCOPE "
        f"{clf['out_of_scope_share']:.3f}.",
        "",
        f"| routing group | n | recall@{k}, logreg_fallback | recall@{k}, unfiltered |",
        "|---|---|---|---|",
    ]
    for name, g in clf["recall_by_routing"].items():
        lines.append(
            f"| {name} | {g['n']} | {_num(g[f'recall_at_{k}_logreg_fallback'])} "
            f"| {_num(g[f'recall_at_{k}_unfiltered'])} |"
        )
    lines += ["", "Top confusions (gold -> predicted):", ""]
    lines += [f"- {c['gold']} -> {c['predicted']}: {c['n']}" for c in clf["top_confusions"]]
    lines += ["", "| gold topic | n | accuracy |", "|---|---|---|"]
    lines += [f"| {t} | {v['n']} | {v['accuracy']:.3f} |" for t, v in clf["per_topic"].items()]
    lines += [
        "",
        "Confusion matrix (rows gold KB topic, columns logreg prediction):",
        "",
        "| gold \\ predicted | " + " | ".join(preds) + " |",
        "|---" * (len(preds) + 1) + "|",
    ]
    for g, row in clf["confusion"].items():
        lines.append(f"| {g} | " + " | ".join(str(row.get(p, 0)) for p in preds) + " |")
    return [*lines, ""]


def render_markdown(res: dict[str, Any]) -> str:
    cfg, kb, clf, run_id = res["config"], res["kb"], res["classifier"], res["run_id"]
    rk, mk = f"recall_at_{cfg['recall_k']}", f"mrr_at_{cfg['mrr_k']}"
    dirty = " (working tree had uncommitted changes)" if res["git_dirty"] else ""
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
        f"entry sha256 `{clf['thresholds_sha256']}`).",
        f"- Git SHA `{res['git_sha']}`{dirty}; seed {cfg['seed']}; {cfg['n_bootstrap']} "
        "bootstrap resamples of chunks (cluster bootstrap: each chunk's questions are drawn "
        "together). 95% CIs in brackets; the gain is paired per question.",
        "- SPEC R7.5 is only partly met by this report: llm without fallback, the encoder and "
        "the realworld_test gold set (R7.4b) are pending (see Not run).",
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
    lines += ["", *_breakdown(clf, cfg["recall_k"])]
    lines += ["## Not run", ""] + [f"- {n}" for n in res["not_run"]] + [""]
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
    questions = load_questions(questions_path, chunks)
    real = embedder or FastEmbedEmbedder(DEFAULT_MODEL)
    bundle_model = read_bundle(model_dir / BUNDLE_FILE)["embedding_model"]
    if bundle_model != real.model_name:
        raise ValueError(f"logreg was trained on {bundle_model}, embedder is {real.model_name}")
    texts = sorted({q.text for q in questions})
    lookup = LookupEmbedder(real.model_name, texts, real.embed(texts))

    model = load_logreg(model_dir, thresholds_path, embedder=lookup)
    llm_entry = read_thresholds(thresholds_path).get("llm")
    res = evaluate(chunks, questions, model, llm_entry, cfg, real, lookup)
    res["kb"]["questions_sha256"] = file_sha256(questions_path)
    sha = git_sha()
    res.update(
        report_name=report_name,
        command=command,
        git_sha=sha,
        git_dirty=sha.endswith("-dirty"),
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
                "git_dirty": str(res["git_dirty"]),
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
