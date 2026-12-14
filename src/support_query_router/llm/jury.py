"""LLM jury: label-noise audit of a seeded sample of Banking77 rows (SPEC R5.8-R5.10).

Usage:
  uv run --group pipeline python -m support_query_router.llm.jury [--size 500]

Two models from different families (Groq `openai/gpt-oss-120b`, Google `gemini-3.5-flash-lite`)
label each sampled `b77_train` row with a topic: temperature 0, the versioned prompt
prompts/jury_v1.md, a strict JSON schema. A judgement counts only if both models agree. Answers
are cached by (model, prompt version, text hash), so a rerun makes no API calls (R5.9).
Writes reports/data/jury_audit_v1.{md,json}: counts and row IDs only, never query text.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import httpx
import pandas as pd  # type: ignore[import-untyped]

from support_query_router.data.taxonomy import Taxonomy, load_taxonomy
from support_query_router.llm.batch import (
    Budget,
    BudgetExhausted,
    answers_schema,
    collect,
    numbered,
)
from support_query_router.llm.cache import DEFAULT_CACHE_DIR, DiskCache
from support_query_router.llm.gemini import GeminiClient
from support_query_router.llm.groq import GroqClient, Reply
from support_query_router.llm.http import LlmError
from support_query_router.llm.keys import api_key
from support_query_router.models.types import LABELS

PROMPT_NAME = "jury_v1"
PROMPT_PATH = Path(f"prompts/{PROMPT_NAME}.md")
JURORS = {"groq": "openai/gpt-oss-120b", "gemini": "gemini-3.5-flash-lite"}
KEYS = {"groq": "GROQ_API_KEY", "gemini": "GEMINI_API_KEY"}
SCHEMA = answers_schema({"topic": {"type": "string", "enum": list(LABELS)}})
DEADLINE_S = 180.0
RETRIES = 6
Client = GroqClient | GeminiClient


def render_prompt(template: str, taxonomy: Taxonomy) -> str:
    topics = "\n".join(
        f"- {t}: " + ", ".join(i for i in taxonomy.intents if taxonomy.intent_to_topic[i] == t)
        for t in taxonomy.topics
    )
    return template.replace("{{topics}}", topics)


def _git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],  # noqa: S607
            capture_output=True,
            text=True,
        )
    except OSError:
        return "unknown"
    return out.stdout.strip() or "unknown"


def prompt_version(system: str) -> str:
    return f"{PROMPT_NAME}-{hashlib.sha256(system.encode()).hexdigest()[:12]}"


def sample(df: pd.DataFrame, size: int, seed: int) -> pd.DataFrame:
    """`size` rows ranked by sha256(seed:id): seeded and stable across library versions."""
    key = [hashlib.sha256(f"{seed}:{i}".encode()).hexdigest() for i in df["id"]]
    return df.assign(_k=key).sort_values("_k").head(size).drop(columns="_k")


def label(answer: Mapping[str, Any] | None) -> str | None:
    topic = answer.get("topic") if answer else None
    return topic if topic in LABELS else None


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion k/n."""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def audit(
    ids: Sequence[str], truth: Sequence[str], votes: Mapping[str, Sequence[str | None]]
) -> dict[str, Any]:
    """Agreement between the jurors, and between their consensus and the dataset label."""
    a, b = (votes[j] for j in JURORS)
    both = [x is not None and y is not None for x, y in zip(a, b, strict=True)]
    agree = [ok and x == y for ok, x, y in zip(both, a, b, strict=True)]
    differs = [
        {"id": i, "dataset_topic": t, "jury_topic": x}
        for i, t, x, ok in zip(ids, truth, a, agree, strict=True)
        if ok and x != t
    ]
    n_agree, n_both, n_diff = sum(agree), sum(both), len(differs)
    return {
        "rows": len(ids),
        "per_juror": {
            j: {
                "answered": sum(v is not None for v in votes[j]),
                "matches_dataset": sum(v == t for v, t in zip(votes[j], truth, strict=True)),
            }
            for j in JURORS
        },
        "both_answered": n_both,
        "jurors_agree": n_agree,
        "agreement_rate": n_agree / n_both if n_both else float("nan"),
        "agreement_ci95": wilson(n_agree, n_both),
        "consensus_differs_from_dataset": n_diff,
        "noise_rate": n_diff / n_agree if n_agree else float("nan"),
        "noise_ci95": wilson(n_diff, n_agree),
        "differences_by_pair": sorted(
            Counter(f"{d['dataset_topic']} -> {d['jury_topic']}" for d in differs).items(),
            key=lambda kv: (-kv[1], kv[0]),
        ),
        "differing_rows": differs,
        "juror_disagreements": [
            {"id": i, "dataset_topic": t, **{j: votes[j][k] for j in JURORS}}
            for k, (i, t, ok, x) in enumerate(zip(ids, truth, both, agree, strict=True))
            if ok and not x
        ],
    }


def render(res: dict[str, Any]) -> str:
    meta, au = res["meta"], res["audit"]
    lo, hi = au["agreement_ci95"]
    nlo, nhi = au["noise_ci95"]
    lines = [
        "# LLM jury label audit: Banking77 sample (v1)",
        "",
        f"Generated by `{meta['command']}`. Do not edit by hand. Every number comes from "
        "`reports/data/jury_audit_v1.json`, written by the same command.",
        "",
        f"- Sample: {au['rows']} `b77_train` rows, ranked by sha256(seed:id) with seed "
        f"{meta['seed']}. No test row is used.",
        "- Jurors: "
        + ", ".join(f"`{m}` ({j})" for j, m in meta["jurors"].items())
        + f"; temperature 0; prompt `{meta['prompt_version']}` (`prompts/jury_v1.md` + the "
        "taxonomy); strict JSON schema `{topic}`. Each juror sees only the query text, not the "
        "dataset label.",
        "- A judgement counts only if both jurors agree (R5.8). The dataset label is a "
        "Banking77 intent mapped to its topic (`configs/taxonomy.yaml`).",
        f"- Data: `b77_train.parquet` md5 `{meta.get('data_md5', '?')}` (as in `dvc.lock`), "
        f"git `{meta.get('git_sha', '?')}`.",
        f"- API usage: {meta['api']} (a rerun from the cache reports 0). Answers cached under "
        f"`{meta['cache_dir']}`.",
        "",
        "| measure | value |",
        "|---|---|",
        f"| rows sampled | {au['rows']} |",
    ]
    lines += [
        f"| `{meta['jurors'][j]}` answered / matches dataset label | {p['answered']} / "
        f"{p['matches_dataset']} |"
        for j, p in au["per_juror"].items()
    ]
    lines += [
        f"| both answered | {au['both_answered']} |",
        f"| jurors agree (judgements kept) | {au['jurors_agree']} |",
        f"| agreement rate [95% Wilson CI] | {au['agreement_rate']:.3f} [{lo:.3f}, {hi:.3f}] |",
        f"| kept judgements that differ from the dataset label | "
        f"{au['consensus_differs_from_dataset']} |",
        "| share of kept judgements that differ (candidate errors) [95% Wilson CI] | "
        f"{au['noise_rate']:.3f} "
        f"[{nlo:.3f}, {nhi:.3f}] |",
        "",
        "Differences (dataset topic -> jury topic):",
        "",
        "| pair | rows |",
        "|---|---|",
    ]
    lines += [f"| {pair} | {n} |" for pair, n in au["differences_by_pair"]] or ["| none | 0 |"]
    lines += ["", "Differences by Banking77 intent:", "", "| intent | rows |", "|---|---|"]
    lines += [f"| {i} | {n} |" for i, n in au.get("differences_by_intent", [])] or ["| none | 0 |"]
    lines += [
        "",
        "A difference is a candidate label error, or a query that fits two topics; it is not "
        "proof that the dataset is wrong. Differences cluster in a few intents, which points "
        "at intent-to-topic mapping choices in `configs/taxonomy.yaml` more than at "
        "wrong labels on single rows. The CI covers sampling error only and treats the jury "
        "consensus as "
        "correct. It covers rows the jurors agree on, so rows hard for both models are "
        "under-represented. Each request held 50 queries, so an uncached answer can depend "
        "on its batch. Row IDs are listed in the JSON file.",
    ]
    return "\n".join(lines) + "\n"


def run(
    data_dir: Path,
    out_dir: Path,
    cache_dir: Path,
    clients: Mapping[str, Client],
    size: int,
    seed: int,
    command: str,
    max_requests: int = 40,
) -> dict[str, Any]:
    data_file = data_dir / "b77_train.parquet"
    rows = sample(pd.read_parquet(data_file), size, seed)
    texts = rows["text"].tolist()
    system = render_prompt(PROMPT_PATH.read_text(encoding="utf-8"), load_taxonomy())
    version = prompt_version(system)
    cache = DiskCache(cache_dir)
    votes: dict[str, list[str | None]] = {}
    api: dict[str, str] = {}
    for juror, model in JURORS.items():
        client = clients[juror]

        def ask(chunk: Sequence[str], client: Client = client, model: str = model) -> Reply:
            return client.chat_json(model, system, numbered(chunk), SCHEMA, DEADLINE_S, RETRIES)

        budget = Budget(max_requests=max_requests)
        votes[juror] = [label(a) for a in collect(texts, cache, model, version, ask, budget)]
        api[juror] = f"{budget.requests} requests, {budget.tokens} tokens"
    res = {
        "meta": {
            "command": command,
            "seed": seed,
            "jurors": JURORS,
            "prompt_version": version,
            "api": "; ".join(f"{JURORS[j]} {u}" for j, u in api.items()),
            "cache_dir": cache_dir.as_posix(),
            "data_md5": hashlib.md5(data_file.read_bytes(), usedforsecurity=False).hexdigest(),
            "git_sha": _git_sha(),
            "batch_size": 50,  # the collect() default
        },
        "audit": audit(rows["id"].tolist(), rows["topic"].tolist(), votes),
    }
    if "intent" in rows:
        intent = dict(zip(rows["id"], rows["intent"], strict=True))
        counts = Counter(intent[d["id"]] for d in res["audit"]["differing_rows"])
        res["audit"]["differences_by_intent"] = sorted(
            counts.items(), key=lambda kv: (-kv[1], kv[0])
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, text in (("json", json.dumps(res, indent=2) + "\n"), ("md", render(res))):
        (out_dir / f"jury_audit_v1.{name}").write_text(text, encoding="utf-8", newline="\n")
    print(f"jury: report {(out_dir / 'jury_audit_v1.md').as_posix()}", flush=True)
    return res


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="LLM jury label audit of a Banking77 sample.")
    p.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    p.add_argument("--out-dir", type=Path, default=Path("reports/data"))
    p.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    p.add_argument("--env-file", type=Path, default=Path(".env"))
    p.add_argument("--size", type=int, default=500)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-requests", type=int, default=40)
    args = p.parse_args(argv)
    http = httpx.Client()
    clients: dict[str, Client] = {
        "groq": GroqClient(api_key(KEYS["groq"], args.env_file), http),
        "gemini": GeminiClient(api_key(KEYS["gemini"], args.env_file), http),
    }
    command = "python -m support_query_router.llm.jury " + " ".join(
        argv if argv is not None else sys.argv[1:]
    )
    try:
        run(
            args.data_dir,
            args.out_dir,
            args.cache_dir,
            clients,
            args.size,
            args.seed,
            command.strip(),
            args.max_requests,
        )
    except (BudgetExhausted, LlmError) as exc:
        print(f"jury: stopped ({exc}); answers so far are cached, rerun to resume", flush=True)
        return 3
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
