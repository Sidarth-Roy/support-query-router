"""Draft the Northwind Bank knowledge base and kb_questions with Groq (SPEC R7.1, R7.4a).

One API call per (topic, intent): it returns a few chunks for that intent, each with 3-5
customer questions. Every response is cached under kb/.cache/, keyed by (model, prompt
version, topic, index), so a rerun makes no API calls. A shared fact sheet keeps fees,
limits and timings consistent across chunks.

Usage: uv run --env-file .env python scripts/draft_kb.py
The key is read from GROQ_API_KEY and never printed.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import yaml  # type: ignore[import-untyped]

from support_query_router.data.taxonomy import load_taxonomy
from support_query_router.retrieval.facts import FACTS
from support_query_router.retrieval.kb import chunk_paths, parse_chunk

URL = "https://api.groq.com/openai/v1/chat/completions"
MODEL = "openai/gpt-oss-120b"
PROMPT_VERSION = 1
TOTAL_CHUNKS = 300
MIN_PER_TOPIC = 15
KB_DIR = Path("kb")
CACHE_DIR = KB_DIR / ".cache"
LOW_TOKENS = 3000  # wait for the per-minute token window to reset below this

PROMPT = """{facts}

Write {count} distinct help-centre articles ("chunks") for Northwind Bank about the customer
intent "{intent}" (topic {topic}). Each chunk covers a different aspect (how-to, timings,
fees, limits, troubleshooting, exceptions) and stays strictly within topic {topic}.
Each body is plain Markdown (short paragraphs or a bullet list, no headings), 120-200 words,
written to the customer ("you"). Never mention any real bank, fintech or money app.
For each chunk also write 4 questions a customer might type that this chunk answers. Phrase
them casually in the customer's own words; do not copy the title.
Reply as JSON matching the schema."""

SCHEMA = {
    "type": "object",
    "properties": {
        "chunks": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "body": {"type": "string"},
                    "questions": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["title", "body", "questions"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["chunks"],
    "additionalProperties": False,
}


def plan(topics: dict[str, list[str]]) -> list[tuple[str, int, str, int]]:
    """Return (topic, index, intent, count) per call; chunks per topic follow its intent share."""
    n_intents = sum(len(i) for i in topics.values())
    calls = []
    for topic, intents in topics.items():
        total = max(MIN_PER_TOPIC, round(TOTAL_CHUNKS * len(intents) / n_intents))
        for index, intent in enumerate(intents):
            count = total // len(intents) + (index < total % len(intents))
            calls.append((topic, index, intent, count))
    return calls


def cache_path(topic: str, index: int) -> Path:
    return CACHE_DIR / MODEL.replace("/", "_") / f"v{PROMPT_VERSION}" / f"{topic}-{index:02d}.json"


def seconds(value: str | None, default: float) -> float:
    """Parse Groq reset headers such as '7.66s', '2m59.56s' or '120ms'."""
    if not value:
        return default
    if value.endswith("ms"):
        return float(value[:-2]) / 1000
    if re.fullmatch(r"[\d.]+", value):
        return float(value)
    match = re.fullmatch(r"(?:(\d+)h)?(?:(\d+)m)?(?:([\d.]+)s)?", value)
    if not match:
        return default
    h, m, s = match.groups()
    return int(h or 0) * 3600 + int(m or 0) * 60 + float(s or 0)


def call(client: httpx.Client, prompt: str) -> dict[str, Any]:
    """POST one chat completion, waiting on 429/5xx and when the token window runs low."""
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "kb_chunks", "strict": True, "schema": SCHEMA},
        },
        "reasoning_effort": "low",
        "include_reasoning": False,
        "max_completion_tokens": 6000,
    }
    for attempt in range(8):
        resp = client.post(URL, json=body)
        if resp.status_code == 429 or resp.status_code >= 500:
            wait = seconds(resp.headers.get("retry-after"), 2.0**attempt)
            print(f"  HTTP {resp.status_code}, waiting {wait:.0f}s")
            time.sleep(wait)
            continue
        resp.raise_for_status()
        if int(resp.headers.get("x-ratelimit-remaining-tokens", LOW_TOKENS)) < LOW_TOKENS:
            time.sleep(seconds(resp.headers.get("x-ratelimit-reset-tokens"), 60.0))
        data: dict[str, Any] = resp.json()
        return data
    raise RuntimeError("Groq API kept failing; rerun later (cached calls are kept)")


def fetch(client: httpx.Client | None, topic: str, index: int, intent: str, count: int) -> Any:
    """Return the parsed chunks for one call, from the cache when possible."""
    path = cache_path(topic, index)
    if not path.exists():
        if client is None:
            raise SystemExit("GROQ_API_KEY is not set and the cache is incomplete")
        prompt = PROMPT.format(facts=FACTS, count=count, intent=intent, topic=topic)
        data = call(client, prompt)
        path.parent.mkdir(parents=True, exist_ok=True)
        content = json.loads(data["choices"][0]["message"]["content"])
        path.write_text(json.dumps({"content": content, "usage": data.get("usage")}), "utf-8")
        print(f"  called API for {topic}-{index:02d} ({intent})")
    return json.loads(path.read_text("utf-8"))["content"]["chunks"]


# Typographic characters the model likes, mapped to plain ASCII.
PLAIN = str.maketrans(
    {
        "\u2011": "-",
        "\u2013": "-",
        "\u2014": " - ",
        "\u2019": "'",
        "\u2018": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u00a0": " ",
        "\u202f": " ",
    }
)


def render(chunk_id: str, topic: str, title: str, body: str) -> str:
    title = title.translate(PLAIN).strip()
    body = "\n".join(line.rstrip() for line in body.translate(PLAIN).strip().splitlines())
    meta = {"id": chunk_id, "topic": topic, "title": title, "version": 1}
    front = yaml.safe_dump(meta, sort_keys=False, allow_unicode=True, width=1000)
    return f"---\n{front}---\n{body}\n"


def edited_chunks(root: Path = KB_DIR) -> list[str]:
    """Ids of chunks edited by hand (version > 1); a redraft would overwrite them."""
    return [c.id for c in map(parse_chunk, chunk_paths(root)) if c.version > 1]


def main() -> int:
    edited = edited_chunks()
    if edited:
        print(f"refusing to redraft: {len(edited)} chunks were edited by hand (version > 1);")
        print("the committed kb/ is the source of truth. Edit chunks directly instead.")
        return 1
    key = os.environ.get("GROQ_API_KEY", "").strip()
    usable = bool(key) and key != "changeme"
    client = (
        httpx.Client(headers={"Authorization": f"Bearer {key}"}, timeout=120) if usable else None
    )
    taxonomy = load_taxonomy()
    topics = {
        t: [i for i, tt in taxonomy.intent_to_topic.items() if tt == t] for t in taxonomy.topics
    }
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    (CACHE_DIR / ".gitignore").write_text("*\n", newline="\n")
    for topic in topics:
        shutil.rmtree(KB_DIR / topic, ignore_errors=True)
    questions: list[str] = []
    numbers = dict.fromkeys(topics, 0)
    for topic, index, intent, count in plan(topics):
        for chunk in fetch(client, topic, index, intent, count)[:count]:
            numbers[topic] += 1
            chunk_id = f"{topic.lower()}-{numbers[topic]:03d}"
            path = KB_DIR / topic / f"{chunk_id}.md"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                render(chunk_id, topic, chunk["title"], chunk["body"]),
                encoding="utf-8",
                newline="\n",
            )
            for q in chunk["questions"][:5]:
                row = {"chunk_id": chunk_id, "topic": topic, "question": q.translate(PLAIN).strip()}
                questions.append(json.dumps(row, ensure_ascii=False))
    (KB_DIR / "questions.jsonl").write_text(
        "\n".join(questions) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"wrote {sum(numbers.values())} chunks and {len(questions)} questions")
    return 0


if __name__ == "__main__":
    sys.exit(main())
