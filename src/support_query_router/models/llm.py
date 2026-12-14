"""`llm`: a Groq chat model with a few-shot prompt and JSON-schema output (SPEC 6.2, R6.4).

The prompt template (prompts/classify_v1.md) is filled with the taxonomy and seeded b77_train
examples. The filled prompt holds dataset rows, so it is never committed: it is rebuilt from the
data and logged to MLflow. Its sha256 is part of the version, so a new prompt never reuses old
cached answers (R5.9).
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from support_query_router.data.taxonomy import Taxonomy
from support_query_router.llm.batch import answers_schema, by_id, cached_answers, numbered
from support_query_router.llm.cache import DiskCache
from support_query_router.llm.groq import GroqClient, Reply
from support_query_router.llm.http import LlmError
from support_query_router.models.types import LABELS, Label, Prediction

NAME = "llm"
MODEL_ID = "openai/gpt-oss-20b"
PROMPT_NAME = "classify_v1"
PROMPT_PATH = Path(f"prompts/{PROMPT_NAME}.md")
DEADLINE_S = 3.0  # total per request, including one retry (SPEC 6.2)
SCHEMA = answers_schema(
    {"topic": {"type": "string", "enum": list(LABELS)}, "confidence": {"type": "number"}}
)


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def pick_examples(
    rows: Iterable[tuple[str, str, str]], per_topic: int, seed: int
) -> list[tuple[str, str]]:
    """Seeded few-shot examples: `per_topic` (text, topic) pairs per topic from (id, text,
    topic) rows, ranked by sha256(seed:id) so the choice is stable across library versions."""
    ranked = sorted(rows, key=lambda r: _sha(f"{seed}:{r[0]}"))
    picked: dict[str, list[str]] = {}
    for _, text, topic in ranked:
        if len(picked.setdefault(topic, [])) < per_topic:
            picked[topic].append(text)
    return [(text, topic) for topic in sorted(picked) for text in picked[topic]]


def render_prompt(template: str, taxonomy: Taxonomy, examples: Sequence[tuple[str, str]]) -> str:
    topics = "\n".join(
        f"- {t}: " + ", ".join(i for i in taxonomy.intents if taxonomy.intent_to_topic[i] == t)
        for t in taxonomy.topics
    )
    shots = "\n".join(f"{json.dumps(text, ensure_ascii=False)} -> {t}" for text, t in examples)
    return template.replace("{{topics}}", topics).replace("{{examples}}", shots)


def prompt_version(system_prompt: str) -> str:
    return f"{PROMPT_NAME}-{_sha(system_prompt)[:12]}"


def calibrate(confidence: float, x: Sequence[float], y: Sequence[float]) -> float:
    """Isotonic map fitted on dev (SPEC 6.2), linearly interpolated, clipped at the ends."""
    return float(np.interp(confidence, x, y))


def raw_answer(answer: dict[str, Any] | None) -> tuple[str, float] | None:
    """(label, self-reported confidence) or None when the answer is unusable."""
    if answer is None or answer.get("topic") not in LABELS:
        return None
    conf = answer.get("confidence")
    if not isinstance(conf, int | float) or conf != conf:
        return None
    return str(answer["topic"]), min(max(float(conf), 0.0), 1.0)


class LlmClassifier:
    """Implements the Classifier protocol. `predict` raises LlmError when there is no answer
    within the deadline; the API then returns 504 or searches unfiltered (R8.2)."""

    def __init__(
        self,
        client: GroqClient,
        system_prompt: str,
        cache: DiskCache | None = None,
        calibration: tuple[Sequence[float], Sequence[float]] | None = None,
        model: str = MODEL_ID,
    ) -> None:
        self.client = client
        self.system_prompt = system_prompt
        self.cache = cache
        self.calibration = calibration
        self.model = model
        self.version = prompt_version(system_prompt)
        self.last_reply: Reply | None = None

    def _ask(self, texts: Sequence[str], deadline_s: float, retries: int) -> dict[str, Any]:
        self.last_reply = self.client.chat_json(
            self.model, self.system_prompt, numbered(texts), SCHEMA, deadline_s, retries
        )
        return self.last_reply.data

    def answers(
        self, texts: Sequence[str], deadline_s: float = DEADLINE_S, retries: int = 1
    ) -> list[dict[str, Any] | None]:
        """Raw answers for several texts in one request (cache first when there is one)."""
        if self.cache is None:
            return by_id(self._ask(texts, deadline_s, retries), len(texts))
        return cached_answers(
            texts,
            self.cache,
            self.model,
            self.version,
            lambda batch: self._ask(batch, deadline_s, retries),
        )

    def predict(self, texts: Sequence[str]) -> list[Prediction]:
        out: list[Prediction] = []
        for text in texts:  # one request per query, as served
            parsed = raw_answer(self.answers([text])[0])
            if parsed is None:
                raise LlmError("no valid answer")
            label, conf = parsed
            if self.calibration is not None:
                conf = calibrate(conf, *self.calibration)
            out.append(
                Prediction(
                    topic=Label(label),
                    confidence=conf,
                    model_name=NAME,
                    model_version=self.version,
                )
            )
        return out
