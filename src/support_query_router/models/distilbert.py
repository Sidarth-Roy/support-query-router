"""`encoder`: fine-tuned DistilBERT as int8 ONNX, run with onnxruntime + tokenizers (SPEC 6.2).

The files come from notebooks/distilbert_kaggle.py: model.onnx, tokenizer.json, labels.json and
manifest.json (sha256 of each file). `load_distilbert` checks every hash before loading.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt
from tokenizers import Tokenizer

from support_query_router.models.calibration import Calibrator, IdentityCalibrator
from support_query_router.models.types import LABELS, Label, Prediction

NAME = "encoder"
MODEL_SUBDIR = "distilbert"  # the files live in MODEL_DIR/distilbert/
MANIFEST = "manifest.json"
FILES = ("model.onnx", "tokenizer.json", "labels.json")


class Session(Protocol):
    """The part of onnxruntime.InferenceSession used here."""

    def run(self, output_names: Any, input_feed: dict[str, Any]) -> list[Any]: ...


class ModelHashMismatch(ValueError):
    """A model file does not match the sha256 in manifest.json."""


class DistilbertClassifier:
    """Implements the Classifier protocol; `classes` is the ONNX output order (labels.json)."""

    def __init__(
        self,
        session: Session,
        tokenizer: Tokenizer,
        classes: Sequence[str],
        version: str,
        calibrator: Calibrator | None = None,
        # 1, as in serving: dynamic int8 quantises activations per batch (padding included),
        # so a few predictions change with batch size (6 of 1492 b77_val rows, PR #70).
        batch_size: int = 1,
    ) -> None:
        self.session = session
        self.tokenizer = tokenizer
        self.classes = [Label(c) for c in classes]
        self.version = version
        self.calibrator: Calibrator = calibrator or IdentityCalibrator()
        self.batch_size = batch_size

    def logits(self, texts: Sequence[str]) -> npt.NDArray[np.float64]:
        parts = []
        for i in range(0, len(texts), self.batch_size):
            enc = self.tokenizer.encode_batch(list(texts[i : i + self.batch_size]))
            feed = {
                "input_ids": np.array([e.ids for e in enc], dtype=np.int64),
                "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64),
            }
            parts.append(np.asarray(self.session.run(None, feed)[0], dtype=np.float64))
        if not parts:
            return np.zeros((0, len(self.classes)), dtype=np.float64)
        out: npt.NDArray[np.float64] = np.concatenate(parts)
        return out

    def predictions_from_logits(self, logits: npt.ArrayLike) -> list[Prediction]:
        z = np.asarray(logits, dtype=np.float64)
        conf = np.clip(self.calibrator.confidence(z), 0.0, 1.0)
        return [
            Prediction(
                topic=self.classes[int(i)],
                confidence=float(c),
                model_name=NAME,
                model_version=self.version,
            )
            for i, c in zip(z.argmax(axis=1), conf, strict=True)
        ]

    def predict(self, texts: Sequence[str]) -> list[Prediction]:
        if not texts:
            return []
        return self.predictions_from_logits(self.logits(texts))


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_manifest(model_dir: Path) -> dict[str, Any]:
    """manifest.json, after checking the sha256 of every model file it lists."""
    manifest: dict[str, Any] = json.loads((model_dir / MANIFEST).read_text(encoding="utf-8"))
    for name in FILES:
        expected = manifest.get("sha256", {}).get(name)
        if expected is None or file_sha256(model_dir / name) != expected:
            raise ModelHashMismatch(f"{model_dir / name} does not match {MANIFEST}")
    return manifest


def ort_session(path: Path) -> Session:
    import onnxruntime as ort  # type: ignore[import-untyped]  # installed with fastembed

    session: Session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return session


def load_distilbert(
    model_dir: Path,
    calibrator: Calibrator | None = None,
    make_session: Callable[[Path], Session] = ort_session,
) -> DistilbertClassifier:
    """Load the encoder from `model_dir` (e.g. models/distilbert); hashes checked first."""
    manifest = read_manifest(model_dir)
    classes = json.loads((model_dir / "labels.json").read_text(encoding="utf-8"))
    if sorted(classes) != sorted(LABELS):
        raise ValueError(f"labels.json must hold the 11 topics and OUT_OF_SCOPE, got {classes}")
    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=int(manifest["max_length"]))
    tokenizer.enable_padding(pad_id=int(manifest["pad_id"]), pad_token=str(manifest["pad_token"]))
    version = f"{manifest['version']}-{manifest['sha256']['model.onnx'][:8]}"
    return DistilbertClassifier(
        make_session(model_dir / "model.onnx"), tokenizer, classes, version, calibrator
    )
