"""DistilBERT `encoder` classifier, offline: a real tokenizers file and a fake ONNX session."""

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from support_query_router.models.calibration import TemperatureCalibrator, raw_confidence
from support_query_router.models.distilbert import (
    DistilbertClassifier,
    ModelHashMismatch,
    load_distilbert,
    read_manifest,
)
from support_query_router.models.types import LABELS, Label

WORDS = [w.lower() for w in LABELS[:-1]] + ["weather"]  # one keyword per label, in LABELS order


class FakeSession:
    """Logits: a strong vote for the label whose keyword is in the text, plus seeded noise."""

    def __init__(self, vocab: dict[str, int]) -> None:
        self.label_of = {vocab[w]: i for i, w in enumerate(WORDS)}
        self.calls: list[dict[str, Any]] = []

    def run(self, output_names: Any, input_feed: dict[str, Any]) -> list[Any]:
        self.calls.append(input_feed)
        ids, mask = input_feed["input_ids"], input_feed["attention_mask"]
        assert ids.dtype == np.int64 and ids.shape == mask.shape
        out = np.random.default_rng(int(ids.sum())).normal(0, 0.3, (len(ids), len(LABELS)))
        for r, row in enumerate(ids):
            for token in row[mask[r] == 1]:
                if int(token) in self.label_of:
                    out[r, self.label_of[int(token)]] += 4.0
        return [out.astype(np.float32)]


def fake_model_dir(path: Path, texts: list[str] | None = None) -> Path:
    """Write tokenizer.json, labels.json, a placeholder model.onnx and a matching manifest."""
    words = sorted({w for t in (texts or []) for w in t.lower().split()} | set(WORDS))
    vocab = {"[PAD]": 0, "[UNK]": 1} | {w: i + 2 for i, w in enumerate(words)}
    tok = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))  # noqa: S106 - not a secret
    tok.pre_tokenizer = Whitespace()
    path.mkdir(parents=True, exist_ok=True)
    tok.save(str(path / "tokenizer.json"))
    (path / "labels.json").write_text(json.dumps(list(LABELS)), encoding="utf-8")
    (path / "model.onnx").write_bytes(b"fake onnx")
    files = ("model.onnx", "tokenizer.json", "labels.json")
    manifest = {
        "version": "distilbert-v1",
        "base_model": "distilbert/distilbert-base-uncased",
        "revision": "abc",
        "seed": 42,
        "max_length": 16,
        "pad_id": 0,
        "pad_token": "[PAD]",
        "data_md5": {"data.b77_train.md5": "x"},
        "b77_val_macro_f1": {"onnx_fp32": 0.9, "onnx_int8": 0.895},
        "sha256": {n: hashlib.sha256((path / n).read_bytes()).hexdigest() for n in files},
    }
    (path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return path


def session_for(model_dir: Path) -> FakeSession:
    vocab = json.loads((model_dir / "tokenizer.json").read_text(encoding="utf-8"))["model"]["vocab"]
    return FakeSession(vocab)


def test_load_and_predict(tmp_path: Path) -> None:
    d = fake_model_dir(tmp_path / "distilbert")
    session = session_for(d)
    model = load_distilbert(d, make_session=lambda _: session)
    model.batch_size = 3  # one padded batch, to check padding and the attention mask
    texts = ["my top_up failed", "card_order please now and quickly", "weather today"]
    preds = model.predict(texts)
    assert [p.topic for p in preds] == [Label.TOP_UP, Label.CARD_ORDER, Label.OUT_OF_SCOPE]
    assert all(p.model_name == "encoder" for p in preds)
    assert preds[0].model_version.startswith("distilbert-v1-")
    np.testing.assert_allclose(
        [p.confidence for p in preds], raw_confidence(model.logits(texts)), rtol=1e-6
    )
    feed = session.calls[0]
    assert feed["input_ids"].shape == (3, 5)  # padded to the longest row
    assert feed["attention_mask"][0].tolist() == [1, 1, 1, 0, 0]
    assert model.predict([]) == []


def test_batches_truncation_and_calibration(tmp_path: Path) -> None:
    d = fake_model_dir(tmp_path)
    session = session_for(d)
    tok = Tokenizer.from_file(str(d / "tokenizer.json"))
    tok.enable_truncation(max_length=4)
    tok.enable_padding(pad_id=0, pad_token="[PAD]")  # noqa: S106
    model = DistilbertClassifier(session, tok, LABELS, "v", batch_size=2)
    z = model.logits(["refunds a b c d e f", "security", "identity"])
    assert z.shape == (3, len(LABELS)) and len(session.calls) == 2
    assert session.calls[0]["input_ids"].shape == (2, 4)
    assert model.logits([]).shape == (0, len(LABELS))
    hot = DistilbertClassifier(session, tok, LABELS, "v", TemperatureCalibrator(10.0))
    a, b = model.predict(["refunds"])[0], hot.predict(["refunds"])[0]
    assert a.topic == b.topic == Label.REFUNDS and b.confidence < a.confidence


def test_default_scores_one_query_per_run_like_serving(tmp_path: Path) -> None:
    d = fake_model_dir(tmp_path)
    session = session_for(d)
    model = DistilbertClassifier(
        session, Tokenizer.from_file(str(d / "tokenizer.json")), LABELS, "v"
    )
    model.logits(["refunds", "security", "identity"])
    assert len(session.calls) == 3 and all(c["input_ids"].shape[0] == 1 for c in session.calls)


def test_hash_mismatch_is_refused(tmp_path: Path) -> None:
    d = fake_model_dir(tmp_path)
    assert read_manifest(d)["version"] == "distilbert-v1"
    (d / "model.onnx").write_bytes(b"tampered")
    with pytest.raises(ModelHashMismatch):
        load_distilbert(d, make_session=lambda _: session_for(d))


def test_wrong_labels_are_refused(tmp_path: Path) -> None:
    d = fake_model_dir(tmp_path)
    (d / "labels.json").write_text(json.dumps(list(LABELS[:-1])), encoding="utf-8")
    manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    manifest["sha256"]["labels.json"] = hashlib.sha256((d / "labels.json").read_bytes()).hexdigest()
    (d / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match=r"labels\.json"):
        load_distilbert(d, make_session=lambda _: session_for(d))
