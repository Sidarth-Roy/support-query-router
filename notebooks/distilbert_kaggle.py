# ruff: noqa: E402, S603
"""Fine-tune DistilBERT for support-query-router on a Kaggle GPU (T-501, SPEC 6.2 `encoder`).

Run on Kaggle, not locally: paste this file into one cell of a Kaggle notebook with a GPU and
the private dataset holding b77_train, oos_train and b77_val parquet files (docs/setup.md).

Trains on b77_train + oos_train (11 topics + OUT_OF_SCOPE, ADR 0015), early stopping on b77_val
macro F1 over the 11 topics. No realworld_* or oos_dev/test file is read: calibration, threshold
and test scoring happen locally (`task eval MODEL=models/distilbert`).

Writes to /kaggle/working/distilbert/: model.onnx (dynamic int8), tokenizer.json, labels.json,
manifest.json (sha256 of each file, versions, b77_val macro F1 for fp32 and int8).
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # one GPU: simpler and more repeatable than two

import subprocess
import sys

# Pinned export tools. onnxruntime matches the version that serves the model (uv.lock).
PINS = ["transformers==5.27.1", "accelerate==1.16.0", "onnx==1.23.2", "onnxruntime==1.32.0"]
subprocess.run([sys.executable, "-m", "pip", "install", "-q", *PINS], check=True)

import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
import sklearn
import tokenizers
import torch
import transformers
from onnxruntime.quantization import QuantType, quantize_dynamic
from sklearn.metrics import f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)

BASE = "distilbert/distilbert-base-uncased"
REVISION = "12040accade4e8a0f71eabdb258fecc2e7e948be"  # HF commit, 2024-05-06
VERSION = "distilbert-v1"
SEED = 42
MAX_LENGTH = 128  # longest Banking77 query is under 450 characters
# Same order as support_query_router.models.types.LABELS.
LABELS = [
    "ACCOUNT", "CARD_ORDER", "CARD_PAYMENTS", "CARD_PROBLEMS", "CASH_ATM", "FEES_EXCHANGE",
    "IDENTITY", "REFUNDS", "SECURITY", "TOP_UP", "TRANSFERS", "OUT_OF_SCOPE",
]  # fmt: skip
TOPIC_IDS = list(range(11))  # macro F1 over the 11 topics, as for logreg
OUT = Path("/kaggle/working/distilbert")
WORK = Path("/kaggle/working/tmp")


def find(name: str) -> Path:
    hits = sorted(Path("/kaggle/input").rglob(f"{name}.parquet"))
    if len(hits) != 1:
        raise FileNotFoundError(f"expected one {name}.parquet under /kaggle/input, got {hits}")
    return hits[0]


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()  # noqa: S324 - same hash as DVC


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


set_seed(SEED)
files = {n: find(n) for n in ("b77_train", "oos_train", "b77_val")}
train_df = pd.concat([pd.read_parquet(files["b77_train"]), pd.read_parquet(files["oos_train"])])
val_df = pd.read_parquet(files["b77_val"])
label2id = {label: i for i, label in enumerate(LABELS)}

tokenizer = AutoTokenizer.from_pretrained(BASE, revision=REVISION)
model = AutoModelForSequenceClassification.from_pretrained(
    BASE,
    revision=REVISION,
    num_labels=len(LABELS),
    id2label=dict(enumerate(LABELS)),
    label2id=label2id,
)


class Rows(torch.utils.data.Dataset):
    """Tokenised rows; the collator pads each batch."""

    def __init__(self, df: pd.DataFrame) -> None:
        self.enc = tokenizer(df["text"].tolist(), truncation=True, max_length=MAX_LENGTH)
        self.labels = [label2id[t] for t in df["topic"]]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, i: int) -> dict[str, object]:
        return {
            "input_ids": self.enc["input_ids"][i],
            "attention_mask": self.enc["attention_mask"][i],
            "labels": self.labels[i],
        }


def macro_f1(y_true: np.ndarray, logits: np.ndarray) -> float:
    pred = logits.argmax(axis=1)
    return float(f1_score(y_true, pred, labels=TOPIC_IDS, average="macro", zero_division=0))


def compute_metrics(p: transformers.EvalPrediction) -> dict[str, float]:
    return {"macro_f1": macro_f1(p.label_ids, p.predictions)}


args = TrainingArguments(
    output_dir=str(WORK),
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="macro_f1",
    greater_is_better=True,
    save_total_limit=2,
    num_train_epochs=8,
    learning_rate=5e-5,
    weight_decay=0.01,
    per_device_train_batch_size=32,
    per_device_eval_batch_size=128,
    fp16=torch.cuda.is_available(),
    seed=SEED,
    data_seed=SEED,
    report_to="none",
)
trainer = Trainer(
    model=model,
    args=args,
    train_dataset=Rows(train_df),
    eval_dataset=Rows(val_df),
    data_collator=DataCollatorWithPadding(tokenizer),
    compute_metrics=compute_metrics,
    callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
)
trainer.train()
fp32_f1 = trainer.evaluate()["eval_macro_f1"]
print(f"b77_val macro F1 (best epoch, PyTorch; chosen on b77_val, so optimistic): {fp32_f1:.4f}")

# Export the best checkpoint to ONNX (TorchScript exporter), then int8 dynamic quantisation.
OUT.mkdir(parents=True, exist_ok=True)
fp32_path = WORK / "model_fp32.onnx"
model = trainer.model.float().cpu().eval()
# Kaggle's image can swap layers for GPU-only "hub kernels" (seen: a CUDA-only GELU), which
# fail on CPU. DistilBERT uses exact GELU, so put the plain PyTorch one back, then refuse any
# layer that is not plain PyTorch or transformers.
for layer in model.distilbert.transformer.layer:
    layer.ffn.activation = torch.nn.GELU()
foreign = {
    type(m).__module__
    for m in model.modules()
    if not type(m).__module__.startswith(("torch.", "transformers."))
}
if foreign:
    raise RuntimeError(f"non-standard layers would not export on CPU: {sorted(foreign)}")
sample = tokenizer(["how do i top up"], return_tensors="pt")
torch.onnx.export(
    model,
    (sample["input_ids"], sample["attention_mask"]),
    str(fp32_path),
    input_names=["input_ids", "attention_mask"],
    output_names=["logits"],
    dynamic_axes={n: {0: "batch", 1: "seq"} for n in ("input_ids", "attention_mask")}
    | {"logits": {0: "batch"}},
    opset_version=17,
    dynamo=False,
)
quantize_dynamic(fp32_path, OUT / "model.onnx", weight_type=QuantType.QInt8)
tokenizer.backend_tokenizer.save(str(OUT / "tokenizer.json"))
(OUT / "labels.json").write_text(json.dumps(LABELS) + "\n")

# The served tokenizer (tokenizers library, as in models/distilbert.py) must match this one.
served = tokenizers.Tokenizer.from_file(str(OUT / "tokenizer.json"))
served.no_padding()
served.enable_truncation(max_length=MAX_LENGTH)
for text in val_df["text"].head(200):
    hf_ids = tokenizer(text, truncation=True, max_length=MAX_LENGTH)["input_ids"]
    if served.encode(text).ids != hf_ids:
        raise ValueError(f"tokenizer.json does not match the HF tokenizer on {text!r}")


def onnx_logits(path: Path, texts: list[str]) -> np.ndarray:
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    parts = []
    for i in range(0, len(texts), 64):
        enc = tokenizer(texts[i : i + 64], truncation=True, max_length=MAX_LENGTH,
                        padding=True, return_tensors="np")  # fmt: skip
        feed = {k: enc[k].astype(np.int64) for k in ("input_ids", "attention_mask")}
        parts.append(session.run(None, feed)[0])
    return np.concatenate(parts)


# int8 vs fp32 check (SPEC 10.1 target: drop < 1 pt), both through onnxruntime on b77_val.
y_val = np.array([label2id[t] for t in val_df["topic"]])
val_texts = val_df["text"].tolist()
f1_fp32 = macro_f1(y_val, onnx_logits(fp32_path, val_texts))
f1_int8 = macro_f1(y_val, onnx_logits(OUT / "model.onnx", val_texts))
print(f"b77_val macro F1: ONNX fp32 {f1_fp32:.4f}, ONNX int8 {f1_int8:.4f}")
if abs(f1_fp32 - fp32_f1) > 0.01:  # the export must behave like the trained model
    raise ValueError(f"ONNX fp32 F1 {f1_fp32:.4f} differs from PyTorch {fp32_f1:.4f}")

names = ("model.onnx", "tokenizer.json", "labels.json")
manifest = {
    "version": VERSION,
    "base_model": BASE,
    "revision": REVISION,
    "seed": SEED,
    "max_length": MAX_LENGTH,
    "pad_id": tokenizer.pad_token_id,
    "pad_token": tokenizer.pad_token,
    "labels": LABELS,
    "train": {
        "files": ["b77_train", "oos_train"],
        "rows": len(train_df),
        "out_of_scope_rows": int((train_df["topic"] == "OUT_OF_SCOPE").sum()),
        "epochs_run": float(trainer.state.epoch or 0),
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "args": {
            k: getattr(args, k)
            for k in (
                "learning_rate",
                "weight_decay",
                "per_device_train_batch_size",
                "num_train_epochs",
                "fp16",
            )
        },
    },
    "data_md5": {f"data.{n}.md5": md5(p) for n, p in files.items()},
    "b77_val_macro_f1": {"torch": fp32_f1, "onnx_fp32": f1_fp32, "onnx_int8": f1_int8},
    "versions": {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "tokenizers": tokenizers.__version__,
        "scikit-learn": sklearn.__version__,
        "onnxruntime": ort.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
    },
    "sha256": {n: sha256(OUT / n) for n in names},
    "size_bytes": {n: (OUT / n).stat().st_size for n in names},
}
(OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(json.dumps(manifest["sha256"], indent=2), "\nDone: download /kaggle/working/distilbert/")
