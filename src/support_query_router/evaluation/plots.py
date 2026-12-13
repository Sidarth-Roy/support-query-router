"""Confusion matrix and reliability diagram PNGs (matplotlib, headless)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix  # type: ignore[import-untyped]

from support_query_router.evaluation.metrics import ReliabilityBin


def confusion_png(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str],
    path: Path,
    title: str,
) -> Path:
    """Row-normalised confusion matrix with raw counts in each cell."""
    cm = confusion_matrix(list(y_true), list(y_pred), labels=list(labels))
    rows = cm.sum(axis=1, keepdims=True)
    norm = np.divide(cm, rows, out=np.zeros(cm.shape, dtype=float), where=rows > 0)
    fig, ax = plt.subplots(figsize=(8, 7))
    ax.imshow(norm, cmap="Blues", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(len(labels)), labels=list(labels), rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(labels)), labels=list(labels), fontsize=8)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title, fontsize=10)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            if cm[i, j]:
                color = "white" if norm[i, j] > 0.5 else "black"
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=7, color=color)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=90)
    plt.close(fig)
    return path


def reliability_png(curves: dict[str, Sequence[ReliabilityBin]], path: Path, title: str) -> Path:
    """Accuracy vs mean confidence per bin, one line per curve, with the diagonal."""
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", linewidth=1, label="perfect")
    for name, bins in curves.items():
        used = [b for b in bins if b.count]
        ax.plot(
            [b.confidence for b in used],
            [b.accuracy for b in used],
            marker="o",
            markersize=3,
            linewidth=1.5,
            label=name,
        )
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("mean confidence in bin")
    ax.set_ylabel("accuracy in bin")
    ax.set_title(title, fontsize=10)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=90)
    plt.close(fig)
    return path
