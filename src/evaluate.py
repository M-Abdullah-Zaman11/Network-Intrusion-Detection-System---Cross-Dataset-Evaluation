"""Evaluation helpers: metrics, confusion-matrix plots and the results table.

Main entry point:  compute_metrics(y_true, y_pred) -> dict
Positive class = attack (1). FPR = false positives / all benign records.
"""
from pathlib import Path

import numpy as np
import pandas as pd

METRIC_COLUMNS = ["accuracy", "precision", "recall", "f1", "fpr"]
COUNT_COLUMNS = ["tn", "fp", "fn", "tp"]


def compute_metrics(y_true, y_pred):
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    n = tp + tn + fp + fn

    def safe(a, b):
        return a / b if b else 0.0

    precision = safe(tp, tp + fp)
    recall = safe(tp, tp + fn)
    return {
        "n": n,
        "attack_rate": safe(tp + fn, n),
        "accuracy": safe(tp + tn, n),
        "precision": precision,
        "recall": recall,
        "f1": safe(2 * precision * recall, precision + recall),
        "fpr": safe(fp, fp + tn),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def plot_confusion_matrix(metrics, title, path):
    """Save a confusion-matrix figure (cell text = count and row percentage)."""
    import matplotlib.pyplot as plt

    cm = np.array([[metrics["tn"], metrics["fp"]], [metrics["fn"], metrics["tp"]]])
    row_pct = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(4.6, 4))
    ax.imshow(row_pct, cmap="Blues", vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            color = "white" if row_pct[i, j] > 0.5 else "black"
            ax.text(j, i, f"{cm[i, j]:,}\n({row_pct[i, j]:.1%})", ha="center", va="center", color=color)
    ax.set_xticks([0, 1], ["pred benign", "pred attack"])
    ax.set_yticks([0, 1], ["true benign", "true attack"])
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def save_results(rows, path, keys=("source", "experiment", "model")):
    """Merge new result rows into a CSV, replacing older rows with the same key."""
    path = Path(path)
    new = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path)
        merged_key = old[list(keys)].astype(str).agg("|".join, axis=1)
        new_key = set(new[list(keys)].astype(str).agg("|".join, axis=1))
        old = old[~merged_key.isin(new_key)]
        new = pd.concat([old, new], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    new.sort_values(list(keys)).to_csv(path, index=False)
    return new
