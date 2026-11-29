"""Draws the architecture / pipeline diagrams used in the report (report/Figures/*.png).

Run from the repo root:  python src/make_diagrams.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / "report" / "Figures"
OUT.mkdir(parents=True, exist_ok=True)

BLUE, GREEN, ORANGE, GREY = "#d6e4f5", "#d9ead3", "#fce5cd", "#eeeeee"


def box(ax, x, y, w, h, text, color, fs=9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=color, ec="#333333", lw=1.1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)


def arrow(ax, x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color="#333333", lw=1.2))


def architecture():
    fig, ax = plt.subplots(figsize=(11, 7.4))
    ax.set_xlim(0, 11); ax.set_ylim(0, 7.4); ax.axis("off")
    rows = {"Data": 6.5, "Cleaning": 5.2, "Processed data": 3.9, "Experiments": 2.6, "Analysis": 1.3}
    for t, y in rows.items():
        ax.text(0.05, y + 0.35, t, fontsize=10, fontweight="bold", va="center")
    box(ax, 2.0, 6.5, 3.2, 0.7, "CIC-IDS2017\nMachineLearningCSV (8 files)", BLUE)
    box(ax, 5.6, 6.5, 3.2, 0.7, "UNSW-NB15\ntraining + testing-set CSVs", BLUE)
    box(ax, 2.0, 5.2, 3.2, 0.7, "clean_cic.py\n(us -> s, binary label)", GREEN)
    box(ax, 5.6, 5.2, 3.2, 0.7, "clean_unsw.py\n(utf-8-sig, merge sets)", GREEN)
    box(ax, 9.2, 5.2, 1.7, 0.7, "schema.py\n10-feature schema", ORANGE, 8.5)
    box(ax, 2.0, 3.9, 3.2, 0.7, "data/processed/cic_common.csv", GREY)
    box(ax, 5.6, 3.9, 3.2, 0.7, "data/processed/unsw_common.csv", GREY)
    box(ax, 2.0, 2.6, 6.8, 0.7, "experiments.py: 80/20 split, 300k cap, within- and cross-dataset runs", GREEN)
    box(ax, 9.2, 2.9, 1.7, 0.55, "models.py\nlog1p+scale+clf", ORANGE, 8.5)
    box(ax, 9.2, 2.2, 1.7, 0.55, "evaluate.py\nmetrics + CM", ORANGE, 8.5)
    box(ax, 2.0, 1.3, 6.8, 0.7, "analysis.py: within-vs-cross, KS feature shift, per-attack rates", GREEN)
    box(ax, 2.0, 0.2, 6.8, 0.6, "results/*.csv, results/figures/*.png, notebooks/, report/", GREY)
    arrow(ax, 3.6, 6.5, 3.6, 5.9); arrow(ax, 7.2, 6.5, 7.2, 5.9)
    arrow(ax, 9.2, 5.55, 8.8, 5.55);
    arrow(ax, 3.6, 5.2, 3.6, 4.6); arrow(ax, 7.2, 5.2, 7.2, 4.6)
    arrow(ax, 3.6, 3.9, 3.6, 3.3); arrow(ax, 7.2, 3.9, 7.2, 3.3)
    arrow(ax, 9.2, 3.1, 8.8, 3.0); arrow(ax, 9.2, 2.5, 8.8, 2.8)
    arrow(ax, 5.4, 2.6, 5.4, 2.0); arrow(ax, 5.4, 1.3, 5.4, 0.8)
    fig.savefig(OUT / "architecture.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def protocol():
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.set_xlim(0, 10); ax.set_ylim(0, 3.6); ax.axis("off")
    box(ax, 0.1, 2.4, 2.2, 0.8, "Source dataset A\n(80% train, capped\nat 300k rows)", BLUE, 8.5)
    box(ax, 0.1, 0.5, 2.2, 0.8, "Source dataset A\n(20% held-out test)", BLUE, 8.5)
    box(ax, 3.2, 2.4, 3.0, 0.8, "Pipeline.fit\nlog1p -> StandardScaler -> RF/LR/SVM", GREEN, 8.5)
    box(ax, 3.2, 0.5, 3.0, 0.8, "Fitted model (scaler\nstatistics frozen)", ORANGE, 8.5)
    box(ax, 6.9, 1.9, 3.0, 0.8, "WITHIN: predict A test\n-> metrics + confusion matrix", GREY, 8.5)
    box(ax, 6.9, 0.5, 3.0, 0.8, "CROSS: predict all of B\n-> metrics + confusion matrix", GREY, 8.5)
    arrow(ax, 2.3, 2.8, 3.2, 2.8); arrow(ax, 4.7, 2.4, 4.7, 1.3)
    arrow(ax, 2.3, 0.9, 3.2, 0.9); arrow(ax, 6.2, 1.0, 6.9, 0.9); arrow(ax, 6.2, 1.2, 6.9, 2.3)
    fig.savefig(OUT / "protocol.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    architecture()
    protocol()
    print("wrote", OUT)
