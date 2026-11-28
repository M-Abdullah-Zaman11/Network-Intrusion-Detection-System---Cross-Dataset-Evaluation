"""Step 8 analysis: within-vs-cross comparison, feature shift, per-attack-type detection.

Usage (from the repo root, after the experiments have produced results/metrics_*_source.csv):
  python src/analysis.py compare                          # comparison table + chart
  python src/analysis.py shift                            # how the two datasets' features differ
  python src/analysis.py per-attack --source cic          # which attack types the model flags in the other dataset
  python src/analysis.py per-attack --source unsw
  python src/analysis.py per-attack --source cic --models rf   # only some models (merged into the CSV)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import save_results  # noqa: E402
from experiments import DATA, NAMES, TARGET, load, stratified_cap  # noqa: E402
from models import ALIASES, MODEL_NAMES, build_pipeline, max_train_rows  # noqa: E402
from schema import BASE_FEATURES, CIC_MAP, FEATURES, LABEL, RANDOM_STATE, UNSW_MAP, add_derived  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = RES / "figures"
SETTINGS = ["cic->cic", "cic->unsw", "unsw->unsw", "unsw->cic"]


# ------------------------------------------------------------------ 1. comparison
def compare():
    import matplotlib.pyplot as plt

    m = pd.concat([pd.read_csv(RES / f"metrics_{s}_source.csv") for s in ("cic", "unsw")], ignore_index=True)
    m["setting"] = m["source"] + "->" + m["target"]
    order = [s for s in SETTINGS if s in set(m["setting"])]
    label = {s: f"{s.split('->')[0].upper()} -> {s.split('->')[1].upper()}\n({'within' if s.split('->')[0] == s.split('->')[1] else 'cross'})" for s in order}
    m["setting"] = pd.Categorical(m["setting"], categories=order, ordered=True)
    cols = ["setting", "experiment", "model", "n", "attack_rate", "accuracy", "precision", "recall", "f1", "fpr", "tn", "fp", "fn", "tp"]
    summary = m[cols].sort_values(["setting", "model"]).reset_index(drop=True)
    summary.to_csv(RES / "summary_within_vs_cross.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    for ax, (metric, title) in zip(axes, [("f1", "F1-score (higher is better)"), ("recall", "Recall (higher is better)"), ("fpr", "False positive rate (lower is better)")]):
        piv = summary.pivot(index="setting", columns="model", values=metric).reindex(order)[MODEL_NAMES]
        piv.index = [label[s] for s in piv.index]
        piv.plot.bar(ax=ax, width=0.8, rot=0, legend=(metric == "f1"))
        for cont in ax.containers:
            ax.bar_label(cont, fmt="%.2f", fontsize=7, padding=1)
        ax.set_title(title, fontsize=11)
        ax.set_ylim(0, 1.1)
        ax.tick_params(axis="x", labelsize=8)
    fig.suptitle("Within-dataset vs cross-dataset performance (same fitted models)", fontsize=12)
    fig.tight_layout()
    fig.savefig(FIG / "comparison_within_vs_cross.png", dpi=150)
    plt.close(fig)
    print(summary.round(3).to_string(index=False))
    print("Saved results/summary_within_vs_cross.csv and results/figures/comparison_within_vs_cross.png")


# ------------------------------------------------------------------ 2. feature shift
def shift(sample=100_000):
    import matplotlib.pyplot as plt
    from scipy.stats import ks_2samp

    cic, unsw = pd.read_csv(DATA["cic"]), pd.read_csv(DATA["unsw"])
    groups = [("benign", 0), ("attack", 1), ("all", None)]
    rows = []
    for f in FEATURES:
        row = {"feature": f}
        for name, lab in groups:
            a = cic if lab is None else cic[cic[LABEL] == lab]
            b = unsw if lab is None else unsw[unsw[LABEL] == lab]
            sa = np.log1p(a[f].sample(min(len(a), sample), random_state=RANDOM_STATE))
            sb = np.log1p(b[f].sample(min(len(b), sample), random_state=RANDOM_STATE))
            row[f"ks_{name}"] = ks_2samp(sa, sb).statistic
            row[f"median_cic_{name}"] = float(a[f].median())
            row[f"median_unsw_{name}"] = float(b[f].median())
        rows.append(row)
    ks = pd.DataFrame(rows)
    ks.to_csv(RES / "feature_shift_ks.csv", index=False)

    # KS bar chart
    fig, ax = plt.subplots(figsize=(10, 4.2))
    x = np.arange(len(FEATURES))
    ax.bar(x - 0.2, ks["ks_benign"], 0.4, label="benign traffic", color="#4c72b0")
    ax.bar(x + 0.2, ks["ks_attack"], 0.4, label="attack traffic", color="#c44e52")
    ax.set_xticks(x, FEATURES, rotation=30, ha="right")
    ax.set_ylabel("KS statistic (CIC vs UNSW)")
    ax.set_title("How different is each feature between the two datasets? (0 = identical, 1 = disjoint)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "shift_ks_by_feature.png", dpi=150)
    plt.close(fig)

    # Overlaid histograms
    show = ["duration_s", "fwd_bytes", "bwd_bytes", "fwd_pkt_mean", "bytes_per_s"]
    fig, axes = plt.subplots(2, len(show), figsize=(20, 7))
    for r, (name, lab) in enumerate(groups[:2]):
        for c, f in enumerate(show):
            ax = axes[r, c]
            for ds, df, color in [("CIC-IDS2017", cic, "#4c72b0"), ("UNSW-NB15", unsw, "#dd8452")]:
                vals = np.log1p(df.loc[df[LABEL] == lab, f].sample(min((df[LABEL] == lab).sum(), sample), random_state=RANDOM_STATE))
                ax.hist(vals, bins=50, alpha=0.55, density=True, label=ds, color=color)
            ax.set_title(f"{name}: log1p({f})", fontsize=10)
    axes[0, 0].legend()
    fig.tight_layout()
    fig.savefig(FIG / "shift_feature_distributions.png", dpi=130)
    plt.close(fig)
    print(ks.round(3).to_string(index=False))
    print("Saved results/feature_shift_ks.csv and results/figures/shift_*.png")


# ------------------------------------------------------------------ 3. per-attack detection
def _clean_with_category(df):
    """Same cleaning as schema.finalize_common, but keeps the attack-type column."""
    df = df[BASE_FEATURES + [LABEL, "category"]].replace([np.inf, -np.inf], np.nan).dropna()
    df = df[(df[BASE_FEATURES] >= 0).all(axis=1)]
    df = df.drop_duplicates(subset=BASE_FEATURES + [LABEL])
    return add_derived(df).reset_index(drop=True)


def _load_cic_with_category():
    from clean_cic import RAW_DIR

    files = sorted(Path(RAW_DIR).rglob("*.csv"))
    wanted = set(CIC_MAP) | {"Label"}
    parts = []
    for f in files:
        p = pd.read_csv(f, usecols=lambda c: c.strip() in wanted, encoding="latin-1", low_memory=False)
        p.columns = [c.strip() for c in p.columns]
        parts.append(p)
    df = pd.concat(parts, ignore_index=True).rename(columns=CIC_MAP)
    df["duration_s"] = df["duration_s"] / 1e6
    cat = df["Label"].astype(str).str.strip().str.replace("\xef\xbf\xbd", "-", regex=False)
    df["category"] = cat.where(cat.str.upper() != "BENIGN", "BENIGN")
    df[LABEL] = (df["category"] != "BENIGN").astype(int)
    return _clean_with_category(df)


def _load_unsw_with_category():
    from clean_unsw import read_raw

    df = read_raw().rename(columns=UNSW_MAP)
    cat = df["attack_cat"].astype(str).str.strip()
    df["category"] = cat.where(cat.str.upper() != "NORMAL", "BENIGN")
    return _clean_with_category(df)


def load_with_category(key):
    df = _load_cic_with_category() if key == "cic" else _load_unsw_with_category()
    X_ref, y_ref = load(key)  # the cleaned CSV used by the experiments
    assert len(df) == len(y_ref) and np.allclose(df[FEATURES].to_numpy(), X_ref) and (df[LABEL].to_numpy() == y_ref).all(), \
        f"{key}: rows with attack types do not match the cleaned CSV"
    return df


def per_attack(source, model_names):
    target = TARGET[source]
    X, y = load(source)
    X_tr, _, y_tr, _ = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    tgt = load_with_category(target)
    Xt = tgt[FEATURES].to_numpy()
    ref = pd.read_csv(RES / f"metrics_{source}_source.csv")
    rows = []
    for name in model_names:
        Xf, yf = stratified_cap(X_tr, y_tr, max_train_rows(name))
        pred = build_pipeline(name).fit(Xf, yf).predict(Xt)
        # consistency check against the numbers already reported by experiments.py
        r = ref[(ref.model == name) & (ref.experiment == "cross")].iloc[0]
        tp, fp = int(((pred == 1) & (tgt[LABEL] == 1)).sum()), int(((pred == 1) & (tgt[LABEL] == 0)).sum())
        assert (tp, fp) == (int(r.tp), int(r.fp)), f"{name}: {(tp, fp)} != {(int(r.tp), int(r.fp))}"
        g = pd.DataFrame({"category": tgt["category"], "flagged": pred}).groupby("category")["flagged"].agg(["size", "sum"])
        for cat, rec in g.iterrows():
            rows.append({"source": source, "target": target, "model": name, "category": cat,
                         "kind": "benign (false alarm rate)" if cat == "BENIGN" else "attack (detection rate)",
                         "n": int(rec["size"]), "flagged": int(rec["sum"]), "rate": rec["sum"] / rec["size"]})
        print(f"{name}: per-attack rates computed (matches experiments.py)")
    out = RES / f"per_attack_{source}_to_{target}.csv"
    df = save_results(rows, out, keys=("source", "model", "category"))
    plot_per_attack(source)
    return df


def plot_per_attack(source):
    import matplotlib.pyplot as plt

    target = TARGET[source]
    df = pd.read_csv(RES / f"per_attack_{source}_to_{target}.csv")
    piv = df.pivot(index="category", columns="model", values="rate")
    counts = df.groupby("category")["n"].first()
    piv = piv.loc[counts.sort_values(ascending=True).index]
    piv = piv[[m for m in MODEL_NAMES if m in piv.columns]]
    piv.index = [f"{c} (n={counts[c]:,})" for c in piv.index]
    fig, ax = plt.subplots(figsize=(9, 0.55 * len(piv) + 2))
    piv.plot.barh(ax=ax, width=0.8)
    ax.legend(title="model", loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("fraction flagged as attack  (attack rows: detection rate; BENIGN row: false alarm rate)")
    ax.set_title(f"Trained on {NAMES[source]}, tested on {NAMES[target]}: flagged fraction by traffic type", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / f"per_attack_{source}_to_{target}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved results/per_attack_{source}_to_{target}.csv and the matching figure")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task", choices=["compare", "shift", "per-attack"])
    ap.add_argument("--source", choices=["cic", "unsw"])
    ap.add_argument("--models", default="rf,lr,svm")
    args = ap.parse_args()
    if args.task == "compare":
        compare()
    elif args.task == "shift":
        shift()
    else:
        if not args.source:
            ap.error("per-attack needs --source cic|unsw")
        per_attack(args.source, [ALIASES[m.strip().lower()] for m in args.models.split(",")])


if __name__ == "__main__":
    main()
