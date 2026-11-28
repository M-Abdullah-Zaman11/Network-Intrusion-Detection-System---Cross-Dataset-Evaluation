"""Experiment 1 (within-dataset) and Experiment 2 (cross-dataset).

For one SOURCE dataset the script:
  1. makes a stratified 80/20 split (random_state=42),
  2. fits each model on (a capped, stratified subsample of) the 80% training part,
  3. Experiment 1: tests it on the held-out 20% of the same dataset,
  4. Experiment 2: tests the SAME fitted model on the ENTIRE other dataset,
     with no refitting, no tuning and no statistics taken from the target data.

Usage (from the repo root):
  python src/experiments.py --source cic
  python src/experiments.py --source unsw
Options:
  --models rf,lr,svm     run only some models (results are merged into the CSV)
  --quick                tiny smoke test; writes to results/quick/ instead
"""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import compute_metrics, plot_confusion_matrix, save_results  # noqa: E402
from models import ALIASES, MODEL_NAMES, build_pipeline, max_train_rows  # noqa: E402
from schema import FEATURES, LABEL, RANDOM_STATE  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = {
    "cic": ROOT / "data" / "processed" / "cic_common.csv",
    "unsw": ROOT / "data" / "processed" / "unsw_common.csv",
}
TARGET = {"cic": "unsw", "unsw": "cic"}
NAMES = {"cic": "CIC-IDS2017", "unsw": "UNSW-NB15"}


def load(key):
    path = DATA[key]
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run src/clean_{key}.py first.")
    df = pd.read_csv(path)
    return df[FEATURES].to_numpy(dtype="float64"), df[LABEL].to_numpy()


def stratified_cap(X, y, n, seed=RANDOM_STATE):
    if n is None or len(y) <= n:
        return X, y
    X_keep, _, y_keep, _ = train_test_split(X, y, train_size=n, stratify=y, random_state=seed)
    return X_keep, y_keep


def run(source, model_names, quick=False):
    target = TARGET[source]
    out_dir = ROOT / "results" / ("quick" if quick else "")
    fig_dir = ROOT / "results" / "figures" / ("quick" if quick else "")
    X, y = load(source)
    X_tgt, y_tgt = load(target)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    if quick:
        X_te, y_te = stratified_cap(X_te, y_te, 20_000)
        X_tgt, y_tgt = stratified_cap(X_tgt, y_tgt, 20_000)
    print(f"source={NAMES[source]}  train={len(y_tr):,}  within-test={len(y_te):,}  cross-test ({NAMES[target]})={len(y_tgt):,}")

    rows = []
    for name in model_names:
        cap = 5_000 if quick else max_train_rows(name)
        Xf, yf = stratified_cap(X_tr, y_tr, cap)
        pipe = build_pipeline(name)
        t0 = time.time()
        pipe.fit(Xf, yf)
        fit_s = time.time() - t0
        for experiment, Xt, yt, tgt in [("within", X_te, y_te, source), ("cross", X_tgt, y_tgt, target)]:
            t1 = time.time()
            m = compute_metrics(yt, pipe.predict(Xt))
            row = {
                "source": source, "target": tgt, "experiment": experiment, "model": name,
                "n_train": len(yf), **m, "fit_seconds": round(fit_s, 1), "predict_seconds": round(time.time() - t1, 1),
            }
            rows.append(row)
            title = f"{name}: train {NAMES[source]} -> test {NAMES[tgt]}"
            plot_confusion_matrix(m, title, fig_dir / f"cm_{source}_to_{tgt}_{name}.png")
            print(f"  {name:<18} {experiment:<6} acc={m['accuracy']:.3f} prec={m['precision']:.3f} "
                  f"rec={m['recall']:.3f} f1={m['f1']:.3f} fpr={m['fpr']:.3f}  (fit {fit_s:.0f}s)")
    save_results(rows, out_dir / f"metrics_{source}_source.csv")
    print(f"Saved -> {out_dir / f'metrics_{source}_source.csv'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, choices=["cic", "unsw"])
    ap.add_argument("--models", default="rf,lr,svm", help="comma list from: rf, lr, svm")
    ap.add_argument("--quick", action="store_true", help="tiny smoke test, writes to results/quick/")
    args = ap.parse_args()
    names = [ALIASES[m.strip().lower()] for m in args.models.split(",")]
    run(args.source, names, quick=args.quick)


if __name__ == "__main__":
    main()
