"""Unit tests for the core modules (schema, evaluate, models, experiments helpers).

Run from the repo root:   python tests/test_core.py        (or: python -m pytest tests)
"""
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from evaluate import compute_metrics, save_results  # noqa: E402
from experiments import stratified_cap  # noqa: E402
from models import MODEL_NAMES, build_pipeline  # noqa: E402
from schema import BASE_FEATURES, COLUMNS, FEATURES, LABEL, add_derived, finalize_common  # noqa: E402


def _frame(rows):
    return pd.DataFrame(rows, columns=BASE_FEATURES + [LABEL])


def test_metrics_perfect_and_inverted():
    m = compute_metrics([0, 0, 1, 1], [0, 0, 1, 1])
    assert m["accuracy"] == 1 and m["f1"] == 1 and m["fpr"] == 0
    m = compute_metrics([1, 1, 0, 0], [0, 0, 1, 1])
    assert m["accuracy"] == 0 and m["recall"] == 0 and m["fpr"] == 1


def test_metrics_degenerate_cases_do_not_crash():
    m = compute_metrics([0, 0, 0], [0, 0, 0])  # no attacks at all
    assert m["precision"] == 0 and m["recall"] == 0 and m["f1"] == 0 and m["fpr"] == 0
    m = compute_metrics([1, 1, 1], [0, 0, 0])  # no benign records, nothing flagged
    assert m["recall"] == 0 and m["fpr"] == 0


def test_metrics_known_confusion_matrix():
    y = [1, 1, 1, 0, 0, 0, 0, 1]
    p = [1, 0, 1, 0, 1, 0, 0, 1]
    m = compute_metrics(y, p)
    assert (m["tp"], m["fn"], m["fp"], m["tn"]) == (3, 1, 1, 3)
    for key in ("precision", "recall", "f1"):
        assert abs(m[key] - 0.75) < 1e-12
    assert abs(m["fpr"] - 0.25) < 1e-12


def test_finalize_common_cleaning_rules():
    rows = [
        [1.0, 2, 3, 100, 200, 50, 60, 0],     # good
        [1.0, 2, 3, 100, 200, 50, 60, 0],     # exact duplicate
        [np.inf, 2, 3, 100, 200, 50, 60, 1],  # infinite value
        [np.nan, 2, 3, 100, 200, 50, 60, 1],  # missing value
        [-1.0, 2, 3, 100, 200, 50, 60, 1],    # negative value
        [2.0, 5, 0, 10, 0, 2, 0, 1],          # good (no reply traffic)
    ]
    clean, stats = finalize_common(_frame(rows))
    assert list(clean.columns) == COLUMNS and len(clean) == 2
    assert (stats["rows_in"], stats["dropped_nan_inf"], stats["dropped_negative"], stats["dropped_duplicates"], stats["rows_out"]) == (6, 2, 1, 1, 2)
    assert np.isfinite(clean[FEATURES].to_numpy()).all()


def test_derived_features_handle_zero_duration():
    out = add_derived(_frame([[0.0, 2, 2, 100, 100, 50, 50, 0], [2.0, 2, 2, 100, 100, 50, 50, 0]]))
    assert out.loc[0, "bytes_per_s"] == 0 and out.loc[0, "pkts_per_s"] == 0
    assert abs(out.loc[1, "bytes_per_s"] - 100) < 1e-9 and abs(out.loc[1, "pkts_per_s"] - 2) < 1e-9
    assert abs(out.loc[1, "byte_ratio"] - 100 / 101) < 1e-12


def test_scaler_uses_training_data_only():
    rng = np.random.default_rng(0)
    X_train = rng.uniform(0, 100, size=(200, len(FEATURES)))
    y_train = rng.integers(0, 2, 200)
    X_other = rng.uniform(1000, 5000, size=(50, len(FEATURES)))
    pipe = build_pipeline("LogisticRegression").fit(X_train, y_train)
    scaler = pipe.named_steps["scale"]
    assert np.allclose(scaler.mean_, np.log1p(X_train).mean(axis=0))
    before = scaler.mean_.copy()
    pipe.predict(X_other)  # predicting on other data must not change the fitted scaler
    assert np.allclose(scaler.mean_, before)


def test_all_models_learn_a_simple_rule():
    rng = np.random.default_rng(1)
    X = rng.uniform(0, 100, size=(400, len(FEATURES)))
    y = (X[:, 0] > 50).astype(int)
    for name in MODEL_NAMES:
        pred = build_pipeline(name, n_jobs=1).fit(X, y).predict(X)
        assert set(np.unique(pred)) <= {0, 1} and len(pred) == len(y)
        assert (pred == y).mean() > 0.9, name


def test_stratified_cap_keeps_class_ratio():
    y = np.r_[np.zeros(9000), np.ones(1000)].astype(int)
    X = np.arange(len(y) * 2, dtype=float).reshape(-1, 2)
    Xc, yc = stratified_cap(X, y, 1000)
    assert len(yc) == 1000 and abs(yc.mean() - 0.1) < 0.01
    Xc, yc = stratified_cap(X, y, 20000)  # cap larger than the data: unchanged
    assert len(yc) == len(y)


def test_save_results_merges_and_replaces_rows():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "r.csv"
        save_results([{"source": "cic", "experiment": "within", "model": "A", "f1": 0.5}], path)
        save_results([{"source": "cic", "experiment": "within", "model": "B", "f1": 0.6}], path)
        out = save_results([{"source": "cic", "experiment": "within", "model": "A", "f1": 0.9}], path)
        assert len(out) == 2 and out.loc[out.model == "A", "f1"].iloc[0] == 0.9


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, func in tests:
        try:
            func()
            print(f"PASS  {name}")
        except Exception:
            failed += 1
            print(f"FAIL  {name}")
            traceback.print_exc()
    print(f"\n{len(tests) - failed}/{len(tests)} tests passed")
    sys.exit(1 if failed else 0)
