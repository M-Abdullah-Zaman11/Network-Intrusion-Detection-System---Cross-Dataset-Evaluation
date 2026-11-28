"""Helpers for the EDA notebooks, with small on-disk caches (data/cache/) so re-runs are fast.

Delete data/cache/ (and data/processed/cic_raw_common.pkl) to force a fresh read.
"""
from functools import reduce
from pathlib import Path

import numpy as np
import pandas as pd


def _cached(cache_dir, name, fn):
    if cache_dir is None:
        return fn()
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / name
    if path.exists():
        return pd.read_pickle(path)
    out = fn()
    pd.to_pickle(out, path)
    return out


def label_counts(path, cache_dir=None):
    """Counts of each value in the Label column of one CIC-IDS2017 CSV."""

    def run():
        lab = pd.read_csv(path, usecols=lambda c: c.strip() == "Label", encoding="latin-1")
        # some labels contain a mangled dash (bytes EF BF BD read as latin-1): normalise to "-"
        names = lab.iloc[:, 0].astype(str).str.strip().str.replace("\xef\xbf\xbd", "-", regex=False)
        return names.value_counts()

    return _cached(cache_dir, f"{Path(path).name}.labels.v2.pkl", run)


def quality_counts(path, cache_dir=None, chunksize=200_000):
    """(n_rows, DataFrame[nan, inf, negative] per numeric column) for one CSV, read in chunks."""

    def run():
        n, acc = 0, None
        for chunk in pd.read_csv(path, encoding="latin-1", chunksize=chunksize, low_memory=False):
            chunk.columns = [c.strip() for c in chunk.columns]
            num = chunk.select_dtypes("number")
            n += len(num)
            cur = pd.DataFrame({"nan": num.isna().sum(), "inf": np.isinf(num).sum(), "negative": (num < 0).sum()})
            acc = cur if acc is None else acc.add(cur, fill_value=0)
        return n, acc.astype(int)

    return _cached(cache_dir, f"{Path(path).name}.quality.pkl", run)


def sum_quality(results):
    """Combine several quality_counts() results into one (n_rows, DataFrame)."""
    n = sum(r[0] for r in results)
    q = reduce(lambda a, b: a.add(b, fill_value=0), [r[1] for r in results]).astype(int)
    return n, q
