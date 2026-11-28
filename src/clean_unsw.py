"""Clean UNSW-NB15 into the common schema.

The official training-set and testing-set CSVs are merged into one pool; each
experiment then makes its own stratified split (see COMMON_SCHEMA.md).

Usage (from the repo root):  python src/clean_unsw.py
Output: data/processed/unsw_common.csv
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from schema import BASE_FEATURES, LABEL, UNSW_MAP, finalize_common  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "unsw"
OUT_FILE = ROOT / "data" / "processed" / "unsw_common.csv"
FILES = ["UNSW_NB15_training-set.csv", "UNSW_NB15_testing-set.csv"]


def read_raw(raw_dir=RAW_DIR):
    """All columns of the training + testing sets, concatenated (no cleaning)."""
    parts = []
    for name in FILES:
        path = Path(raw_dir) / name
        if not path.exists():
            raise FileNotFoundError(f"Missing {path}. See data/README.md.")
        # utf-8-sig: the file starts with a hidden BOM character
        parts.append(pd.read_csv(path, encoding="utf-8-sig"))
    return pd.concat(parts, ignore_index=True)


def load_raw_common(raw_dir=RAW_DIR):
    """Map to common names and keep only the common columns (no cleaning yet)."""
    df = read_raw(raw_dir).rename(columns=UNSW_MAP)
    missing = [c for c in BASE_FEATURES + [LABEL] if c not in df.columns]
    if missing:
        raise KeyError(f"Columns missing after mapping: {missing}")
    return df[BASE_FEATURES + [LABEL]]


def main():
    df = load_raw_common()
    clean, stats = finalize_common(df)
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(OUT_FILE, index=False)
    print("UNSW-NB15 cleaning summary")
    for k, v in stats.items():
        print(f"  {k:>20}: {v:,}")
    print(f"Saved -> {OUT_FILE}")


if __name__ == "__main__":
    main()
