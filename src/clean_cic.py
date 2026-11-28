"""Clean CIC-IDS2017 (MachineLearningCSV) into the common schema.

Usage (from the repo root):  python src/clean_cic.py
Output: data/processed/cic_common.csv
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from schema import CIC_MAP, LABEL, finalize_common  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "cic"
OUT_FILE = ROOT / "data" / "processed" / "cic_common.csv"


RAW_CACHE = ROOT / "data" / "processed" / "cic_raw_common.pkl"


def load_raw_common(raw_dir=RAW_DIR, use_cache=False):
    """Read only the needed columns from every daily CSV and map them to common names.

    No cleaning happens here (inf/NaN/negatives/duplicates are still present).
    use_cache=True keeps a pickle so notebooks re-run quickly (delete it to refresh).
    """
    if use_cache and RAW_CACHE.exists():
        return pd.read_pickle(RAW_CACHE)
    files = sorted(Path(raw_dir).rglob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files found under {raw_dir}. See data/README.md.")
    wanted = set(CIC_MAP) | {"Label"}
    parts = []
    for f in files:
        # latin-1: the web-attack labels contain a non-UTF-8 dash character
        part = pd.read_csv(
            f,
            usecols=lambda c: c.strip() in wanted,
            encoding="latin-1",
            low_memory=False,
        )
        part.columns = [c.strip() for c in part.columns]  # CIC headers have leading spaces
        parts.append(part)
    df = pd.concat(parts, ignore_index=True).rename(columns=CIC_MAP)
    df["duration_s"] = df["duration_s"] / 1e6  # microseconds -> seconds
    df[LABEL] = (df["Label"].astype(str).str.strip().str.upper() != "BENIGN").astype(int)
    df = df.drop(columns=["Label"])
    if use_cache:
        RAW_CACHE.parent.mkdir(parents=True, exist_ok=True)
        df.to_pickle(RAW_CACHE)
    return df


def main():
    df = load_raw_common()
    clean, stats = finalize_common(df)
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(OUT_FILE, index=False)
    print("CIC-IDS2017 cleaning summary")
    for k, v in stats.items():
        print(f"  {k:>20}: {v:,}")
    print(f"Saved -> {OUT_FILE}")


if __name__ == "__main__":
    main()
