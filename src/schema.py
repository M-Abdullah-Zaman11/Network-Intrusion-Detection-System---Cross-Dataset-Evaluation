"""Common schema shared by both datasets. Keep in sync with COMMON_SCHEMA.md."""

BASE_FEATURES = [
    "duration_s",
    "fwd_pkts",
    "bwd_pkts",
    "fwd_bytes",
    "bwd_bytes",
    "fwd_pkt_mean",
    "bwd_pkt_mean",
]

DERIVED_FEATURES = ["bytes_per_s", "pkts_per_s", "byte_ratio"]

FEATURES = BASE_FEATURES + DERIVED_FEATURES
LABEL = "label"
COLUMNS = FEATURES + [LABEL]

RANDOM_STATE = 42

# DRAFT mappings (verify against the real files during EDA)
UNSW_MAP = {
    "dur": "duration_s",
    "spkts": "fwd_pkts",
    "dpkts": "bwd_pkts",
    "sbytes": "fwd_bytes",
    "dbytes": "bwd_bytes",
    "smean": "fwd_pkt_mean",
    "dmean": "bwd_pkt_mean",
}

CIC_MAP = {
    "Flow Duration": "duration_s",
    "Total Fwd Packets": "fwd_pkts",
    "Total Backward Packets": "bwd_pkts",
    "Total Length of Fwd Packets": "fwd_bytes",
    "Total Length of Bwd Packets": "bwd_bytes",
    "Fwd Packet Length Mean": "fwd_pkt_mean",
    "Bwd Packet Length Mean": "bwd_pkt_mean",
}


def add_derived(df):
    """Add derived features in place-safe way; expects BASE_FEATURES columns."""
    import numpy as np

    df = df.copy()
    total_bytes = df["fwd_bytes"] + df["bwd_bytes"]
    total_pkts = df["fwd_pkts"] + df["bwd_pkts"]
    dur = df["duration_s"]
    df["bytes_per_s"] = np.where(dur > 0, total_bytes / dur.where(dur > 0, 1), 0.0)
    df["pkts_per_s"] = np.where(dur > 0, total_pkts / dur.where(dur > 0, 1), 0.0)
    df["byte_ratio"] = df["fwd_bytes"] / (df["bwd_bytes"] + 1)
    return df


def finalize_common(df):
    """Shared cleaning for a frame that already has BASE_FEATURES + LABEL columns.

    Steps: keep common columns -> inf to NaN -> drop NaN -> drop negative values
    -> drop exact duplicates -> add derived features.
    Returns (clean_df, stats_dict).
    """
    import numpy as np

    df = df[BASE_FEATURES + [LABEL]].copy()
    stats = {"rows_in": int(len(df))}

    df = df.replace([np.inf, -np.inf], np.nan)
    before = len(df)
    df = df.dropna()
    stats["dropped_nan_inf"] = int(before - len(df))

    before = len(df)
    df = df[(df[BASE_FEATURES] >= 0).all(axis=1)]
    stats["dropped_negative"] = int(before - len(df))

    before = len(df)
    df = df.drop_duplicates()
    stats["dropped_duplicates"] = int(before - len(df))

    df[LABEL] = df[LABEL].astype(int)
    df = add_derived(df)[COLUMNS].reset_index(drop=True)

    stats["rows_out"] = int(len(df))
    stats["benign"] = int((df[LABEL] == 0).sum())
    stats["attack"] = int((df[LABEL] == 1).sum())
    # Rows whose base features also appear with the other label (ambiguous, kept but reported)
    stats["ambiguous_rows"] = int(df.duplicated(subset=BASE_FEATURES, keep=False).sum())
    return df, stats
