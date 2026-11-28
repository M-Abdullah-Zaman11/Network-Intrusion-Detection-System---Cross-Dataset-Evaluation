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
