"""Turn raw file events into one feature row per user per hour."""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = [
    "n_events",
    "share_read",
    "share_write",
    "share_delete",
    "share_rename",
    "share_copy_external",
    "log_total_bytes",
    "log_max_bytes",
    "sensitive_ratio",
    "distinct_ext",
    "unusual_ext_ratio",
    "after_hours",
    "events_vs_user_median",
]
KNOWN_EXTENSIONS = {"docx", "xlsx", "pdf", "csv", "pptx", "py", "sql", "txt"}


def build_windows(events: pd.DataFrame) -> pd.DataFrame:
    """Aggregate events into user-hour windows with behavioral features.

    `events_vs_user_median` compares each window with that user's own typical
    activity, so a quiet user doing 100 actions stands out even if a busy user
    does that every hour.
    """
    df = events.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["window"] = df["timestamp"].dt.floor("h")
    df["unusual_ext"] = ~df["file_ext"].isin(KNOWN_EXTENSIONS)
    keys = ["user", "window"]

    grouped = df.groupby(keys)
    out = grouped.agg(
        n_events=("action", "size"),
        log_total_bytes=("bytes", lambda b: np.log1p(b.sum())),
        log_max_bytes=("bytes", lambda b: np.log1p(b.max())),
        sensitive_ratio=("sensitive_path", "mean"),
        distinct_ext=("file_ext", "nunique"),
        unusual_ext_ratio=("unusual_ext", "mean"),
    )
    shares = pd.crosstab([df["user"], df["window"]], df["action"], normalize="index")
    for action in ["read", "write", "delete", "rename", "copy_external"]:
        out[f"share_{action}"] = shares[action] if action in shares else 0.0
    out = out.reset_index()
    hour = out["window"].dt.hour
    out["after_hours"] = ((hour < 7) | (hour >= 20)).astype(int)
    user_median = out.groupby("user")["n_events"].transform("median")
    out["events_vs_user_median"] = out["n_events"] / user_median.clip(lower=1)

    if "scenario" in df:
        label = grouped["scenario"].agg(lambda s: next((x for x in s if x != "normal"), "normal"))
        out = out.merge(label.rename("scenario").reset_index(), on=keys)
        out["is_anomaly"] = (out["scenario"] != "normal").astype(int)
    return out
