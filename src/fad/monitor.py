"""Data drift monitoring with the Population Stability Index (PSI).

PSI under 0.1 means the feature looks like training data; 0.1 to 0.25 is a
moderate shift worth watching; above 0.25 usually means retrain.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def reference_bins(train: pd.DataFrame, n_bins: int = 10) -> dict:
    """Store decile edges and training shares per feature for later comparison."""
    ref = {}
    for col in train.columns:
        edges = np.unique(np.quantile(train[col], np.linspace(0, 1, n_bins + 1)))
        if len(edges) < 3:
            edges = np.array([train[col].min() - 1e-9, train[col].max() + 1e-9])
        counts, _ = np.histogram(np.clip(train[col], edges[0], edges[-1]), bins=edges)
        ref[col] = {"edges": edges.tolist(), "shares": (counts / counts.sum()).tolist()}
    return ref


def psi(reference: dict, current: pd.Series) -> float:
    edges = np.array(reference["edges"])
    expected = np.array(reference["shares"])
    counts, _ = np.histogram(np.clip(current, edges[0], edges[-1]), bins=edges)
    actual = counts / max(counts.sum(), 1)
    expected, actual = np.clip(expected, 1e-4, None), np.clip(actual, 1e-4, None)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def drift_report(bundle: dict, windows: pd.DataFrame) -> dict:
    scores = {f: round(psi(bundle["reference_bins"][f], windows[f]), 4) for f in bundle["features"]}
    worst = max(scores, key=scores.get)
    status = "retrain" if scores[worst] > 0.25 else "watch" if scores[worst] > 0.1 else "stable"
    return {"status": status, "worst_feature": worst, "psi": scores}
