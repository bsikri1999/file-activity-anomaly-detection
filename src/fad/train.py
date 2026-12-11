"""Train the anomaly detector and behavior clusters, track the run in MLflow."""

from __future__ import annotations

import argparse
import json
import os

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("DO_NOT_TRACK", "true")
from datetime import UTC, datetime
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from fad.data import generate
from fad.features import FEATURES, build_windows
from fad.monitor import reference_bins

ARTIFACT_DIR = Path("artifacts")


def split_by_time(windows: pd.DataFrame, test_share: float = 0.3):
    """Hold out the latest days, the way the model would meet new data in production."""
    days = np.sort(windows["window"].dt.normalize().unique())
    cutoff = days[int(len(days) * (1 - test_share))]
    return windows[windows["window"] < cutoff], windows[windows["window"] >= cutoff]


def precision_at_k(y_true, scores, k):
    top = np.argsort(scores)[::-1][:k]
    return float(np.asarray(y_true)[top].mean())


def fit_clusters(train: pd.DataFrame, seed: int):
    """Group users into behavior profiles; pick k by silhouette score."""
    profiles = train.groupby("user")[FEATURES].mean()
    scaler = StandardScaler().fit(profiles)
    x = scaler.transform(profiles)
    best = None
    for k in range(2, 7):
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(x)
        sil = silhouette_score(x, km.labels_)
        if best is None or sil > best[1]:
            best = (km, sil)
    return scaler, best[0], best[1]


def train(events: pd.DataFrame, n_estimators: int = 300, seed: int = 617, out_dir: Path = ARTIFACT_DIR):
    windows = build_windows(events)
    train_w, test_w = split_by_time(windows)

    # Fit only on the training period; labels are never used for fitting (unsupervised).
    scaler = StandardScaler().fit(train_w[FEATURES])
    model = IsolationForest(n_estimators=n_estimators, contamination="auto", random_state=seed)
    model.fit(scaler.transform(train_w[FEATURES]))

    train_scores = -model.score_samples(scaler.transform(train_w[FEATURES]))
    test_scores = -model.score_samples(scaler.transform(test_w[FEATURES]))
    threshold = float(np.quantile(train_scores, 0.99))
    y = test_w["is_anomaly"].to_numpy()
    flagged = test_scores >= threshold

    cl_scaler, kmeans, silhouette = fit_clusters(train_w, seed)
    metrics = {
        "roc_auc": float(roc_auc_score(y, test_scores)),
        "average_precision": float(average_precision_score(y, test_scores)),
        "precision_at_k": precision_at_k(y, test_scores, int(y.sum())),
        "recall_at_threshold": float(flagged[y == 1].mean()),
        "precision_at_threshold": float(y[flagged].mean()) if flagged.any() else 0.0,
        "alert_rate": float(flagged.mean()),
        "cluster_silhouette": float(silhouette),
        "n_clusters": int(kmeans.n_clusters),
        "test_windows": int(len(test_w)),
        "test_anomalies": int(y.sum()),
    }
    recall_by_scenario = (
        test_w.assign(flagged=flagged)[test_w["is_anomaly"] == 1].groupby("scenario")["flagged"].mean().round(3).to_dict()
    )

    version = datetime.now(UTC).strftime("%Y%m%d%H%M%S")
    bundle = {
        "version": version,
        "features": FEATURES,
        "scaler": scaler,
        "model": model,
        "threshold": threshold,
        "feature_means": train_w[FEATURES].mean().to_dict(),
        "feature_stds": train_w[FEATURES].std().replace(0, 1).to_dict(),
        "reference_bins": reference_bins(train_w[FEATURES]),
        "cluster_scaler": cl_scaler,
        "kmeans": kmeans,
        "metrics": metrics,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out_dir / "model.joblib")
    (out_dir / "metrics.json").write_text(json.dumps({**metrics, "recall_by_scenario": recall_by_scenario}, indent=2))

    if not os.environ.get("MLFLOW_TRACKING_URI"):
        mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("file-activity-anomaly-detection")
    with mlflow.start_run(run_name=f"iforest-{version}"):
        mlflow.log_params({"n_estimators": n_estimators, "seed": seed, "n_features": len(FEATURES), "threshold_quantile": 0.99})
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(out_dir / "metrics.json"))
        mlflow.log_artifact(str(out_dir / "model.joblib"))
    return metrics, recall_by_scenario


def main():
    parser = argparse.ArgumentParser(description="Train the file-activity anomaly detector")
    parser.add_argument("--data", help="parquet of events; generated if omitted")
    parser.add_argument("--quick", action="store_true", help="small run for CI and Docker builds")
    args = parser.parse_args()
    if args.data:
        events = pd.read_parquet(args.data)
    else:
        events = generate(n_users=60, n_days=10) if args.quick else generate(n_users=300, n_days=21)
    metrics, by_scenario = train(events, n_estimators=100 if args.quick else 300)
    print(json.dumps({**metrics, "recall_by_scenario": by_scenario}, indent=2))


if __name__ == "__main__":
    main()
