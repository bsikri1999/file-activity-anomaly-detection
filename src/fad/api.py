"""FastAPI service that scores file activity and reports data drift."""

from __future__ import annotations

import os
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from fad.features import build_windows
from fad.monitor import drift_report

MODEL_PATH = Path(os.environ.get("MODEL_PATH", "artifacts/model.joblib"))

app = FastAPI(title="File Activity Anomaly Detection", version="1.0.0")


class FileEvent(BaseModel):
    timestamp: datetime
    user: str
    department: str = "unknown"
    action: Literal["read", "write", "delete", "rename", "copy_external"]
    file_ext: str
    bytes: int = Field(ge=0)
    sensitive_path: bool = False


class EventBatch(BaseModel):
    events: list[FileEvent] = Field(min_length=1)


@lru_cache(maxsize=1)
def load_bundle() -> dict:
    if not MODEL_PATH.exists():
        raise HTTPException(status_code=503, detail="Model not trained yet. Run `python -m fad.train`.")
    return joblib.load(MODEL_PATH)


def _windows(batch: EventBatch) -> pd.DataFrame:
    return build_windows(pd.DataFrame([e.model_dump() for e in batch.events]))


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": MODEL_PATH.exists()}


@app.get("/model-info")
def model_info():
    b = load_bundle()
    return {"version": b["version"], "features": b["features"], "threshold": b["threshold"], "metrics": b["metrics"]}


@app.post("/score")
def score(batch: EventBatch):
    """Score each user-hour window and explain the features that drove each alert."""
    b = load_bundle()
    w = _windows(batch)
    x = w[b["features"]]
    scores = -b["model"].score_samples(b["scaler"].transform(x))
    means, stds = pd.Series(b["feature_means"]), pd.Series(b["feature_stds"])
    z = (x - means) / stds

    profiles = w.groupby("user")[b["features"]].mean()
    clusters = dict(zip(profiles.index, b["kmeans"].predict(b["cluster_scaler"].transform(profiles)), strict=True))

    results = []
    for i, row in w.iterrows():
        top = z.loc[i].abs().sort_values(ascending=False).head(3).index
        results.append(
            {
                "user": row["user"],
                "window": row["window"].isoformat(),
                "anomaly_score": round(float(scores[i]), 4),
                "is_anomaly": bool(scores[i] >= b["threshold"]),
                "behavior_cluster": int(clusters[row["user"]]),
                "top_drivers": {f: round(float(z.loc[i, f]), 2) for f in top},
            }
        )
    flagged = int(np.sum(scores >= b["threshold"]))
    return {"model_version": b["version"], "windows": len(results), "flagged": flagged, "results": results}


@app.post("/drift")
def drift(batch: EventBatch):
    """Compare a batch against the training distribution (PSI per feature)."""
    return drift_report(load_bundle(), _windows(batch))
