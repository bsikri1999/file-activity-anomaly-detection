# File Activity Anomaly Detection

![CI](https://github.com/bsikri1999/file-activity-anomaly-detection/actions/workflows/ci.yml/badge.svg)

An end to end machine learning service that spots risky file activity, such as mass deletes, ransomware style renames, after hours data exfiltration and scans of sensitive folders. It covers the full lifecycle: data, features, unsupervised model, experiment tracking, a REST API, drift monitoring, tests, a Docker image and a CI pipeline.

## Why unsupervised

Real security teams rarely have labeled attacks, and new attack patterns don't look like old ones. So the model learns what normal activity looks like and scores how far each user hour departs from it. Labels in the simulated data are used **only to evaluate**, never to train.

## How it works

```
file events ──► user-hour windows ──► 13 behavioral features ──► Isolation Forest ──► score + alert
                                                    │                                     │
                                                    ├──► K-Means user behavior clusters   ├──► top 3 drivers (z-scores)
                                                    └──► PSI drift check vs training data └──► FastAPI /score
```

| Step | File | What it does |
|---|---|---|
| Data | `src/fad/data.py` | Simulates file logs for users in 4 departments, plus 4 attack types and legitimate busy hours (archive cleanups, quarter close) that a good model should *not* flag |
| Features | `src/fad/features.py` | Per user per hour: event volume, action mix, bytes moved, sensitive path ratio, unusual extensions, after hours flag, and activity compared with the user's own median |
| Model | `src/fad/train.py` | Isolation Forest (300 trees) on a time based split (train on earlier days, test on later days); alert threshold at the 99th percentile of training scores; K-Means clusters users into behavior profiles, with k chosen by silhouette |
| Tracking | MLflow | Logs parameters, metrics and the model bundle for every run |
| Monitoring | `src/fad/monitor.py` | Population Stability Index per feature: under 0.1 stable, 0.1 to 0.25 watch, over 0.25 retrain |
| Serving | `src/fad/api.py` | `GET /health`, `GET /model-info`, `POST /score`, `POST /drift`, with request validation |
| Quality | `tests/`, `.github/workflows/ci.yml` | 9 pytest tests; CI runs ruff, tests, a model quality gate (ROC-AUC > 0.9), then builds and smoke tests the Docker image |

## Results (held out last 30% of days, 300 users, 21 days)

| Metric | Value |
|---|---|
| ROC-AUC | 0.997 |
| Attacks caught at the alert threshold | 56 of 56 (100%) across all 4 attack types |
| Share of user hours raising an alert | 1.2% |
| Precision of alerts | 30% (most false alerts are the legitimate busy hours) |
| Test windows scored | 15,946 |

The data is simulated, so these numbers show the pipeline works; they are not a claim about real world accuracy. The interesting trade off is the threshold: lowering it would cut false alerts but start missing the smallest attacks.

## Run it

```bash
make install        # dependencies
make train          # trains, logs to MLflow, writes artifacts/model.joblib
make test           # 9 tests
make serve          # API on http://localhost:8000/docs
make mlflow         # browse runs at http://localhost:5000
make docker         # or run everything in a container
```

Example request:

```bash
curl -X POST localhost:8000/score -H "Content-Type: application/json" -d '{"events": [
  {"timestamp": "2026-12-07T02:10:00", "user": "analyst_b", "action": "copy_external",
   "file_ext": "pdf", "bytes": 400000000, "sensitive_path": true}]}'
```

Each result returns an anomaly score, an alert flag, the user's behavior cluster and the three features that drove the score. For example, an after hours bulk copy comes back with `after_hours`, `share_copy_external` and `log_total_bytes` as its top drivers.

## Possible next steps

- Swap the simulated generator for real audit logs (Windows Security events, S3 access logs)
- Add a supervised model once analysts label alerts, and compare it with the unsupervised baseline
- Schedule the drift check and retrain automatically when PSI passes 0.25
