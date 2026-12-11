"""Simulated enterprise file-activity logs with injected attack scenarios.

Real file-audit logs are confidential, so this module generates realistic
synthetic events: normal work patterns per user and department, plus four
labeled anomaly scenarios that security teams look for.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ACTIONS = ["read", "write", "delete", "rename", "copy_external"]
EXTENSIONS = ["docx", "xlsx", "pdf", "csv", "pptx", "py", "sql", "txt"]
DEPARTMENTS = {
    "finance": {"read": 0.55, "write": 0.30, "delete": 0.05, "rename": 0.06, "copy_external": 0.04},
    "engineering": {"read": 0.45, "write": 0.40, "delete": 0.07, "rename": 0.07, "copy_external": 0.01},
    "operations": {"read": 0.60, "write": 0.25, "delete": 0.05, "rename": 0.05, "copy_external": 0.05},
    "hr": {"read": 0.65, "write": 0.25, "delete": 0.04, "rename": 0.04, "copy_external": 0.02},
}
SCENARIOS = ["mass_delete", "ransomware_rename", "exfiltration", "sensitive_scan"]


def _normal_events(rng, user, dept, day, n_events):
    probs = DEPARTMENTS[dept]
    hours = np.clip(rng.normal(13, 2.5, n_events), 7, 20).astype(int)
    minutes = rng.integers(0, 60, n_events)
    ts = [day + pd.Timedelta(hours=int(h), minutes=int(m)) for h, m in zip(hours, minutes, strict=True)]
    return pd.DataFrame(
        {
            "timestamp": ts,
            "user": user,
            "department": dept,
            "action": rng.choice(ACTIONS, n_events, p=list(probs.values())),
            "file_ext": rng.choice(EXTENSIONS, n_events),
            "bytes": rng.lognormal(11, 1.2, n_events).astype(int),
            "sensitive_path": rng.random(n_events) < 0.05,
            "scenario": "normal",
        }
    )


def _attack_events(rng, user, dept, day, scenario):
    """Attacks vary in size and timing; many are small enough to blend into a busy hour."""
    after_hours = scenario == "exfiltration" and rng.random() < 0.6
    hour = int(rng.choice([1, 2, 3, 21, 22, 23])) if after_hours else int(rng.integers(9, 18))
    start = day + pd.Timedelta(hours=hour)
    if scenario == "mass_delete":
        n, action, ext, size, sens = rng.integers(15, 150), "delete", None, (9, 1.0), 0.10
    elif scenario == "ransomware_rename":
        n, action, size, sens = rng.integers(20, 250), "rename", (10, 1.0), 0.05
        ext = "locked" if rng.random() < 0.6 else None  # some strains keep the original extension
    elif scenario == "exfiltration":
        n, action, ext, size, sens = rng.integers(5, 45), "copy_external", None, (rng.uniform(12.5, 16), 1.0), 0.5
    else:  # sensitive_scan
        n, action, ext, size, sens = rng.integers(15, 120), "read", None, (11, 1.0), rng.uniform(0.3, 0.9)
    minutes = np.sort(rng.integers(0, 55, n))
    return pd.DataFrame(
        {
            "timestamp": [start + pd.Timedelta(minutes=int(m)) for m in minutes],
            "user": user,
            "department": dept,
            "action": action,
            "file_ext": ext if ext else rng.choice(EXTENSIONS, n),
            "bytes": rng.lognormal(size[0], size[1], n).astype(int),
            "sensitive_path": rng.random(n) < sens,
            "scenario": scenario,
        }
    )


def _benign_spike(rng, user, dept, day):
    """Legitimate but unusual work (archive cleanup, quarter close) that should not be alerts."""
    start = day + pd.Timedelta(hours=int(rng.integers(8, 19)))
    n = int(rng.integers(40, 160))
    action = rng.choice(["delete", "write", "read", "copy_external"], p=[0.35, 0.3, 0.3, 0.05])
    minutes = np.sort(rng.integers(0, 55, n))
    return pd.DataFrame(
        {
            "timestamp": [start + pd.Timedelta(minutes=int(m)) for m in minutes],
            "user": user,
            "department": dept,
            "action": action,
            "file_ext": rng.choice(EXTENSIONS, n),
            "bytes": rng.lognormal(11, 1.3, n).astype(int),
            "sensitive_path": rng.random(n) < 0.15,
            "scenario": "normal",
        }
    )


def generate(
    n_users: int = 200, n_days: int = 14, attack_rate: float = 0.03, benign_rate: float = 0.04, seed: int = 617
) -> pd.DataFrame:
    """Return one row per file event, with a `scenario` label (normal or attack type)."""
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2026-11-02")
    depts = rng.choice(list(DEPARTMENTS), n_users)
    activity = rng.lognormal(3.8, 0.5, n_users)  # users differ in how busy they are
    frames = []
    for d in range(n_days):
        day = start + pd.Timedelta(days=d)
        if day.dayofweek >= 5:
            continue
        for u in range(n_users):
            user = f"u{u:04d}"
            frames.append(_normal_events(rng, user, depts[u], day, rng.poisson(activity[u])))
            if rng.random() < attack_rate:
                frames.append(_attack_events(rng, user, depts[u], day, rng.choice(SCENARIOS)))
            if rng.random() < benign_rate:
                frames.append(_benign_spike(rng, user, depts[u], day))
    return pd.concat(frames, ignore_index=True).sort_values("timestamp", ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description="Generate simulated file-activity logs")
    parser.add_argument("--users", type=int, default=200)
    parser.add_argument("--days", type=int, default=14)
    parser.add_argument("--out", default="data/file_events.parquet")
    args = parser.parse_args()
    df = generate(args.users, args.days)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)
    print(f"wrote {len(df):,} events to {args.out}")


if __name__ == "__main__":
    main()
