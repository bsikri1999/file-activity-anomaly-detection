import pandas as pd
import pytest

from fad.data import generate
from fad.features import FEATURES, build_windows
from fad.monitor import drift_report, psi, reference_bins


@pytest.fixture(scope="module")
def events():
    return generate(n_users=30, n_days=5, attack_rate=0.1, seed=1)


def test_generator_is_reproducible():
    a = generate(n_users=10, n_days=2, seed=3)
    b = generate(n_users=10, n_days=2, seed=3)
    pd.testing.assert_frame_equal(a, b)


def test_windows_have_all_features_and_valid_shares(events):
    w = build_windows(events)
    assert set(FEATURES) <= set(w.columns)
    assert not w[FEATURES].isna().any().any()
    shares = w[[c for c in FEATURES if c.startswith("share_")]].sum(axis=1)
    assert (shares.round(6) == 1).all()
    assert w["is_anomaly"].sum() > 0


def test_psi_is_zero_for_same_data_and_large_for_shift(events):
    w = build_windows(events)
    ref = reference_bins(w[["n_events"]])["n_events"]
    assert psi(ref, w["n_events"]) < 0.01
    assert psi(ref, w["n_events"] * 20) > 0.25


def test_drift_report_flags_shift(events):
    w = build_windows(events)
    bundle = {"features": FEATURES, "reference_bins": reference_bins(w[FEATURES])}
    assert drift_report(bundle, w)["status"] == "stable"
    shifted = w.assign(log_total_bytes=w["log_total_bytes"] + 5)
    assert drift_report(bundle, shifted)["status"] == "retrain"
