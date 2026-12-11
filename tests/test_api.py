from datetime import datetime, timedelta

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client(tmp_path_factory, monkeypatch_module):
    from fad import api
    from fad.data import generate
    from fad.train import train

    out = tmp_path_factory.mktemp("artifacts")
    monkeypatch_module.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{out}/mlflow.db")
    train(generate(n_users=40, n_days=6, seed=5), n_estimators=50, out_dir=out)
    monkeypatch_module.setattr(api, "MODEL_PATH", out / "model.joblib")
    api.load_bundle.cache_clear()
    return TestClient(api.app)


@pytest.fixture(scope="module")
def monkeypatch_module():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


def _events(n, action, hour, ext="docx", size=20_000, user="u001"):
    start = datetime(2026, 12, 7, hour)
    return [
        {
            "timestamp": (start + timedelta(seconds=30 * i)).isoformat(),
            "user": user,
            "department": "finance",
            "action": action,
            "file_ext": ext,
            "bytes": size,
            "sensitive_path": False,
        }
        for i in range(n)
    ]


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_model_info(client):
    info = client.get("/model-info").json()
    assert info["threshold"] > 0 and "roc_auc" in info["metrics"]


def test_ransomware_burst_is_flagged_and_normal_hour_is_not(client):
    normal = _events(6, "read", 10, user="u002")
    attack = _events(200, "rename", 2, ext="locked", user="u003")
    res = client.post("/score", json={"events": normal + attack}).json()
    by_user = {r["user"]: r for r in res["results"]}
    assert by_user["u003"]["is_anomaly"] is True
    assert by_user["u002"]["is_anomaly"] is False
    assert len(by_user["u003"]["top_drivers"]) == 3


def test_invalid_action_is_rejected(client):
    bad = _events(1, "read", 10)
    bad[0]["action"] = "format_disk"
    assert client.post("/score", json={"events": bad}).status_code == 422


def test_drift_endpoint(client):
    res = client.post("/drift", json={"events": _events(50, "copy_external", 3, size=10**9)}).json()
    assert res["status"] in {"stable", "watch", "retrain"} and res["worst_feature"]
