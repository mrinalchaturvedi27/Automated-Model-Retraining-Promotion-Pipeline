import pytest
from fastapi.testclient import TestClient

from src.champion_challenger.data import load_eval_set
from src.champion_challenger.run_cycle import run_cycle


@pytest.fixture(scope="module", autouse=True)
def ensure_champion_exists():
    """The serving app loads whatever the registry's champion alias points to
    at startup, so tests need at least one registered champion to exist."""
    run_cycle()


@pytest.fixture(scope="module")
def client():
    from src.serving.app import app

    with TestClient(app) as c:
        yield c


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_model_info_reports_a_champion_version(client):
    response = client.get("/model-info")
    assert response.status_code == 200
    assert response.json()["champion_version"] is not None


def test_predict_returns_a_label_and_served_version(client):
    X_eval, _ = load_eval_set()
    features = X_eval.iloc[0].tolist()

    response = client.post("/predict", json={"features": features})
    assert response.status_code == 200
    body = response.json()
    assert body["label"] in {"fraud", "legitimate"}
    assert body["served_by_model_version"] is not None


def test_predict_rejects_wrong_feature_count(client):
    response = client.post("/predict", json={"features": [1.0, 2.0]})
    assert response.status_code == 422


def test_reload_picks_up_current_champion(client):
    response = client.post("/reload")
    assert response.status_code == 200
    assert response.json()["reloaded"] is True


def test_metrics_exposes_request_count_latency_and_model_version(client):
    client.get("/health")  # generate at least one recorded request

    response = client.get("/metrics")
    assert response.status_code == 200
    body = response.text
    assert "http_requests_total" in body
    assert "http_request_duration_seconds" in body
    assert "served_model_version" in body
