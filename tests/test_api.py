import pytest
from fastapi.testclient import TestClient

from serving.app import app


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_ready_reports_circuit_and_admission(client):
    body = client.get("/ready").json()
    assert body["status"] == "ready"
    assert body["circuit"]["state"] == "closed"


def test_predict_positive(client):
    r = client.post("/predict", json={"text": "this is great and wonderful"})
    assert r.status_code == 200
    body = r.json()
    assert body["label"] == "positive"
    assert body["model"] == "sentiment-lexicon"
    assert body["latency_ms"] >= 0


def test_predict_negative(client):
    body = client.post("/predict", json={"text": "awful terrible broken"}).json()
    assert body["label"] == "negative"


def test_predict_neutral(client):
    body = client.post("/predict", json={"text": "the object exists"}).json()
    assert body["label"] == "neutral"


def test_empty_text_rejected(client):
    assert client.post("/predict", json={"text": ""}).status_code == 422


def test_oversized_text_rejected(client):
    assert client.post("/predict", json={"text": "x" * 20_000}).status_code == 422


def test_missing_field_rejected(client):
    assert client.post("/predict", json={}).status_code == 422


def test_metrics_endpoint_is_prometheus_text(client):
    client.post("/predict", json={"text": "good"})
    r = client.get("/metrics")
    assert r.status_code == 200
    assert "# TYPE" in r.text
    assert "batcher_" in r.text


def test_stats_reports_batcher_activity(client):
    for i in range(5):
        client.post("/predict", json={"text": f"good thing number {i}"})
    stats = client.get("/stats").json()
    assert stats["batcher"]["requests"] >= 5
    assert stats["model"]["batch_calls"] >= 1
    assert stats["circuit"]["state"] == "closed"
