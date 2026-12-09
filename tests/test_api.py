import pytest
from fastapi.testclient import TestClient

from churn_predictor.api import app
from tests.conftest import requires_model

pytestmark = requires_model


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_model_info(client):
    body = client.get("/v1/model").json()
    assert body["model_version"] != "unversioned"
    assert 0 < body["threshold"] <= 1


def test_predict(client, customer):
    r = client.post("/v1/predict", json={"customer": customer})
    assert r.status_code == 200
    body = r.json()
    assert set(body) >= {"churn_probability", "churn_prediction", "risk_level", "key_factors", "model_version"}
    assert r.headers["x-request-id"]


def test_predict_threshold_override(client, customer):
    body = client.post("/v1/predict", json={"customer": customer, "threshold": 0.01}).json()
    assert body["threshold_used"] == 0.01
    assert body["risk_level"] == "High Risk"


def test_predict_rejects_bad_input(client, customer):
    assert client.post("/v1/predict", json={"customer": {**customer, "tenure": -5}}).status_code == 422
    assert client.post("/v1/predict", json={"customer": customer, "threshold": 2}).status_code == 422


def test_batch(client, customer, loyal_customer):
    r = client.post("/v1/predict/batch", json={"customers": [customer, loyal_customer]})
    assert r.status_code == 200
    assert len(r.json()["results"]) == 2


def test_batch_empty_rejected(client):
    assert client.post("/v1/predict/batch", json={"customers": []}).status_code == 422
