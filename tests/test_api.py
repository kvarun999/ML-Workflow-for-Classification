import pytest
import numpy as np
from fastapi.testclient import TestClient
from src.inference_api import app


# 🔧 Dummy model & scaler for testing
class DummyScaler:
    n_features_in_ = 30

    def transform(self, X):
        return X


class DummyModel:
    def predict(self, X):
        return np.array([1])

    def predict_proba(self, X):
        return np.array([[0.2, 0.8]])


@pytest.fixture(autouse=True)
def mock_model_and_scaler():
    app.state.model = DummyModel()
    app.state.scaler = DummyScaler()
    yield
    app.state.model = None
    app.state.scaler = None


@pytest.fixture
def client():
    return TestClient(app)


# ✅ Test 1 — health
def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


# ✅ Test 2 — valid prediction
def test_predict_valid(client):
    payload = {
        "features": [0.1] * 30
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 200
    data = response.json()

    assert data["prediction"] == 1
    assert len(data["probability"]) == 2
    assert data["status"] == "ok"


# ❌ Test 3 — wrong feature length
def test_predict_invalid_length(client):
    payload = {
        "features": [0.1] * 10
    }

    response = client.post("/predict", json=payload)

    assert response.status_code == 400

def test_predict_invalid_payload():
    with TestClient(app) as client:
        response = client.post(
            "/predict",
            json={"features": "not a list"}
        )

        assert response.status_code == 422

def test_health_model_not_loaded():
    with TestClient(app) as client:
        app.state.model = None
        app.state.scaler = None

        response = client.get("/health")

        assert response.status_code == 503
        assert response.json()["status"] == "unavailable"