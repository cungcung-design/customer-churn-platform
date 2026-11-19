import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
from fastapi.testclient import TestClient
from src.api.main import app


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200


def test_prediction_endpoint(client):
    customer = {
        "SeniorCitizen": 0,
        "tenure": 2,
        "MonthlyCharges": 85.5,
        "TotalCharges": 171.0,
        "gender": "Female",
        "Partner": "No",
        "Dependents": "No",
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
    }
    response = client.post("/predict", json=customer)
    assert response.status_code == 200
    result = response.json()
    assert result["prediction"] in ["Churn", "No Churn"]
    assert 0 <= result["churn_probability"] <= 1
    assert 0 <= result["churn_percentage"] <= 100
    assert result["threshold"] == 0.2
    assert isinstance(result["likely_to_churn"], bool)


def test_prediction_rejects_missing_fields(client):
    response = client.post("/predict", json={})
    assert response.status_code == 422
