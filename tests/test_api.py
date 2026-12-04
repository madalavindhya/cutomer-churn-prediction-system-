"""API behavior tests using the trained model and FastAPI TestClient."""

import pytest
from fastapi.testclient import TestClient

from app.main import app

CUSTOMER = {
    "tenure_months": 12,
    "monthly_charges_inr": 1200.0,
    "total_charges_inr": 14400.0,
    "contract_type": "Month-to-month",
    "internet_service": "Fiber",
    "phone_service": "Yes",
    "tech_support": "No",
    "streaming_service": "Yes",
    "payment_method": "Electronic check",
    "support_calls_last_90_days": 3,
    "late_payments_last_6_months": 2,
}


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_application_startup_and_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["model_loaded"] is True
    assert response.json()["model_name"]


def test_prediction_response_format(client):
    response = client.post("/predict", json=CUSTOMER)
    assert response.status_code == 200
    result = response.json()
    assert result["prediction"] in {"Churn", "Not Churn"}
    assert 0 <= result["churn_probability"] <= 1
    assert result["risk_category"] in {"Low", "Medium", "High"}


def test_missing_required_input_is_rejected(client):
    response = client.post("/predict", json={"tenure_months": 12})
    assert response.status_code == 422


def test_invalid_negative_numeric_input_is_rejected(client):
    invalid_customer = {**CUSTOMER, "monthly_charges_inr": -1}
    response = client.post("/predict", json=invalid_customer)
    assert response.status_code == 422


def test_batch_prediction(client):
    response = client.post("/predict/batch", json={"customers": [CUSTOMER, CUSTOMER]})
    assert response.status_code == 200
    assert len(response.json()["predictions"]) == 2