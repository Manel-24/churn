"""Smoke tests against a *deployed* API (used by the CD pipeline after each deployment).

API_URL=http://localhost:8000 pytest tests/smoke
"""

from __future__ import annotations

import os

import pytest
import requests

API_URL = os.getenv("API_URL")
pytestmark = pytest.mark.skipif(not API_URL, reason="API_URL not set")

PAYLOAD = {
    "gender": "Male", "SeniorCitizen": 0, "Partner": "No", "Dependents": "No", "tenure": 2,
    "PhoneService": "Yes", "MultipleLines": "No", "InternetService": "Fiber optic",
    "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No",
    "TechSupport": "No", "StreamingTV": "Yes", "StreamingMovies": "Yes",
    "Contract": "Month-to-month", "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check", "MonthlyCharges": 99.65, "TotalCharges": 199.3,
}  # fmt: skip


def test_health():
    body = requests.get(f"{API_URL}/health", timeout=5).json()
    assert body["model_loaded"], body


def test_prediction_is_sane():
    r = requests.post(f"{API_URL}/predict", json=PAYLOAD, timeout=5)
    assert r.status_code == 200
    # a 2-month fiber, month-to-month, e-check customer is a textbook churner
    assert r.json()["churn_probability"] > 0.5


def test_validation_active():
    bad = {**PAYLOAD, "Contract": "Forever"}
    assert requests.post(f"{API_URL}/predict", json=bad, timeout=5).status_code == 422


def test_metrics_endpoint():
    assert "churn_api_requests_total" in requests.get(f"{API_URL}/metrics", timeout=5).text
