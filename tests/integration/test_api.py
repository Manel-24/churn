"""API integration tests: endpoints, payload contract, logging, metrics, latency."""

from __future__ import annotations

import json
import statistics
import time

import joblib
import pytest
from fastapi.testclient import TestClient

from churn.data.preprocess import clean, feature_columns
from churn.models.train import build_model
from tests.conftest import make_customers

pytestmark = pytest.mark.integration

VALID = {
    "customerID": "TEST-1",
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "No",
    "tenure": 1,
    "PhoneService": "No",
    "MultipleLines": "No phone service",
    "InternetService": "DSL",
    "OnlineSecurity": "No",
    "OnlineBackup": "Yes",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 29.85,
    "TotalCharges": 29.85,
}


@pytest.fixture(scope="module")
def env(tmp_path_factory, params):
    tmp = tmp_path_factory.mktemp("api")
    df = clean(make_customers(400), params)
    model = build_model("logistic_regression", params).fit(df[feature_columns(params)], df["Churn"])
    model_path = tmp / "model.joblib"
    joblib.dump(model, model_path)
    return {"model": model_path, "pred_log": tmp / "pred.jsonl", "fb_log": tmp / "fb.jsonl"}


@pytest.fixture(scope="module")
def client(env):
    mp = pytest.MonkeyPatch()
    mp.delenv("MODEL_URI", raising=False)
    mp.setenv("LOCAL_MODEL_PATH", str(env["model"]))
    mp.setenv("PREDICTION_LOG_PATH", str(env["pred_log"]))
    mp.setenv("FEEDBACK_LOG_PATH", str(env["fb_log"]))
    from api.main import app

    with TestClient(app) as c:
        yield c
    mp.undo()


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["model_loaded"] is True


def test_frontend_is_served(client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "Estimer le risque de churn" in response.text


def test_model_info(client):
    assert client.get("/model-info").json()["source"] == "file"


def test_predict_contract(client):
    r = client.post("/predict", json=VALID)
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {
        "request_id",
        "customerID",
        "churn_probability",
        "churn",
        "risk_level",
        "model_version",
    }
    assert 0 <= body["churn_probability"] <= 1
    assert body["churn"] == (body["churn_probability"] >= 0.5)
    assert body["risk_level"] in {"low", "medium", "high"}
    assert "x-process-time-ms" in r.headers


def test_total_charges_is_optional(client):
    payload = {**VALID, "tenure": 0}
    payload.pop("TotalCharges")
    assert client.post("/predict", json=payload).status_code == 200


@pytest.mark.parametrize(
    "patch",
    [
        {"Contract": "Weekly"},  # unknown category
        {"tenure": -3},  # out of range
        {"MonthlyCharges": "cheap"},  # wrong type
        {"SeniorCitizen": 2},
    ],
)
def test_invalid_payload_is_rejected(client, patch):
    assert client.post("/predict", json={**VALID, **patch}).status_code == 422


def test_missing_field_is_rejected(client):
    payload = dict(VALID)
    payload.pop("Contract")
    assert client.post("/predict", json=payload).status_code == 422


def test_batch(client):
    r = client.post("/predict/batch", json={"customers": [VALID] * 5})
    assert r.status_code == 200
    assert len(r.json()["predictions"]) == 5
    assert client.post("/predict/batch", json={"customers": []}).status_code == 422


def test_predictions_are_logged_for_monitoring(client, env):
    rid = client.post("/predict", json=VALID).json()["request_id"]
    lines = [json.loads(line) for line in env["pred_log"].read_text().splitlines()]
    record = next(r for r in lines if r["request_id"] == rid)
    assert record["features"]["Contract"] == "Month-to-month"
    assert "probability" in record and "model_version" in record


def test_feedback(client, env):
    rid = client.post("/predict", json=VALID).json()["request_id"]
    assert client.post("/feedback", json={"request_id": rid, "actual": 1}).status_code == 202
    assert rid in env["fb_log"].read_text()
    assert client.post("/feedback", json={"request_id": rid, "actual": 3}).status_code == 422


def test_prometheus_metrics_exposed(client):
    client.post("/predict", json=VALID)
    text = client.get("/metrics").text
    for metric in (
        "churn_api_requests_total",
        "churn_api_request_latency_seconds_bucket",
        "churn_predictions_total",
        "churn_prediction_probability_bucket",
        "churn_model_loaded",
    ):
        assert metric in text


def test_latency_budget(client):
    """p95 in-process latency must stay well under the 500 ms alert threshold."""
    client.post("/predict", json=VALID)  # warm-up
    timings = []
    for _ in range(30):
        start = time.perf_counter()
        assert client.post("/predict", json=VALID).status_code == 200
        timings.append(time.perf_counter() - start)
    p95 = statistics.quantiles(timings, n=20)[-1]
    assert p95 < 0.2, f"p95 latency {p95:.3f}s"


def test_openapi_documentation(client):
    spec = client.get("/openapi.json").json()
    assert {"/predict", "/predict/batch", "/feedback", "/health"} <= set(spec["paths"])


def test_reload_keeps_serving(client):
    r = client.post("/admin/reload")
    assert r.status_code == 200 and r.json()["current_version"].startswith("local:")


def test_503_when_no_model(client, monkeypatch):
    from api.model_loader import store

    saved = store.current
    store.current = None
    monkeypatch.setenv("LOCAL_MODEL_PATH", "/nonexistent/model.joblib")
    try:
        assert client.post("/predict", json=VALID).status_code == 503
        assert client.get("/health").json()["status"] == "degraded"
    finally:
        store.current = saved
