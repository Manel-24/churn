"""Churn prediction API (FastAPI).

Endpoints
---------
GET  /                customer-facing churn prediction interface
GET  /health          liveness + model status (used by Docker / CD health checks)
GET  /model-info      served model version / source
POST /predict         score one customer
POST /predict/batch   score up to 1000 customers
POST /feedback        ground truth for a past prediction (live quality monitoring)
POST /admin/reload    reload the model from the registry (after a promotion / rollback)
GET  /metrics         Prometheus metrics
GET  /docs            Swagger UI (OpenAPI)
"""

from __future__ import annotations

import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from api.model_loader import store
from api.schemas import (
    BatchRequest,
    BatchResponse,
    Customer,
    Feedback,
    HealthResponse,
    Prediction,
)
from api.telemetry import (
    ERRORS,
    FEEDBACK,
    LATENCY,
    MODEL_INFO,
    MODEL_LOADED,
    PREDICTIONS,
    PROBABILITY,
    REQUESTS,
    prediction_logger,
)
from churn.logging_utils import get_logger, log_event

logger = get_logger("api")
ENVIRONMENT = os.getenv("APP_ENV", "dev")
THRESHOLD = float(os.getenv("DECISION_THRESHOLD", "0.5"))
FEATURES = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "SeniorCitizen",
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]


def _refresh_model_metrics() -> None:
    current = store.current
    MODEL_LOADED.set(1 if current else 0)
    if current:
        MODEL_INFO.info(
            {"version": current.version, "source": current.source, "environment": ENVIRONMENT}
        )


@asynccontextmanager
async def lifespan(app: FastAPI):
    store.load()
    _refresh_model_metrics()
    yield


app = FastAPI(
    title="Telco Churn Prediction API",
    version="1.0.0",
    description="Scores the probability that a telecom customer will churn. "
    "Part of an end-to-end MLOps pipeline (DVC, MLflow, Airflow, Prometheus).",
    lifespan=lifespan,
)

FRONTEND_INDEX = Path(__file__).resolve().parents[1] / "frontend" / "index.html"


@app.middleware("http")
async def metrics_middleware(request: Request, call_next):
    start = time.perf_counter()
    endpoint = request.url.path
    try:
        response = await call_next(request)
    except Exception as exc:  # noqa: BLE001
        ERRORS.labels(type=type(exc).__name__).inc()
        log_event(logger, "unhandled error", level=40, endpoint=endpoint, error=str(exc))
        response = JSONResponse({"detail": "internal error"}, status_code=500)
    elapsed = time.perf_counter() - start
    if endpoint != "/metrics":
        LATENCY.labels(endpoint=endpoint).observe(elapsed)
        REQUESTS.labels(request.method, endpoint, str(response.status_code)).inc()
    response.headers["X-Process-Time-Ms"] = f"{elapsed * 1000:.2f}"
    return response


@app.get("/", include_in_schema=False)
def frontend():
    return FileResponse(FRONTEND_INDEX)


def _risk(p: float) -> str:
    return "high" if p >= 0.7 else "medium" if p >= 0.4 else "low"


def _score(customers: list[Customer]) -> list[Prediction]:
    current = store.current or store.load()
    _refresh_model_metrics()
    if current is None:
        ERRORS.labels(type="model_not_loaded").inc()
        raise HTTPException(status_code=503, detail="model not loaded")

    frame = pd.DataFrame([c.model_dump() for c in customers])
    try:
        proba = current.model.predict_proba(frame[FEATURES])[:, 1]
    except Exception as exc:  # noqa: BLE001
        ERRORS.labels(type="prediction_failed").inc()
        log_event(logger, "prediction failed", level=40, error=str(exc))
        raise HTTPException(status_code=500, detail="prediction failed") from exc

    results = []
    for customer, p in zip(customers, proba, strict=True):
        p = float(p)
        churn = p >= THRESHOLD
        pred = Prediction(
            request_id=str(uuid.uuid4()),
            customerID=customer.customerID,
            churn_probability=round(p, 4),
            churn=churn,
            risk_level=_risk(p),
            model_version=current.version,
        )
        PREDICTIONS.labels("churn" if churn else "stay", current.version).inc()
        PROBABILITY.observe(p)
        prediction_logger.log_prediction(
            {
                "request_id": pred.request_id,
                "environment": ENVIRONMENT,
                "model_version": current.version,
                "probability": pred.churn_probability,
                "prediction": int(churn),
                "features": customer.model_dump(exclude={"customerID"}),
            }
        )
        results.append(pred)
    return results


@app.get("/health", response_model=HealthResponse, tags=["ops"])
def health():
    current = store.current
    return HealthResponse(
        status="ok" if current else "degraded",
        model_loaded=current is not None,
        model_version=current.version if current else None,
        environment=ENVIRONMENT,
    )


@app.get("/model-info", tags=["ops"])
def model_info():
    current = store.current
    if current is None:
        raise HTTPException(status_code=503, detail="model not loaded")
    return {
        "version": current.version,
        "source": current.source,
        "threshold": THRESHOLD,
        "environment": ENVIRONMENT,
        "model_uri": os.getenv("MODEL_URI"),
    }


@app.post("/predict", response_model=Prediction, tags=["prediction"])
def predict(customer: Customer):
    return _score([customer])[0]


@app.post("/predict/batch", response_model=BatchResponse, tags=["prediction"])
def predict_batch(batch: BatchRequest):
    preds = _score(batch.customers)
    return BatchResponse(predictions=preds, model_version=preds[0].model_version)


@app.post("/feedback", status_code=202, tags=["monitoring"])
def feedback(item: Feedback):
    prediction_logger.log_feedback(item.model_dump())
    FEEDBACK.labels(actual=str(item.actual)).inc()
    return {"status": "accepted"}


@app.post("/admin/reload", tags=["ops"])
def reload_model(x_admin_token: str | None = Header(default=None)):
    expected = os.getenv("ADMIN_TOKEN")
    if expected and x_admin_token != expected:
        raise HTTPException(status_code=401, detail="invalid admin token")
    previous = store.current.version if store.current else None
    current = store.load()
    _refresh_model_metrics()
    if current is None:
        raise HTTPException(status_code=503, detail="no model could be loaded")
    return {
        "previous_version": previous,
        "current_version": current.version,
        "source": current.source,
    }


@app.get("/metrics", include_in_schema=False)
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
