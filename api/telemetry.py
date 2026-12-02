"""Prometheus metrics + structured prediction logging."""

from __future__ import annotations

import json
import os
import threading
from datetime import UTC, datetime
from pathlib import Path

from prometheus_client import Counter, Gauge, Histogram, Info

REQUESTS = Counter("churn_api_requests_total", "HTTP requests", ["method", "endpoint", "status"])
LATENCY = Histogram(
    "churn_api_request_latency_seconds",
    "Request latency",
    ["endpoint"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5),
)
PREDICTIONS = Counter("churn_predictions_total", "Predictions served", ["outcome", "model_version"])
PROBABILITY = Histogram(
    "churn_prediction_probability",
    "Distribution of predicted churn probabilities",
    buckets=[i / 10 for i in range(1, 11)],
)
ERRORS = Counter("churn_api_errors_total", "Unhandled errors / failed predictions", ["type"])
MODEL_LOADED = Gauge("churn_model_loaded", "1 if a model is loaded")
MODEL_INFO = Info("churn_model", "Currently served model")
FEEDBACK = Counter("churn_feedback_total", "Ground-truth labels received", ["actual"])


class PredictionLogger:
    """Append-only JSONL log of every prediction (input features + output).

    This is the raw material for drift detection and live performance
    computation (joined with /feedback on request_id).
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()

    @staticmethod
    def _path(env: str, default: str) -> Path:
        p = Path(os.getenv(env, default))
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def _append(self, path: Path, record: dict) -> None:
        line = json.dumps(record, default=str)
        with self._lock, open(path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    def log_prediction(self, record: dict) -> None:
        record.setdefault("timestamp", datetime.now(UTC).isoformat())
        self._append(
            self._path("PREDICTION_LOG_PATH", "logs/predictions/predictions.jsonl"), record
        )

    def log_feedback(self, record: dict) -> None:
        record.setdefault("timestamp", datetime.now(UTC).isoformat())
        self._append(self._path("FEEDBACK_LOG_PATH", "logs/predictions/feedback.jsonl"), record)


prediction_logger = PredictionLogger()
