"""Publish batch-computed model metrics to Prometheus through the Pushgateway.

The API exposes *online* metrics (latency, throughput...) on ``/metrics``.
Drift and live-quality metrics are computed by a batch job (Airflow), which is
short-lived - hence the Pushgateway pattern.
"""

from __future__ import annotations

import os
import time

from prometheus_client import CollectorRegistry, Gauge, push_to_gateway

from churn.logging_utils import get_logger, log_event

logger = get_logger(__name__)


def push_monitoring_metrics(drift: dict, performance: dict, gateway: str | None = None) -> bool:
    gateway = gateway or os.getenv("PUSHGATEWAY_URL", "localhost:9091")
    registry = CollectorRegistry()

    def gauge(name, doc, value, labels=None):
        g = Gauge(name, doc, labelnames=list(labels or {}), registry=registry)
        (g.labels(**labels) if labels else g).set(value)
        return g

    gauge("churn_monitoring_last_run_timestamp", "Unix time of last monitoring run", time.time())
    if drift.get("status") == "ok":
        dd = drift["data_drift"]
        gauge("churn_monitoring_samples", "Predictions analysed", drift["n_samples"])
        gauge("churn_data_drift_share", "Share of drifted features", dd["drift_share"])
        gauge(
            "churn_data_drift_detected",
            "1 if drift share above threshold",
            int(drift["drift_detected"]),
        )
        g = Gauge(
            "churn_feature_drift_score",
            "Per-feature drift test score",
            ["feature"],
            registry=registry,
        )
        for feat, info in dd["features"].items():
            g.labels(feature=feat).set(info["score"])
        if drift.get("prediction_drift"):
            pdr = drift["prediction_drift"]
            gauge(
                "churn_prediction_drift_pvalue", "KS p-value on churn probabilities", pdr["p_value"]
            )
            gauge(
                "churn_prediction_mean_proba",
                "Mean served churn probability",
                pdr["current_mean_proba"],
            )
    if performance.get("status") == "ok":
        for k, v in performance["metrics"].items():
            gauge(f"churn_live_{k}", f"Live {k} computed from feedback", v)
        gauge(
            "churn_live_labelled_samples",
            "Predictions with ground truth",
            performance["n_labelled"],
        )
    try:
        push_to_gateway(gateway, job="churn_monitoring", registry=registry)
        log_event(logger, "metrics pushed", gateway=gateway)
        return True
    except OSError as exc:  # gateway down must not hide the drift result
        log_event(logger, "pushgateway unreachable", gateway=gateway, error=str(exc))
        return False
