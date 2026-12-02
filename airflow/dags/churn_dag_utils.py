"""Shared Airflow helpers: default args, failure handling, alerting.

Error-handling strategy used by every DAG
-----------------------------------------
* transient errors (network, MLflow server restart, API not ready)
    -> automatic ``retries`` with exponential backoff (``retry_exponential_backoff``)
* deterministic errors (invalid data, quality gate failed)
    -> ``AirflowFailException``: fail immediately, retrying would not help
* every task has an ``execution_timeout`` so a hung task never blocks the DAG
* ``on_failure_callback`` emits a structured alert log + a Prometheus metric
  (Pushgateway) -> Grafana / Prometheus alert ``ChurnPipelineTaskFailed``
* ``on_retry_callback`` logs every retry for post-mortem analysis
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from datetime import timedelta

PROJECT_ROOT = os.getenv("PROJECT_ROOT", "/opt/project")
if f"{PROJECT_ROOT}/src" not in sys.path:
    sys.path.insert(0, f"{PROJECT_ROOT}/src")

log = logging.getLogger("churn.airflow")


def _push_failure_metric(dag_id: str, task_id: str) -> None:
    try:
        from prometheus_client import CollectorRegistry, Gauge, push_to_gateway

        registry = CollectorRegistry()
        g = Gauge(
            "churn_pipeline_task_failure_timestamp",
            "Unix time of the last task failure",
            ["dag_id", "task_id"],
            registry=registry,
        )
        g.labels(dag_id=dag_id, task_id=task_id).set(time.time())
        push_to_gateway(
            os.getenv("PUSHGATEWAY_URL", "pushgateway:9091"),
            job=f"airflow_{dag_id}",
            registry=registry,
        )
    except Exception as exc:  # noqa: BLE001 - alerting must never raise
        log.warning("could not push failure metric: %s", exc)


def on_failure(context) -> None:
    ti = context["task_instance"]
    alert = {
        "alert": "TASK_FAILED",
        "dag_id": ti.dag_id,
        "task_id": ti.task_id,
        "run_id": context.get("run_id"),
        "try_number": ti.try_number,
        "exception": str(context.get("exception")),
        "log_url": ti.log_url,
    }
    log.error(json.dumps(alert))
    _push_failure_metric(ti.dag_id, ti.task_id)


def on_retry(context) -> None:
    ti = context["task_instance"]
    log.warning(
        json.dumps(
            {
                "alert": "TASK_RETRY",
                "dag_id": ti.dag_id,
                "task_id": ti.task_id,
                "try_number": ti.try_number,
                "exception": str(context.get("exception")),
            }
        )
    )


DEFAULT_ARGS = {
    "owner": "mlops-team",
    "depends_on_past": False,
    "retries": 2,
    "retry_delay": timedelta(seconds=30),
    "retry_exponential_backoff": True,
    "max_retry_delay": timedelta(minutes=10),
    "execution_timeout": timedelta(minutes=30),
    "on_failure_callback": on_failure,
    "on_retry_callback": on_retry,
}

API_PROD_URL = os.getenv("API_PROD_URL", "http://api-prod:8000")
API_STAGING_URL = os.getenv("API_STAGING_URL", "http://api-staging:8000")
