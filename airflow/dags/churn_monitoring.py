"""DAG 3 - production monitoring and Continuous Training trigger.

compute_drift ─┐
               ├─> publish_metrics -> decide_retraining -> trigger_retraining | no_retraining
compute_perf ──┘

* data drift   : Evidently report on features received by the production API
* prediction drift : KS test on served probabilities
* concept drift: live F1 from ground-truth feedback
Retraining is triggered when drift or degradation is detected, with a cooldown
to avoid retraining loops.
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta

from churn_dag_utils import DEFAULT_ARGS

from airflow import DAG
from airflow.models import Variable
from airflow.operators.empty import EmptyOperator
from airflow.operators.python import BranchPythonOperator, PythonOperator
from airflow.operators.trigger_dagrun import TriggerDagRunOperator

COOLDOWN = timedelta(hours=6)
LAST_TRIGGER_VAR = "churn_last_retrain_trigger"


def _dispatch_retraining(reason: list[str]) -> None:
    repo = os.getenv("GITHUB_REPO")
    token = os.getenv("GITHUB_DISPATCH_TOKEN")
    if not repo or not token:
        return

    import requests

    response = requests.post(
        f"https://api.github.com/repos/{repo}/dispatches",
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "X-GitHub-Api-Version": "2022-11-28",
        },
        json={
            "event_type": "retrain",
            "client_payload": {"reason": "; ".join(reason)},
        },
        timeout=10,
    )
    response.raise_for_status()


def _drift():
    from churn.monitoring.drift import run

    return run()


def _performance():
    from churn.monitoring.performance import run

    return run()


def _publish(ti):
    from churn.monitoring.exporter import push_monitoring_metrics

    pushed = push_monitoring_metrics(
        ti.xcom_pull(task_ids="compute_drift"), ti.xcom_pull(task_ids="compute_performance")
    )
    return {"pushed": pushed}


def _decide(ti):
    drift = ti.xcom_pull(task_ids="compute_drift") or {}
    perf = ti.xcom_pull(task_ids="compute_performance") or {}
    reasons = []
    if drift.get("drift_detected"):
        reasons.append(f"data drift share={drift['data_drift']['drift_share']:.2f}")
    if perf.get("degraded"):
        reasons.append(f"live f1={perf['metrics']['f1']}")
    if not reasons:
        return "no_retraining"

    last = Variable.get(LAST_TRIGGER_VAR, default_var=None)
    if last and datetime.fromisoformat(last) > datetime.utcnow() - COOLDOWN:
        ti.xcom_push(key="reasons", value=reasons + ["cooldown active"])
        return "no_retraining"
    ti.xcom_push(key="reasons", value=reasons)
    _dispatch_retraining(reasons)
    Variable.set(LAST_TRIGGER_VAR, datetime.utcnow().isoformat())
    return "trigger_retraining"


with DAG(
    dag_id="churn_monitoring",
    description="Drift & live-performance monitoring; triggers retraining when needed",
    default_args={**DEFAULT_ARGS, "execution_timeout": timedelta(minutes=15)},
    start_date=datetime(2026, 1, 1),
    schedule="@hourly",
    catchup=False,
    max_active_runs=1,
    tags=["churn", "monitoring", "ct"],
) as dag:
    compute_drift = PythonOperator(task_id="compute_drift", python_callable=_drift)
    compute_performance = PythonOperator(
        task_id="compute_performance", python_callable=_performance
    )
    publish_metrics = PythonOperator(task_id="publish_metrics", python_callable=_publish)
    decide_retraining = BranchPythonOperator(task_id="decide_retraining", python_callable=_decide)
    trigger_retraining = TriggerDagRunOperator(
        task_id="trigger_retraining",
        trigger_dag_id="churn_training_pipeline",
        conf={"reason": "{{ ti.xcom_pull(task_ids='decide_retraining', key='reasons') }}"},
    )
    no_retraining = EmptyOperator(task_id="no_retraining")

    [compute_drift, compute_performance] >> publish_metrics >> decide_retraining
    decide_retraining >> [trigger_retraining, no_retraining]
