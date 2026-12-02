"""DAG 2 - (re)training, registration, promotion and deployment of the model.

validate_data -> preprocess -> train -> evaluate -> quality_gate
   quality_gate --(passed)--> register_model -> promote_model -> reload_production_api
          -> smoke_test_production --(failed)--> rollback_model
   quality_gate --(failed)--> notify_rejection

Triggered weekly, by the ingestion DAG (new data) or by the monitoring DAG
(drift / performance degradation) -> Continuous Training.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from churn_dag_utils import API_PROD_URL, DEFAULT_ARGS

from airflow import DAG
from airflow.exceptions import AirflowFailException, AirflowSkipException
from airflow.operators.empty import EmptyOperator
from airflow.operators.python import BranchPythonOperator, PythonOperator
from airflow.utils.trigger_rule import TriggerRule


def _validate():
    from churn.data.validate import DataValidationError, run

    try:
        return run()
    except DataValidationError as exc:
        raise AirflowFailException(f"invalid training data: {exc}") from exc


def _preprocess():
    from churn.data.preprocess import run

    return run()


def _train():
    from churn.models.train import run

    return run()


def _evaluate():
    from churn.models.evaluate import run

    scores = run()
    return {k: scores[k] for k in ("roc_auc", "f1", "recall", "quality_gate_passed")}


def _quality_gate(ti):
    scores = ti.xcom_pull(task_ids="evaluate")
    return "register_model" if scores["quality_gate_passed"] else "notify_rejection"


def _register():
    from churn.models.registry import register

    return register()


def _promote():
    from churn.models.registry import promote

    return promote()


def _reload_api(ti):
    import requests

    decision = ti.xcom_pull(task_ids="promote_model")
    if not decision or not decision.get("promoted"):
        raise AirflowSkipException("challenger not promoted - production API unchanged")
    resp = requests.post(f"{API_PROD_URL}/admin/reload", timeout=30)
    resp.raise_for_status()  # API down -> exception -> retried with backoff
    return resp.json()


def _smoke_test(ti):
    import requests

    payload = {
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
    resp = requests.post(f"{API_PROD_URL}/predict", json=payload, timeout=10)
    resp.raise_for_status()
    body = resp.json()
    expected = ti.xcom_pull(task_ids="promote_model")["challenger_version"]
    if not 0.0 <= body["churn_probability"] <= 1.0:
        raise AirflowFailException(f"invalid probability {body}")
    if not body["model_version"].endswith(f":v{expected}"):
        raise AirflowFailException(f"API serves {body['model_version']}, expected v{expected}")
    return body


def _rollback():
    import requests

    from churn.models.registry import rollback

    result = rollback()
    requests.post(f"{API_PROD_URL}/admin/reload", timeout=30).raise_for_status()
    return result


def _notify_rejection(ti):
    import logging

    logging.getLogger("churn.airflow").warning(
        "MODEL REJECTED by quality gate: %s", ti.xcom_pull(task_ids="evaluate")
    )


with DAG(
    dag_id="churn_training_pipeline",
    description="Train, evaluate, register, promote and deploy the churn model",
    default_args=DEFAULT_ARGS,
    start_date=datetime(2026, 1, 1),
    schedule="@weekly",
    catchup=False,
    max_active_runs=1,  # never two trainings writing the same artefacts
    dagrun_timeout=timedelta(hours=2),
    tags=["churn", "training", "ct"],
) as dag:
    validate_data = PythonOperator(task_id="validate_data", python_callable=_validate, retries=0)
    preprocess = PythonOperator(task_id="preprocess", python_callable=_preprocess)
    train = PythonOperator(
        task_id="train", python_callable=_train, execution_timeout=timedelta(minutes=45)
    )
    evaluate = PythonOperator(task_id="evaluate", python_callable=_evaluate)
    quality_gate = BranchPythonOperator(task_id="quality_gate", python_callable=_quality_gate)
    register_model = PythonOperator(task_id="register_model", python_callable=_register, retries=3)
    promote_model = PythonOperator(task_id="promote_model", python_callable=_promote, retries=3)
    reload_production_api = PythonOperator(
        task_id="reload_production_api", python_callable=_reload_api, retries=5
    )
    smoke_test_production = PythonOperator(
        task_id="smoke_test_production", python_callable=_smoke_test, retries=2
    )
    rollback_model = PythonOperator(
        task_id="rollback_model",
        python_callable=_rollback,
        trigger_rule=TriggerRule.ONE_FAILED,  # only runs if the deployment check failed
        retries=3,
    )
    notify_rejection = PythonOperator(task_id="notify_rejection", python_callable=_notify_rejection)
    end = EmptyOperator(task_id="end", trigger_rule=TriggerRule.NONE_FAILED_MIN_ONE_SUCCESS)

    validate_data >> preprocess >> train >> evaluate >> quality_gate
    quality_gate >> register_model >> promote_model >> reload_production_api
    reload_production_api >> smoke_test_production >> end
    [reload_production_api, smoke_test_production] >> rollback_model
    quality_gate >> notify_rejection >> end
