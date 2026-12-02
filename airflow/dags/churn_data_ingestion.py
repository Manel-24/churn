"""DAG 1 - ingestion of new customer batches.

wait_for_new_batch -> validate_batch -> ingest_batch -> version_dataset -> trigger_training

A new labelled batch is a CSV dropped in ``data/incoming/`` (by a CRM export,
or ``scripts/simulate_new_data.py`` for the demo).
"""

from __future__ import annotations

from datetime import datetime, timedelta

from churn_dag_utils import DEFAULT_ARGS, PROJECT_ROOT

from airflow import DAG
from airflow.exceptions import AirflowFailException
from airflow.operators.bash import BashOperator
from airflow.operators.python import PythonOperator
from airflow.operators.trigger_dagrun import TriggerDagRunOperator
from airflow.sensors.python import PythonSensor


def _has_new_batch() -> bool:
    from churn.data.ingest import list_incoming

    return bool(list_incoming())


def _validate_batch() -> dict:
    import shutil
    from pathlib import Path

    import pandas as pd

    from churn.config import load_params, resolve
    from churn.data.ingest import list_incoming
    from churn.data.validate import validate_dataframe

    params = load_params()
    # a batch can legitimately be small: relax the row-count rule only
    relaxed = {**params, "validation": {**params["validation"], "min_rows": 1}}
    batches = list_incoming()
    report = validate_dataframe(pd.concat([pd.read_csv(b) for b in batches]), relaxed)
    if not report["success"]:
        quarantine = resolve("data/quarantine")
        quarantine.mkdir(parents=True, exist_ok=True)
        for b in batches:
            shutil.move(str(b), quarantine / Path(b).name)
        # deterministic failure: bad data will not become good with a retry
        raise AirflowFailException(f"batch rejected and quarantined: {report['errors']}")
    return {"batches": [Path(b).name for b in batches], "warnings": report["warnings"]}


def _ingest() -> dict:
    from churn.data.ingest import ingest_batches

    return ingest_batches()


with DAG(
    dag_id="churn_data_ingestion",
    description="Validate and ingest new labelled customer batches, then trigger retraining",
    default_args=DEFAULT_ARGS,
    start_date=datetime(2026, 1, 1),
    schedule="@hourly",
    catchup=False,
    max_active_runs=1,
    tags=["churn", "data"],
) as dag:
    wait_for_new_batch = PythonSensor(
        task_id="wait_for_new_batch",
        python_callable=_has_new_batch,
        mode="reschedule",  # frees the worker slot between pokes
        poke_interval=60,
        timeout=timedelta(minutes=50).total_seconds(),
        soft_fail=True,  # no data this hour -> run is "skipped", not failed
    )
    validate_batch = PythonOperator(
        task_id="validate_batch", python_callable=_validate_batch, retries=0
    )
    ingest_batch = PythonOperator(task_id="ingest_batch", python_callable=_ingest)
    version_dataset = BashOperator(
        task_id="version_dataset",
        # DVC snapshot of the new raw dataset + push to the DVC remote.
        # git metadata (the .dvc pointer) is committed by the CT workflow / developer.
        bash_command=(
            f"cd {PROJECT_ROOT} && git config --global --add safe.directory {PROJECT_ROOT} && "
            "dvc add data/raw/telco_churn.csv && dvc push data/raw/telco_churn.csv.dvc && "
            "cat data/raw/telco_churn.csv.dvc"
        ),
        retries=3,
    )
    trigger_training = TriggerDagRunOperator(
        task_id="trigger_training",
        trigger_dag_id="churn_training_pipeline",
        conf={"reason": "new_data", "ingestion": "{{ ti.xcom_pull(task_ids='ingest_batch') }}"},
        wait_for_completion=False,
    )

    wait_for_new_batch >> validate_batch >> ingest_batch >> version_dataset >> trigger_training
