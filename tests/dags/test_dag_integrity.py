"""Airflow DAG integrity: import errors, structure, error-handling configuration."""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("airflow.models")  # ./airflow (DAG folder) is only a namespace pkg
from airflow.models import DagBag  # noqa: E402

DAG_FOLDER = Path(__file__).resolve().parents[2] / "airflow" / "dags"


@pytest.fixture(scope="module")
def dagbag():
    return DagBag(dag_folder=str(DAG_FOLDER), include_examples=False)


def test_no_import_errors(dagbag):
    assert dagbag.import_errors == {}


def test_expected_dags(dagbag):
    assert {"churn_data_ingestion", "churn_training_pipeline", "churn_monitoring"} <= set(
        dagbag.dag_ids
    )


@pytest.mark.parametrize(
    "dag_id", ["churn_data_ingestion", "churn_training_pipeline", "churn_monitoring"]
)
def test_error_handling_defaults(dagbag, dag_id):
    dag = dagbag.get_dag(dag_id)
    assert dag.max_active_runs == 1 and not dag.catchup
    for task in dag.tasks:
        assert task.on_failure_callback is not None, task.task_id
        assert task.execution_timeout is not None, task.task_id


def test_training_dag_structure(dagbag):
    dag = dagbag.get_dag("churn_training_pipeline")
    order = ["validate_data", "preprocess", "train", "evaluate", "quality_gate"]
    for up, down in zip(order, order[1:], strict=False):
        assert down in dag.get_task(up).downstream_task_ids
    assert dag.get_task("rollback_model").trigger_rule == "one_failed"
    assert dag.get_task("validate_data").retries == 0  # bad data is not retried
