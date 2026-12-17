"""Tests for the monitoring DAG retraining decision."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock

import pytest

pytest.importorskip("airflow.models")
from airflow.models import DagBag, Variable  # noqa: E402

DAG_FOLDER = Path(__file__).resolve().parents[2] / "airflow" / "dags"


@pytest.fixture
def decide_retraining(monkeypatch):
    monkeypatch.setattr(Variable, "get", lambda *args, **kwargs: None)
    monkeypatch.setattr(Variable, "set", lambda *args, **kwargs: None)
    dag = DagBag(dag_folder=str(DAG_FOLDER), include_examples=False).get_dag("churn_monitoring")
    return dag.get_task("decide_retraining").python_callable


def test_dispatches_retraining_to_github(decide_retraining, monkeypatch):
    import requests

    monkeypatch.setenv("GITHUB_REPO", "owner/churn")
    monkeypatch.setenv("GITHUB_DISPATCH_TOKEN", "test-token")
    response = Mock()
    post = Mock(return_value=response)
    monkeypatch.setattr(requests, "post", post)
    ti = Mock()
    ti.xcom_pull.side_effect = [
        {"drift_detected": True, "data_drift": {"drift_share": 0.4}},
        {"degraded": False},
    ]

    assert decide_retraining(ti) == "trigger_retraining"

    post.assert_called_once_with(
        "https://api.github.com/repos/owner/churn/dispatches",
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": "Bearer test-token",
            "X-GitHub-Api-Version": "2022-11-28",
        },
        json={
            "event_type": "retrain",
            "client_payload": {"reason": "data drift share=0.40"},
        },
        timeout=10,
    )
    response.raise_for_status.assert_called_once_with()


def test_skips_github_dispatch_without_credentials(decide_retraining, monkeypatch):
    import requests

    monkeypatch.delenv("GITHUB_REPO", raising=False)
    monkeypatch.delenv("GITHUB_DISPATCH_TOKEN", raising=False)
    post = Mock()
    monkeypatch.setattr(requests, "post", post)
    ti = Mock()
    ti.xcom_pull.side_effect = [
        {"drift_detected": True, "data_drift": {"drift_share": 0.4}},
        {"degraded": False},
    ]

    assert decide_retraining(ti) == "trigger_retraining"
    post.assert_not_called()
