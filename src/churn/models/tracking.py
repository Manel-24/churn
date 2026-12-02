"""MLflow configuration helpers."""

from __future__ import annotations

import os
import subprocess

import mlflow

from churn.config import project_root


def tracking_uri() -> str:
    """Remote server if configured (docker compose / CI secret), else local SQLite store.

    SQLite (and not the plain ./mlruns file store) is used locally so the Model
    Registry with aliases works even without the tracking server.
    """
    return os.getenv("MLFLOW_TRACKING_URI") or f"sqlite:///{project_root() / 'mlflow.db'}"


def setup_mlflow(experiment_name: str) -> str:
    uri = tracking_uri()
    mlflow.set_tracking_uri(uri)
    if mlflow.get_experiment_by_name(experiment_name) is None:
        artifact_location = None
        if uri.startswith("sqlite"):
            artifact_location = (project_root() / "mlruns").as_uri()
        mlflow.create_experiment(experiment_name, artifact_location=artifact_location)
    mlflow.set_experiment(experiment_name)
    return uri


def git_commit() -> str:
    if os.getenv("GITHUB_SHA"):
        return os.environ["GITHUB_SHA"]
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=project_root(), stderr=subprocess.DEVNULL
            )
            .decode()
            .strip()
        )
    except Exception:  # noqa: BLE001 - not a git checkout (e.g. inside a container)
        return "unknown"
