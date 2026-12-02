"""Model loading strategy.

1. ``MODEL_URI`` (e.g. ``models:/churn-model@production``) from the MLflow
   Model Registry - the normal path in staging / production.
2. ``LOCAL_MODEL_PATH`` (joblib file produced by ``dvc repro``) - fallback used
   by CI smoke tests and when the registry is unreachable, so the service
   degrades gracefully instead of crashing.
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from pathlib import Path

import joblib

from churn.logging_utils import get_logger, log_event

logger = get_logger("api.model")


@dataclass
class LoadedModel:
    model: object
    version: str
    source: str


class ModelStore:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.current: LoadedModel | None = None

    @staticmethod
    def _from_registry(uri: str) -> LoadedModel:
        import mlflow
        from mlflow.tracking import MlflowClient

        model = mlflow.sklearn.load_model(uri)
        version = uri
        if uri.startswith("models:/") and "@" in uri:
            name, alias = uri.removeprefix("models:/").split("@", 1)
            mv = MlflowClient().get_model_version_by_alias(name, alias)
            version = f"{name}:v{mv.version}"
        return LoadedModel(model=model, version=version, source="registry")

    @staticmethod
    def _from_file(path: str) -> LoadedModel:
        p = Path(path)
        model = joblib.load(p)
        return LoadedModel(model=model, version=f"local:{p.name}", source="file")

    def load(self) -> LoadedModel | None:
        uri = os.getenv("MODEL_URI")
        local = os.getenv("LOCAL_MODEL_PATH", "models/model.joblib")
        errors = []
        candidate = None
        if uri:
            try:
                candidate = self._from_registry(uri)
            except Exception as exc:  # noqa: BLE001 - registry down / alias missing
                errors.append(f"registry: {exc}")
        if candidate is None and Path(local).exists():
            try:
                candidate = self._from_file(local)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"file: {exc}")
        if candidate is None:
            log_event(logger, "model load failed", errors=errors)
            return self.current  # keep serving the previous model if any
        with self._lock:
            self.current = candidate
        log_event(
            logger,
            "model loaded",
            version=candidate.version,
            source=candidate.source,
            fallback_errors=errors,
        )
        return candidate


store = ModelStore()
