"""MLflow Model Registry lifecycle: register -> staging -> production (+ rollback).

Aliases are used instead of the deprecated stages:

* ``@staging``             newest model that passed the quality gate
* ``@production``          model served by the production API
* ``@previous_production`` last production model, target of a rollback

Promotion is a *champion / challenger* comparison: both models are re-scored on
the current hold-out set so the comparison is fair even when data has changed.

CLI::

    python -m churn.models.registry register
    python -m churn.models.registry promote
    python -m churn.models.registry rollback
    python -m churn.models.registry status
"""

from __future__ import annotations

import argparse
import json

import mlflow
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from churn.config import load_params, resolve
from churn.logging_utils import get_logger, log_event
from churn.models.metrics import classification_metrics
from churn.models.tracking import git_commit, setup_mlflow
from churn.models.train import load_split

logger = get_logger(__name__)

STAGING, PRODUCTION, PREVIOUS = "staging", "production", "previous_production"


class QualityGateError(RuntimeError):
    """The candidate model does not meet the minimum quality bar."""


def _client(params: dict) -> MlflowClient:
    setup_mlflow(params["mlflow"]["experiment_name"])
    return MlflowClient()


def _version_by_alias(client: MlflowClient, name: str, alias: str):
    try:
        return client.get_model_version_by_alias(name, alias)
    except MlflowException:
        return None


def register() -> dict:
    """Register the model selected by the last training run and tag it ``@staging``."""
    params = load_params()
    name = params["mlflow"]["registered_model_name"]
    meta = json.loads(resolve("models/model_meta.json").read_text())
    scores = json.loads(resolve("metrics/scores.json").read_text())
    if not scores.get("quality_gate_passed"):
        raise QualityGateError(f"model not registered: {scores.get('quality_gate_failures')}")

    client = _client(params)
    mv = mlflow.register_model(f"runs:/{meta['run_id']}/model", name)
    client.update_registered_model(
        name, description="Telco customer churn classifier (binary, probability of churn)."
    )
    tags = {
        "model_type": meta["model_type"],
        "data_md5": meta["data_md5"],
        "git_commit": git_commit(),
        "holdout_roc_auc": scores["roc_auc"],
        "holdout_f1": scores["f1"],
        "validation_status": "passed",
    }
    for k, v in tags.items():
        client.set_model_version_tag(name, mv.version, k, str(v))
    client.update_model_version(
        name,
        mv.version,
        description=f"{meta['model_type']} - ROC-AUC {scores['roc_auc']} / F1 {scores['f1']}",
    )
    client.set_registered_model_alias(name, STAGING, mv.version)
    result = {"name": name, "version": mv.version, "alias": STAGING, **tags}
    log_event(logger, "model registered", **result)
    return result


def _score_alias(name: str, alias: str, params: dict) -> dict:
    model = mlflow.sklearn.load_model(f"models:/{name}@{alias}")
    _, _, X_test, y_test = load_split(params)
    proba = model.predict_proba(X_test)[:, 1]
    return classification_metrics(y_test, proba, params["evaluate"]["threshold"])


def promote(force: bool = False) -> dict:
    """Promote ``@staging`` to ``@production`` if it beats the current champion."""
    params = load_params()
    mcfg = params["mlflow"]
    name, metric = mcfg["registered_model_name"], mcfg["promotion_metric"]
    client = _client(params)

    challenger = _version_by_alias(client, name, STAGING)
    if challenger is None:
        raise RuntimeError("no model with alias @staging - run `register` first")
    champion = _version_by_alias(client, name, PRODUCTION)

    challenger_score = _score_alias(name, STAGING, params)[metric]
    decision = {
        "challenger_version": challenger.version,
        "challenger_score": challenger_score,
        "metric": metric,
    }
    if champion is not None and champion.version == challenger.version:
        decision.update(promoted=False, reason="challenger is already in production")
        log_event(logger, "promotion skipped", **decision)
        return decision

    if champion is None:
        promote_it, reason = True, "no production model yet"
    else:
        champion_score = _score_alias(name, PRODUCTION, params)[metric]
        decision.update(champion_version=champion.version, champion_score=champion_score)
        # strictly better: retraining on unchanged data yields a tie and must not redeploy
        promote_it = force or challenger_score > champion_score + mcfg["min_improvement"]
        reason = (
            "forced"
            if force
            else f"challenger {challenger_score} vs champion {champion_score} "
            f"(min improvement {mcfg['min_improvement']})"
        )

    if promote_it:
        if champion is not None:
            client.set_registered_model_alias(name, PREVIOUS, champion.version)
            client.set_model_version_tag(name, champion.version, "status", "archived")
        client.set_registered_model_alias(name, PRODUCTION, challenger.version)
        client.set_model_version_tag(name, challenger.version, "status", "production")
    else:
        client.set_model_version_tag(name, challenger.version, "status", "rejected")
    decision.update(promoted=promote_it, reason=reason)
    log_event(logger, "promotion decision", **decision)
    return decision


def rollback() -> dict:
    """Point ``@production`` back to ``@previous_production``."""
    params = load_params()
    name = params["mlflow"]["registered_model_name"]
    client = _client(params)
    previous = _version_by_alias(client, name, PREVIOUS)
    current = _version_by_alias(client, name, PRODUCTION)
    if previous is None:
        raise RuntimeError("nothing to roll back to (no @previous_production alias)")
    client.set_registered_model_alias(name, PRODUCTION, previous.version)
    client.set_model_version_tag(name, previous.version, "status", "production")
    if current is not None:
        client.set_registered_model_alias(name, PREVIOUS, current.version)
        client.set_model_version_tag(name, current.version, "status", "rolled_back")
    result = {
        "production_version": previous.version,
        "rolled_back_version": current.version if current else None,
    }
    log_event(logger, "model rolled back", **result)
    return result


def status() -> dict:
    params = load_params()
    name = params["mlflow"]["registered_model_name"]
    client = _client(params)
    out = {}
    for alias in (STAGING, PRODUCTION, PREVIOUS):
        mv = _version_by_alias(client, name, alias)
        out[alias] = mv.version if mv else None
    out["versions"] = [
        {
            "version": v.version,
            "status": v.tags.get("status"),
            "model_type": v.tags.get("model_type"),
        }
        for v in client.search_model_versions(f"name='{name}'")
    ]
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("action", choices=["register", "promote", "rollback", "status"])
    parser.add_argument("--force", action="store_true", help="promote even if not better")
    args = parser.parse_args()
    actions = {
        "register": register,
        "promote": lambda: promote(args.force),
        "rollback": rollback,
        "status": status,
    }
    print(json.dumps(actions[args.action](), indent=2, default=str))
