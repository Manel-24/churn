"""Model training with MLflow experiment tracking.

For every candidate algorithm listed in ``params.yaml -> train.candidates``:
  1. stratified K-fold cross-validation on the training set,
  2. fit on the full training set,
  3. score on the hold-out test set,
  4. log params / metrics / model (+ signature) to a nested MLflow run.

The candidate with the best CV ``selection_metric`` is saved locally
(``models/model.joblib``) for the DVC pipeline and its MLflow run id is
written to ``models/model_meta.json`` so ``evaluate`` / ``register`` can attach
to it.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

import joblib
import mlflow
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from churn.config import load_params, resolve
from churn.data.ingest import file_md5
from churn.data.preprocess import feature_columns
from churn.features.build_features import build_preprocessor
from churn.logging_utils import get_logger, log_event
from churn.models.metrics import classification_metrics
from churn.models.tracking import git_commit, setup_mlflow

logger = get_logger(__name__)

MODEL_FACTORY = {
    "logistic_regression": LogisticRegression,
    "random_forest": RandomForestClassifier,
    "gradient_boosting": GradientBoostingClassifier,
}
CV_SCORING = ["roc_auc", "f1", "precision", "recall", "accuracy"]


def build_model(name: str, params: dict, overrides: dict | None = None) -> Pipeline:
    if name not in MODEL_FACTORY:
        raise ValueError(f"unknown model '{name}', choose from {sorted(MODEL_FACTORY)}")
    hyper = dict(params["train"]["models"].get(name, {}))
    hyper.update(overrides or {})
    estimator = MODEL_FACTORY[name](random_state=params["data"]["random_state"], **hyper)
    return Pipeline([("features", build_preprocessor(params)), ("model", estimator)])


def load_split(params: dict) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    folder = resolve(params["data"]["processed_dir"])
    target = params["data"]["target"]
    cols = feature_columns(params)
    train = pd.read_csv(folder / "train.csv")
    test = pd.read_csv(folder / "test.csv")
    return train[cols], train[target], test[cols], test[target]


def train_candidate(
    name: str,
    params: dict,
    X_train: pd.DataFrame,  # noqa: N803
    y_train: pd.Series,
    X_test: pd.DataFrame,  # noqa: N803
    y_test: pd.Series,
    overrides: dict | None = None,
) -> dict:
    """Train + log one candidate inside the currently active MLflow run."""
    tcfg = params["train"]
    model = build_model(name, params, overrides)
    cv = StratifiedKFold(
        n_splits=tcfg["cv_folds"], shuffle=True, random_state=params["data"]["random_state"]
    )
    scores = cross_validate(model, X_train, y_train, cv=cv, scoring=CV_SCORING, n_jobs=1)
    cv_metrics = {}
    for metric in CV_SCORING:
        values = scores[f"test_{metric}"]
        cv_metrics[f"cv_{metric}_mean"] = round(float(np.mean(values)), 4)
        cv_metrics[f"cv_{metric}_std"] = round(float(np.std(values)), 4)

    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    test_metrics = {
        f"test_{k}": v
        for k, v in classification_metrics(y_test, proba, params["evaluate"]["threshold"]).items()
    }

    hyper = model.named_steps["model"].get_params()
    mlflow.log_params({"model_type": name, **{f"hp_{k}": v for k, v in hyper.items()}})
    mlflow.log_params(
        {"cv_folds": tcfg["cv_folds"], "engineered_features": params["features"]["engineered"]}
    )
    mlflow.log_metrics(
        {**cv_metrics, **test_metrics, "fit_time_mean": float(np.mean(scores["fit_time"]))}
    )
    mlflow.set_tag("model_type", name)

    example = X_train.head(5)
    signature = infer_signature(example, model.predict_proba(example)[:, 1])
    mlflow.sklearn.log_model(
        model,
        artifact_path="model",
        signature=signature,
        input_example=example,
        pip_requirements=["scikit-learn==1.5.2", "pandas==2.2.3", "numpy==1.26.4"],
    )
    log_event(logger, "candidate trained", model=name, **cv_metrics, **test_metrics)
    return {"model": model, "cv": cv_metrics, "test": test_metrics}


def run() -> dict:
    params = load_params()
    tcfg, mcfg = params["train"], params["mlflow"]
    setup_mlflow(mcfg["experiment_name"])
    X_train, y_train, X_test, y_test = load_split(params)
    data_md5 = file_md5(resolve(params["data"]["raw_path"]))
    select_key = f"cv_{tcfg['selection_metric']}_mean"

    results: dict[str, dict] = {}
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    with mlflow.start_run(run_name=f"training-{stamp}") as parent:
        mlflow.set_tags({"pipeline": "dvc-train", "git_commit": git_commit(), "data_md5": data_md5})
        train_df = pd.concat([X_train, y_train], axis=1)
        mlflow.log_input(
            mlflow.data.from_pandas(
                train_df,
                source=str(params["data"]["raw_path"]),
                name=f"telco-train-{data_md5[:8]}",
                targets=params["data"]["target"],
            ),
            context="training",
        )
        mlflow.log_params(
            {
                "n_train": len(X_train),
                "n_test": len(X_test),
                "selection_metric": tcfg["selection_metric"],
            }
        )
        for name in tcfg["candidates"]:
            with mlflow.start_run(run_name=name, nested=True) as child:
                mlflow.set_tags({"git_commit": git_commit(), "data_md5": data_md5})
                res = train_candidate(name, params, X_train, y_train, X_test, y_test)
                res["run_id"] = child.info.run_id
                results[name] = res

        best_name = max(results, key=lambda n: results[n]["cv"][select_key])
        best = results[best_name]
        mlflow.set_tags({"best_model": best_name, "best_run_id": best["run_id"]})
        mlflow.log_metric(f"best_{select_key}", best["cv"][select_key])
        parent_id = parent.info.run_id

    models_dir = resolve("models")
    models_dir.mkdir(exist_ok=True)
    joblib.dump(best["model"], models_dir / "model.joblib")
    meta = {
        "model_type": best_name,
        "run_id": best["run_id"],
        "parent_run_id": parent_id,
        "selection_metric": select_key,
        "selection_score": best["cv"][select_key],
        "data_md5": data_md5,
        "trained_at": datetime.now(UTC).isoformat(),
    }
    (models_dir / "model_meta.json").write_text(json.dumps(meta, indent=2))

    metrics_dir = resolve("metrics")
    metrics_dir.mkdir(exist_ok=True)
    summary = {name: {**r["cv"], **r["test"]} for name, r in results.items()}
    (metrics_dir / "train_metrics.json").write_text(
        json.dumps({"best_model": best_name, "candidates": summary}, indent=2)
    )
    log_event(logger, "training finished", **meta)
    return meta


if __name__ == "__main__":
    run()
