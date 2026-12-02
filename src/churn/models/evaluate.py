"""Hold-out evaluation of the selected model + quality gate.

Writes ``metrics/scores.json`` (DVC metric, diffable with ``dvc metrics diff``),
diagnostic plots in ``reports/figures`` and attaches everything to the MLflow
run of the selected model.
"""

from __future__ import annotations

import argparse
import json
import sys

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
)

from churn.config import load_params, resolve  # noqa: E402
from churn.logging_utils import get_logger, log_event  # noqa: E402
from churn.models.metrics import classification_metrics  # noqa: E402
from churn.models.tracking import setup_mlflow  # noqa: E402
from churn.models.train import load_split  # noqa: E402

logger = get_logger(__name__)


def quality_gate(metrics: dict, gate: dict) -> tuple[bool, list[str]]:
    failures = []
    for key, minimum in gate.items():
        metric = key.removeprefix("min_")
        if metrics.get(metric, 0.0) < minimum:
            failures.append(f"{metric}={metrics.get(metric)} < {minimum}")
    return not failures, failures


def _feature_importance(model) -> pd.DataFrame | None:
    est = model.named_steps["model"]
    names = model.named_steps["features"].named_steps["columns"].get_feature_names_out()
    if hasattr(est, "feature_importances_"):
        values = est.feature_importances_
    elif hasattr(est, "coef_"):
        values = np.abs(est.coef_[0])
    else:
        return None
    return (
        pd.DataFrame({"feature": names, "importance": values})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


def save_plots(model, X_test, y_test, proba, threshold, fig_dir) -> list:  # noqa: N803
    fig_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_test, (proba >= threshold).astype(int), display_labels=["stay", "churn"], ax=ax
    )
    ax.set_title("Confusion matrix (test)")
    paths.append(fig_dir / "confusion_matrix.png")
    fig.savefig(paths[-1], bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4))
    RocCurveDisplay.from_predictions(y_test, proba, ax=ax)
    ax.set_title("ROC curve (test)")
    paths.append(fig_dir / "roc_curve.png")
    fig.savefig(paths[-1], bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4))
    PrecisionRecallDisplay.from_predictions(y_test, proba, ax=ax)
    ax.set_title("Precision-Recall (test)")
    paths.append(fig_dir / "pr_curve.png")
    fig.savefig(paths[-1], bbox_inches="tight")
    plt.close(fig)

    fi = _feature_importance(model)
    if fi is not None:
        top = fi.head(15).iloc[::-1]
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.barh(top["feature"], top["importance"], color="#4C72B0")
        ax.set_title("Top 15 features")
        paths.append(fig_dir / "feature_importance.png")
        fig.savefig(paths[-1], bbox_inches="tight")
        plt.close(fig)
        fi.to_csv(fig_dir.parent / "feature_importance.csv", index=False)
    return paths


def run(strict: bool = False) -> dict:
    params = load_params()
    ecfg = params["evaluate"]
    meta = json.loads(resolve("models/model_meta.json").read_text())
    model = joblib.load(resolve("models/model.joblib"))
    _, _, X_test, y_test = load_split(params)

    proba = model.predict_proba(X_test)[:, 1]
    metrics = classification_metrics(y_test, proba, ecfg["threshold"])
    passed, failures = quality_gate(metrics, ecfg["quality_gate"])
    scores = {
        **metrics,
        "model_type": meta["model_type"],
        "quality_gate_passed": passed,
        "quality_gate_failures": failures,
    }
    resolve("metrics").mkdir(exist_ok=True)
    resolve("metrics/scores.json").write_text(json.dumps(scores, indent=2))
    plots = save_plots(model, X_test, y_test, proba, ecfg["threshold"], resolve("reports/figures"))
    # reference distribution of served probabilities, used for prediction-drift detection
    pd.DataFrame({"probability": proba}).to_csv(
        resolve("reports/reference_predictions.csv"), index=False
    )

    setup_mlflow(params["mlflow"]["experiment_name"])
    with mlflow.start_run(run_id=meta["run_id"]):
        mlflow.log_metrics({f"holdout_{k}": v for k, v in metrics.items()})
        mlflow.set_tag("quality_gate", "passed" if passed else "failed")
        for p in plots:
            mlflow.log_artifact(str(p), artifact_path="evaluation")

    log_event(logger, "model evaluated", **metrics, quality_gate=passed, failures=failures)
    if strict and not passed:
        sys.exit(f"Quality gate failed: {failures}")
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strict", action="store_true", help="exit 1 if the quality gate fails")
    run(parser.parse_args().strict)
