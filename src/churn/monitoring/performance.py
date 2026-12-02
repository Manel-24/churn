"""Live model quality: join served predictions with ground-truth feedback.

In a churn use-case the true label is only known later (the customer leaves or
renews). The API exposes ``POST /feedback`` to record it; this module joins the
two logs on ``request_id`` to compute production metrics (concept drift signal).
"""

from __future__ import annotations

import json

import pandas as pd

from churn.config import load_params, resolve
from churn.logging_utils import get_logger, log_event
from churn.models.metrics import classification_metrics
from churn.monitoring.drift import load_prediction_log

logger = get_logger(__name__)


def load_feedback(path) -> pd.DataFrame:
    path = resolve(path)
    if not path.exists():
        return pd.DataFrame(columns=["request_id", "actual"])
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return pd.DataFrame(rows)


def run(threshold: float | None = None) -> dict:
    params = load_params()
    mcfg = params["monitoring"]
    threshold = threshold if threshold is not None else params["evaluate"]["threshold"]
    preds = load_prediction_log(mcfg["predictions_log"])
    feedback = load_feedback(mcfg["feedback_log"])
    if preds.empty or feedback.empty:
        return {"status": "skipped", "reason": "no labelled predictions yet", "n_labelled": 0}

    joined = preds.merge(
        feedback.drop_duplicates("request_id", keep="last")[["request_id", "actual"]],
        on="request_id",
    )
    if len(joined) < 20:
        return {
            "status": "skipped",
            "reason": "fewer than 20 labelled predictions",
            "n_labelled": int(len(joined)),
        }

    metrics = classification_metrics(joined["actual"], joined["probability"], threshold)
    result = {
        "status": "ok",
        "n_labelled": int(len(joined)),
        "metrics": metrics,
        "degraded": metrics["f1"] < mcfg["min_production_f1"],
    }
    log_event(logger, "live performance computed", n_labelled=result["n_labelled"], **metrics)
    return result


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
