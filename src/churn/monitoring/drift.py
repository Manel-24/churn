"""Data & prediction drift detection with Evidently.

* data drift       : per-feature statistical tests (KS / chi2 / Wasserstein... chosen
                     automatically by Evidently) between the training reference and the
                     features received by the production API.
* prediction drift : KS test between the churn probabilities served in production and
                     the probabilities of the model on the hold-out set.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from scipy.stats import ks_2samp

from churn.config import load_params, resolve
from churn.data.preprocess import feature_columns
from churn.logging_utils import get_logger, log_event

logger = get_logger(__name__)


def load_prediction_log(path: str | Path, window: int | None = None) -> pd.DataFrame:
    """Read the JSONL prediction log written by the API into a flat DataFrame."""
    path = resolve(path)
    if not path.exists():
        return pd.DataFrame()
    records = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                logger.warning("skipping corrupted log line")
                continue
            flat = {k: v for k, v in rec.items() if k != "features"}
            flat.update(rec.get("features", {}))
            records.append(flat)
    df = pd.DataFrame(records)
    if window and len(df) > window:
        df = df.tail(window).reset_index(drop=True)
    return df


def _parse_evidently(result: dict) -> dict:
    summary = {
        "dataset_drift": False,
        "drift_share": 0.0,
        "n_drifted": 0,
        "n_features": 0,
        "features": {},
    }
    for metric in result.get("metrics", []):
        name, res = metric.get("metric"), metric.get("result", {})
        if name == "DatasetDriftMetric":
            summary.update(
                dataset_drift=bool(res.get("dataset_drift")),
                drift_share=float(res.get("share_of_drifted_columns", 0.0)),
                n_drifted=int(res.get("number_of_drifted_columns", 0)),
                n_features=int(res.get("number_of_columns", 0)),
            )
        elif name == "DataDriftTable":
            for col, info in res.get("drift_by_columns", {}).items():
                summary["features"][col] = {
                    "drift_detected": bool(info.get("drift_detected")),
                    "score": float(info.get("drift_score", 0.0)),
                    "test": info.get("stattest_name"),
                }
    return summary


def compute_data_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    drift_share: float,
    html_path: Path | None = None,
) -> dict:
    from evidently.metric_preset import DataDriftPreset
    from evidently.report import Report

    cols = [c for c in reference.columns if c in current.columns]
    ref, cur = reference[cols].copy(), current[cols].copy()
    for frame in (ref, cur):
        frame["TotalCharges"] = pd.to_numeric(frame.get("TotalCharges"), errors="coerce")
    report = Report(metrics=[DataDriftPreset(drift_share=drift_share)])
    report.run(reference_data=ref, current_data=cur)
    if html_path is not None:
        html_path.parent.mkdir(parents=True, exist_ok=True)
        report.save_html(str(html_path))
    return _parse_evidently(report.as_dict())


def compute_prediction_drift(reference_proba, current_proba, alpha: float = 0.05) -> dict:
    stat, pvalue = ks_2samp(reference_proba, current_proba)
    return {
        "ks_statistic": round(float(stat), 4),
        "p_value": float(pvalue),
        "drift_detected": bool(pvalue < alpha),
        "reference_mean_proba": round(float(pd.Series(reference_proba).mean()), 4),
        "current_mean_proba": round(float(pd.Series(current_proba).mean()), 4),
    }


def run(window: int | None = 1000) -> dict:
    params = load_params()
    mcfg = params["monitoring"]
    current = load_prediction_log(mcfg["predictions_log"], window)
    if len(current) < mcfg["min_samples"]:
        result = {
            "status": "skipped",
            "reason": f"only {len(current)} predictions logged",
            "n_samples": int(len(current)),
        }
        log_event(logger, "drift skipped", **result)
        return result

    reference = pd.read_csv(resolve(mcfg["reference_path"]))[feature_columns(params)]
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    html = resolve(mcfg["reports_dir"]) / f"data_drift_{stamp}.html"
    data_drift = compute_data_drift(reference, current, mcfg["drift_share_threshold"], html)

    pred_drift = None
    ref_pred_path = resolve("reports/reference_predictions.csv")
    if ref_pred_path.exists() and "probability" in current.columns:
        ref_proba = pd.read_csv(ref_pred_path)["probability"]
        pred_drift = compute_prediction_drift(ref_proba, current["probability"].astype(float))

    result = {
        "status": "ok",
        "n_samples": int(len(current)),
        "data_drift": data_drift,
        "prediction_drift": pred_drift,
        "report_html": str(html),
        "drift_detected": data_drift["drift_share"] > mcfg["drift_share_threshold"],
    }
    out = resolve(mcfg["reports_dir"]) / "latest_drift.json"
    out.write_text(json.dumps(result, indent=2))
    log_event(
        logger,
        "drift computed",
        n_samples=result["n_samples"],
        drift_share=data_drift["drift_share"],
        drift_detected=result["drift_detected"],
    )
    return result


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
