"""Drift detection and live-performance computation."""

from __future__ import annotations

import json

import numpy as np

from churn.data.preprocess import feature_columns
from churn.monitoring.drift import (
    compute_data_drift,
    compute_prediction_drift,
    load_prediction_log,
)
from tests.conftest import make_customers


def test_no_prediction_drift_on_same_distribution():
    rng = np.random.default_rng(0)
    res = compute_prediction_drift(rng.beta(2, 5, 2000), rng.beta(2, 5, 2000))
    assert not res["drift_detected"]


def test_prediction_drift_on_shifted_distribution():
    rng = np.random.default_rng(0)
    res = compute_prediction_drift(rng.beta(2, 5, 2000), rng.beta(5, 2, 2000))
    assert res["drift_detected"] and res["current_mean_proba"] > res["reference_mean_proba"]


def test_data_drift_detects_shift(params):
    cols = feature_columns(params)
    ref = make_customers(600, seed=1)[cols]
    same = make_customers(300, seed=2)[cols]
    shifted = same.copy()
    shifted["MonthlyCharges"] *= 2.5
    shifted["tenure"] = (shifted["tenure"] * 0.2).astype(int)
    shifted["Contract"] = "Month-to-month"
    shifted["InternetService"] = "Fiber optic"

    no_drift = compute_data_drift(ref, same, drift_share=0.3)
    drift = compute_data_drift(ref, shifted, drift_share=0.3)

    assert drift["drift_share"] > no_drift["drift_share"]
    assert drift["features"]["MonthlyCharges"]["drift_detected"]
    assert not no_drift["dataset_drift"]


def test_prediction_log_parsing_skips_corrupted_lines(tmp_path):
    log = tmp_path / "pred.jsonl"
    rec = {"request_id": "a", "probability": 0.3, "features": {"tenure": 3}}
    log.write_text(
        json.dumps(rec) + "\n{not json\n" + json.dumps({**rec, "request_id": "b"}) + "\n"
    )
    df = load_prediction_log(log)
    assert list(df["request_id"]) == ["a", "b"]
    assert "tenure" in df.columns


def test_missing_log_returns_empty(tmp_path):
    assert load_prediction_log(tmp_path / "nope.jsonl").empty
