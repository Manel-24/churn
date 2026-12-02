"""Model components: factory, training behaviour, metrics, quality gate."""

from __future__ import annotations

import numpy as np
import pytest

from churn.data.preprocess import feature_columns
from churn.models.evaluate import quality_gate
from churn.models.metrics import classification_metrics
from churn.models.train import MODEL_FACTORY, build_model


@pytest.mark.parametrize("name", sorted(MODEL_FACTORY))
def test_every_candidate_trains_and_outputs_probabilities(name, clean_df, params):
    X, y = clean_df[feature_columns(params)], clean_df["Churn"]
    model = build_model(
        name, params, {"n_estimators": 20} if name != "logistic_regression" else None
    )
    model.fit(X, y)
    proba = model.predict_proba(X)[:, 1]
    assert proba.shape == (len(X),)
    assert ((proba >= 0) & (proba <= 1)).all()


def test_model_learns_signal_better_than_chance(clean_df, params):
    X, y = clean_df[feature_columns(params)], clean_df["Churn"]
    model = build_model("logistic_regression", params).fit(X, y)
    assert classification_metrics(y, model.predict_proba(X)[:, 1])["roc_auc"] > 0.7


def test_training_is_reproducible(clean_df, params):
    X, y = clean_df[feature_columns(params)], clean_df["Churn"]
    p1 = build_model("random_forest", params, {"n_estimators": 20}).fit(X, y).predict_proba(X)
    p2 = build_model("random_forest", params, {"n_estimators": 20}).fit(X, y).predict_proba(X)
    np.testing.assert_allclose(p1, p2)


def test_unknown_model_raises(params):
    with pytest.raises(ValueError, match="unknown model"):
        build_model("deep_magic", params)


def test_classification_metrics_perfect_and_threshold():
    y = [0, 0, 1, 1]
    m = classification_metrics(y, [0.1, 0.2, 0.8, 0.9])
    assert m["f1"] == 1.0 and m["roc_auc"] == 1.0
    assert classification_metrics(y, [0.1, 0.2, 0.8, 0.9], threshold=0.95)["recall"] == 0.0


def test_quality_gate():
    gate = {"min_roc_auc": 0.8, "min_f1": 0.5}
    assert quality_gate({"roc_auc": 0.85, "f1": 0.6}, gate) == (True, [])
    ok, failures = quality_gate({"roc_auc": 0.7, "f1": 0.6}, gate)
    assert not ok and "roc_auc" in failures[0]
