"""Feature engineering must be deterministic and robust to serving-time inputs."""

from __future__ import annotations

import numpy as np

from churn.data.preprocess import feature_columns
from churn.features.build_features import (
    ENGINEERED_BINARY,
    ENGINEERED_NUMERIC,
    ChurnFeatureEngineer,
    build_preprocessor,
)


def test_engineered_columns_are_added(clean_df):
    out = ChurnFeatureEngineer().transform(clean_df)
    for col in ENGINEERED_NUMERIC + ENGINEERED_BINARY:
        assert col in out.columns


def test_num_services_counts_yes_answers(clean_df):
    row = clean_df.iloc[[0]].copy()
    for col in [
        "PhoneService",
        "MultipleLines",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
    ]:
        row[col] = "No"
    row["InternetService"] = "No"
    assert ChurnFeatureEngineer().transform(row)["num_services"].iloc[0] == 0
    row["StreamingTV"] = "Yes"
    row["InternetService"] = "DSL"
    assert ChurnFeatureEngineer().transform(row)["num_services"].iloc[0] == 2


def test_zero_tenure_does_not_divide_by_zero(clean_df):
    row = clean_df.iloc[[0]].copy()
    row["tenure"], row["TotalCharges"] = 0, 0.0
    out = ChurnFeatureEngineer().transform(row)
    assert np.isfinite(out["avg_monthly_spend"]).all()


def test_engineering_can_be_disabled(clean_df):
    out = ChurnFeatureEngineer(enabled=False).transform(clean_df)
    assert "num_services" not in out.columns


def test_preprocessor_output_is_dense_and_finite(clean_df, params):
    X = clean_df[feature_columns(params)]
    matrix = build_preprocessor(params).fit_transform(X)
    assert matrix.shape[0] == len(X)
    assert np.isfinite(matrix).all()


def test_unknown_category_and_missing_value_at_serving_time(clean_df, params):
    X = clean_df[feature_columns(params)]
    pre = build_preprocessor(params).fit(X)
    serving = X.head(2).copy()
    serving.loc[serving.index[0], "PaymentMethod"] = "Crypto"
    serving.loc[serving.index[1], "TotalCharges"] = np.nan
    out = pre.transform(serving)
    assert out.shape[1] == pre.transform(X.head(1)).shape[1]
    assert np.isfinite(out).all()
