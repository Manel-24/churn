"""Reproducible feature engineering.

Everything lives inside a single sklearn ``Pipeline`` so that the exact same
transformations are applied at training time and at serving time (no
training/serving skew): the API only ever receives raw customer fields.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

SERVICE_COLUMNS = [
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]
ENGINEERED_NUMERIC = ["num_services", "avg_monthly_spend", "charge_ratio"]
ENGINEERED_BINARY = ["long_contract", "auto_payment"]


class ChurnFeatureEngineer(BaseEstimator, TransformerMixin):
    """Business features derived from raw columns (stateless)."""

    def __init__(self, enabled: bool = True):
        self.enabled = enabled

    def fit(self, X: pd.DataFrame, y=None):  # noqa: N803 - sklearn API
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:  # noqa: N803
        X = X.copy()
        X["TotalCharges"] = pd.to_numeric(X["TotalCharges"], errors="coerce")
        if not self.enabled:
            return X
        present = [c for c in SERVICE_COLUMNS if c in X.columns]
        X["num_services"] = (X[present] == "Yes").sum(axis=1)
        if "InternetService" in X.columns:
            X["num_services"] += (X["InternetService"] != "No").astype(int)
        X["avg_monthly_spend"] = X["TotalCharges"] / X["tenure"].clip(lower=1)
        X["charge_ratio"] = X["MonthlyCharges"] / X["avg_monthly_spend"].replace(0, np.nan)
        X["long_contract"] = X["Contract"].isin(["One year", "Two year"]).astype(int)
        X["auto_payment"] = X["PaymentMethod"].str.contains("automatic", na=False).astype(int)
        return X


def build_preprocessor(params: dict) -> Pipeline:
    fcfg = params["features"]
    engineered = bool(fcfg.get("engineered", True))
    numeric = list(fcfg["numeric"]) + (ENGINEERED_NUMERIC if engineered else [])
    passthrough = list(fcfg["binary"]) + (ENGINEERED_BINARY if engineered else [])

    columns = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
                ),
                numeric,
            ),
            ("bin", SimpleImputer(strategy="most_frequent"), passthrough),
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                list(fcfg["categorical"]),
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return Pipeline([("engineer", ChurnFeatureEngineer(enabled=engineered)), ("columns", columns)])
