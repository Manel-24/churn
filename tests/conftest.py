"""Shared fixtures: deterministic synthetic data so tests never depend on DVC data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from churn.config import load_params
from churn.data.validate import ALLOWED_VALUES


def make_customers(n: int = 600, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {col: rng.choice(sorted(values), size=n) for col, values in ALLOWED_VALUES.items()}
    )
    df.insert(0, "customerID", [f"C{i:05d}" for i in range(n)])
    df["SeniorCitizen"] = rng.integers(0, 2, n)
    df["tenure"] = rng.integers(0, 72, n)
    df["MonthlyCharges"] = rng.uniform(18, 120, n).round(2)
    df["TotalCharges"] = (df["MonthlyCharges"] * df["tenure"]).round(2).astype(str)
    df.loc[df["tenure"] == 0, "TotalCharges"] = " "  # same quirk as the real dataset
    # learnable signal: short tenure + month-to-month + high price -> churn
    logit = (
        -1.0
        - 0.04 * df["tenure"]
        + 1.2 * (df["Contract"] == "Month-to-month")
        + 0.02 * (df["MonthlyCharges"] - 60)
    )
    df["Churn"] = np.where(rng.random(n) < 1 / (1 + np.exp(-logit)), "Yes", "No")
    return df


@pytest.fixture(scope="session")
def params() -> dict:
    return load_params()


@pytest.fixture
def raw_df() -> pd.DataFrame:
    return make_customers()


@pytest.fixture
def clean_df(raw_df, params) -> pd.DataFrame:
    from churn.data.preprocess import clean

    return clean(raw_df, params)
