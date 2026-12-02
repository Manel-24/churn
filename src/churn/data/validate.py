"""Data validation (schema + quality checks).

Checks are split in two severities:

* ``errors``   -> the data cannot be trusted, the pipeline must stop
                  (raised as ``DataValidationError``; orchestrators must NOT retry it,
                  retrying will not fix bad data).
* ``warnings`` -> logged in the report but the pipeline continues.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from churn.config import load_params, resolve
from churn.logging_utils import get_logger, log_event

logger = get_logger(__name__)

ALLOWED_VALUES: dict[str, set[str]] = {
    "gender": {"Male", "Female"},
    "Partner": {"Yes", "No"},
    "Dependents": {"Yes", "No"},
    "PhoneService": {"Yes", "No"},
    "MultipleLines": {"Yes", "No", "No phone service"},
    "InternetService": {"DSL", "Fiber optic", "No"},
    "OnlineSecurity": {"Yes", "No", "No internet service"},
    "OnlineBackup": {"Yes", "No", "No internet service"},
    "DeviceProtection": {"Yes", "No", "No internet service"},
    "TechSupport": {"Yes", "No", "No internet service"},
    "StreamingTV": {"Yes", "No", "No internet service"},
    "StreamingMovies": {"Yes", "No", "No internet service"},
    "Contract": {"Month-to-month", "One year", "Two year"},
    "PaperlessBilling": {"Yes", "No"},
    "PaymentMethod": {
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    },
}

NUMERIC_RANGES: dict[str, tuple[float, float]] = {
    "tenure": (0, 120),
    "MonthlyCharges": (0, 500),
    "TotalCharges": (0, 60_000),
    "SeniorCitizen": (0, 1),
}


class DataValidationError(ValueError):
    """Raised when the dataset violates a blocking rule."""


def validate_dataframe(df: pd.DataFrame, params: dict | None = None) -> dict:
    params = params or load_params()
    dcfg, vcfg, fcfg = params["data"], params["validation"], params["features"]
    errors: list[str] = []
    warnings: list[str] = []

    expected = (
        [dcfg["id_column"], dcfg["target"]] + fcfg["numeric"] + fcfg["binary"] + fcfg["categorical"]
    )
    missing_cols = [c for c in expected if c not in df.columns]
    if missing_cols:
        errors.append(f"missing columns: {missing_cols}")

    if len(df) < vcfg["min_rows"]:
        errors.append(f"too few rows: {len(df)} < {vcfg['min_rows']}")

    if dcfg["id_column"] in df.columns:
        dup = int(df[dcfg["id_column"]].duplicated().sum())
        if dup:
            warnings.append(f"{dup} duplicated ids (will be dropped)")

    # TotalCharges is a string column with blanks in the source - coerce before checking
    work = df.copy()
    if "TotalCharges" in work.columns:
        work["TotalCharges"] = pd.to_numeric(work["TotalCharges"], errors="coerce")

    for col in [c for c in expected if c in work.columns]:
        ratio = float(work[col].isna().mean())
        if ratio > vcfg["max_missing_ratio"]:
            errors.append(f"{col}: missing ratio {ratio:.2%} > {vcfg['max_missing_ratio']:.0%}")
        elif ratio > 0:
            warnings.append(f"{col}: {ratio:.2%} missing (imputed downstream)")

    for col, (lo, hi) in NUMERIC_RANGES.items():
        if col in work.columns:
            values = work[col].dropna()
            out = int(((values < lo) | (values > hi)).sum())
            if out:
                errors.append(f"{col}: {out} values outside [{lo}, {hi}]")

    for col, allowed in ALLOWED_VALUES.items():
        if col in work.columns:
            unknown = set(work[col].dropna().unique()) - allowed
            if unknown:
                warnings.append(f"{col}: unseen categories {sorted(unknown)}")

    target = dcfg["target"]
    if target in work.columns:
        labels = set(work[target].dropna().unique())
        if not labels <= {"Yes", "No", 0, 1}:
            errors.append(f"target has unexpected labels {sorted(map(str, labels))}")
        else:
            pos = float(work[target].isin(["Yes", 1]).mean())
            if min(pos, 1 - pos) < vcfg["min_target_ratio"]:
                errors.append(f"target too imbalanced: positive ratio {pos:.2%}")

    report = {
        "n_rows": int(len(df)),
        "n_columns": int(df.shape[1]),
        "success": not errors,
        "errors": errors,
        "warnings": warnings,
    }
    return report


def run(
    raw_path: str | Path | None = None, report_path: str | Path = "reports/data_validation.json"
):
    params = load_params()
    raw_path = resolve(raw_path or params["data"]["raw_path"])
    df = pd.read_csv(raw_path)
    report = validate_dataframe(df, params)
    out = resolve(report_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    log_event(
        logger,
        "data validated",
        **{k: report[k] for k in ("n_rows", "success")},
        n_errors=len(report["errors"]),
        n_warnings=len(report["warnings"]),
    )
    if not report["success"]:
        raise DataValidationError("; ".join(report["errors"]))
    return report


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    run()
