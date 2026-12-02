"""Cleaning + deterministic (id-hash) train/test split.

Outputs (tracked by DVC):
  data/processed/train.csv
  data/processed/test.csv
  data/processed/reference.csv   -> feature snapshot used as drift reference
"""

from __future__ import annotations

import hashlib
import json

import pandas as pd

from churn.config import load_params, resolve
from churn.logging_utils import get_logger, log_event

logger = get_logger(__name__)


def clean(df: pd.DataFrame, params: dict | None = None) -> pd.DataFrame:
    """Deterministic cleaning shared by training and batch scoring."""
    params = params or load_params()
    dcfg = params["data"]
    out = df.copy()
    out = out.drop_duplicates(subset=[dcfg["id_column"]], keep="last")
    out["TotalCharges"] = pd.to_numeric(out["TotalCharges"], errors="coerce")
    # new customers (tenure 0) have a blank TotalCharges: they have not been billed yet
    out.loc[out["TotalCharges"].isna() & (out["tenure"] == 0), "TotalCharges"] = 0.0
    if dcfg["target"] in out.columns and out[dcfg["target"]].dtype == object:
        out[dcfg["target"]] = out[dcfg["target"]].map({"Yes": 1, "No": 0})
    out = out.dropna(subset=[dcfg["target"]]) if dcfg["target"] in out.columns else out
    if dcfg["target"] in out.columns:
        out[dcfg["target"]] = out[dcfg["target"]].astype(int)
    return out.reset_index(drop=True)


def feature_columns(params: dict | None = None) -> list[str]:
    fcfg = (params or load_params())["features"]
    return fcfg["numeric"] + fcfg["binary"] + fcfg["categorical"]


def hash_split(ids: pd.Series, test_size: float, salt: str = "") -> pd.Series:
    """Deterministic split on the customer id: True -> test set.

    A random re-split every time new data arrives would move customers the
    current production model was *trained* on into the new test set, which
    biases the champion/challenger comparison (leakage). Hashing the id keeps
    every customer in the same split forever, whatever the dataset size.
    """
    buckets = ids.astype(str).map(
        lambda s: int(hashlib.md5(f"{salt}{s}".encode()).hexdigest(), 16) % 10_000
    )
    return buckets < int(test_size * 10_000)


def run() -> dict:
    params = load_params()
    dcfg = params["data"]
    df = clean(pd.read_csv(resolve(dcfg["raw_path"])), params)

    is_test = hash_split(df[dcfg["id_column"]], dcfg["test_size"], str(dcfg["random_state"]))
    train, test = df[~is_test], df[is_test]
    out_dir = resolve(dcfg["processed_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    train.to_csv(out_dir / "train.csv", index=False)
    test.to_csv(out_dir / "test.csv", index=False)
    train[feature_columns(params)].to_csv(out_dir / "reference.csv", index=False)

    stats = {
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "churn_rate_train": round(float(train[dcfg["target"]].mean()), 4),
        "churn_rate_test": round(float(test[dcfg["target"]].mean()), 4),
    }
    (resolve("reports")).mkdir(exist_ok=True)
    (resolve("reports") / "data_stats.json").write_text(json.dumps(stats, indent=2))
    log_event(logger, "data preprocessed", **stats)
    return stats


if __name__ == "__main__":
    run()
