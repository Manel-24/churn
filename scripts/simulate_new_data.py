"""Create a new labelled customer batch in data/incoming/ (demo of ingestion + drift).

--drift none     : resample existing customers (same distribution)
--drift moderate : younger contracts, higher prices, more fiber / e-check
--drift severe   : strong shift + churn concept change (price-sensitive customers churn more)

Example:
    python scripts/simulate_new_data.py --rows 800 --drift severe
"""

from __future__ import annotations

import argparse
import uuid
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def make_batch(rows: int, drift: str, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    raw = pd.read_csv(ROOT / "data/raw/telco_churn.csv")
    batch = raw.sample(rows, replace=True, random_state=seed).reset_index(drop=True)
    batch["customerID"] = [f"NEW-{uuid.uuid4().hex[:8]}" for _ in range(rows)]
    batch["TotalCharges"] = pd.to_numeric(batch["TotalCharges"], errors="coerce")

    if drift in ("moderate", "severe"):
        k = 1.25 if drift == "moderate" else 1.6
        batch["MonthlyCharges"] = (batch["MonthlyCharges"] * k + rng.normal(0, 5, rows)).clip(
            18, 300
        )
        batch["tenure"] = (
            (batch["tenure"] * (0.6 if drift == "moderate" else 0.3)).round().astype(int)
        )
        share = 0.4 if drift == "moderate" else 0.75
        idx = rng.random(rows) < share
        batch.loc[idx, "Contract"] = "Month-to-month"
        batch.loc[idx, "InternetService"] = "Fiber optic"
        batch.loc[idx, "PaymentMethod"] = "Electronic check"
        batch["TotalCharges"] = (batch["MonthlyCharges"] * batch["tenure"].clip(lower=1)).round(2)
    if drift == "severe":
        # concept drift: the relationship X -> y changes
        p = 0.15 + 0.6 * (batch["MonthlyCharges"] > 100)
        batch["Churn"] = np.where(rng.random(rows) < p, "Yes", "No")
    return batch


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--rows", type=int, default=500)
    parser.add_argument("--drift", choices=["none", "moderate", "severe"], default="moderate")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", default=str(ROOT / "data/incoming"))
    args = parser.parse_args()
    df = make_batch(args.rows, args.drift, args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"batch_{datetime.now(UTC):%Y%m%dT%H%M%S}_{args.drift}.csv"
    df.to_csv(path, index=False)
    print(f"wrote {len(df)} rows -> {path} (churn rate {df['Churn'].eq('Yes').mean():.2%})")
