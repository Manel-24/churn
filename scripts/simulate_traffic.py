"""Send production-like traffic to the API, then the ground truth (feedback).

Example:
    python scripts/simulate_traffic.py --url http://localhost:8000 --n 300 --drift severe
"""

from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from simulate_new_data import make_batch  # noqa: E402

FIELDS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--drift", choices=["none", "moderate", "severe"], default="none")
    parser.add_argument(
        "--feedback-ratio",
        type=float,
        default=0.8,
        help="share of predictions for which the true label is sent back",
    )
    parser.add_argument(
        "--invalid-ratio",
        type=float,
        default=0.02,
        help="share of malformed requests (to exercise error metrics)",
    )
    parser.add_argument("--sleep", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=int(time.time()))
    args = parser.parse_args()

    batch = make_batch(args.n, args.drift, args.seed)
    ok = errors = fb = 0
    for _, row in batch.iterrows():
        payload = {k: (None if str(row[k]) == "nan" else row[k]) for k in FIELDS}
        payload["SeniorCitizen"] = int(payload["SeniorCitizen"])
        payload["tenure"] = int(payload["tenure"])
        payload["customerID"] = row["customerID"]
        if random.random() < args.invalid_ratio:
            payload["Contract"] = "Lifetime"  # invalid -> 422
        r = requests.post(f"{args.url}/predict", json=payload, timeout=10)
        if r.status_code != 200:
            errors += 1
            continue
        ok += 1
        if random.random() < args.feedback_ratio:
            actual = 1 if row["Churn"] == "Yes" else 0
            requests.post(
                f"{args.url}/feedback",
                json={"request_id": r.json()["request_id"], "actual": actual},
                timeout=10,
            )
            fb += 1
        time.sleep(args.sleep)
    print(f"sent {args.n} requests: {ok} ok, {errors} rejected, {fb} feedback labels")


if __name__ == "__main__":
    main()
