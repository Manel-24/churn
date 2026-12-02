# Model performance and monitoring report

*Run of 2026-11-26 on the local platform (docker compose). Every number below comes from
`metrics/*.json`, MLflow, Airflow task logs or Prometheus during this run.*

## 1. Offline performance (DVC `evaluate` stage)

Dataset version `md5 3b0bfab2…` (7,043 customers). Deterministic id-hash split gives 5,622 train / 1,421 test (churn 26.9% / 25.1%).

| Candidate | CV F1 (5-fold) | CV ROC-AUC | CV recall | Hold-out F1 | Hold-out ROC-AUC |
|---|---|---|---|---|---|
| logistic_regression | 0.633 ± 0.017 | 0.847 | 0.806 | 0.599 | 0.832 |
| **random_forest (selected)** | **0.644 ± 0.020** | 0.851 | 0.751 | **0.595** | **0.827** |
| gradient_boosting | 0.596 ± 0.034 | 0.852 | 0.538 | 0.555 | 0.831 |
| dummy (stratified) | 0.271 | 0.503 | 0.272 | | |

Selected model on the hold-out set: accuracy 0.760, precision 0.516, **recall 0.702**, F1 0.595, ROC-AUC 0.827, PR-AUC 0.623.
**Quality gate passed** (ROC-AUC ≥ 0.80, F1 ≥ 0.55, recall ≥ 0.50).

Business reading: of every 10 customers who will actually leave, the model flags 7. About half of the flagged customers
really churn. That's acceptable for a retention call campaign, where a call is cheap compared with a lost subscription.

Top drivers (random forest importance): `Contract_Month-to-month`, `long_contract` (engineered), `tenure`,
`TotalCharges`, `MonthlyCharges`, `avg_monthly_spend` (engineered), `OnlineSecurity_No`. Plots are in `reports/figures/`.

Reproducibility: running `dvc repro` twice on the same environment gives identical metrics (same params, seeds and data hash).

## 2. Production monitoring scenario

| Step | Traffic | Data drift share (Evidently) | Prediction drift (KS) | Live F1 (feedback) | Decision |
|---|---|---|---|---|---|
| 1 | 300 requests, same distribution (289 valid, 11 deliberately invalid → 422) | **0.00** | stat 0.047, p = 0.64 | 0.790 (229 labels) | `no_retraining` |
| 2 | +500 requests with severe drift (higher prices, short tenure, fiber + e-check) | **0.316** (6/19 features) | stat 0.255, **p = 2.7e-29** | **0.698** (630 labels) | `trigger_retraining` |

Drifted features at step 2: `MonthlyCharges` (0.75), `tenure` (0.56), `TotalCharges` (0.32), `PaymentMethod`,
`InternetService`, `Contract`. The mean served churn probability rose from 0.376 to 0.511.
Prometheus alerts `ChurnDataDriftDetected` and `ChurnPredictionDrift` went to **firing**.
Evidently HTML reports are written to `reports/drift/`.

## 3. Continuous training outcomes and lessons

| Model version | Trigger | Outcome |
|---|---|---|
| v1 | initial (scheduled) | promoted (no champion) |
| v2 | manual | promoted |
| v3 | **drift** (monitoring DAG) | promoted |
| v4 | **new data batch** (ingestion DAG, +800 rows, dataset `md5 6c86f255…` pushed to DVC) | **not promoted**: challenger F1 0.639 < champion 0.682 |
| v5 | baseline reset after the fixes below | promoted (forced, documented in a version tag) |

The run exposed two real weaknesses, both fixed and covered by tests:

1. **Ties were promoted.** A drift-triggered retrain on *unchanged* data produced the same model (F1 0.6292 = 0.6292),
   and the `>=` rule redeployed it for nothing. Promotion is now **strictly better**. Retraining can't fix drift without new labelled data.
2. **Champion/challenger leakage.** When new data arrived, the random re-split moved customers the champion had been
   *trained on* into the new test set, so the champion looked better (0.682 vs 0.639). The split is now a **deterministic hash of
   `customerID`**: a customer never changes side as data grows (`tests/unit/test_data.py::TestSplit`). Re-scored on the
   clean split, the old champion still scored 0.681 against 0.595 for the clean model, which confirms the old split was leaking.

## 4. System metrics (Prometheus, same run)

- p95 `/predict` latency ≈ 97 ms in Docker under burst load (in-process p95 < 200 ms is asserted in CI). Alert threshold: 500 ms.
- 5xx error rate 0%. All rejected requests were 422 validation errors (expected).
- API process RSS ≈ 250 to 290 MB per container.
- All Prometheus targets `up` (api-prod, api-staging, pushgateway, node-exporter).

## 5. Retraining and update procedure

1. **Automatic**: monitoring DAG (hourly) → drift share > 0.30 **or** live F1 < 0.50 → `churn_training_pipeline` (6 h cooldown).
2. **New data**: drop labelled CSVs in `data/incoming/` → ingestion DAG validates, versions with DVC and triggers training.
3. **Code / params change**: push to `main` → `ct.yml` (`dvc repro`, metrics diff, quality gate, register).
4. Every retrained model passes the quality gate, then champion/challenger on the current hold-out set, then smoke test in prod, with automatic rollback.
5. **Manual rollback**: `make rollback` then `POST /admin/reload`, or `scripts/deploy.sh prod --rollback` for the image.
