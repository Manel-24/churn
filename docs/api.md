# Churn prediction API

Interactive documentation (Swagger UI): http://localhost:8000/docs. ReDoc is at `/redoc`.
The OpenAPI spec is exported in [openapi.json](openapi.json).

| Method | Path | Description |
|---|---|---|
| GET | `/health` | liveness + `model_loaded`, `model_version`, `environment` (Docker / CD health check) |
| GET | `/model-info` | served version, source (`registry` / `file`), threshold, `MODEL_URI` |
| POST | `/predict` | score one customer |
| POST | `/predict/batch` | score 1 to 1000 customers |
| POST | `/feedback` | ground truth for a past prediction (`request_id`, `actual` 0/1), returns 202 |
| POST | `/admin/reload` | reload the model from the registry (header `X-Admin-Token` if `ADMIN_TOKEN` is set) |
| GET | `/metrics` | Prometheus metrics |

## Example

```bash
curl -s -X POST localhost:8000/predict -H 'Content-Type: application/json' -d '{
  "customerID": "7590-VHVEG", "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes",
  "Dependents": "No", "tenure": 1, "PhoneService": "No", "MultipleLines": "No phone service",
  "InternetService": "DSL", "OnlineSecurity": "No", "OnlineBackup": "Yes",
  "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "No", "StreamingMovies": "No",
  "Contract": "Month-to-month", "PaperlessBilling": "Yes", "PaymentMethod": "Electronic check",
  "MonthlyCharges": 29.85, "TotalCharges": 29.85}'
```

```json
{
  "request_id": "656a2af5-e26b-456f-8733-a851983f9df4",
  "customerID": "7590-VHVEG",
  "churn_probability": 0.6897,
  "churn": true,
  "risk_level": "medium",
  "model_version": "churn-model:v5"
}
```

`risk_level`: `low` < 0.4 ≤ `medium` < 0.7 ≤ `high`. `churn` = probability ≥ `DECISION_THRESHOLD` (default 0.5).

## Contract and validation

Every categorical field is a closed enum (for example `Contract ∈ {Month-to-month, One year, Two year}`), with numeric
ranges (`tenure` 0 to 120, `MonthlyCharges` 0 to 500). Invalid payloads are rejected with **422** before reaching the model.
`TotalCharges` is optional (new customers have none).

| Status | Meaning |
|---|---|
| 200 | prediction |
| 202 | feedback accepted |
| 422 | invalid payload (enum, range, type, missing field, empty batch) |
| 503 | no model loaded (registry down and no local fallback) |
| 500 | unexpected error (counted in `churn_api_errors_total`) |

## Configuration (environment variables)

| Variable | Default | |
|---|---|---|
| `APP_ENV` | `dev` | `staging` / `production`, exposed in `/health` and metrics |
| `MLFLOW_TRACKING_URI` | none | MLflow server |
| `MODEL_URI` | none | e.g. `models:/churn-model@production` |
| `LOCAL_MODEL_PATH` | `/app/models/model.joblib` | fallback model |
| `PREDICTION_LOG_PATH` / `FEEDBACK_LOG_PATH` | `/app/logs/predictions/*.jsonl` | monitoring logs |
| `DECISION_THRESHOLD` | `0.5` | |
| `ADMIN_TOKEN` | none | protects `/admin/reload` |

## Prometheus metrics

`churn_api_requests_total{method,endpoint,status}`, `churn_api_request_latency_seconds` (histogram),
`churn_predictions_total{outcome,model_version}`, `churn_prediction_probability` (histogram),
`churn_api_errors_total{type}`, `churn_model_loaded`, `churn_model_info{version,source,environment}`,
`churn_feedback_total{actual}`, plus process CPU / memory / open fds.
