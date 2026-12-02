# Architecture

## 1. Lifecycle overview

```mermaid
flowchart TB
    A[New labelled batch<br/>data/incoming/*.csv] -->|Airflow: churn_data_ingestion| B[validate batch<br/>quarantine if invalid]
    B --> C[append to raw dataset]
    C --> D[dvc add + dvc push<br/>new data version]
    D -->|TriggerDagRun| E

    subgraph E[Airflow: churn_training_pipeline - same code as dvc repro]
        E1[validate_data] --> E2[preprocess<br/>id-hash split] --> E3[train<br/>3 candidates x 5-fold CV<br/>MLflow nested runs] --> E4[evaluate<br/>hold-out + plots]
        E4 --> QG{quality gate}
        QG -->|fail| R[notify_rejection]
        QG -->|pass| E5[register → @staging]
        E5 --> E6{champion vs challenger<br/>on current hold-out}
        E6 -->|better| E7[@production + reload API]
        E7 --> E8{smoke test}
        E8 -->|fail| RB[rollback_model<br/>@previous_production]
    end

    E7 --> API[api-prod<br/>models:/churn-model@production]
    API -->|predictions.jsonl / feedback.jsonl| M
    subgraph M[Airflow: churn_monitoring - hourly]
        M1[compute_drift<br/>Evidently + KS] --> M3[publish_metrics<br/>Pushgateway]
        M2[compute_performance<br/>live F1 from feedback] --> M3
        M3 --> M4{drift or F1 < 0.5?<br/>6h cooldown}
    end
    M4 -->|yes| E
    API -->|/metrics| P[Prometheus → alert rules → Grafana]
    M3 --> P
```

## 2. Components

| Component | Technology | Role |
|---|---|---|
| Code versioning | Git (`main`, `develop`, `feature/*`) | Source, `params.yaml`, `dvc.yaml`, `dvc.lock`, `.dvc` pointers, metrics JSON |
| Data versioning | DVC (local remote, S3-compatible) | Raw dataset versions, pipeline outputs (processed data, model) by content hash |
| Pipeline | DVC stages `validate → preprocess → train → evaluate` | Incremental and cached. Each stage declares deps / params / outs / metrics / plots |
| Tracking | MLflow server (Postgres backend, proxied artefact store) | Runs, params, metrics, artefacts, dataset lineage, model signatures |
| Registry | MLflow Model Registry | `churn-model` versions + aliases `staging`, `production`, `previous_production` + tags (data md5, git commit, metrics, status) |
| Orchestration | Airflow 2.10 (LocalExecutor, Postgres) | 3 DAGs, retries with exponential backoff, timeouts, failure callbacks, branching, sensors |
| Serving | FastAPI + uvicorn in a multi-stage, non-root Docker image | Loads `models:/churn-model@<alias>` with a local fallback, hot reload, validation with pydantic |
| Registry (images) | `registry:2` locally, GHCR in GitHub Actions | Versioned images (`sha-xxxx`, `staging`, `production`, `production-previous`) |
| Monitoring | Prometheus, Pushgateway, node-exporter, Grafana, Evidently | System and model metrics, alerts, dashboard |
| CI/CD/CT | GitHub Actions | `ci.yml`, `cd.yml`, `ct.yml` |

## 3. Environments

| Env | Where | Model | Purpose |
|---|---|---|---|
| dev | laptop (`.venv`, local SQLite MLflow fallback) | `models/model.joblib` | develop, `dvc repro`, notebooks, tests |
| staging | `api-staging` :8001 / GitHub env `staging` | `@staging` (latest model that passed the gate) | validate a new model or image before prod |
| production | `api-prod` :8000 / GitHub env `production` (required reviewers) | `@production` (champion) | serve real traffic, monitored |

## 4. Error handling and recovery

| Failure | Mechanism | Where |
|---|---|---|
| Transient (network, MLflow restart, API not ready) | `retries=2..5`, `retry_exponential_backoff`, `max_retry_delay=10min` | `airflow/dags/churn_dag_utils.py` |
| Invalid data | `AirflowFailException` (no retry) + batch moved to `data/quarantine/` | `churn_data_ingestion.validate_batch`, `churn_training_pipeline.validate_data` |
| Hung task | `execution_timeout` on every task, `dagrun_timeout` on training | `DEFAULT_ARGS` |
| Concurrent trainings | `max_active_runs=1` | all DAGs |
| No new data | sensor `soft_fail=True`, `mode="reschedule"` → skipped, not failed | ingestion DAG |
| Model worse than gate | branch to `notify_rejection`, never registered | `quality_gate` |
| Retrained model not better | stays `@staging`, tagged `rejected`, prod untouched | `registry.promote` |
| Bad deployment | `smoke_test_production` fails → `rollback_model` (`trigger_rule=one_failed`) → alias back + API reload | training DAG |
| Retrain loop | 6 h cooldown stored in an Airflow Variable | monitoring DAG |
| Any task failure | `on_failure_callback` → structured alert log + `churn_pipeline_task_failure_timestamp` metric → Prometheus alert | `churn_dag_utils.on_failure` |
| Registry unreachable at API start | fallback to the local model file, keep serving the previous model on reload failure | `api/model_loader.py` |
| Bad image | `deploy.sh` and `cd.yml` health check + smoke test → redeploy previous tag | `scripts/deploy.sh`, `cd.yml` |
