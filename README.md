# Telco Customer Churn — End-to-end MLOps

Predict which telecom customers are about to cancel their subscription, and run the
model in production with a complete, automated MLOps loop:
**versioned data → reproducible training → tracked experiments → model registry →
containerised API → orchestration → CI/CD/CT → monitoring and drift detection**.

| | |
|---|---|
| **Business problem** | A churned customer costs far more than a retention offer. The model ranks customers by churn probability so the retention team calls the riskiest first. |
| **ML task** | Binary classification on tabular data (IBM Telco Customer Churn, 7,043 customers, 19 features, 26.5% churn) |
| **Success metrics** | Quality gate: ROC-AUC ≥ 0.80, F1 ≥ 0.55, recall ≥ 0.50 on the hold-out set. Business: recall on churners (share of churners reached) at acceptable precision (cost of calls). |
| **Current model** | Random forest + engineered features. Hold-out ROC-AUC **0.827**, F1 **0.595**, recall **0.702** (5-fold CV F1 0.644 ± 0.020) |

## Architecture

```mermaid
flowchart LR
    subgraph DEV["Developer / Git"]
        GIT[(Git repo<br/>code, params, dvc.lock)]
        DVCR[(DVC remote<br/>data + artefacts)]
    end
    subgraph CI["GitHub Actions"]
        CIW[CI: lint, unit,<br/>integration, DAG tests,<br/>docker build]
        CDW[CD: build → GHCR →<br/>staging → prod → rollback]
        CTW[CT: dvc repro →<br/>quality gate → register]
    end
    subgraph PLATFORM["docker compose platform"]
        AF[Airflow<br/>ingestion / training / monitoring DAGs]
        ML[MLflow server<br/>tracking + model registry]
        PG[(Postgres)]
        APIS[API staging<br/>@staging]
        APIP[API production<br/>@production]
        REG[(Docker registry)]
        PROM[Prometheus + Pushgateway<br/>+ alert rules]
        GRAF[Grafana dashboard]
    end
    USERS((CRM / clients)) -->|POST /predict, /feedback| APIP
    GIT --> CIW --> CDW --> REG
    GIT --> CTW --> ML
    DVCR <--> AF
    AF -->|train, log runs, register, promote| ML
    ML --- PG
    AF --- PG
    ML -->|models:/churn-model@alias| APIS & APIP
    AF -->|/admin/reload + smoke test + rollback| APIP
    APIP -->|prediction + feedback logs JSONL| AF
    APIP -->|/metrics| PROM
    AF -->|drift + live quality metrics| PROM
    PROM --> GRAF
    AF -->|drift → trigger| AF
```

Details: [docs/architecture.md](docs/architecture.md)

## Quick start

Prerequisites: Docker Desktop, Python 3.11 and [uv](https://github.com/astral-sh/uv) (or pip). These ports must be free:
5001, 8000, 8001, 8080, 9090, 9091, 9100, 3000, 5050.

```bash
make setup          # .venv + all dependencies
make data           # dvc pull (falls back to the public source)
make repro          # dvc repro: validate -> preprocess -> train -> evaluate
make test           # ruff + unit + integration tests
make up             # MLflow, Airflow, APIs, Prometheus, Grafana, registry
```

The pipeline is reproducible from scratch with one command: `make all`.

| Service | URL | Credentials |
|---|---|---|
| Customer web UI | http://localhost:8000/ | |
| API production (Swagger) | http://localhost:8000/docs | |
| API staging | http://localhost:8001/docs | |
| MLflow | http://localhost:5001 | |
| Airflow | http://localhost:8080 | admin / admin |
| Grafana | http://localhost:3000 | admin / admin |
| Prometheus | http://localhost:9090 (alerts: `/alerts`) | |
| Docker registry | http://localhost:5050/v2/_catalog | |

Step-by-step deployment: [docs/deployment_guide.md](docs/deployment_guide.md).
Demo script for the oral validation: [docs/VALIDATION_GUIDE_FR.md](docs/VALIDATION_GUIDE_FR.md).

## Repository layout

```
├── api/                    FastAPI service (schemas, model loader, Prometheus telemetry)
├── airflow/dags/           3 DAGs: data ingestion, training pipeline, monitoring (+ shared error handling)
├── src/churn/              Python package
│   ├── data/               ingest (download / new batches), validate (schema + quality), preprocess (split)
│   ├── features/           sklearn feature engineering (inside the model pipeline → no training/serving skew)
│   ├── models/             train (MLflow), evaluate (quality gate), registry (register / promote / rollback)
│   ├── monitoring/         drift (Evidently + KS), live performance (feedback), Pushgateway exporter
│   └── pipeline.py         in-process runner used by the training container
├── tests/                  unit/, integration/ (API + registry lifecycle), dags/, smoke/ (deployed API)
├── notebooks/              01_eda, 02_baseline_experiments (executed, outputs saved)
├── docker/                 api (multi-stage, non-root), train, airflow, mlflow Dockerfiles
├── monitoring/             Prometheus config + alert rules, Grafana provisioning + dashboard
├── .github/workflows/      ci.yml, cd.yml, ct.yml
├── scripts/                deploy.sh (rollback), traffic/data simulators, dashboard generator
├── configs/                dev / staging / production runtime settings (env files)
├── params.yaml             every hyper-parameter / threshold in one DVC-tracked file
├── dvc.yaml / dvc.lock     reproducible pipeline definition + exact versions of every input/output
└── docs/                   architecture, deployment guide, API, monitoring report, validation guide
```

## How each requirement is covered

| Requirement | Implementation |
|---|---|
| Git, standard structure | `src/ tests/ notebooks/ configs/` and `main` / `develop` / `feature/*` branches (CI runs on all of them) |
| Data versioning | DVC: `data/raw/telco_churn.csv.dvc`, local remote `../ci-cd-proj-dvc-remote` (switch to S3: `dvc remote add -d s3 s3://bucket/path`) |
| Reproducible pipeline | `dvc.yaml` (4 stages) + `params.yaml`. `dvc repro` reruns only stages whose deps or params changed |
| Experiment tracking | MLflow: one parent run per training, a nested run per candidate (params, 5-fold CV mean/std, hold-out metrics, model and signature, plots, dataset lineage) |
| Model registry | `churn-model` with aliases `@staging` → `@production` → `@previous_production`. Champion/challenger promotion, rollback |
| Training container | `docker/train.Dockerfile` (`make train-docker`) |
| API | FastAPI: `/predict`, `/predict/batch`, `/feedback`, `/health`, `/model-info`, `/admin/reload`, `/metrics`, Swagger at `/docs` |
| Orchestration | Airflow: ingestion (sensor) → training (branching quality gate, deploy, smoke test, rollback) → monitoring (drift → retrain) |
| CI | lint (ruff), unit, integration, DAG integrity in the real Airflow version, Docker build and container health |
| CD | GHCR image push → staging + smoke tests → production (manual approval environment) → automatic image rollback |
| CT | GitHub `ct.yml` (new data / params / schedule / `repository_dispatch`) and Airflow (drift or live-F1 degradation → retrain) |
| Environments | dev (local), staging (`api-staging`, `@staging`), prod (`api-prod`, `@production`). GitHub environments `staging` / `production` |
| Deployment and rollback | `scripts/deploy.sh` (local registry, health check, auto rollback), registry alias rollback, CD image rollback |
| Monitoring | Prometheus metrics (latency, throughput, errors, CPU/RAM), Evidently data drift, KS prediction drift, live F1 from feedback, 11 alert rules, Grafana dashboard |
| Logging | JSON structured logs everywhere. Every prediction and feedback is logged (JSONL) for drift and quality analysis |

## Technical choices (short)

- **Airflow** rather than Prefect: explicit DAGs, a mature UI with Grid/Graph views, branching, sensors, and trigger rules for rollback. It's the industry standard.
- **MLflow aliases** rather than the deprecated stages (`Staging`/`Production` stages are deprecated since MLflow 2.9).
- **Feature engineering inside the sklearn pipeline**: the API receives raw fields, so serving can't diverge from training.
- **Deterministic id-hash split**: a customer never moves between train and test when data grows. This keeps the champion/challenger comparison free of leakage (see the [monitoring report](docs/monitoring_report.md)).
- **F1 as selection and promotion metric**: it balances reaching churners (recall) against wasted retention calls (precision). Accuracy is misleading with 26.5% positives.
- **Quality gate plus strict promotion**: a model below the gate is never registered, and a retrained model replaces production only if it is strictly better on the current hold-out set.
- **Pushgateway** for batch metrics: drift is computed by a short-lived Airflow task, while the API exposes online metrics directly.
