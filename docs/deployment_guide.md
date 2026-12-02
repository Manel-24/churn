# Deployment guide (step by step)

## 0. Prerequisites

- Docker Desktop ≥ 4.x with at least 6 GB RAM allocated
- Python 3.11, `uv` (or `pip`), `git`, `make`
- Free ports: 3000, 5001, 5050, 8000, 8001, 8080, 9090, 9091, 9100

## 1. Clone and install

```bash
git clone <repo-url> churn-mlops && cd churn-mlops
make setup                     # creates .venv, installs requirements/dev.txt + the churn package
cp .env.example .env           # optional: change passwords / ports
```

## 2. Get the data (DVC)

```bash
make data                      # = dvc pull, falls back to downloading the public CSV
dvc status                     # data/raw/telco_churn.csv must match its .dvc hash
```

The default DVC remote is a folder next to the repo (`../ci-cd-proj-dvc-remote`).
To use S3 or MinIO instead:

```bash
dvc remote add -d s3 s3://my-bucket/churn
dvc remote modify s3 endpointurl http://localhost:9000   # MinIO only
dvc push
```

## 3. Reproduce the training pipeline locally

```bash
make repro                     # dvc repro + dvc metrics show
make test                      # ruff + 50 unit/integration tests
```

Without the platform running, MLflow logs to `./mlflow.db` (SQLite) and `./mlruns`.
`mlflow ui --backend-store-uri sqlite:///mlflow.db` shows them.

## 4. Start the platform

```bash
make up                        # docker compose up -d --build (first build ≈ 5-10 min)
docker compose ps              # every service Up, the APIs (healthy)
```

`airflow-init` runs `airflow db migrate` and creates the admin user, then exits (code 0).
DAGs are un-paused at creation.

## 5. First production model

Option A (orchestrated): in Airflow → `churn_training_pipeline` → ▶ *Trigger DAG*.
It trains, registers v1 as `@staging`, promotes it to `@production` (no champion yet),
reloads `api-prod` and smoke-tests it.

Option B (CLI):

```bash
export MLFLOW_TRACKING_URI=http://localhost:5001
dvc repro && make register && make promote
curl -X POST localhost:8000/admin/reload
```

Check: `curl localhost:8000/model-info` → `"version": "churn-model:vN", "source": "registry"`.

## 6. Deploy a new API image (local registry + rollback)

```bash
make deploy-staging            # build → push localhost:5050/churn-api:<sha> → api-staging → health + smoke test
make deploy-prod               # same tag to api-prod; on failure the previous tag is redeployed
scripts/deploy.sh prod --rollback   # manual rollback to the previous production tag
```

## 7. Model rollback

```bash
make rollback                  # @production ← @previous_production
curl -X POST localhost:8000/admin/reload
```

## 8. GitHub (CI/CD/CT)

1. Push the repo to GitHub. `ci.yml` runs on every push / PR.
2. *Settings → Environments*: create `staging` and `production`. Add **required reviewers** on `production` (manual approval gate).
3. *Settings → Actions → General*: workflow permissions "Read and write" (GHCR push).
4. Optional: secret `MLFLOW_TRACKING_URI` pointing to a reachable MLflow server lets `ct.yml` register and promote models.
5. Trigger CT manually: *Actions → CT → Run workflow*, or via API:

```bash
gh api repos/<owner>/<repo>/dispatches -f event_type=retrain -f client_payload[reason]=drift
```

## 9. Stop / clean

```bash
make down                      # keeps volumes (MLflow runs, registry, Grafana)
docker compose down -v         # also deletes volumes (irreversible)
```

## Troubleshooting

| Symptom | Fix |
|---|---|
| `port is already allocated` | change the host port in `docker-compose.yml` (5000 is used by macOS AirPlay, hence 5001) |
| API `/health` → `degraded` | no `@production` model yet and no `models/model.joblib`: run step 5 |
| Airflow task `version_dataset` fails | the DVC remote folder `../ci-cd-proj-dvc-remote` must exist (it is mounted into Airflow) |
| `dvc` → `cannot import name '_DIR_MARK'` | `pip install pathspec==0.12.1` (pinned in requirements) |
| MLflow `FallbackAsyncAdaptedQueuePool` import error | `pip install SQLAlchemy==2.0.36` (pinned in requirements) |
