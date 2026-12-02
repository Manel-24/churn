# One-command entry points.  `make help` lists them.
PY ?= .venv/bin/python
export PYTHONPATH := src:.

.PHONY: help setup data repro all train-docker register promote rollback test test-unit test-integration lint format up down logs deploy-staging deploy-prod traffic drift-demo monitor

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-18s\033[0m %s\n", $$1, $$2}'

setup:  ## Create the virtualenv and install everything
	uv venv --python 3.11 .venv || python3.11 -m venv .venv
	uv pip install --python $(PY) -r requirements/dev.txt -e . || $(PY) -m pip install -r requirements/dev.txt -e .

data:  ## Fetch the versioned dataset (DVC remote, falls back to the public source)
	.venv/bin/dvc pull || $(PY) -m churn.data.ingest

repro:  ## Re-run the DVC pipeline (validate -> preprocess -> train -> evaluate)
	.venv/bin/dvc repro
	.venv/bin/dvc metrics show

all: setup data repro test  ## From zero to a trained + tested model

train-docker:  ## Run the training pipeline inside the training container (stack must be up)
	docker build -f docker/train.Dockerfile -t churn-train .
	docker run --rm --network churn-mlops_default -e MLFLOW_TRACKING_URI=http://mlflow:5000 \
	  -v $(PWD)/data:/project/data -v $(PWD)/models:/project/models \
	  -v $(PWD)/metrics:/project/metrics -v $(PWD)/reports:/project/reports churn-train

register:  ## Register the last trained model as @staging
	$(PY) -m churn.models.registry register

promote:  ## Champion/challenger promotion @staging -> @production
	$(PY) -m churn.models.registry promote

rollback:  ## Point @production back to @previous_production
	$(PY) -m churn.models.registry rollback

test: lint test-unit test-integration  ## Lint + all tests

test-unit:  ## Unit tests
	$(PY) -m pytest tests/unit -v

test-integration:  ## API integration tests
	$(PY) -m pytest tests/integration -v

lint:  ## Static checks
	.venv/bin/ruff check src api tests airflow scripts
	.venv/bin/ruff format --check src api tests airflow scripts

format:  ## Auto-format
	.venv/bin/ruff check --fix src api tests airflow scripts
	.venv/bin/ruff format src api tests airflow scripts

up:  ## Start the whole platform (MLflow, Airflow, APIs, Prometheus, Grafana)
	mkdir -p logs/predictions logs/predictions-staging airflow/logs
	docker compose up -d --build
	@echo "MLflow http://localhost:5001 | Airflow http://localhost:8080 | API http://localhost:8000/docs | Grafana http://localhost:3000"

down:  ## Stop the platform
	docker compose down

logs:  ## Tail platform logs
	docker compose logs -f --tail=50

deploy-staging:  ## Build, push and deploy the API to staging (auto rollback)
	scripts/deploy.sh staging

deploy-prod:  ## Promote the staging image tag to production (auto rollback)
	scripts/deploy.sh prod $$(cat .deploy/staging.current)

traffic:  ## Send 300 normal requests (+ feedback) to the production API
	$(PY) scripts/simulate_traffic.py --n 300 --drift none

drift-demo:  ## Send drifted traffic + drop a drifted batch for the ingestion DAG
	$(PY) scripts/simulate_traffic.py --n 300 --drift severe
	$(PY) scripts/simulate_new_data.py --rows 800 --drift severe

monitor:  ## Compute drift + live performance locally
	$(PY) -m churn.monitoring.drift
	$(PY) -m churn.monitoring.performance
