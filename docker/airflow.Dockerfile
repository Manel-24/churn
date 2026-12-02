FROM apache/airflow:2.10.3-python3.11
USER root
RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*
USER airflow
COPY requirements/airflow.txt /tmp/requirements-airflow.txt
# Pinning apache-airflow in the same command keeps pip from upgrading Airflow's own deps
RUN pip install --no-cache-dir "apache-airflow==${AIRFLOW_VERSION}" -r /tmp/requirements-airflow.txt
