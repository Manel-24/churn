# syntax=docker/dockerfile:1
# ---------- Training environment: same code/params as `dvc repro` ----------
FROM python:3.11-slim
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONUNBUFFERED=1 PROJECT_ROOT=/project
WORKDIR /project
COPY requirements/base.txt requirements/train.txt requirements/
RUN pip install -r requirements/train.txt
COPY pyproject.toml README.md params.yaml dvc.yaml ./
COPY src ./src
RUN pip install --no-deps -e .
# data/, models/, reports/ and metrics/ are mounted as volumes at runtime
ENTRYPOINT ["python", "-m", "churn.pipeline"]
CMD ["--register", "--promote"]
