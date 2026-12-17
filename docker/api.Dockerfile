# syntax=docker/dockerfile:1
# ---------- Inference image: multi-stage, slim, non-root ----------
FROM python:3.11-slim AS builder
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
COPY requirements/base.txt requirements/api.txt /tmp/req/
RUN pip install -r /tmp/req/api.txt
COPY pyproject.toml README.md /build/
COPY src /build/src
RUN pip install --no-deps /build

FROM python:3.11-slim AS runtime
LABEL org.opencontainers.image.title="churn-api" \
      org.opencontainers.image.description="Telco churn prediction API"
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    APP_ENV=dev \
    LOCAL_MODEL_PATH=/app/models/model.joblib \
    PREDICTION_LOG_PATH=/app/logs/predictions/predictions.jsonl \
    FEEDBACK_LOG_PATH=/app/logs/predictions/feedback.jsonl
RUN useradd --create-home --uid 1000 app \
    && mkdir -p /app/models /app/logs/predictions \
    && chown -R app:app /app
COPY --from=builder /opt/venv /opt/venv
WORKDIR /app
COPY --chown=app:app api ./api
COPY --chown=app:app frontend ./frontend
USER app
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=3)" || exit 1
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
