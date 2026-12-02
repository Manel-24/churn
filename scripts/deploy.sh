#!/usr/bin/env bash
# Deployment of the API image with health check and automatic rollback.
#
#   scripts/deploy.sh staging            # build + push + deploy current commit to staging
#   scripts/deploy.sh prod <tag>         # promote an already-pushed tag to production
#   scripts/deploy.sh prod --rollback    # redeploy the previous production tag
#
# 1. build & push  localhost:5050/churn-api:<git-sha>   (local Docker registry)
# 2. recreate the api-<env> container with that image
# 3. health check + smoke prediction
# 4. on failure -> redeploy the previously running tag (rollback) and exit 1
set -euo pipefail

ENV="${1:-staging}"
ARG="${2:-}"
REGISTRY="${REGISTRY:-localhost:5050}"
IMAGE="$REGISTRY/churn-api"
case "$ENV" in
  staging) SERVICE=api-staging; PORT=8001 ;;
  prod|production) ENV=prod; SERVICE=api-prod; PORT=8000 ;;
  *) echo "usage: $0 staging|prod [tag|--rollback]"; exit 2 ;;
esac

STATE_DIR=".deploy"; mkdir -p "$STATE_DIR"
CURRENT_FILE="$STATE_DIR/$ENV.current"; PREVIOUS_FILE="$STATE_DIR/$ENV.previous"
CURRENT="$(cat "$CURRENT_FILE" 2>/dev/null || true)"
PREVIOUS="$(cat "$PREVIOUS_FILE" 2>/dev/null || true)"

deploy_tag() {
  echo "==> deploying $IMAGE:$1 to $SERVICE"
  API_IMAGE="$IMAGE:$1" docker compose up -d --no-deps --no-build "$SERVICE"
}

healthy() {
  for _ in $(seq 1 30); do
    if curl -fsS "http://localhost:$PORT/health" | grep -q '"model_loaded":true'; then
      curl -fsS -X POST "http://localhost:$PORT/predict" -H 'Content-Type: application/json' \
        -d '{"gender":"Male","SeniorCitizen":0,"Partner":"No","Dependents":"No","tenure":5,
             "PhoneService":"Yes","MultipleLines":"No","InternetService":"Fiber optic",
             "OnlineSecurity":"No","OnlineBackup":"No","DeviceProtection":"No","TechSupport":"No",
             "StreamingTV":"Yes","StreamingMovies":"Yes","Contract":"Month-to-month",
             "PaperlessBilling":"Yes","PaymentMethod":"Electronic check",
             "MonthlyCharges":95.5,"TotalCharges":480.0}' >/dev/null && return 0
    fi
    sleep 2
  done
  return 1
}

if [[ "$ARG" == "--rollback" ]]; then
  [[ -n "$PREVIOUS" ]] || { echo "no previous $ENV deployment recorded"; exit 1; }
  deploy_tag "$PREVIOUS" && healthy
  echo "$CURRENT" > "$PREVIOUS_FILE"; echo "$PREVIOUS" > "$CURRENT_FILE"
  echo "==> rolled back $ENV to $PREVIOUS"; exit 0
fi

TAG="${ARG:-$(git rev-parse --short HEAD 2>/dev/null || date +%Y%m%d%H%M%S)}"
if [[ -z "$ARG" ]]; then
  echo "==> building $IMAGE:$TAG"
  docker build -f docker/api.Dockerfile -t "$IMAGE:$TAG" .
  docker push "$IMAGE:$TAG"
fi

deploy_tag "$TAG"
if healthy; then
  if [[ -n "$CURRENT" && "$CURRENT" != "$TAG" ]]; then echo "$CURRENT" > "$PREVIOUS_FILE"; fi
  echo "$TAG" > "$CURRENT_FILE"
  echo "==> $ENV is now running $TAG"
else
  echo "!! health check failed for $TAG"
  if [[ -n "$CURRENT" ]]; then
    echo "==> automatic rollback to $CURRENT"
    deploy_tag "$CURRENT"
    healthy && echo "==> rollback OK"
  fi
  exit 1
fi
