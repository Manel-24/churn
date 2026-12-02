"""Generate monitoring/grafana/dashboards/churn.json (dashboard-as-code)."""

import json
from pathlib import Path

DS = {"type": "prometheus", "uid": "prometheus"}
panels, pid = [], 0


def nid():
    global pid
    pid += 1
    return pid


def row(title, y):
    panels.append(
        {
            "type": "row",
            "title": title,
            "id": nid(),
            "collapsed": False,
            "gridPos": {"h": 1, "w": 24, "x": 0, "y": y},
        }
    )


def ts(title, targets, x, y, w=8, h=8, unit="short", desc=""):
    panels.append(
        {
            "type": "timeseries",
            "title": title,
            "id": nid(),
            "datasource": DS,
            "description": desc,
            "gridPos": {"h": h, "w": w, "x": x, "y": y},
            "fieldConfig": {
                "defaults": {"unit": unit, "custom": {"lineWidth": 2, "fillOpacity": 10}},
                "overrides": [],
            },
            "options": {
                "legend": {"displayMode": "list", "placement": "bottom"},
                "tooltip": {"mode": "multi"},
            },
            "targets": [
                {"datasource": DS, "expr": e, "legendFormat": legend, "refId": chr(65 + i)}
                for i, (e, legend) in enumerate(targets)
            ],
        }
    )


def stat(title, expr, x, y, w=4, h=4, unit="short", thresholds=None, legend="", decimals=None):
    steps = thresholds or [{"color": "green", "value": None}]
    defaults = {"unit": unit, "thresholds": {"mode": "absolute", "steps": steps}}
    if decimals is not None:
        defaults["decimals"] = decimals
    panels.append(
        {
            "type": "stat",
            "title": title,
            "id": nid(),
            "datasource": DS,
            "gridPos": {"h": h, "w": w, "x": x, "y": y},
            "fieldConfig": {"defaults": defaults, "overrides": []},
            "options": {
                "colorMode": "background",
                "reduceOptions": {"calcs": ["lastNotNull"]},
                "textMode": "auto",
            },
            "targets": [{"datasource": DS, "expr": expr, "legendFormat": legend, "refId": "A"}],
        }
    )


def bargauge(title, expr, legend, x, y, w=8, h=8, unit="short", maxv=None):
    defaults = {
        "unit": unit,
        "min": 0,
        "thresholds": {
            "mode": "absolute",
            "steps": [
                {"color": "green", "value": None},
                {"color": "orange", "value": 0.1},
                {"color": "red", "value": 0.3},
            ],
        },
    }
    if maxv is not None:
        defaults["max"] = maxv
    panels.append(
        {
            "type": "bargauge",
            "title": title,
            "id": nid(),
            "datasource": DS,
            "gridPos": {"h": h, "w": w, "x": x, "y": y},
            "fieldConfig": {"defaults": defaults, "overrides": []},
            "options": {
                "orientation": "horizontal",
                "displayMode": "gradient",
                "reduceOptions": {"calcs": ["lastNotNull"]},
            },
            "targets": [
                {
                    "datasource": DS,
                    "expr": expr,
                    "legendFormat": legend,
                    "refId": "A",
                    "instant": True,
                }
            ],
        }
    )


RED_BELOW = [{"color": "red", "value": None}, {"color": "green", "value": 1}]
GOOD_HIGH = [
    {"color": "red", "value": None},
    {"color": "orange", "value": 0.5},
    {"color": "green", "value": 0.6},
]

# ---------------- API / system performance ----------------
row("API service (system level)", 0)
stat("Model loaded (prod)", 'churn_model_loaded{env="production"}', 0, 1, thresholds=RED_BELOW)
stat("Served model", 'churn_model_info{env="production"}', 4, 1, w=8, legend="{{version}}")
panels[-1]["options"]["textMode"] = "name"
panels[-1]["targets"][0]["instant"] = True  # only the version currently served
panels[-1]["fieldConfig"]["defaults"]["thresholds"]["steps"][0]["color"] = "blue"
stat(
    "Requests / s",
    'sum(rate(churn_api_requests_total{env="production"}[1m]))',
    12,
    1,
    unit="reqps",
    decimals=2,
)
stat(
    "Error rate (5xx)",
    '(sum(rate(churn_api_requests_total{env="production",status=~"5.."}[5m])) or vector(0)) '
    '/ clamp_min(sum(rate(churn_api_requests_total{env="production"}[5m])), 1e-9)',
    16,
    1,
    unit="percentunit",
    thresholds=[{"color": "green", "value": None}, {"color": "red", "value": 0.05}],
)
stat(
    "p95 latency /predict",
    "histogram_quantile(0.95, sum by (le) (rate(churn_api_request_latency_seconds_bucket"
    '{env="production",endpoint="/predict"}[5m])))',
    20,
    1,
    unit="s",
    thresholds=[{"color": "green", "value": None}, {"color": "red", "value": 0.5}],
)
ts(
    "Throughput by endpoint",
    [
        (
            'sum by (endpoint, status) (rate(churn_api_requests_total{env="production"}[1m]))',
            "{{endpoint}} {{status}}",
        )
    ],
    0,
    5,
    unit="reqps",
)
ts(
    "Latency percentiles /predict",
    [
        (
            "histogram_quantile(0.50, sum by (le) (rate(churn_api_request_latency_seconds_bucket"
            '{env="production",endpoint="/predict"}[5m])))',
            "p50",
        ),
        (
            "histogram_quantile(0.95, sum by (le) (rate(churn_api_request_latency_seconds_bucket"
            '{env="production",endpoint="/predict"}[5m])))',
            "p95",
        ),
        (
            "histogram_quantile(0.99, sum by (le) (rate(churn_api_request_latency_seconds_bucket"
            '{env="production",endpoint="/predict"}[5m])))',
            "p99",
        ),
    ],
    8,
    5,
    unit="s",
)
ts(
    "API process resources",
    [
        ('rate(process_cpu_seconds_total{job="churn-api"}[1m])', "CPU cores {{env}}"),
        ('process_resident_memory_bytes{job="churn-api"} / 1024 / 1024', "RSS MB {{env}}"),
    ],
    16,
    5,
    unit="short",
)
ts(
    "Host CPU / memory",
    [
        ('100 - avg(rate(node_cpu_seconds_total{mode="idle"}[2m])) * 100', "CPU %"),
        ("100 * (1 - node_memory_MemAvailable_bytes / node_memory_MemTotal_bytes)", "Memory %"),
    ],
    0,
    13,
    w=12,
    unit="percent",
)
ts(
    "Errors by type",
    [("sum by (type) (increase(churn_api_errors_total[5m]))", "{{type}}")],
    12,
    13,
    w=12,
)

# ---------------- Model level ----------------
row("Model quality & drift (model level)", 21)
stat(
    "Data drift share",
    "churn_data_drift_share",
    0,
    22,
    unit="percentunit",
    thresholds=[
        {"color": "green", "value": None},
        {"color": "orange", "value": 0.15},
        {"color": "red", "value": 0.3},
    ],
)
stat(
    "Drift detected",
    "churn_data_drift_detected",
    4,
    22,
    thresholds=[{"color": "green", "value": None}, {"color": "red", "value": 1}],
)
stat(
    "Prediction drift p-value",
    "churn_prediction_drift_pvalue",
    8,
    22,
    decimals=4,
    thresholds=[{"color": "red", "value": None}, {"color": "green", "value": 0.01}],
)
stat("Live F1 (feedback)", "churn_live_f1", 12, 22, decimals=3, thresholds=GOOD_HIGH)
stat(
    "Live ROC-AUC",
    "churn_live_roc_auc",
    16,
    22,
    decimals=3,
    thresholds=[{"color": "red", "value": None}, {"color": "green", "value": 0.75}],
)
stat("Labelled samples", "churn_live_labelled_samples", 20, 22)
bargauge(
    "Per-feature drift score (Evidently)",
    "sort_desc(churn_feature_drift_score)",
    "{{feature}}",
    0,
    26,
    w=8,
    h=12,
)
ts(
    "Live quality over time",
    [
        ("churn_live_f1", "F1"),
        ("churn_live_precision", "precision"),
        ("churn_live_recall", "recall"),
        ("churn_live_accuracy", "accuracy"),
    ],
    8,
    26,
    unit="short",
)
ts(
    "Prediction mix & mean probability",
    [
        ('sum by (outcome) (rate(churn_predictions_total{env="production"}[5m]))', "{{outcome}}/s"),
        ("churn_prediction_mean_proba", "mean churn proba (monitoring window)"),
    ],
    16,
    26,
)
ts("Drift share over time", [("churn_data_drift_share", "drift share")], 8, 34, unit="percentunit")
bargauge(
    "Served probability distribution (last 1h)",
    'sum by (le) (increase(churn_prediction_probability_bucket{env="production"}[1h]))',
    "{{le}}",
    16,
    34,
)
panels[-1]["targets"][0]["format"] = "heatmap"  # cumulative buckets -> per-bucket counts
panels[-1]["options"]["orientation"] = "vertical"
panels[-1]["fieldConfig"]["defaults"]["thresholds"]["steps"] = [{"color": "blue", "value": None}]

dashboard = {
    "uid": "churn-mlops",
    "title": "Churn MLOps - Production Monitoring",
    "tags": ["churn", "mlops"],
    "timezone": "browser",
    "schemaVersion": 39,
    "version": 1,
    "refresh": "10s",
    "time": {"from": "now-1h", "to": "now"},
    "panels": panels,
}
out = Path(__file__).resolve().parents[1] / "monitoring/grafana/dashboards/churn.json"
out.write_text(json.dumps(dashboard, indent=2))
print(f"wrote {out} ({len(panels)} panels)")
