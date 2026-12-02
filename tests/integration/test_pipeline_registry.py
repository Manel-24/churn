"""End-to-end: preprocess -> train (MLflow) -> evaluate -> register -> promote -> rollback.

Runs against a throw-away project root and a temporary SQLite MLflow store.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import yaml

from tests.conftest import make_customers

pytestmark = pytest.mark.integration
ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def project(tmp_path, monkeypatch):
    params = yaml.safe_load((ROOT / "params.yaml").read_text())
    params["train"]["cv_folds"] = 2
    params["train"]["candidates"] = ["logistic_regression", "random_forest"]
    params["train"]["models"]["random_forest"]["n_estimators"] = 30
    params["evaluate"]["quality_gate"] = {"min_roc_auc": 0.6, "min_f1": 0.3, "min_recall": 0.2}
    (tmp_path / "params.yaml").write_text(yaml.safe_dump(params))
    (tmp_path / "data/raw").mkdir(parents=True)
    make_customers(600, seed=3).to_csv(tmp_path / "data/raw/telco_churn.csv", index=False)

    monkeypatch.setenv("PROJECT_ROOT", str(tmp_path))
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    from churn.config import _load

    _load.cache_clear()
    yield tmp_path
    _load.cache_clear()
    shutil.rmtree(tmp_path / "mlruns", ignore_errors=True)


def test_full_lifecycle(project):
    import mlflow

    from churn.data import preprocess, validate
    from churn.models import evaluate, registry, train

    assert validate.run()["success"]
    preprocess.run()
    meta = train.run()
    scores = evaluate.run()

    assert (project / "models/model.joblib").exists()
    assert scores["quality_gate_passed"]
    assert (project / "reports/figures/roc_curve.png").exists()

    # the selected run must be in MLflow with its CV metrics and model artefact
    run = mlflow.get_run(meta["run_id"])
    assert "cv_f1_mean" in run.data.metrics and "holdout_roc_auc" in run.data.metrics

    v1 = registry.register()
    assert v1["version"] == 1
    first = registry.promote()
    assert first["promoted"] and first["reason"] == "no production model yet"

    v2 = registry.register()
    decision = registry.promote(force=True)
    assert decision["promoted"] and decision["challenger_version"] == v2["version"]

    status = registry.status()
    assert status["production"] == 2 and status["previous_production"] == 1

    rolled = registry.rollback()
    assert rolled["production_version"] == 1
    assert registry.status()["production"] == 1


def test_quality_gate_blocks_registration(project):
    from churn.data import preprocess
    from churn.models import evaluate, registry, train

    params = yaml.safe_load((project / "params.yaml").read_text())
    params["evaluate"]["quality_gate"] = {"min_roc_auc": 0.99}
    (project / "params.yaml").write_text(yaml.safe_dump(params))
    from churn.config import _load

    _load.cache_clear()
    preprocess.run()
    train.run()
    assert not evaluate.run()["quality_gate_passed"]
    with pytest.raises(registry.QualityGateError):
        registry.register()
