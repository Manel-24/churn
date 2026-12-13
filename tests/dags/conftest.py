"""Make DAG helper modules importable in local and CI test environments."""

from __future__ import annotations

import sys
from pathlib import Path

DAG_FOLDER = Path(__file__).resolve().parents[2] / "airflow" / "dags"
if str(DAG_FOLDER) not in sys.path:
    sys.path.insert(0, str(DAG_FOLDER))
