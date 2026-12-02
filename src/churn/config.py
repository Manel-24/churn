"""Configuration helpers: project root resolution and params.yaml loading."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml


def project_root() -> Path:
    """Root of the repository.

    Overridable with ``PROJECT_ROOT`` so the same code runs on a laptop, in the
    training container and inside the Airflow workers (where the repo is mounted
    at ``/opt/project``).
    """
    env = os.getenv("PROJECT_ROOT")
    if env:
        return Path(env).resolve()
    return Path(__file__).resolve().parents[2]


def resolve(path: str | Path) -> Path:
    """Resolve a path from params.yaml relative to the project root."""
    p = Path(path)
    return p if p.is_absolute() else project_root() / p


@lru_cache(maxsize=4)
def _load(path: str) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def load_params(path: str | Path | None = None) -> dict[str, Any]:
    """Load ``params.yaml`` (cached)."""
    target = Path(path) if path else project_root() / "params.yaml"
    return _load(str(target.resolve()))
