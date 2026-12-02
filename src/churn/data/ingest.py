"""Data ingestion.

* ``download``      : bootstrap the raw dataset from its public source.
* ``ingest_batches``: append new batches dropped in ``data/incoming`` to the raw
                      dataset (used by the Airflow ingestion DAG), archive them
                      and return the new dataset fingerprint.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from churn.config import load_params, resolve
from churn.logging_utils import get_logger, log_event

logger = get_logger(__name__)


def file_md5(path: str | Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str | None = None, dest: str | Path | None = None, timeout: int = 30) -> Path:
    """Download the raw CSV. Raises on HTTP errors so orchestrators can retry."""
    import urllib.request

    params = load_params()["data"]
    url = url or params["source_url"]
    dest = resolve(dest or params["raw_path"])
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    with urllib.request.urlopen(url, timeout=timeout) as resp, open(tmp, "wb") as out:  # noqa: S310
        shutil.copyfileobj(resp, out)
    # validate it is a readable CSV before replacing the previous version (atomic swap)
    pd.read_csv(tmp, nrows=5)
    tmp.replace(dest)
    log_event(logger, "dataset downloaded", url=url, path=str(dest), md5=file_md5(dest))
    return dest


def list_incoming(incoming_dir: str | Path | None = None) -> list[Path]:
    params = load_params()["data"]
    folder = resolve(incoming_dir or params["incoming_dir"])
    return sorted(folder.glob("*.csv"))


def ingest_batches(
    incoming_dir: str | Path | None = None,
    raw_path: str | Path | None = None,
    archive_dir: str | Path | None = None,
) -> dict:
    """Append every CSV of ``incoming_dir`` to the raw dataset and archive it."""
    params = load_params()["data"]
    raw_path = resolve(raw_path or params["raw_path"])
    archive = resolve(archive_dir or params["archive_dir"])
    archive.mkdir(parents=True, exist_ok=True)

    batches = list_incoming(incoming_dir)
    if not batches:
        log_event(logger, "no new batch to ingest")
        return {"batches": 0, "new_rows": 0, "md5": file_md5(raw_path)}

    raw = pd.read_csv(raw_path)
    new_frames = [pd.read_csv(b) for b in batches]
    new = pd.concat(new_frames, ignore_index=True)
    missing = set(raw.columns) - set(new.columns)
    if missing:
        raise ValueError(f"incoming batch is missing columns: {sorted(missing)}")

    id_col = params["id_column"]
    merged = pd.concat([raw, new[raw.columns]], ignore_index=True)
    merged = merged.drop_duplicates(subset=[id_col], keep="last")
    merged.to_csv(raw_path, index=False)

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    for b in batches:
        shutil.move(str(b), archive / f"{stamp}_{b.name}")

    result = {
        "batches": len(batches),
        "new_rows": int(len(new)),
        "total_rows": int(len(merged)),
        "md5": file_md5(raw_path),
    }
    log_event(logger, "batches ingested", **result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batches", action="store_true", help="ingest data/incoming batches")
    args = parser.parse_args()
    print(ingest_batches() if args.batches else download())
