"""Artifact I/O chokepoint for the dashboard.

This is the only module that touches Path or boto3 for artifact reads.
All dashboard loaders call through here; none constructs file paths or
S3 keys directly.

When S3_BUCKET is non-empty, every read goes to s3://$S3_BUCKET/<prefix>/<name>.
Otherwise reads resolve to PROJECT_ROOT/outputs/<prefix>/<name>, preserving
today's local behavior bit for bit.

On S3 failure or a read exceeding S3_READ_TIMEOUT_S: up to S3_MAX_ATTEMPTS total
attempts, then an error message naming the prefix and file, then an empty
DataFrame (or empty dict for JSON) — never a terminated process.
"""

from __future__ import annotations

import io
import json
import logging
import os
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PREFIXES = ("artifacts", "predictions", "submission", "reports")

S3_READ_TIMEOUT_S = 10
S3_MAX_ATTEMPTS = 3

# Mapping from prefix/name patterns to suggested Makefile targets.
_MAKE_TARGETS: dict[str, str] = {
    "artifacts": "all",
    "predictions": "predict",
    "submission": "predict",
    "reports": "evaluate",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _s3_bucket() -> str:
    """Return the configured S3 bucket name, or empty string for local mode."""
    return os.environ.get("S3_BUCKET", "")


def _local_path(prefix: str, name: str) -> Path:
    """Resolve a local artifact path."""
    return PROJECT_ROOT / "outputs" / prefix / name


def _make_target_for(prefix: str, name: str) -> str:
    """Determine a reasonable Makefile target for a given artifact."""
    # More specific matches first
    lower_name = name.lower()
    if "pavement" in lower_name and "prediction" in lower_name:
        return "pavement-predict"
    if "bridge" in lower_name and "prediction" in lower_name:
        return "predict"
    if "submission" in lower_name or prefix == "submission":
        return "predict"
    if "prioriti" in lower_name:
        return "predict"
    if "validation" in lower_name or "metrics" in lower_name:
        return "evaluate"
    if "feature" in lower_name:
        return "features"
    if "clean" in lower_name:
        return "data"
    return _MAKE_TARGETS.get(prefix, "all")


def missing_artifact_message(prefix: str, name: str) -> str:
    """Produce a user-facing message for an absent artifact.

    Returns the single message shape:
        "outputs/<prefix>/<name> not found. Produce it with: make <target>"
    """
    target = _make_target_for(prefix, name)
    return f"outputs/{prefix}/{name} not found. Produce it with: make {target}"


def artifact_exists(prefix: str, name: str) -> bool:
    """Check whether an artifact exists (locally or on S3).

    Returns True if the artifact can be found, False otherwise.
    Never raises.
    """
    bucket = _s3_bucket()
    if bucket:
        try:
            import boto3
            from botocore.config import Config as BotoConfig

            config = BotoConfig(
                read_timeout=S3_READ_TIMEOUT_S,
                retries={"max_attempts": 0},
            )
            s3 = boto3.client("s3", config=config)
            s3.head_object(Bucket=bucket, Key=f"{prefix}/{name}")
            return True
        except Exception:
            return False
    else:
        return _local_path(prefix, name).exists()


# ---------------------------------------------------------------------------
# S3 read internals
# ---------------------------------------------------------------------------


def _read_s3_bytes(prefix: str, name: str) -> bytes | None:
    """Read raw bytes from S3 with retry. Returns None on exhaustion."""
    import boto3
    from botocore.config import Config as BotoConfig

    bucket = _s3_bucket()
    key = f"{prefix}/{name}"
    config = BotoConfig(
        read_timeout=S3_READ_TIMEOUT_S,
        connect_timeout=S3_READ_TIMEOUT_S,
        retries={"max_attempts": 0},  # we handle retries ourselves
    )

    last_exc: Exception | None = None
    for attempt in range(S3_MAX_ATTEMPTS):
        try:
            s3 = boto3.client("s3", config=config)
            response = s3.get_object(Bucket=bucket, Key=key)
            return response["Body"].read()
        except Exception as exc:
            last_exc = exc
            logger.warning(
                "S3 read attempt %d/%d failed for s3://%s/%s: %s",
                attempt + 1,
                S3_MAX_ATTEMPTS,
                bucket,
                key,
                exc,
            )

    logger.error(
        "All %d S3 read attempts exhausted for s3://%s/%s: %s",
        S3_MAX_ATTEMPTS,
        bucket,
        key,
        last_exc,
    )
    return None


# ---------------------------------------------------------------------------
# Public read functions
# ---------------------------------------------------------------------------


def read_csv_artifact(prefix: str, name: str, **kw: Any) -> pd.DataFrame:
    """Read a CSV artifact. Returns empty DataFrame on failure.

    Parameters
    ----------
    prefix : str
        One of PREFIXES (e.g. "predictions", "artifacts").
    name : str
        File name within the prefix directory.
    **kw
        Extra keyword arguments passed to ``pd.read_csv``.
    """
    bucket = _s3_bucket()
    if bucket:
        data = _read_s3_bytes(prefix, name)
        if data is None:
            logger.error(
                "Cannot read CSV artifact %s/%s from S3.", prefix, name
            )
            return pd.DataFrame()
        try:
            return pd.read_csv(io.BytesIO(data), **kw)
        except Exception as exc:
            logger.error(
                "Failed to parse CSV from s3://%s/%s/%s: %s",
                bucket,
                prefix,
                name,
                exc,
            )
            return pd.DataFrame()
    else:
        path = _local_path(prefix, name)
        if not path.exists():
            return pd.DataFrame()
        try:
            return pd.read_csv(path, **kw)
        except Exception as exc:
            logger.error("Failed to read local CSV %s: %s", path, exc)
            return pd.DataFrame()


def read_parquet_artifact(prefix: str, name: str) -> pd.DataFrame:
    """Read a Parquet artifact. Returns empty DataFrame on failure.

    Parameters
    ----------
    prefix : str
        One of PREFIXES.
    name : str
        File name within the prefix directory.
    """
    bucket = _s3_bucket()
    if bucket:
        data = _read_s3_bytes(prefix, name)
        if data is None:
            logger.error(
                "Cannot read Parquet artifact %s/%s from S3.", prefix, name
            )
            return pd.DataFrame()
        try:
            return pd.read_parquet(io.BytesIO(data))
        except Exception as exc:
            logger.error(
                "Failed to parse Parquet from s3://%s/%s/%s: %s",
                bucket,
                prefix,
                name,
                exc,
            )
            return pd.DataFrame()
    else:
        path = _local_path(prefix, name)
        if not path.exists():
            return pd.DataFrame()
        try:
            return pd.read_parquet(path)
        except Exception as exc:
            logger.error("Failed to read local Parquet %s: %s", path, exc)
            return pd.DataFrame()


def read_json_artifact(prefix: str, name: str) -> dict:
    """Read a JSON artifact. Returns empty dict on failure.

    Parameters
    ----------
    prefix : str
        One of PREFIXES.
    name : str
        File name within the prefix directory.
    """
    bucket = _s3_bucket()
    if bucket:
        data = _read_s3_bytes(prefix, name)
        if data is None:
            logger.error(
                "Cannot read JSON artifact %s/%s from S3.", prefix, name
            )
            return {}
        try:
            return json.loads(data.decode("utf-8"))
        except Exception as exc:
            logger.error(
                "Failed to parse JSON from s3://%s/%s/%s: %s",
                bucket,
                prefix,
                name,
                exc,
            )
            return {}
    else:
        path = _local_path(prefix, name)
        if not path.exists():
            return {}
        try:
            with open(path) as f:
                return json.load(f)
        except Exception as exc:
            logger.error("Failed to read local JSON %s: %s", path, exc)
            return {}
