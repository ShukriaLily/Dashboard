"""Pavement data loading utilities for the dashboard.

Mirrors the bridge data_loader.py style with @st.cache_data decorators.
All artifact reads go through artifact_io — no direct Path or boto3 usage
for artifacts under outputs/.

The schema file lives at the project root and is read directly via Path
since it is not an artifact under outputs/.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd
import streamlit as st

from src.dashboard.artifact_io import (
    missing_artifact_message,
    read_csv_artifact,
    read_json_artifact,
    read_parquet_artifact,
)

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@st.cache_data(ttl=3600)
def load_pavement_predictions() -> pd.DataFrame:
    """Load pavement predictions CSV.

    Source: outputs/predictions/pavement_predictions.csv
    """
    df = read_csv_artifact("predictions", "pavement_predictions.csv")
    if df.empty:
        msg = missing_artifact_message("predictions", "pavement_predictions.csv")
        st.error(msg)
    return df


@st.cache_data(ttl=3600)
def load_prioritized_pavement() -> pd.DataFrame:
    """Load prioritized pavement segments CSV.

    Source: outputs/predictions/prioritized_pavement.csv
    """
    df = read_csv_artifact("predictions", "prioritized_pavement.csv")
    if df.empty:
        msg = missing_artifact_message("predictions", "prioritized_pavement.csv")
        st.error(msg)
    return df


@st.cache_data(ttl=3600)
def load_pavement_features() -> pd.DataFrame:
    """Load pavement features parquet.

    Source: outputs/artifacts/pavement_features.parquet
    """
    df = read_parquet_artifact("artifacts", "pavement_features.parquet")
    if df.empty:
        msg = missing_artifact_message("artifacts", "pavement_features.parquet")
        st.error(msg)
    return df


@st.cache_data(ttl=3600)
def load_pavement_history(segment_id: str) -> pd.DataFrame:
    """Return IRI history for one segment across ascending measurement_sequence.

    Filters the features parquet to the given segment_id and sorts by
    measurement_sequence ascending.

    Parameters
    ----------
    segment_id : str
        The challenge_segment_id to filter on.

    Returns
    -------
    pd.DataFrame
        Rows for the segment sorted by measurement_sequence, or empty DataFrame.
    """
    features = read_parquet_artifact("artifacts", "pavement_features.parquet")
    if features.empty:
        return pd.DataFrame()

    segment_df = features[features["challenge_segment_id"] == segment_id].copy()
    if segment_df.empty:
        return pd.DataFrame()

    if "measurement_sequence" in segment_df.columns:
        segment_df = segment_df.sort_values(
            "measurement_sequence", ascending=True
        ).reset_index(drop=True)

    return segment_df


@st.cache_data(ttl=3600)
def load_pavement_schema() -> dict:
    """Read pavement_dashboard_schema.json from the project root.

    This file is not under outputs/ so it is read directly via Path,
    not through artifact_io.

    Returns the schema dict with groupings: identifiers, current_condition,
    asset_context, prediction_fields, data_quality, and iri_thresholds.
    """
    schema_path = PROJECT_ROOT / "pavement_dashboard_schema.json"
    if not schema_path.exists():
        logger.error("Pavement schema not found at %s", schema_path)
        st.error(
            f"pavement_dashboard_schema.json not found at project root. "
            f"Expected: {schema_path}"
        )
        return {}
    try:
        with open(schema_path) as f:
            return json.load(f)
    except Exception as exc:
        logger.error("Failed to read pavement schema: %s", exc)
        return {}


@st.cache_data(ttl=3600)
def load_pavement_column_manifest() -> dict:
    """Load the pavement column manifest with KEEP/DROP decisions and roles.

    Source: outputs/reports/pavement_column_manifest.json

    Returns the full manifest dict including retained_columns,
    dropped_columns (each with dashboard_decision and role),
    and derivation_source_columns.
    """
    manifest = read_json_artifact("reports", "pavement_column_manifest.json")
    if not manifest:
        msg = missing_artifact_message("reports", "pavement_column_manifest.json")
        st.error(msg)
    return manifest


@st.cache_data(ttl=3600)
def load_metrics_report(asset_class: str) -> dict:
    """Load the model validation metrics report for an asset class.

    Parameters
    ----------
    asset_class : str
        Either "bridge" or "pavement".

    Source: outputs/reports/model_validation_{asset_class}.json
    """
    name = f"model_validation_{asset_class}.json"
    report = read_json_artifact("reports", name)
    if not report:
        msg = missing_artifact_message("reports", name)
        st.error(msg)
    return report
