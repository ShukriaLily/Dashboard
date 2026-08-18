"""High-uncertainty visual flag component.

Validates: Requirement 7.6
When prediction_interval_upper - prediction_interval_lower > 2, display amber warning.
"""

import streamlit as st
import pandas as pd


HIGH_UNCERTAINTY_THRESHOLD = 2.0


def compute_interval_width(row) -> float:
    """Compute the prediction interval width for a row."""
    return row["prediction_interval_upper"] - row["prediction_interval_lower"]


def is_high_uncertainty(row) -> bool:
    """Check if a prediction has high uncertainty (interval > 2)."""
    return compute_interval_width(row) > HIGH_UNCERTAINTY_THRESHOLD


def show_uncertainty_flag(row):
    """Display amber warning if prediction has high uncertainty."""
    width = compute_interval_width(row)
    if width > HIGH_UNCERTAINTY_THRESHOLD:
        st.markdown(
            f":orange[⚠️ **High Uncertainty** — Prediction interval width: "
            f"{width:.2f} rating points (> {HIGH_UNCERTAINTY_THRESHOLD}). "
            f"Additional review recommended.]"
        )


def flag_uncertain_bridges(df: pd.DataFrame) -> pd.DataFrame:
    """Add a high_uncertainty column to a predictions DataFrame."""
    df = df.copy()
    df["interval_width"] = (
        df["prediction_interval_upper"] - df["prediction_interval_lower"]
    )
    df["high_uncertainty"] = df["interval_width"] > HIGH_UNCERTAINTY_THRESHOLD
    return df
