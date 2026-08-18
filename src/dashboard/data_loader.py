"""Data loading utilities for the dashboard.

Loads prediction outputs and raw data for visualization.
"""

from pathlib import Path

import pandas as pd
import streamlit as st


# Resolve paths relative to project root
PROJECT_ROOT = Path(__file__).resolve().parents[2]
PREDICTIONS_DIR = PROJECT_ROOT / "outputs" / "predictions"
ARTIFACTS_DIR = PROJECT_ROOT / "outputs" / "artifacts"
BRIDGE_TRACK_DIR = PROJECT_ROOT / "bridge_track"


@st.cache_data
def load_predictions() -> pd.DataFrame:
    """Load bridge predictions CSV."""
    path = PREDICTIONS_DIR / "bridge_predictions.csv"
    if not path.exists():
        st.error(f"Predictions file not found: {path}. Run the pipeline first.")
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data
def load_prioritized() -> pd.DataFrame:
    """Load prioritized bridges CSV."""
    path = PREDICTIONS_DIR / "prioritized_bridges.csv"
    if not path.exists():
        st.error(f"Prioritized bridges file not found: {path}. Run the pipeline first.")
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data
def load_inspection_history() -> pd.DataFrame:
    """Load bridge inspection history."""
    path = BRIDGE_TRACK_DIR / "bridge_inspection_history.csv"
    if not path.exists():
        st.error(f"Inspection history not found: {path}.")
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data
def load_inventory() -> pd.DataFrame:
    """Load bridge inventory data."""
    path = BRIDGE_TRACK_DIR / "bridge_inventory.csv"
    if not path.exists():
        st.error(f"Bridge inventory not found: {path}.")
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data
def load_test_observations() -> pd.DataFrame:
    """Load test observations."""
    path = BRIDGE_TRACK_DIR / "bridge_test_observations.csv"
    if not path.exists():
        st.error(f"Test observations not found: {path}.")
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data
def load_merged_data() -> pd.DataFrame:
    """Load and merge predictions with prioritization and inventory data.

    Returns a comprehensive DataFrame suitable for filtering and display.
    """
    predictions = load_predictions()
    prioritized = load_prioritized()
    test_obs = load_test_observations()
    history = load_inspection_history()
    inventory = load_inventory()

    if predictions.empty or prioritized.empty:
        return pd.DataFrame()

    # Test observations have challenge_bridge_id and inspection_observation_id
    # Join predictions with test obs to get bridge IDs
    test_cols = [c for c in ["inspection_observation_id", "challenge_bridge_id"]
                 if c in test_obs.columns]
    merged = predictions.merge(
        test_obs[test_cols].drop_duplicates(),
        on="inspection_observation_id",
        how="left",
    )

    # Get latest inspection data per bridge from history (for condition/aadt/year info)
    if not history.empty and "challenge_bridge_id" in merged.columns:
        hist_cols = ["challenge_bridge_id", "lowest_applicable_rating",
                     "condition_class", "aadt", "snapshot_year", "year_built"]
        available_hist_cols = [c for c in hist_cols if c in history.columns]
        # Take the latest inspection per bridge
        latest_hist = (
            history[available_hist_cols]
            .sort_values("snapshot_year" if "snapshot_year" in history.columns else "challenge_bridge_id")
            .drop_duplicates(subset=["challenge_bridge_id"], keep="last")
        )
        merged = merged.merge(latest_hist, on="challenge_bridge_id", how="left")

    # Join with prioritized to get risk_score and priority_tier
    if not prioritized.empty and "challenge_bridge_id" in merged.columns:
        prioritized_cols = ["challenge_bridge_id", "risk_score", "priority_tier",
                           "top_contributing_factors", "cluster_id"]
        available_cols = [c for c in prioritized_cols if c in prioritized.columns]
        merged = merged.merge(
            prioritized[available_cols].drop_duplicates(),
            on="challenge_bridge_id",
            how="left",
        )

    # Join with inventory to get county and functional class
    if not inventory.empty and "challenge_bridge_id" in merged.columns:
        inv_cols = ["challenge_bridge_id", "county", "bridge_functional_class",
                    "bridge_functional_class_desc", "approx_latitude", "approx_longitude"]
        available_inv_cols = [c for c in inv_cols if c in inventory.columns]
        # Inventory may have multiple rows per bridge (one per inspection sequence)
        inv_dedup = inventory[available_inv_cols].drop_duplicates(
            subset=["challenge_bridge_id"], keep="last"
        )
        merged = merged.merge(inv_dedup, on="challenge_bridge_id", how="left")

    return merged
