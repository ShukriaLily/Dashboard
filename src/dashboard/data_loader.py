"""Data loading utilities for the dashboard.

Loads prediction outputs and raw data for visualization.
"""

import numpy as np
import pandas as pd
import streamlit as st

from src.dashboard.artifact_io import (
    artifact_exists,
    missing_artifact_message,
    read_csv_artifact,
    read_json_artifact,
    read_parquet_artifact,
    PROJECT_ROOT,
)


# Resolve paths relative to project root (used for source data, not artifacts)
BRIDGE_TRACK_DIR = PROJECT_ROOT / "bridge_track"


@st.cache_data
def load_predictions() -> pd.DataFrame:
    """Load bridge predictions CSV."""
    df = read_csv_artifact("predictions", "bridge_predictions.csv")
    if df.empty:
        st.error(missing_artifact_message("predictions", "bridge_predictions.csv"))
    return df


@st.cache_data
def load_prioritized() -> pd.DataFrame:
    """Load prioritized bridges CSV."""
    df = read_csv_artifact("predictions", "prioritized_bridges.csv")
    if df.empty:
        st.error(missing_artifact_message("predictions", "prioritized_bridges.csv"))
    return df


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



@st.cache_data
def load_training_labels() -> pd.DataFrame:
    """Load bridge training labels (ground truth)."""
    path = BRIDGE_TRACK_DIR / "bridge_training_labels.csv"
    if not path.exists():
        st.error(f"Training labels not found: {path}.")
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data
def load_training_report() -> dict:
    """Load the training report JSON with saved metrics."""
    report = read_json_artifact("reports", "training_report.json")
    return report


@st.cache_data
def load_validation_predictions() -> pd.DataFrame:
    """Generate predictions on the 30% validation set using saved models.

    Recreates the same 70/30 GroupShuffleSplit (random_state=42) used
    during training, then runs inference on the held-out portion. This
    gives honest, unbiased accuracy metrics since these observations
    were NOT seen during model training.

    Returns:
        DataFrame with columns: inspection_observation_id, actual_rating,
        predicted_rating, actual_deteriorated, predicted_deterioration_prob,
        plus the challenge_bridge_id for joining.
    """
    import joblib
    from sklearn.model_selection import GroupShuffleSplit

    # Load training data
    train_df = read_parquet_artifact("artifacts", "cleaned_train.parquet")
    if train_df.empty:
        return pd.DataFrame()

    # Load models — check existence via artifact_io, load via joblib from local path
    if not all(
        artifact_exists("artifacts", name)
        for name in [
            "lgb_regressor.joblib",
            "xgb_regressor.joblib",
            "lgb_classifier.joblib",
            "xgb_classifier.joblib",
        ]
    ):
        return pd.DataFrame()

    # Resolve local paths for joblib loading (artifact_io does not support joblib)
    artifacts_dir = PROJECT_ROOT / "outputs" / "artifacts"
    lgb_reg_data = joblib.load(artifacts_dir / "lgb_regressor.joblib")
    xgb_reg_data = joblib.load(artifacts_dir / "xgb_regressor.joblib")
    lgb_clf_data = joblib.load(artifacts_dir / "lgb_classifier.joblib")
    xgb_clf_data = joblib.load(artifacts_dir / "xgb_classifier.joblib")

    # Get feature names from classifier artifacts
    feature_names = lgb_clf_data.get("feature_names", [])
    if not feature_names:
        feature_names = xgb_clf_data.get("feature_names", [])
    if not feature_names:
        return pd.DataFrame()

    # Filter to rows that have the regression target
    target_col = "next_lowest_applicable_rating"
    clf_target_col = "deteriorated_next_inspection"

    df_with_target = train_df.dropna(subset=[target_col])

    # Recreate the same 70/30 split used during training
    groups = df_with_target["challenge_bridge_id"]
    gss = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=42)

    # Get available features
    available_features = [f for f in feature_names if f in df_with_target.columns]
    X_all = df_with_target[available_features]
    y_all = df_with_target[target_col]

    _, val_idx = next(gss.split(X_all, y_all, groups=groups))

    # Extract validation set
    X_val = X_all.iloc[val_idx].copy()
    y_val_rating = y_all.iloc[val_idx].values
    val_obs_ids = df_with_target["inspection_observation_id"].iloc[val_idx].values
    val_bridge_ids = df_with_target["challenge_bridge_id"].iloc[val_idx].values

    # Get deterioration labels for validation set
    y_val_deteriorated = None
    if clf_target_col in df_with_target.columns:
        y_val_deteriorated = df_with_target[clf_target_col].iloc[val_idx].values

    # Handle NaN in features
    X_val = X_val.fillna(0)

    # --- Regression predictions (ensemble average) ---
    lgb_reg_model = lgb_reg_data["model"] if isinstance(lgb_reg_data, dict) else lgb_reg_data
    xgb_reg_model = xgb_reg_data["model"] if isinstance(xgb_reg_data, dict) else xgb_reg_data

    pred_lgb = lgb_reg_model.predict(X_val)
    pred_xgb = xgb_reg_model.predict(X_val)
    predicted_ratings = np.clip((pred_lgb + pred_xgb) / 2, 0, 9)

    # --- Classification predictions (ensemble average) ---
    lgb_clf_model = lgb_clf_data.get("calibrated_model") or lgb_clf_data.get("model")
    xgb_clf_model = xgb_clf_data.get("calibrated_model") or xgb_clf_data.get("model")

    # Handle predict_proba output shape
    def _get_positive_proba(model, X):
        proba = model.predict_proba(X)
        if hasattr(proba, "ndim") and proba.ndim == 2:
            return proba[:, 1]
        return proba

    prob_lgb = _get_positive_proba(lgb_clf_model, X_val)
    prob_xgb = _get_positive_proba(xgb_clf_model, X_val)
    predicted_probs = np.clip((prob_lgb + prob_xgb) / 2, 0, 1)

    # Assemble results
    result = pd.DataFrame({
        "inspection_observation_id": val_obs_ids,
        "challenge_bridge_id": val_bridge_ids,
        "actual_rating": y_val_rating,
        "predicted_rating": predicted_ratings,
        "predicted_deterioration_prob": predicted_probs,
    })

    if y_val_deteriorated is not None:
        result["actual_deteriorated"] = y_val_deteriorated

    return result


@st.cache_data
def load_test_reasonableness() -> pd.DataFrame:
    """Compare test predictions against last known ratings for reasonableness.

    Joins test predictions with the bridge's most recent historical rating
    to compute the predicted change and flag unreasonable jumps.

    Returns:
        DataFrame with predicted vs. last known rating and change metrics.
    """
    predictions = load_predictions()
    test_obs = load_test_observations()
    history = load_inspection_history()

    if predictions.empty or test_obs.empty or history.empty:
        return pd.DataFrame()

    # Join predictions with test obs to get bridge IDs
    merged = predictions.merge(
        test_obs[["inspection_observation_id", "challenge_bridge_id"]],
        on="inspection_observation_id",
        how="left",
    )

    # Get last known rating per bridge from history
    latest_hist = (
        history[["challenge_bridge_id", "lowest_applicable_rating", "snapshot_year"]]
        .sort_values("snapshot_year")
        .drop_duplicates(subset=["challenge_bridge_id"], keep="last")
        .rename(columns={"lowest_applicable_rating": "last_known_rating",
                         "snapshot_year": "last_inspection_year"})
    )

    merged = merged.merge(latest_hist, on="challenge_bridge_id", how="left")

    # Compute change metrics
    merged["predicted_change"] = merged["predicted_next_rating"] - merged["last_known_rating"]
    merged["abs_change"] = merged["predicted_change"].abs()

    # Flag unreasonable predictions (jump > 2 rating points in one cycle)
    merged["unreasonable_jump"] = merged["abs_change"] > 2.0

    # Compute whether prediction stays within historical range
    # (using the confidence interval)
    merged["interval_contains_last"] = (
        (merged["prediction_interval_lower"] <= merged["last_known_rating"])
        & (merged["last_known_rating"] <= merged["prediction_interval_upper"])
    )

    return merged


@st.cache_data
def load_feature_importance() -> dict:
    """Load global feature importance from JSON.

    Returns
    -------
    dict
        Feature importance dict with keys like 'regression' and 'classification'.
        Returns empty dict if file missing or on error.
    """
    return read_json_artifact("reports", "feature_importance.json")


@st.cache_data
def load_shap_values() -> pd.DataFrame:
    """Load SHAP values from parquet file.

    Returns per-bridge SHAP values quantifying each feature's contribution
    to individual predictions.
    """
    df = read_parquet_artifact("artifacts", "shap_values.parquet")
    if df.empty:
        st.error(missing_artifact_message("artifacts", "shap_values.parquet"))
    return df
