"""Compute SHAP-based explainability for trained bridge deterioration models.

Loads the trained LightGBM regressor and classifier, computes:
1. Global feature importance (mean |SHAP|) on training sample
2. Batch SHAP values for all 875 test observations
3. Partial dependence plot data for top 5 globally important features
4. Leakage flag checks for unexpected feature importance

Saves results to:
- outputs/reports/feature_importance.json (global importance + flags)
- outputs/artifacts/shap_values.parquet (per-observation SHAP values for test set)
- outputs/reports/partial_dependence.json (PDP data for top 5 features)

**Validates**: Requirement 5, Tasks 8.2, 8.3, 8.5, 8.6, 8.7
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import partial_dependence

from src.explainer import ModelExplainer

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "outputs" / "artifacts"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"

REGRESSOR_PATH = ARTIFACTS_DIR / "lgb_regressor.joblib"
CLASSIFIER_PATH = ARTIFACTS_DIR / "lgb_classifier.joblib"
TRAIN_DATA_PATH = ARTIFACTS_DIR / "cleaned_train.parquet"
TEST_DATA_PATH = ARTIFACTS_DIR / "cleaned_test.parquet"
IMPORTANCE_OUTPUT_PATH = REPORTS_DIR / "feature_importance.json"
SHAP_VALUES_OUTPUT_PATH = ARTIFACTS_DIR / "shap_values.parquet"
PDP_OUTPUT_PATH = REPORTS_DIR / "partial_dependence.json"

# Number of rows to sample for global importance computation
SAMPLE_SIZE = 200
# Number of grid points for partial dependence plots
PDP_GRID_RESOLUTION = 50


def load_model_from_artifact(artifact_path: Path) -> tuple:
    """Load a model artifact dict and extract the underlying model.

    Args:
        artifact_path: Path to the .joblib artifact.

    Returns:
        Tuple of (model, feature_names, model_type).
    """
    artifact = joblib.load(artifact_path)

    if isinstance(artifact, dict):
        model = artifact["model"]
        feature_names = artifact.get("feature_names", [])
        model_type = artifact.get("model_type", "regression")
    else:
        # Direct model object
        model = artifact
        feature_names = []
        model_type = "regression"

    return model, feature_names, model_type


def compute_and_save_global_importance() -> dict:
    """Compute global feature importance for regression and classification models.

    Loads models, samples training data, computes mean |SHAP| values,
    flags unexpected importance, and saves results to JSON.

    Returns:
        Dict with "regression" and "classification" importance rankings.
    """
    # Load training data
    logger.info("Loading training data from %s", TRAIN_DATA_PATH)
    train_df = pd.read_parquet(TRAIN_DATA_PATH)

    # Load regressor
    logger.info("Loading regression model from %s", REGRESSOR_PATH)
    reg_model, reg_features, _ = load_model_from_artifact(REGRESSOR_PATH)

    # Load classifier
    logger.info("Loading classification model from %s", CLASSIFIER_PATH)
    clf_model, clf_features, _ = load_model_from_artifact(CLASSIFIER_PATH)

    # Prepare feature samples — use first SAMPLE_SIZE rows
    sample_size = min(SAMPLE_SIZE, len(train_df))
    logger.info("Using %d rows for SHAP computation", sample_size)

    # Regression features
    reg_X = train_df[reg_features].head(sample_size)

    # Classification features
    clf_X = train_df[clf_features].head(sample_size)

    # Compute regression importance
    logger.info("Computing regression global importance...")
    reg_explainer = ModelExplainer(reg_model, model_type="regression")
    reg_importance = reg_explainer.compute_global_importance(reg_X)

    # Compute classification importance
    logger.info("Computing classification global importance...")
    clf_explainer = ModelExplainer(clf_model, model_type="classification")
    clf_importance = clf_explainer.compute_global_importance(clf_X)

    # Flag unexpected importance for both models (Task 8.6)
    logger.info("Checking for unexpected feature importance (leakage indicators)...")
    reg_flagged = reg_explainer.flag_unexpected_importance(reg_importance)
    clf_flagged = clf_explainer.flag_unexpected_importance(clf_importance)

    if reg_flagged:
        logger.warning(
            "Regression: suspect features in top importance: %s", reg_flagged
        )
    if clf_flagged:
        logger.warning(
            "Classification: suspect features in top importance: %s", clf_flagged
        )

    # Build output
    result = {
        "regression": reg_importance,
        "classification": clf_importance,
    }

    # Add flagged features if any
    if reg_flagged or clf_flagged:
        result["flagged_features"] = {
            "regression": reg_flagged,
            "classification": clf_flagged,
        }

    # Save to JSON (Task 8.7 — importance rankings)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(IMPORTANCE_OUTPUT_PATH, "w") as f:
        json.dump(result, f, indent=2)
    logger.info("Saved feature importance rankings to %s", IMPORTANCE_OUTPUT_PATH)

    # Log top 5 for each model type
    logger.info("--- Regression Top 5 ---")
    for i, (feat, val) in enumerate(list(reg_importance.items())[:5], 1):
        logger.info("  %d. %s: %.4f", i, feat, val)

    logger.info("--- Classification Top 5 ---")
    for i, (feat, val) in enumerate(list(clf_importance.items())[:5], 1):
        logger.info("  %d. %s: %.4f", i, feat, val)

    return result


def compute_batch_shap_for_test() -> pd.DataFrame:
    """Compute SHAP values for all 875 test observations (Task 8.3).

    Loads the regression model and test features, computes SHAP values
    for every test observation using explain_batch(), and saves the result
    as a Parquet file.

    Returns:
        DataFrame of SHAP values (one row per test observation, columns = features).
    """
    # Load test data
    logger.info("Loading test data from %s", TEST_DATA_PATH)
    test_df = pd.read_parquet(TEST_DATA_PATH)
    logger.info("Test data shape: %s", test_df.shape)

    # Load regressor (primary model for explanations)
    logger.info("Loading regression model for batch SHAP...")
    reg_model, reg_features, _ = load_model_from_artifact(REGRESSOR_PATH)

    # Extract features for test observations
    test_X = test_df[reg_features]
    logger.info(
        "Computing batch SHAP values for %d test observations with %d features...",
        len(test_X),
        len(reg_features),
    )

    # Compute batch SHAP using the ModelExplainer
    reg_explainer = ModelExplainer(reg_model, model_type="regression")
    shap_df = reg_explainer.explain_batch(test_X)

    # Add observation ID for linking back to predictions
    if "inspection_observation_id" in test_df.columns:
        shap_df.insert(0, "inspection_observation_id", test_df["inspection_observation_id"].values)

    # Save to Parquet (Task 8.7 — SHAP values)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    shap_df.to_parquet(SHAP_VALUES_OUTPUT_PATH, index=False)
    logger.info(
        "Saved SHAP values (%d rows x %d cols) to %s",
        len(shap_df),
        len(shap_df.columns),
        SHAP_VALUES_OUTPUT_PATH,
    )

    return shap_df


def compute_partial_dependence_data(top_n: int = 5) -> dict:
    """Compute partial dependence plot data for top N globally important features (Task 8.5).

    Uses sklearn's partial_dependence() on the regression model to compute
    PDP data for the top features identified by global importance.

    Args:
        top_n: Number of top features to compute PDP for (default 5).

    Returns:
        Dict with PDP data for each feature, suitable for JSON serialization.
    """
    # Load the feature importance to identify top features
    if IMPORTANCE_OUTPUT_PATH.exists():
        with open(IMPORTANCE_OUTPUT_PATH) as f:
            importance_data = json.load(f)
        reg_importance = importance_data.get("regression", {})
    else:
        logger.warning("Feature importance file not found; computing on the fly.")
        reg_importance = {}

    # Get top N features by importance
    sorted_features = sorted(reg_importance.items(), key=lambda x: x[1], reverse=True)
    top_features = [feat for feat, _ in sorted_features[:top_n]]

    if not top_features:
        logger.error("No features found for PDP computation.")
        return {}

    logger.info("Computing PDP for top %d features: %s", top_n, top_features)

    # Load model and training data for PDP computation
    reg_model, reg_features, _ = load_model_from_artifact(REGRESSOR_PATH)
    train_df = pd.read_parquet(TRAIN_DATA_PATH)

    # Use a sample of training data for PDP (full data can be slow)
    sample_size = min(300, len(train_df))
    X_sample = train_df[reg_features].head(sample_size).copy()

    # Cast integer columns to float to avoid sklearn PDP issues with integer data
    for col in X_sample.select_dtypes(include=["int", "int32", "int64"]).columns:
        X_sample[col] = X_sample[col].astype(float)

    pdp_data = {}
    for feature in top_features:
        if feature not in reg_features:
            logger.warning("Feature '%s' not in model features; skipping PDP.", feature)
            continue

        feature_idx = reg_features.index(feature)
        logger.info("  Computing PDP for '%s' (index %d)...", feature, feature_idx)

        try:
            result = partial_dependence(
                reg_model,
                X_sample,
                features=[feature_idx],
                grid_resolution=PDP_GRID_RESOLUTION,
                kind="average",
            )

            # Extract grid values and average predictions
            grid_values = result["grid_values"][0]
            avg_predictions = result["average"][0]

            pdp_data[feature] = {
                "grid_values": grid_values.tolist(),
                "average_prediction": avg_predictions.tolist(),
                "feature_min": float(X_sample[feature].min()),
                "feature_max": float(X_sample[feature].max()),
                "feature_mean": float(X_sample[feature].mean()),
            }
        except Exception as e:
            logger.error("Failed to compute PDP for '%s': %s", feature, e)
            continue

    # Save PDP data to JSON
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(PDP_OUTPUT_PATH, "w") as f:
        json.dump(pdp_data, f, indent=2)
    logger.info("Saved partial dependence data for %d features to %s", len(pdp_data), PDP_OUTPUT_PATH)

    return pdp_data


def main():
    """Run the complete explainability pipeline.

    Executes:
    1. Global feature importance computation (Task 8.2)
    2. Batch SHAP for all test observations (Task 8.3)
    3. Partial dependence plots for top 5 features (Task 8.5)
    4. Leakage flag checks (Task 8.6 — done as part of global importance)
    5. Saves all artifacts (Task 8.7)
    """
    logger.info("=" * 60)
    logger.info("EXPLAINABILITY PIPELINE")
    logger.info("=" * 60)

    # Step 1: Global importance (also handles Task 8.6 leakage flags)
    logger.info("\n--- Step 1: Global Feature Importance ---")
    compute_and_save_global_importance()

    # Step 2: Batch SHAP for all test observations
    logger.info("\n--- Step 2: Batch SHAP for Test Observations ---")
    compute_batch_shap_for_test()

    # Step 3: Partial dependence plots for top 5 features
    logger.info("\n--- Step 3: Partial Dependence Plots ---")
    compute_partial_dependence_data(top_n=5)

    logger.info("\n" + "=" * 60)
    logger.info("EXPLAINABILITY PIPELINE COMPLETE")
    logger.info("=" * 60)
    logger.info("Outputs:")
    logger.info("  - %s", IMPORTANCE_OUTPUT_PATH)
    logger.info("  - %s", SHAP_VALUES_OUTPUT_PATH)
    logger.info("  - %s", PDP_OUTPUT_PATH)


if __name__ == "__main__":
    main()
