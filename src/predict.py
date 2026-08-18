"""Prediction pipeline for bridge deterioration prediction.

Generates predictions for all 875 test observations by:
1. Loading trained classification models from outputs/artifacts/
2. Training regression models on cleaned_train.parquet (no saved regressor artifacts)
3. Creating ensemble combiners with inverse-RMSE / AUC weighting
4. Generating rating predictions and deterioration probabilities for all test obs
5. Handling the 164 unseen bridges (no prior labels) via feature-based generalization

Key insight: Unseen bridges still have valid features (age, condition, aadt,
inspection history) computed from their inspection records. The models generalize
to them through learned patterns — no special handling needed beyond valid features.

Outputs:
- DataFrame with: inspection_observation_id, predicted_next_rating, deterioration_probability,
  prediction_interval_lower, prediction_interval_upper
- Saved to outputs/predictions/bridge_predictions.csv
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from src.models.ensemble import ClassificationEnsemble, EnsembleRegressor
from src.models.regression import RatingRegressionModel, XGBoostRegressionModel

logger = logging.getLogger(__name__)

# Directories
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_ARTIFACTS_DIR = _PROJECT_ROOT / "outputs" / "artifacts"
_PREDICTIONS_DIR = _PROJECT_ROOT / "outputs" / "predictions"
_REPORTS_DIR = _PROJECT_ROOT / "outputs" / "reports"


# ---------------------------------------------------------------------------
# Feature set definition (must match what classifiers were trained on)
# ---------------------------------------------------------------------------

# Features used by classification models (extracted from saved artifact)
_CLASSIFICATION_FEATURES: list[str] | None = None  # loaded dynamically from artifact


def _get_feature_columns(artifact_data: dict) -> list[str]:
    """Extract feature column list from a loaded model artifact.

    Args:
        artifact_data: Dict loaded from .joblib artifact containing 'feature_names'.

    Returns:
        List of feature column names.
    """
    return artifact_data.get("feature_names", [])


# ---------------------------------------------------------------------------
# Model loading utilities
# ---------------------------------------------------------------------------


class _PositiveClassWrapper:
    """Wraps a sklearn-style classifier to return only positive class probability.

    The ClassificationEnsemble expects predict_proba() to return a 1-D array
    of positive-class probabilities. Sklearn classifiers (including
    CalibratedClassifierCV) return a 2-D array with shape (n_samples, 2).
    This wrapper extracts column 1 (positive class) automatically.
    """

    def __init__(self, model: Any):
        self._model = model

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        proba = self._model.predict_proba(X)
        if proba.ndim == 2:
            return proba[:, 1]
        return proba


def load_classifiers(
    artifacts_dir: Path = _ARTIFACTS_DIR,
) -> tuple[list[Any], list[str], list[str]]:
    """Load trained classification models from artifacts.

    Returns:
        Tuple of (models_list, model_names, feature_names)
        where models_list contains objects with predict_proba() method
        that returns 1-D positive-class probabilities.
    """
    models = []
    names = []
    feature_names: list[str] = []

    # Load LightGBM classifier
    lgb_path = artifacts_dir / "lgb_classifier.joblib"
    if lgb_path.exists():
        data = joblib.load(lgb_path)
        # Use calibrated model if available, otherwise raw model
        raw_model = data.get("calibrated_model") or data.get("model")
        if raw_model is not None:
            models.append(_PositiveClassWrapper(raw_model))
            names.append("lgb_classifier")
            if not feature_names:
                feature_names = data.get("feature_names", [])
            logger.info("Loaded LightGBM classifier from %s", lgb_path)

    # Load XGBoost classifier
    xgb_path = artifacts_dir / "xgb_classifier.joblib"
    if xgb_path.exists():
        data = joblib.load(xgb_path)
        raw_model = data.get("calibrated_model") or data.get("model")
        if raw_model is not None:
            models.append(_PositiveClassWrapper(raw_model))
            names.append("xgb_classifier")
            if not feature_names:
                feature_names = data.get("feature_names", [])
            logger.info("Loaded XGBoost classifier from %s", xgb_path)

    if not models:
        raise FileNotFoundError(
            f"No classifier artifacts found in {artifacts_dir}. "
            "Run classification training first (Task 5)."
        )

    return models, names, feature_names


def load_or_train_regressors(
    train_df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str = "next_lowest_applicable_rating",
    group_col: str = "challenge_bridge_id",
    artifacts_dir: Path = _ARTIFACTS_DIR,
) -> tuple[list[Any], list[str], list[float]]:
    """Load regression models from artifacts, or train them if not available.

    The regression models are trained using 70/30 GroupKFold split by bridge.
    Training also computes validation RMSE for inverse-RMSE weight computation.

    Args:
        train_df: Training DataFrame with features and target.
        feature_cols: List of feature column names.
        target_col: Target column name.
        group_col: Grouping column for GroupKFold split.
        artifacts_dir: Directory to load/save model artifacts.

    Returns:
        Tuple of (models_list, model_names, rmse_scores) for ensemble weighting.
    """
    models = []
    names = []
    rmse_scores = []

    # Check if saved regression artifacts exist
    lgb_path = artifacts_dir / "lgb_regressor.joblib"
    xgb_path = artifacts_dir / "xgb_regressor.joblib"

    if lgb_path.exists() and xgb_path.exists():
        logger.info("Loading regression models from saved artifacts...")
        lgb_data = joblib.load(lgb_path)
        xgb_data = joblib.load(xgb_path)

        # Extract models
        lgb_model = lgb_data.get("model") if isinstance(lgb_data, dict) else lgb_data
        xgb_model = xgb_data.get("model") if isinstance(xgb_data, dict) else xgb_data

        models = [lgb_model, xgb_model]
        names = ["lgb_regressor", "xgb_regressor"]

        # Try to get RMSE from saved reports
        rmse_scores = _load_rmse_from_report()
        if not rmse_scores:
            # Fallback: equal weights
            rmse_scores = [1.0, 1.0]

        return models, names, rmse_scores

    # --- Train regression models ---
    logger.info("Regression artifacts not found. Training models...")

    # Prepare features and target
    X = train_df[feature_cols].copy()
    y = train_df[target_col].values
    groups = train_df[group_col].values

    # 70/30 GroupKFold split — use first fold of a 3-fold split for ~70/30
    # Actually use a single split: take ~70% of groups for training
    unique_groups = train_df[group_col].unique()
    np.random.seed(42)
    unique_groups = np.array(unique_groups, dtype=str)
    np.random.shuffle(unique_groups)
    n_train_groups = int(len(unique_groups) * 0.7)
    train_groups = set(unique_groups[:n_train_groups])

    train_mask = train_df[group_col].isin(train_groups)
    val_mask = ~train_mask

    X_train, X_val = X[train_mask], X[val_mask]
    y_train, y_val = y[train_mask], y[val_mask]

    logger.info(
        "Train/Val split: %d train rows (%d bridges), %d val rows (%d bridges)",
        len(X_train),
        len(train_groups),
        len(X_val),
        len(unique_groups) - n_train_groups,
    )

    # Train LightGBM regressor
    lgb_model = RatingRegressionModel()
    lgb_results = lgb_model.train(X_train, y_train, X_val, y_val)
    lgb_rmse = lgb_results["rmse"]
    logger.info("LightGBM regressor RMSE: %.4f", lgb_rmse)

    # Train XGBoost regressor
    xgb_model = XGBoostRegressionModel()
    xgb_results = xgb_model.train(X_train, y_train, X_val, y_val)
    xgb_rmse = xgb_results["rmse"]
    logger.info("XGBoost regressor RMSE: %.4f", xgb_rmse)

    # Save artifacts
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        {
            "model": lgb_model.model,
            "feature_names": feature_cols,
            "best_iteration": lgb_model.best_iteration,
            "params": lgb_model.params,
            "model_type": "RatingRegressionModel",
        },
        lgb_path,
    )
    logger.info("Saved LightGBM regressor to %s", lgb_path)

    joblib.dump(
        {
            "model": xgb_model.model,
            "feature_names": feature_cols,
            "best_iteration": xgb_model.best_iteration,
            "params": xgb_model.params,
            "model_type": "XGBoostRegressionModel",
        },
        xgb_path,
    )
    logger.info("Saved XGBoost regressor to %s", xgb_path)

    # The models themselves have .predict() methods
    models = [lgb_model, xgb_model]
    names = ["lgb_regressor", "xgb_regressor"]
    rmse_scores = [lgb_rmse, xgb_rmse]

    # Update training report with regression metrics
    _update_training_report(lgb_results, xgb_results)

    return models, names, rmse_scores


def _load_rmse_from_report(
    reports_dir: Path = _REPORTS_DIR,
) -> list[float]:
    """Load RMSE scores from training report for weight computation.

    Returns:
        List of [lgb_rmse, xgb_rmse] or empty list if not available.
    """
    report_path = reports_dir / "training_report.json"
    if not report_path.exists():
        return []

    try:
        with open(report_path) as f:
            report = json.load(f)

        rmse_scores = []
        for key in ["regression_lgb", "regression_xgb"]:
            section = report.get(key, {})
            metrics = section.get("metrics", {})
            rmse = metrics.get("rmse")
            if rmse is not None and rmse > 0:
                rmse_scores.append(rmse)

        if len(rmse_scores) == 2:
            return rmse_scores
        return []
    except Exception as e:
        logger.warning("Could not load RMSE from training report: %s", e)
        return []


def _update_training_report(
    lgb_results: dict[str, Any],
    xgb_results: dict[str, Any],
    reports_dir: Path = _REPORTS_DIR,
) -> None:
    """Update training report with regression model metrics."""
    report_path = reports_dir / "training_report.json"

    # Load existing report or create new
    report: dict[str, Any] = {}
    if report_path.exists():
        with open(report_path) as f:
            report = json.load(f)

    # Add/update regression sections
    report["regression_lgb"] = {
        "hyperparameters": lgb_results.get("feature_importances", {}),
        "metrics": {
            "rmse": lgb_results.get("rmse"),
            "mae": lgb_results.get("mae"),
            "r2": lgb_results.get("r2"),
        },
        "best_iteration": lgb_results.get("best_iteration"),
    }

    report["regression_xgb"] = {
        "hyperparameters": xgb_results.get("feature_importances", {}),
        "metrics": {
            "rmse": xgb_results.get("rmse"),
            "mae": xgb_results.get("mae"),
            "r2": xgb_results.get("r2"),
        },
        "best_iteration": xgb_results.get("best_iteration"),
    }

    # Save
    reports_dir.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2, default=str)

    logger.info("Updated training report at %s", report_path)


# ---------------------------------------------------------------------------
# Prediction Pipeline
# ---------------------------------------------------------------------------


def generate_predictions(
    project_root: Path | str | None = None,
) -> pd.DataFrame:
    """Generate predictions for all 875 test observations.

    Full pipeline:
    1. Load test features from outputs/artifacts/cleaned_test.parquet
    2. Load or train regression models
    3. Create EnsembleRegressor with inverse-RMSE weights
    4. Generate rating predictions for all 875 test observations
    5. Load classification models from artifacts
    6. Create ClassificationEnsemble
    7. Generate deterioration probability predictions for all 875
    8. Handle 164 unseen bridges via feature-based generalization
       (they have valid features from their inspection records)

    Args:
        project_root: Project root directory. Defaults to auto-detected root.

    Returns:
        DataFrame with columns:
            - inspection_observation_id
            - predicted_next_rating
            - deterioration_probability
            - prediction_interval_lower
            - prediction_interval_upper
    """
    root = Path(project_root) if project_root else _PROJECT_ROOT
    artifacts_dir = root / "outputs" / "artifacts"
    predictions_dir = root / "outputs" / "predictions"
    predictions_dir.mkdir(parents=True, exist_ok=True)

    # --- 1. Load test features ---
    test_path = artifacts_dir / "cleaned_test.parquet"
    if not test_path.exists():
        raise FileNotFoundError(
            f"Test features not found at {test_path}. "
            "Run data cleaning pipeline first (Task 2)."
        )

    test_df = pd.read_parquet(test_path)
    n_test = len(test_df)
    logger.info("Loaded test features: %d observations", n_test)

    # Identify unseen bridges (those not in training data)
    train_path = artifacts_dir / "cleaned_train.parquet"
    if train_path.exists():
        train_df = pd.read_parquet(train_path)
        train_bridges = set(train_df["challenge_bridge_id"].unique())
        test_bridges = set(test_df["challenge_bridge_id"].unique())
        unseen_bridges = test_bridges - train_bridges
        n_unseen = len(unseen_bridges)
        n_unseen_obs = test_df[
            test_df["challenge_bridge_id"].isin(unseen_bridges)
        ].shape[0]
        logger.info(
            "Unseen bridges (no training labels): %d bridges, %d observations",
            n_unseen,
            n_unseen_obs,
        )
        logger.info(
            "These bridges have valid features from their inspection records — "
            "models generalize to them via learned patterns."
        )
    else:
        train_df = None
        logger.warning("Training data not found — cannot identify unseen bridges.")

    # --- 2. Load classifiers to determine shared feature set ---
    classifiers, clf_names, clf_features = load_classifiers(artifacts_dir)
    logger.info("Classification features (%d): %s", len(clf_features), clf_features[:5])

    # --- 3. Determine regression feature columns ---
    # Use the same features as the classifiers for consistency
    regression_features = clf_features.copy()

    # Verify all features are available in test data
    available_cols = set(test_df.columns)
    missing_features = [f for f in regression_features if f not in available_cols]
    if missing_features:
        logger.warning(
            "Features missing from test data: %s. Removing them.", missing_features
        )
        regression_features = [f for f in regression_features if f in available_cols]

    # --- 4. Load or train regression models ---
    if train_df is not None:
        # Verify features available in training data too
        train_available = set(train_df.columns)
        regression_features = [f for f in regression_features if f in train_available]

        reg_models, reg_names, rmse_scores = load_or_train_regressors(
            train_df=train_df,
            feature_cols=regression_features,
            target_col="next_lowest_applicable_rating",
            group_col="challenge_bridge_id",
            artifacts_dir=artifacts_dir,
        )
    else:
        raise RuntimeError(
            "Training data required for regression model training. "
            "Run data cleaning pipeline first."
        )

    # --- 5. Create EnsembleRegressor with inverse-RMSE weights ---
    ensemble_reg = EnsembleRegressor(
        models=reg_models,
        model_names=reg_names,
    )

    # Compute weights from RMSE if available
    if rmse_scores and all(r > 0 for r in rmse_scores):
        ensemble_reg.compute_weights_from_rmse(rmse_scores)
        logger.info(
            "Ensemble regression weights (inverse-RMSE): %s",
            dict(zip(reg_names, ensemble_reg.weights)),
        )
    else:
        logger.info("Using equal weights for regression ensemble (RMSE not available).")

    # --- 6. Generate rating predictions for all 875 test observations ---
    X_test_reg = test_df[regression_features].copy()

    # Handle any remaining NaN in features with median imputation
    for col in X_test_reg.columns:
        n_na = int(X_test_reg[col].isna().sum())
        if n_na > 0:
            median_val = X_test_reg[col].median()
            if pd.isna(median_val):
                median_val = 0.0
            X_test_reg[col] = X_test_reg[col].fillna(median_val)
            logger.info(
                "Imputed %d NaN values in test feature '%s' with median=%.2f",
                n_na,
                col,
                median_val,
            )

    # Generate predictions with intervals (uses quantile models from LightGBM/XGBoost)
    interval_results = ensemble_reg.predict_with_intervals(X_test_reg)
    rating_predictions = interval_results["predicted_next_rating"].values
    prediction_interval_lower = interval_results["prediction_interval_lower"].values
    prediction_interval_upper = interval_results["prediction_interval_upper"].values

    logger.info(
        "Rating predictions: mean=%.3f, std=%.3f, min=%.3f, max=%.3f",
        np.mean(rating_predictions),
        np.std(rating_predictions),
        np.min(rating_predictions),
        np.max(rating_predictions),
    )
    logger.info(
        "Prediction intervals: lower mean=%.3f, upper mean=%.3f, "
        "mean width=%.3f",
        np.mean(prediction_interval_lower),
        np.mean(prediction_interval_upper),
        np.mean(prediction_interval_upper - prediction_interval_lower),
    )

    # --- 7. Create ClassificationEnsemble ---
    clf_ensemble = ClassificationEnsemble(
        models=classifiers,
        model_names=clf_names,
    )
    # Equal weights for classifiers (AUC metrics not available in current report)
    logger.info("Classification ensemble using equal weights (AUC metrics not available).")

    # --- 8. Generate deterioration probability predictions ---
    X_test_clf = test_df[clf_features].copy()

    # Handle any remaining NaN in features
    for col in X_test_clf.columns:
        n_na = int(X_test_clf[col].isna().sum())
        if n_na > 0:
            median_val = X_test_clf[col].median()
            if pd.isna(median_val):
                median_val = 0.0
            X_test_clf[col] = X_test_clf[col].fillna(median_val)

    deterioration_probs = clf_ensemble.predict_proba(X_test_clf)
    logger.info(
        "Deterioration probabilities: mean=%.3f, std=%.3f, min=%.3f, max=%.3f",
        np.mean(deterioration_probs),
        np.std(deterioration_probs),
        np.min(deterioration_probs),
        np.max(deterioration_probs),
    )

    # --- 9. Assemble results DataFrame ---
    results = pd.DataFrame(
        {
            "inspection_observation_id": test_df["inspection_observation_id"].values,
            "predicted_next_rating": rating_predictions,
            "deterioration_probability": deterioration_probs,
            "prediction_interval_lower": prediction_interval_lower,
            "prediction_interval_upper": prediction_interval_upper,
        }
    )

    # --- Validation checks ---
    assert len(results) == n_test, (
        f"Expected {n_test} predictions, got {len(results)}"
    )
    assert results["predicted_next_rating"].between(0, 9).all(), (
        "Some rating predictions outside [0, 9]"
    )
    assert results["deterioration_probability"].between(0, 1).all(), (
        "Some probabilities outside [0, 1]"
    )
    assert results["inspection_observation_id"].notna().all(), (
        "Missing observation IDs in results"
    )
    assert not results["predicted_next_rating"].isna().any(), (
        "NaN in rating predictions"
    )
    assert not results["deterioration_probability"].isna().any(), (
        "NaN in deterioration probabilities"
    )
    assert results["prediction_interval_lower"].between(0, 9).all(), (
        "Some prediction interval lower bounds outside [0, 9]"
    )
    assert results["prediction_interval_upper"].between(0, 9).all(), (
        "Some prediction interval upper bounds outside [0, 9]"
    )
    assert (
        results["prediction_interval_lower"] <= results["prediction_interval_upper"]
    ).all(), "Lower interval bound exceeds upper bound"
    assert not results["prediction_interval_lower"].isna().any(), (
        "NaN in prediction interval lower bounds"
    )
    assert not results["prediction_interval_upper"].isna().any(), (
        "NaN in prediction interval upper bounds"
    )

    # Log info about unseen bridges in predictions
    if train_df is not None and unseen_bridges:
        unseen_mask = test_df["challenge_bridge_id"].isin(unseen_bridges)
        unseen_results = results[unseen_mask.values]
        logger.info(
            "Unseen bridge predictions (n=%d): "
            "rating mean=%.3f, deterioration_prob mean=%.3f",
            len(unseen_results),
            unseen_results["predicted_next_rating"].mean(),
            unseen_results["deterioration_probability"].mean(),
        )

    # --- Save predictions ---
    output_path = predictions_dir / "bridge_predictions.csv"
    results.to_csv(output_path, index=False)
    logger.info("Predictions saved to %s (%d rows)", output_path, len(results))

    return results


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------


def main() -> None:
    """CLI entry point for generating predictions."""
    import argparse

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    parser = argparse.ArgumentParser(
        description="Generate bridge deterioration predictions for all test observations."
    )
    parser.add_argument(
        "--project-root",
        type=str,
        default=None,
        help="Project root directory (auto-detected if not specified)",
    )
    args = parser.parse_args()

    root = Path(args.project_root) if args.project_root else None

    results = generate_predictions(project_root=root)

    print(f"\n{'='*60}")
    print("Prediction Generation Complete")
    print(f"{'='*60}")
    print(f"Total predictions: {len(results)}")
    print(f"Rating range: [{results['predicted_next_rating'].min():.2f}, "
          f"{results['predicted_next_rating'].max():.2f}]")
    print(f"Rating mean: {results['predicted_next_rating'].mean():.3f}")
    print(f"Deterioration prob range: [{results['deterioration_probability'].min():.3f}, "
          f"{results['deterioration_probability'].max():.3f}]")
    print(f"Deterioration prob mean: {results['deterioration_probability'].mean():.3f}")
    print(f"Prediction interval lower: mean={results['prediction_interval_lower'].mean():.3f}")
    print(f"Prediction interval upper: mean={results['prediction_interval_upper'].mean():.3f}")
    mean_width = (results['prediction_interval_upper'] - results['prediction_interval_lower']).mean()
    print(f"Mean interval width: {mean_width:.3f}")
    print(f"\nOutput: outputs/predictions/bridge_predictions.csv")


if __name__ == "__main__":
    main()
