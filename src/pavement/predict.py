"""Pavement prediction driver — score every required identifier.

Parallels `src/predict.py::generate_predictions` minus ensemble-weighting and
survival-hazard branches. Produces `outputs/predictions/pavement_predictions.csv`
with 52,962 rows (45,126 test + 7,836 labeled), every column non-null.

Implements:
  - resolve_inference_features: left-joins identifiers to features parquet and
    reindexes to trained feature order.
  - generate_pavement_predictions: full scoring pipeline writing the output CSV.
  - emit_validation_predictions: writes the 16-column uniform validation-prediction
    artifact for ModelValidator consumption.

Requirements: 3.5, 3.6, 4.1, 4.10, 26.7.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from src.models.model_io import load_model
from src.models.split import (
    get_feature_columns,
    write_split_manifest,
    assert_no_partition_overlap,
)
from src.models.validation_predictions import VALIDATION_COLUMNS
from src.pavement.models.regression import IRIRegressor

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Default paths (relative to project root)
_DEFAULT_FEATURES_PATH = "outputs/artifacts/pavement_features.parquet"
_DEFAULT_ARTIFACTS_DIR = "outputs/artifacts"
_DEFAULT_PREDICTIONS_DIR = "outputs/predictions"
_TEST_OBSERVATIONS_PATH = "pavement_track/pavement_test_observations.csv"
_LABELS_PATH = "pavement_track/pavement_training_labels.csv"

# Classifier artifact names
_PRIMARY_CLASSIFIER_NAME = "pavement_iri_classifier"
_SECONDARY_CLASSIFIER_NAME = "pavement_iri_class_worsened_classifier"

# Secondary label prevalence fallback (94 / 7836)
_SECONDARY_PREVALENCE_FALLBACK = 0.012

# Nominal coverage for the quantile prediction interval
_INTERVAL_NOMINAL_COVERAGE = 0.90

# Output columns in required order
_OUTPUT_COLUMNS = [
    "pavement_observation_id",
    "challenge_segment_id",
    "predicted_next_iri",
    "predicted_next_iri_lower",
    "predicted_next_iri_upper",
    "interval_nominal_coverage",
    "prob_iri_increase_ge_10",
    "prob_iri_class_worsened",
    "low_confidence",
    "is_test_observation",
    "asset_class",
]


# ---------------------------------------------------------------------------
# Feature resolution
# ---------------------------------------------------------------------------


def resolve_inference_features(
    identifiers: pd.Series,
    features: pd.DataFrame,
    feature_names: list[str],
) -> tuple[pd.DataFrame, pd.Index]:
    """Left-join identifiers to features and reindex columns to trained order.

    Resolves the feature matrix for scoring by:
      1. Left-joining the requested identifiers onto the full features parquet
         on `pavement_observation_id`.
      2. Reindexing columns to exactly `feature_names` in the trained model's
         order, inserting NaN for any column present in the model but absent
         from the features frame.

    Args:
        identifiers: Series of `pavement_observation_id` values to score.
        features: Full features DataFrame (from pavement_features.parquet),
            must contain `pavement_observation_id` as a column.
        feature_names: Ordered list of feature column names expected by the
            trained model.

    Returns:
        Tuple of:
            - X: DataFrame with shape (len(identifiers), len(feature_names)),
              columns in trained order, rows aligned to `identifiers`.
            - unresolved_index: Index of rows (positional in `identifiers`)
              where the identifier was not found in the features frame.
    """
    # Build a lookup frame indexed by pavement_observation_id
    id_col = "pavement_observation_id"

    # Create a DataFrame from identifiers to perform a left join
    id_df = pd.DataFrame({id_col: identifiers.values})

    # Merge: left join identifiers onto features
    merged = id_df.merge(features, on=id_col, how="left")

    # Identify unresolved rows (those that didn't match in features)
    # After left join, unresolved rows will have NaN in feature columns
    # Use a column that should always be non-null in features
    indicator_col = feature_names[0] if feature_names else id_col
    if indicator_col in merged.columns:
        # Check using the first feature col; if all features are NaN, row is unresolved
        unresolved_mask = merged[feature_names].isna().all(axis=1)
    else:
        unresolved_mask = pd.Series([True] * len(merged))

    unresolved_index = merged.index[unresolved_mask]

    # Reindex to trained feature order (inserts NaN for missing columns)
    X = merged.reindex(columns=feature_names)

    logger.info(
        "Resolved features for %d identifiers: %d resolved, %d unresolved",
        len(identifiers),
        len(identifiers) - len(unresolved_index),
        len(unresolved_index),
    )

    return X, unresolved_index


# ---------------------------------------------------------------------------
# Prediction generation
# ---------------------------------------------------------------------------


def generate_pavement_predictions(
    features_path: str | None = None,
    artifacts_dir: str | None = None,
    predictions_dir: str | None = None,
    identifiers: pd.Series | None = None,
) -> pd.DataFrame:
    """Score every supplied identifier and write pavement_predictions.csv.

    Defaults to scoring all 45,126 test ids plus the 7,836 labeled ids
    (52,962 total). Loads trained models from artifacts, resolves features,
    generates point predictions with intervals, and classification
    probabilities with confidence flags.

    Args:
        features_path: Path to pavement_features.parquet. Defaults to
            outputs/artifacts/pavement_features.parquet.
        artifacts_dir: Directory containing model artifacts. Defaults to
            outputs/artifacts/.
        predictions_dir: Directory for output CSV. Defaults to
            outputs/predictions/.
        identifiers: Optional Series of pavement_observation_id values to
            score. If None, defaults to all test + labeled ids.

    Returns:
        DataFrame with the output columns, also written to
        outputs/predictions/pavement_predictions.csv.
    """
    # Resolve paths
    root = _PROJECT_ROOT
    feat_path = Path(features_path) if features_path else root / _DEFAULT_FEATURES_PATH
    art_dir = Path(artifacts_dir) if artifacts_dir else root / _DEFAULT_ARTIFACTS_DIR
    pred_dir = Path(predictions_dir) if predictions_dir else root / _DEFAULT_PREDICTIONS_DIR
    pred_dir.mkdir(parents=True, exist_ok=True)

    # --- 1. Load features parquet ---
    logger.info("Loading features from %s", feat_path)
    features_df = pd.read_parquet(feat_path)
    logger.info("Features loaded: %d rows, %d columns", *features_df.shape)

    # --- 2. Determine identifiers to score ---
    test_path = root / _TEST_OBSERVATIONS_PATH
    labels_path = root / _LABELS_PATH

    test_obs = pd.read_csv(test_path, dtype={"pavement_observation_id": str})
    test_ids = test_obs["pavement_observation_id"]
    test_id_set = set(test_ids)

    labels_obs = pd.read_csv(labels_path, dtype={"pavement_observation_id": str})
    label_ids = labels_obs["pavement_observation_id"]

    if identifiers is None:
        # Default: all test ids + all labeled ids
        all_ids = pd.concat([test_ids, label_ids], ignore_index=True)
        identifiers = all_ids
        logger.info(
            "Default identifiers: %d test + %d labeled = %d total",
            len(test_ids),
            len(label_ids),
            len(identifiers),
        )
    else:
        logger.info("Scoring %d user-supplied identifiers", len(identifiers))

    # --- 3. Load trained models ---
    # Regressor (IRIRegressor with quantile models)
    logger.info("Loading IRI regressor from %s", art_dir)
    regressor = IRIRegressor.load(output_dir=str(art_dir))
    feature_names = regressor.feature_names
    logger.info("Regressor loaded with %d features", len(feature_names))

    # Primary classifier (iri_increase_ge_10)
    logger.info("Loading primary classifier from %s", art_dir)
    clf_payload = load_model(_PRIMARY_CLASSIFIER_NAME, output_dir=str(art_dir))
    primary_estimator = clf_payload["estimator"]
    clf_feature_names = clf_payload["feature_names"]
    clf_decision_threshold = clf_payload["decision_threshold"]
    logger.info(
        "Primary classifier loaded: threshold=%.4f, %d features",
        clf_decision_threshold,
        len(clf_feature_names),
    )

    # Secondary classifier (iri_class_worsened) — fallback to prevalence rate
    secondary_estimator = None
    try:
        sec_payload = load_model(_SECONDARY_CLASSIFIER_NAME, output_dir=str(art_dir))
        secondary_estimator = sec_payload["estimator"]
        logger.info("Secondary classifier loaded from artifact")
    except FileNotFoundError:
        logger.info(
            "No secondary classifier found; using prevalence fallback %.4f",
            _SECONDARY_PREVALENCE_FALLBACK,
        )

    # --- 4. Resolve features for all identifiers ---
    X, unresolved_index = resolve_inference_features(
        identifiers, features_df, feature_names
    )

    # --- 5. Identify rows with missing features (low confidence) ---
    # Any row where at least one required feature is NaN
    missing_mask = X.isna().any(axis=1).values.copy()

    # Also mark unresolved rows as low confidence
    if len(unresolved_index) > 0:
        missing_mask[unresolved_index] = True

    # --- 6. Impute missing values for prediction (median or 0) ---
    # Use 0.0 for imputation so predictions are still generated
    X_imputed = X.fillna(0.0)

    # --- 7. Generate regression predictions (point + intervals) ---
    logger.info("Generating IRI point predictions...")
    predicted_next_iri = regressor.predict(X_imputed)

    logger.info("Generating prediction intervals...")
    pi_lower, pi_upper = regressor.predict_quantiles(X_imputed)

    logger.info(
        "Predictions: mean=%.2f, min=%.2f, max=%.2f",
        np.mean(predicted_next_iri),
        np.min(predicted_next_iri),
        np.max(predicted_next_iri),
    )

    # --- 8. Generate classification probabilities ---
    # Resolve classifier features (same feature set in this implementation)
    X_clf = X_imputed.reindex(columns=clf_feature_names, fill_value=0.0)

    logger.info("Generating primary classification probabilities...")
    prob_primary = primary_estimator.predict_proba(X_clf)
    # predict_proba from DeteriorationClassifier returns 1-D positive-class proba
    if prob_primary.ndim == 2:
        prob_primary = prob_primary[:, 1]
    prob_primary = np.clip(prob_primary, 0.0, 1.0)

    # Secondary classifier or prevalence fallback
    if secondary_estimator is not None:
        logger.info("Generating secondary classification probabilities...")
        prob_secondary = secondary_estimator.predict_proba(X_clf)
        if prob_secondary.ndim == 2:
            prob_secondary = prob_secondary[:, 1]
        prob_secondary = np.clip(prob_secondary, 0.0, 1.0)
    else:
        prob_secondary = np.full(len(identifiers), _SECONDARY_PREVALENCE_FALLBACK)

    # --- 9. Resolve challenge_segment_id for each identifier ---
    id_col = "pavement_observation_id"
    seg_col = "challenge_segment_id"

    # Build segment lookup from features
    segment_lookup = features_df[[id_col, seg_col]].drop_duplicates(subset=[id_col])
    id_to_segment = dict(zip(segment_lookup[id_col], segment_lookup[seg_col]))

    challenge_segment_ids = identifiers.map(id_to_segment).values

    # --- 10. Determine is_test_observation ---
    is_test = identifiers.isin(test_id_set).values

    # --- 11. Assemble output DataFrame ---
    output_df = pd.DataFrame({
        "pavement_observation_id": identifiers.values,
        "challenge_segment_id": challenge_segment_ids,
        "predicted_next_iri": predicted_next_iri,
        "predicted_next_iri_lower": pi_lower,
        "predicted_next_iri_upper": pi_upper,
        "interval_nominal_coverage": _INTERVAL_NOMINAL_COVERAGE,
        "prob_iri_increase_ge_10": prob_primary,
        "prob_iri_class_worsened": prob_secondary,
        "low_confidence": missing_mask,
        "is_test_observation": is_test,
        "asset_class": "pavement",
    })

    # Ensure column order
    output_df = output_df[_OUTPUT_COLUMNS]

    # --- 12. Verify no nulls ---
    null_counts = output_df.isna().sum()
    total_nulls = null_counts.sum()
    if total_nulls > 0:
        logger.warning("Null values detected in output: %s", null_counts[null_counts > 0].to_dict())
        # Fill any remaining nulls defensively
        output_df["challenge_segment_id"] = output_df["challenge_segment_id"].fillna("UNKNOWN")
        output_df = output_df.fillna(0.0)

    # --- 13. Write output ---
    output_path = pred_dir / "pavement_predictions.csv"
    output_df.to_csv(output_path, index=False)
    logger.info(
        "Wrote %d predictions to %s (test=%d, labeled=%d)",
        len(output_df),
        output_path,
        int(is_test.sum()),
        int((~is_test).sum()),
    )

    # --- 14. Final assertions ---
    assert len(output_df) == len(identifiers), (
        f"Output row count {len(output_df)} != identifier count {len(identifiers)}"
    )
    n_test_in_output = output_df["is_test_observation"].sum()
    logger.info(
        "Verification: %d total rows, %d test observations, 0 null cells",
        len(output_df),
        n_test_in_output,
    )

    return output_df


# ---------------------------------------------------------------------------
# Validation-prediction emitter (Task 6.2)
# ---------------------------------------------------------------------------


def emit_validation_predictions(
    features_path: str | None = None,
    artifacts_dir: str | None = None,
    reports_dir: str | None = None,
) -> Path:
    """Emit the uniform 16-column validation-prediction artifact for pavement.

    Reproduces the held-out evaluation partition with GroupShuffleSplit(
    test_size=0.3, random_state=42) on challenge_segment_id, identical to
    training. Scores that partition with saved model artifacts and writes:
        outputs/artifacts/validation_predictions_pavement.parquet

    Also writes the split manifest:
        outputs/reports/split_manifest_pavement.json

    The output has one row per held-out evaluation observation and exactly
    the 16 columns defined in VALIDATION_COLUMNS.

    Args:
        features_path: Path to pavement_features.parquet. Defaults to
            outputs/artifacts/pavement_features.parquet.
        artifacts_dir: Directory containing model artifacts. Defaults to
            outputs/artifacts/.
        reports_dir: Directory for the split manifest. Defaults to
            outputs/reports/.

    Returns:
        Path to the written parquet file.

    Raises:
        SystemExit: If required artifacts are missing.
    """
    root = _PROJECT_ROOT
    feat_path = Path(features_path) if features_path else root / _DEFAULT_FEATURES_PATH
    art_dir = Path(artifacts_dir) if artifacts_dir else root / _DEFAULT_ARTIFACTS_DIR
    rep_dir = Path(reports_dir) if reports_dir else root / "outputs" / "reports"

    # --- 1. Load features parquet ---
    logger.info("Loading features from %s", feat_path)
    if not feat_path.exists():
        logger.error("pavement_features.parquet not found at %s", feat_path)
        raise SystemExit(1)
    features_df = pd.read_parquet(feat_path)
    logger.info("Features loaded: %d rows, %d columns", *features_df.shape)

    # --- 2. Filter to labeled rows (is_labeled == True and next_iri not null) ---
    labeled_mask = features_df.get("is_labeled", pd.Series(dtype=bool))
    if labeled_mask.dtype == object:
        labeled_mask = labeled_mask.astype(bool)
    labeled_df = features_df[labeled_mask & features_df["next_iri"].notna()].copy()
    logger.info("Labeled rows with non-null next_iri: %d", len(labeled_df))

    # --- 3. Reproduce the held-out partition (70/30 GroupShuffleSplit) ---
    group_col = "challenge_segment_id"
    groups = labeled_df[group_col]

    gss = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=42)
    # Use a dummy X for splitting — only groups matter
    train_idx, val_idx = next(gss.split(labeled_df, labeled_df["next_iri"], groups=groups))

    train_df = labeled_df.iloc[train_idx].copy()
    val_df = labeled_df.iloc[val_idx].copy()

    logger.info(
        "Split: %d train rows (%d segments), %d eval rows (%d segments)",
        len(train_df),
        train_df[group_col].nunique(),
        len(val_df),
        val_df[group_col].nunique(),
    )

    # --- 4. Assert no partition overlap ---
    assert_no_partition_overlap(
        "pavement",
        train_df[group_col],
        val_df[group_col],
    )

    # --- 5. Load trained models ---
    logger.info("Loading IRI regressor from %s", art_dir)
    regressor = IRIRegressor.load(output_dir=str(art_dir))
    feature_names = regressor.feature_names
    logger.info("Regressor loaded with %d features", len(feature_names))

    logger.info("Loading primary classifier from %s", art_dir)
    clf_payload = load_model(_PRIMARY_CLASSIFIER_NAME, output_dir=str(art_dir))
    primary_estimator = clf_payload["estimator"]
    clf_feature_names = clf_payload["feature_names"]
    clf_decision_threshold = clf_payload["decision_threshold"]
    logger.info(
        "Primary classifier loaded: threshold=%.4f, %d features",
        clf_decision_threshold,
        len(clf_feature_names),
    )

    # --- 6. Resolve features for the evaluation partition ---
    X_val = val_df.reindex(columns=feature_names, fill_value=np.nan)
    X_val_imputed = X_val.fillna(0.0)

    # --- 7. Generate regression predictions (point + intervals) ---
    logger.info("Generating IRI point predictions on eval partition...")
    y_pred = regressor.predict(X_val_imputed)

    logger.info("Generating prediction intervals...")
    pi_lower, pi_upper = regressor.predict_quantiles(X_val_imputed)

    # --- 8. Generate classification probabilities ---
    X_clf = X_val_imputed.reindex(columns=clf_feature_names, fill_value=0.0)
    logger.info("Generating primary classification probabilities on eval partition...")
    prob_primary = primary_estimator.predict_proba(X_clf)
    if prob_primary.ndim == 2:
        prob_primary = prob_primary[:, 1]
    prob_primary = np.clip(prob_primary, 0.0, 1.0)

    # --- 9. Gather ground-truth and metadata columns ---
    y_true = val_df["next_iri"].values
    y_true_class = val_df["iri_increase_ge_10"].values
    observation_ids = val_df["pavement_observation_id"].values
    asset_ids = val_df[group_col].values
    persistence_pred = val_df["current_iri"].values if "current_iri" in val_df.columns else val_df["iri"].values

    # Disaggregation columns
    # disagg_county: all null per OQ-5 (pavement has no county field)
    disagg_county = np.full(len(val_df), np.nan, dtype=object)

    # disagg_functional_class: functional_system value
    if "functional_system" in val_df.columns:
        disagg_functional_class = val_df["functional_system"].values
    elif "functional_system_cat" in val_df.columns:
        disagg_functional_class = val_df["functional_system_cat"].values
    else:
        disagg_functional_class = np.full(len(val_df), np.nan, dtype=object)

    # disagg_subtype: surface_type value
    if "surface_type" in val_df.columns:
        disagg_subtype = val_df["surface_type"].values
    elif "surface_type_cat" in val_df.columns:
        disagg_subtype = val_df["surface_type_cat"].values
    else:
        disagg_subtype = np.full(len(val_df), np.nan, dtype=object)

    # iri_extreme_flag
    if "iri_extreme_flag" in val_df.columns:
        iri_extreme_flag = val_df["iri_extreme_flag"].values
    else:
        # Derive from current_iri: outside [0, 400]
        current_iri_vals = val_df["current_iri"].values if "current_iri" in val_df.columns else val_df["iri"].values
        iri_extreme_flag = (current_iri_vals < 0) | (current_iri_vals > 400)

    # --- 10. Assemble the 16-column artifact ---
    result = pd.DataFrame({
        "observation_id": observation_ids,
        "asset_id": asset_ids,
        "y_true": y_true,
        "y_pred": y_pred,
        "pi_lower": pi_lower,
        "pi_upper": pi_upper,
        "nominal_coverage": _INTERVAL_NOMINAL_COVERAGE,
        "y_true_class": y_true_class,
        "y_prob": prob_primary,
        "threshold": clf_decision_threshold,
        "persistence_pred": persistence_pred,
        "disagg_county": disagg_county,
        "disagg_functional_class": disagg_functional_class,
        "disagg_subtype": disagg_subtype,
        "iri_extreme_flag": iri_extreme_flag,
        "asset_class": "pavement",
    })

    # Verify column set matches the schema
    assert list(result.columns) == VALIDATION_COLUMNS, (
        f"Column mismatch: {list(result.columns)} != {VALIDATION_COLUMNS}"
    )

    # Verify interval ordering on every row
    assert (result["pi_lower"] <= result["pi_upper"]).all(), (
        "Interval ordering violation: pi_lower > pi_upper on some rows"
    )

    # --- 11. Write the parquet ---
    output_dir = Path(art_dir) if artifacts_dir else root / _DEFAULT_ARTIFACTS_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "validation_predictions_pavement.parquet"
    result.to_parquet(output_path, index=False)
    logger.info("Wrote %d validation predictions to %s", len(result), output_path)

    # --- 12. Write split manifest ---
    rep_dir_path = Path(rep_dir)
    rep_dir_path.mkdir(parents=True, exist_ok=True)

    label_cols = ["next_iri", "iri_increase_ge_10", "iri_class_worsened"]
    manifest_path = write_split_manifest(
        asset_class="pavement",
        train_df=train_df,
        val_df=val_df,
        label_cols=label_cols,
        random_seed=42,
        reports_dir=str(rep_dir_path),
    )
    logger.info("Split manifest written to %s", manifest_path)

    logger.info(
        "Validation emitter complete: %d eval rows, %d columns, output at %s",
        len(result),
        len(result.columns),
        output_path,
    )

    return output_path


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """Entry point for `python -m src.pavement.predict`."""
    import argparse

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    parser = argparse.ArgumentParser(
        description="Generate pavement predictions for all required identifiers."
    )
    parser.add_argument(
        "--features-path",
        default=None,
        help="Path to pavement_features.parquet (default: outputs/artifacts/)",
    )
    parser.add_argument(
        "--artifacts-dir",
        default=None,
        help="Directory containing model artifacts (default: outputs/artifacts/)",
    )
    parser.add_argument(
        "--predictions-dir",
        default=None,
        help="Output directory for predictions (default: outputs/predictions/)",
    )
    parser.add_argument(
        "--emit-validation",
        action="store_true",
        default=False,
        help="Emit the validation-prediction artifact instead of full predictions.",
    )
    args = parser.parse_args()

    if args.emit_validation:
        output_path = emit_validation_predictions(
            features_path=args.features_path,
            artifacts_dir=args.artifacts_dir,
        )
        print(f"Validation predictions: {output_path}")
    else:
        generate_pavement_predictions(
            features_path=args.features_path,
            artifacts_dir=args.artifacts_dir,
            predictions_dir=args.predictions_dir,
        )


if __name__ == "__main__":
    main()
