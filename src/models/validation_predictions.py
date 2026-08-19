"""Uniform validation-prediction emitter for both asset classes.

Lifts the split-and-score logic into a pipeline stage and produces the
16-column parquet artifact that ModelValidator consumes. The bridge emitter
adds quantile intervals that the dashboard loader omits, which
Interval_Coverage needs.

This module is additive — it does not modify the bridge training or
prediction modules.
"""

from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit

from src.models.split import get_feature_columns, write_split_manifest, assert_no_partition_overlap

logger = logging.getLogger(__name__)

# Resolve paths relative to project root.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = PROJECT_ROOT / "outputs" / "artifacts"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"

# Column schema for the uniform validation-prediction artifact.
VALIDATION_COLUMNS = [
    "observation_id",
    "asset_id",
    "y_true",
    "y_pred",
    "pi_lower",
    "pi_upper",
    "nominal_coverage",
    "y_true_class",
    "y_prob",
    "threshold",
    "persistence_pred",
    "disagg_county",
    "disagg_functional_class",
    "disagg_subtype",
    "iri_extreme_flag",
    "asset_class",
]


def _load_bridge_models() -> dict:
    """Load all four bridge model artifacts.

    Returns:
        Dictionary with keys 'lgb_reg', 'xgb_reg', 'lgb_clf', 'xgb_clf',
        each containing the artifact dict.
    """
    lgb_reg = joblib.load(ARTIFACTS_DIR / "lgb_regressor.joblib")
    xgb_reg = joblib.load(ARTIFACTS_DIR / "xgb_regressor.joblib")
    lgb_clf = joblib.load(ARTIFACTS_DIR / "lgb_classifier.joblib")
    xgb_clf = joblib.load(ARTIFACTS_DIR / "xgb_classifier.joblib")

    return {
        "lgb_reg": lgb_reg,
        "xgb_reg": xgb_reg,
        "lgb_clf": lgb_clf,
        "xgb_clf": xgb_clf,
    }


def _get_positive_proba(model, X: pd.DataFrame) -> np.ndarray:
    """Extract positive-class probability from a classifier's predict_proba output."""
    proba = model.predict_proba(X)
    if hasattr(proba, "ndim") and proba.ndim == 2:
        return proba[:, 1]
    return np.asarray(proba)


def _write_bridge_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    n_train: int,
    n_val: int,
) -> Path:
    """Compute bridge classification metrics and write to JSON.

    Produces `outputs/reports/bridge_classification_metrics.json` in the same
    schema as `pavement_classification_metrics.json` for the
    `deteriorated_next_inspection` label. This closes OQ-2.

    Args:
        y_true: Ground truth binary labels (deteriorated_next_inspection).
        y_prob: Predicted positive-class probabilities.
        threshold: Decision threshold used to binarize probabilities.
        n_train: Number of training partition rows.
        n_val: Number of evaluation partition rows.

    Returns:
        Path to the written JSON file.
    """
    # Binarize predictions at the given threshold
    y_pred_class = (y_prob >= threshold).astype(int)

    # Core metrics
    auc_roc = float(roc_auc_score(y_true, y_prob))
    auc_pr = float(average_precision_score(y_true, y_prob))
    f1 = float(f1_score(y_true, y_pred_class))
    precision = float(precision_score(y_true, y_pred_class, zero_division=0))
    recall_val = float(recall_score(y_true, y_pred_class, zero_division=0))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred_class))

    # Prevalence
    positive = int(np.sum(y_true == 1))
    negative = int(np.sum(y_true == 0))
    total = positive + negative
    rate = positive / total if total > 0 else 0.0

    # Confusion matrix as 2D list [[TN, FP], [FN, TP]]
    cm = confusion_matrix(y_true, y_pred_class).tolist()

    metrics = {
        "asset_class": "bridge",
        "label": "deteriorated_next_inspection",
        "auc_roc": auc_roc,
        "auc_pr": auc_pr,
        "f1": f1,
        "threshold": float(threshold),
        "prevalence": {
            "rate": round(rate, 4),
            "positive": positive,
            "negative": negative,
            "total": total,
        },
        "confusion_matrix": cm,
        "precision": precision,
        "recall": recall_val,
        "balanced_accuracy": bal_acc,
        "training_rows": n_train,
        "evaluation_rows": n_val,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = REPORTS_DIR / "bridge_classification_metrics.json"
    with open(output_path, "w") as f:
        json.dump(metrics, f, indent=2)

    logger.info(
        "Wrote bridge classification metrics to %s (AUC-ROC=%.4f, PR-AUC=%.4f, F1=%.4f)",
        output_path,
        auc_roc,
        auc_pr,
        f1,
    )
    return output_path


def _train_quantile_models(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    base_params: dict,
) -> tuple:
    """Train LightGBM quantile models at alpha=0.05 and 0.95.

    Uses the same base hyperparameters as the main LGB regressor but
    overrides the objective to quantile.

    Returns:
        Tuple of (lower_model, upper_model) fitted LGBMRegressors.
    """
    import lightgbm as lgb

    quantile_params = {k: v for k, v in base_params.items()}
    # Remove non-LightGBM keys
    for key in ["model_type", "is_unbalance"]:
        quantile_params.pop(key, None)

    results = []
    for alpha in (0.05, 0.95):
        qp = {**quantile_params}
        qp["objective"] = "quantile"
        qp["alpha"] = alpha
        qp["metric"] = "quantile"
        # Use fewer estimators for quantile — faster and sufficient
        qp["n_estimators"] = min(qp.get("n_estimators", 500), 500)

        model = lgb.LGBMRegressor(**qp)
        model.fit(
            X_train,
            y_train,
            eval_X=X_val,
            eval_y=y_val,
            eval_metric="quantile",
            callbacks=[
                lgb.early_stopping(stopping_rounds=50, verbose=False),
                lgb.log_evaluation(period=0),
            ],
        )
        results.append(model)
        logger.info("Quantile model alpha=%.2f trained, best iter=%d", alpha, model.best_iteration_)

    return results[0], results[1]


def emit_validation_predictions_bridge() -> tuple[Path, Path]:
    """Emit the uniform validation-prediction artifact for bridges.

    Reproduces the held-out 30% partition with GroupShuffleSplit(test_size=0.3,
    random_state=42), identical to training and to the existing
    src/dashboard/data_loader.py::load_validation_predictions.

    Scores the held-out partition with saved artifacts and writes:
      outputs/artifacts/validation_predictions_bridge.parquet

    Also writes the split manifest:
      outputs/reports/split_manifest_bridge.json

    Returns:
        Tuple of (parquet_path, manifest_path).

    Raises:
        SystemExit: If required artifacts are missing.
    """
    # Load training data
    train_path = ARTIFACTS_DIR / "cleaned_train.parquet"
    if not train_path.exists():
        logger.error("cleaned_train.parquet not found at %s", train_path)
        raise SystemExit(1)

    train_df = pd.read_parquet(train_path)

    # Load models
    models = _load_bridge_models()
    feature_names = models["lgb_clf"]["feature_names"]

    # The regression and classification targets
    target_col = "next_lowest_applicable_rating"
    clf_target_col = "deteriorated_next_inspection"

    # Filter to rows that have the regression target
    df_with_target = train_df.dropna(subset=[target_col]).copy()

    # Recreate the same 70/30 split
    groups = df_with_target["challenge_bridge_id"]
    gss = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=42)

    # Get available features (matching the logic in data_loader.py)
    available_features = [f for f in feature_names if f in df_with_target.columns]
    X_all = df_with_target[available_features]
    y_all = df_with_target[target_col]

    train_idx, val_idx = next(gss.split(X_all, y_all, groups=groups))

    # Extract train and validation sets
    X_train = X_all.iloc[train_idx].copy()
    y_train = y_all.iloc[train_idx].values
    X_val = X_all.iloc[val_idx].copy()
    y_val_rating = y_all.iloc[val_idx].values

    val_obs_ids = df_with_target["inspection_observation_id"].iloc[val_idx].values
    val_bridge_ids = df_with_target["challenge_bridge_id"].iloc[val_idx].values

    # Get deterioration labels for validation set
    y_val_deteriorated = df_with_target[clf_target_col].iloc[val_idx].values

    # Get persistence prediction (current lowest applicable rating)
    persistence_pred = df_with_target["lowest_applicable_rating"].iloc[val_idx].values

    # Get disaggregation columns
    disagg_county = df_with_target["county"].iloc[val_idx].values
    disagg_functional_class = df_with_target["bridge_functional_class"].iloc[val_idx].values
    disagg_subtype = df_with_target["is_culvert"].iloc[val_idx].values

    # Handle NaN in features for prediction
    X_val_filled = X_val.fillna(0)
    X_train_filled = X_train.fillna(0)

    # --- Regression predictions (ensemble average) ---
    lgb_reg_model = models["lgb_reg"]["model"]
    xgb_reg_model = models["xgb_reg"]["model"]

    pred_lgb = lgb_reg_model.predict(X_val_filled)
    pred_xgb = xgb_reg_model.predict(X_val_filled)
    y_pred = np.clip((pred_lgb + pred_xgb) / 2, 0, 9)

    # --- Quantile intervals ---
    # Train LGB quantile models on the training partition
    lgb_params = models["lgb_reg"].get("params", {})
    lower_model, upper_model = _train_quantile_models(
        X_train_filled, y_train, X_val_filled, y_val_rating, lgb_params
    )

    pi_lower_raw = lower_model.predict(X_val_filled)
    pi_upper_raw = upper_model.predict(X_val_filled)

    # Post-process: ensure lower <= upper and clip to [0, 9]
    pi_lower = np.clip(np.minimum(pi_lower_raw, pi_upper_raw), 0, 9)
    pi_upper = np.clip(np.maximum(pi_lower_raw, pi_upper_raw), 0, 9)

    # --- Classification predictions (ensemble average) ---
    lgb_clf_model = models["lgb_clf"].get("calibrated_model") or models["lgb_clf"]["model"]
    xgb_clf_model = models["xgb_clf"].get("calibrated_model") or models["xgb_clf"]["model"]

    prob_lgb = _get_positive_proba(lgb_clf_model, X_val_filled)
    prob_xgb = _get_positive_proba(xgb_clf_model, X_val_filled)
    y_prob = np.clip((prob_lgb + prob_xgb) / 2, 0, 1)

    # Decision threshold (average of the two)
    threshold_lgb = models["lgb_clf"].get("decision_threshold", 0.5)
    threshold_xgb = models["xgb_clf"].get("decision_threshold", 0.5)
    threshold = (threshold_lgb + threshold_xgb) / 2

    # --- Assemble the 16-column artifact ---
    result = pd.DataFrame({
        "observation_id": val_obs_ids,
        "asset_id": val_bridge_ids,
        "y_true": y_val_rating,
        "y_pred": y_pred,
        "pi_lower": pi_lower,
        "pi_upper": pi_upper,
        "nominal_coverage": 0.90,
        "y_true_class": y_val_deteriorated,
        "y_prob": y_prob,
        "threshold": threshold,
        "persistence_pred": persistence_pred,
        "disagg_county": disagg_county,
        "disagg_functional_class": disagg_functional_class,
        "disagg_subtype": disagg_subtype,
        "iri_extreme_flag": False,  # Always False for bridges
        "asset_class": "bridge",
    })

    # Verify column set matches the schema
    assert list(result.columns) == VALIDATION_COLUMNS, (
        f"Column mismatch: {list(result.columns)} != {VALIDATION_COLUMNS}"
    )

    # Write the parquet
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = ARTIFACTS_DIR / "validation_predictions_bridge.parquet"
    result.to_parquet(output_path, index=False)
    logger.info(
        "Wrote %d validation predictions to %s", len(result), output_path
    )

    # Write split manifest
    train_partition_df = df_with_target.iloc[train_idx]
    val_partition_df = df_with_target.iloc[val_idx]

    # Assert no partition overlap
    assert_no_partition_overlap(
        "bridge",
        train_partition_df["challenge_bridge_id"],
        val_partition_df["challenge_bridge_id"],
    )

    manifest_path = write_split_manifest(
        asset_class="bridge",
        train_df=train_partition_df,
        val_df=val_partition_df,
        label_cols=[target_col, clf_target_col],
        random_seed=42,
        reports_dir=str(REPORTS_DIR),
    )

    logger.info("Split manifest written to %s", manifest_path)

    # Verify pi_lower <= pi_upper
    assert (result["pi_lower"] <= result["pi_upper"]).all(), (
        "Interval ordering violation: pi_lower > pi_upper on some rows"
    )

    # --- Write bridge classification metrics (closes OQ-2) ---
    clf_metrics_path = _write_bridge_classification_metrics(
        y_true=y_val_deteriorated,
        y_prob=y_prob,
        threshold=threshold,
        n_train=len(train_idx),
        n_val=len(val_idx),
    )
    logger.info("Bridge classification metrics written to %s", clf_metrics_path)

    return output_path, manifest_path


def emit_validation_predictions(asset_class: str) -> tuple[Path, Path]:
    """Emit the uniform validation-prediction artifact for the given asset class.

    Args:
        asset_class: Either "bridge" or "pavement".

    Returns:
        Tuple of (parquet_path, manifest_path).

    Raises:
        ValueError: If asset_class is not recognized.
        SystemExit: If required artifacts are missing.
    """
    if asset_class == "bridge":
        return emit_validation_predictions_bridge()
    elif asset_class == "pavement":
        # Pavement emitter is in src/pavement/predict.py
        raise NotImplementedError(
            "Pavement validation predictions are emitted by "
            "src.pavement.predict.emit_validation_predictions"
        )
    else:
        raise ValueError(f"Unknown asset_class: {asset_class!r}. Must be 'bridge' or 'pavement'.")


def main() -> None:
    """CLI entry point: python -m src.models.validation_predictions --asset bridge."""
    parser = argparse.ArgumentParser(
        description="Emit uniform validation-prediction artifacts."
    )
    parser.add_argument(
        "--asset",
        choices=["bridge", "pavement"],
        default="bridge",
        help="Asset class to emit predictions for (default: bridge).",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )

    parquet_path, manifest_path = emit_validation_predictions(args.asset)
    print(f"Validation predictions: {parquet_path}")
    print(f"Split manifest: {manifest_path}")


if __name__ == "__main__":
    main()
