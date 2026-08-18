"""Training report generation for bridge deterioration prediction models.

Generates a comprehensive JSON report at outputs/reports/training_report.json
consolidating hyperparameters, validation metrics, and feature importances
across all trained models (regression, classification, survival).
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Default report output path (relative to project root).
_DEFAULT_REPORT_PATH = "outputs/reports/training_report.json"

# Default survival report path (produced by survival training).
_SURVIVAL_REPORT_PATH = "outputs/reports/survival_training_report.json"


def _top_k_features(
    feature_importances: dict[str, float], k: int = 20
) -> list[dict[str, Any]]:
    """Return the top-k features by importance as a sorted list of dicts.

    Args:
        feature_importances: Mapping of feature name to importance score.
        k: Number of top features to return. Defaults to 20.

    Returns:
        List of dicts with 'feature' and 'importance' keys, sorted descending.
    """
    sorted_features = sorted(
        feature_importances.items(), key=lambda x: x[1], reverse=True
    )[:k]
    return [{"feature": name, "importance": score} for name, score in sorted_features]


def _build_regression_section(
    results: dict[str, Any],
    params: dict[str, Any],
) -> dict[str, Any]:
    """Build the regression model section of the training report.

    Args:
        results: Dict returned by model.train() containing metrics and importances.
        params: Model hyperparameters dict.

    Returns:
        Dict with hyperparameters, metrics, best_iteration, feature_importances.
    """
    metrics = {
        "rmse": results.get("rmse"),
        "mae": results.get("mae"),
        "r2": results.get("r2"),
    }

    feature_importances = results.get("feature_importances", {})
    top_features = _top_k_features(feature_importances, k=20)

    return {
        "hyperparameters": params,
        "metrics": metrics,
        "best_iteration": results.get("best_iteration"),
        "feature_importances_top20": top_features,
    }


def _build_classification_section(
    results: dict[str, Any],
    params: dict[str, Any],
) -> dict[str, Any]:
    """Build the classification model section of the training report.

    Args:
        results: Dict returned by classifier.train() containing metrics.
        params: Model hyperparameters dict.

    Returns:
        Dict with hyperparameters, metrics, confusion_matrix.
    """
    metrics = {
        "auc_roc": results.get("auc_roc"),
        "auc_pr": results.get("auc_pr"),
        "f1": results.get("f1_score"),
        "prevalence": results.get("positive_class_prevalence"),
        "threshold": results.get("decision_threshold"),
    }

    return {
        "hyperparameters": params,
        "metrics": metrics,
        "best_iteration": results.get("best_iteration"),
        "confusion_matrix": results.get("confusion_matrix"),
    }


def _load_survival_report(project_root: Path) -> dict[str, Any] | None:
    """Load the survival training report if it exists.

    Args:
        project_root: Project root directory.

    Returns:
        Dict with survival model metrics or None if report doesn't exist.
    """
    report_path = project_root / _SURVIVAL_REPORT_PATH
    if not report_path.exists():
        logger.info("Survival training report not found at %s — skipping", report_path)
        return None

    with open(report_path) as f:
        data = json.load(f)

    return {
        "concordance_index_train": data.get("concordance_index_train"),
        "concordance_index_val": data.get("concordance_index_val"),
        "n_samples": data.get("n_train", 0) + data.get("n_val", 0),
        "n_events": data.get("n_events_train", 0) + data.get("n_events_val", 0),
    }


def generate_training_report(
    regression_lgb_results: dict[str, Any] | None = None,
    regression_lgb_params: dict[str, Any] | None = None,
    regression_xgb_results: dict[str, Any] | None = None,
    regression_xgb_params: dict[str, Any] | None = None,
    classification_lgb_results: dict[str, Any] | None = None,
    classification_lgb_params: dict[str, Any] | None = None,
    classification_xgb_results: dict[str, Any] | None = None,
    classification_xgb_params: dict[str, Any] | None = None,
    data_split_info: dict[str, Any] | None = None,
    project_root: str | Path | None = None,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Generate the comprehensive training report JSON.

    Consolidates hyperparameters, validation metrics, and top feature
    importances from all models into a single JSON file.

    Args:
        regression_lgb_results: Return value from LightGBM regressor train().
        regression_lgb_params: LightGBM regressor hyperparameters.
        regression_xgb_results: Return value from XGBoost regressor train().
        regression_xgb_params: XGBoost regressor hyperparameters.
        classification_lgb_results: Return value from LightGBM classifier train().
        classification_lgb_params: LightGBM classifier hyperparameters.
        classification_xgb_results: Return value from XGBoost classifier train().
        classification_xgb_params: XGBoost classifier hyperparameters.
        data_split_info: Dict with n_train, n_val, n_test, split_method, group_column.
        project_root: Project root directory. Defaults to current working directory.
        output_path: Where to write the report. Defaults to
            outputs/reports/training_report.json relative to project_root.

    Returns:
        The complete report dict that was written to disk.
    """
    root = Path(project_root) if project_root else Path.cwd()

    report: dict[str, Any] = {}

    # Regression sections
    if regression_lgb_results and regression_lgb_params:
        report["regression_lgb"] = _build_regression_section(
            regression_lgb_results, regression_lgb_params
        )

    if regression_xgb_results and regression_xgb_params:
        report["regression_xgb"] = _build_regression_section(
            regression_xgb_results, regression_xgb_params
        )

    # Classification sections
    if classification_lgb_results and classification_lgb_params:
        report["classification_lgb"] = _build_classification_section(
            classification_lgb_results, classification_lgb_params
        )

    if classification_xgb_results and classification_xgb_params:
        report["classification_xgb"] = _build_classification_section(
            classification_xgb_results, classification_xgb_params
        )

    # Survival section (read from existing report file)
    survival_data = _load_survival_report(root)
    if survival_data is not None:
        report["survival"] = survival_data

    # Data split info
    if data_split_info:
        report["data_split"] = data_split_info

    # Timestamp
    report["timestamp"] = datetime.now(timezone.utc).isoformat()

    # Write to disk
    if output_path is None:
        out_file = root / _DEFAULT_REPORT_PATH
    else:
        out_file = Path(output_path)

    out_file.parent.mkdir(parents=True, exist_ok=True)

    with open(out_file, "w") as f:
        json.dump(report, f, indent=2, default=str)

    logger.info("Training report written to %s", out_file)
    return report


def generate_training_report_from_artifacts(
    project_root: str | Path | None = None,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Generate training report by loading saved model artifacts.

    This is an alternative entry point that loads already-trained models
    from outputs/artifacts/ and reconstructs what metrics are available.
    Best used when models were trained in separate runs and the training
    results dicts are not directly available in memory.

    Note: This function provides limited metric information since trained
    model objects don't retain their validation metrics. Prefer calling
    generate_training_report() with results dicts from training.

    Args:
        project_root: Project root directory.
        output_path: Where to write the report.

    Returns:
        The report dict (may have partial data for models without metrics).
    """
    import joblib

    # Ensure model classes are importable for joblib deserialization
    try:
        import src.models.classification  # noqa: F401
        import src.models.regression  # noqa: F401
    except ImportError:
        pass

    root = Path(project_root) if project_root else Path.cwd()
    artifacts_dir = root / "outputs" / "artifacts"

    report: dict[str, Any] = {}

    # Helper to extract params/importances from our model wrapper classes
    def _extract_model_info(model_obj: Any) -> tuple[dict, dict, int | None]:
        """Extract params, feature importances, and best_iteration from a model."""
        params: dict = {}
        importances: dict = {}
        best_iter: int | None = None

        # Handle dict-format artifacts (serialized as plain dicts)
        if isinstance(model_obj, dict):
            params = dict(model_obj.get("params", {}))
            best_iter = model_obj.get("best_iteration")
            feature_names = model_obj.get("feature_names", [])
            inner = model_obj.get("model")
            if inner is not None and hasattr(inner, "feature_importances_"):
                if feature_names:
                    importances = dict(
                        zip(feature_names, inner.feature_importances_.tolist())
                    )
            return params, importances, best_iter

        # Handle class-instance artifacts (our wrapper classes)
        if hasattr(model_obj, "params"):
            params = dict(model_obj.params)

        # Get underlying sklearn/lgb/xgb model for importances
        inner = getattr(model_obj, "model", model_obj)
        if inner is not None:
            if hasattr(inner, "feature_importances_"):
                feature_names = getattr(model_obj, "feature_names", None)
                if feature_names is None:
                    feature_names = getattr(inner, "feature_name_", None)
                if feature_names is None:
                    feature_names = getattr(inner, "feature_names_in_", None)
                if feature_names is not None:
                    imp = inner.feature_importances_
                    importances = dict(zip(feature_names, imp.tolist()))

        # Best iteration
        best_iter = getattr(model_obj, "best_iteration", None)
        if best_iter is None and inner is not None:
            best_iter = getattr(inner, "best_iteration_", None)
            if best_iter is None:
                best_iter = getattr(inner, "best_iteration", None)

        return params, importances, best_iter

    # Try loading LightGBM regressor
    lgb_reg_path = artifacts_dir / "lgb_regressor.joblib"
    if lgb_reg_path.exists():
        try:
            model = joblib.load(lgb_reg_path)
            params, importances, best_iter = _extract_model_info(model)
            report["regression_lgb"] = {
                "hyperparameters": params,
                "metrics": {"rmse": None, "mae": None, "r2": None},
                "best_iteration": best_iter,
                "feature_importances_top20": _top_k_features(importances, k=20),
                "note": "Metrics unavailable — loaded from artifact without re-evaluation",
            }
        except Exception as e:
            logger.warning("Could not load LGB regressor artifact: %s", e)

    # Try loading XGBoost regressor
    xgb_reg_path = artifacts_dir / "xgb_regressor.joblib"
    if xgb_reg_path.exists():
        try:
            model = joblib.load(xgb_reg_path)
            params, importances, best_iter = _extract_model_info(model)
            report["regression_xgb"] = {
                "hyperparameters": params,
                "metrics": {"rmse": None, "mae": None, "r2": None},
                "best_iteration": best_iter,
                "feature_importances_top20": _top_k_features(importances, k=20),
                "note": "Metrics unavailable — loaded from artifact without re-evaluation",
            }
        except Exception as e:
            logger.warning("Could not load XGB regressor artifact: %s", e)

    # Try loading LightGBM classifier
    lgb_cls_path = artifacts_dir / "lgb_classifier.joblib"
    if lgb_cls_path.exists():
        try:
            model = joblib.load(lgb_cls_path)
            params, _, best_iter = _extract_model_info(model)
            report["classification_lgb"] = {
                "hyperparameters": params,
                "metrics": {
                    "auc_roc": None,
                    "auc_pr": None,
                    "f1": None,
                    "prevalence": None,
                    "threshold": None,
                },
                "best_iteration": best_iter,
                "confusion_matrix": None,
                "note": "Metrics unavailable — loaded from artifact without re-evaluation",
            }
        except Exception as e:
            logger.warning("Could not load LGB classifier artifact: %s", e)

    # Try loading XGBoost classifier
    xgb_cls_path = artifacts_dir / "xgb_classifier.joblib"
    if xgb_cls_path.exists():
        try:
            model = joblib.load(xgb_cls_path)
            params, _, best_iter = _extract_model_info(model)
            report["classification_xgb"] = {
                "hyperparameters": params,
                "metrics": {
                    "auc_roc": None,
                    "auc_pr": None,
                    "f1": None,
                    "prevalence": None,
                    "threshold": None,
                },
                "best_iteration": best_iter,
                "confusion_matrix": None,
                "note": "Metrics unavailable — loaded from artifact without re-evaluation",
            }
        except Exception as e:
            logger.warning("Could not load XGB classifier artifact: %s", e)

    # Survival section
    survival_data = _load_survival_report(root)
    if survival_data is not None:
        report["survival"] = survival_data

    # Timestamp
    report["timestamp"] = datetime.now(timezone.utc).isoformat()

    # Write to disk
    if output_path is None:
        out_file = root / _DEFAULT_REPORT_PATH
    else:
        out_file = Path(output_path)

    out_file.parent.mkdir(parents=True, exist_ok=True)

    with open(out_file, "w") as f:
        json.dump(report, f, indent=2, default=str)

    logger.info("Training report (from artifacts) written to %s", out_file)
    return report


if __name__ == "__main__":
    """CLI entry point for generating the training report from saved artifacts."""
    import argparse
    import sys

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    parser = argparse.ArgumentParser(
        description="Generate training_report.json from saved model artifacts."
    )
    parser.add_argument(
        "--project-root",
        type=str,
        default=None,
        help="Project root directory (defaults to current working directory)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output path for report JSON (defaults to outputs/reports/training_report.json)",
    )
    args = parser.parse_args()

    # Ensure model classes are importable for joblib deserialization
    # when running as __main__ (required for pickle to find the classes).
    try:
        from src.models.classification import (  # noqa: F401
            DeteriorationClassifier,
            XGBoostClassifier,
        )
        from src.models.regression import (  # noqa: F401
            RatingRegressionModel,
            XGBoostRegressionModel,
        )
    except ImportError:
        pass

    try:
        report = generate_training_report_from_artifacts(
            project_root=args.project_root,
            output_path=args.output,
        )
        n_sections = len([k for k in report if k != "timestamp"])
        print(f"\nTraining report generated with {n_sections} sections")
        for section in report:
            if section != "timestamp":
                print(f"  - {section}")
        print(f"\nSaved to: {args.output or _DEFAULT_REPORT_PATH}")
    except Exception as e:
        logger.error("Training report generation failed: %s", e)
        sys.exit(1)
