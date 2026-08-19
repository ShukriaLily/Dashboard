"""Model validation metrics for both asset classes.

Computes the accuracy-evidence metrics defined in Requirement 26 for bridge and
pavement asset classes.  Asset-class-agnostic by construction: reads one uniform
16-column parquet artifact per asset class and **imports no pavement or bridge
module**.

Reuses :class:`src.models.evaluation.RegressionEvaluator` and
:class:`src.models.evaluation.ClassificationEvaluator` for primitives they
already implement.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

logger = logging.getLogger(__name__)

# Resolve paths relative to project root.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# ---------------------------------------------------------------------------
# Path maps — one uniform artifact and one report per asset class.
# ---------------------------------------------------------------------------

VALIDATION_PREDICTIONS: dict[str, str] = {
    "bridge": "outputs/artifacts/validation_predictions_bridge.parquet",
    "pavement": "outputs/artifacts/validation_predictions_pavement.parquet",
}

METRICS_REPORT: dict[str, str] = {
    "bridge": "outputs/reports/model_validation_bridge.json",
    "pavement": "outputs/reports/model_validation_pavement.json",
}

# Classification metrics files to read headline metrics from.
CLASSIFICATION_METRICS_FILES: dict[str, str] = {
    "bridge": "outputs/reports/bridge_classification_metrics.json",
    "pavement": "outputs/reports/pavement_classification_metrics.json",
}

# Regression metrics files to read RMSE/MAE from.
REGRESSION_METRICS_FILES: dict[str, str] = {
    "bridge": "outputs/reports/training_report.json",
    "pavement": "outputs/reports/pavement_regression_metrics.json",
}

# Bridge tolerance is fixed at 1.0 NBI rating point (R26.6).
# Pavement tolerance comes from config: validation.iri_tolerance.
TOLERANCE: dict[str, float] = {"bridge": 1.0}

# Minimum evaluation rows in a disaggregation group before it is flagged
# low-confidence (R18.7).
LOW_CONFIDENCE_MIN_ROWS: int = 30

# Disaggregation groups per asset class.
DISAGG_GROUPS: dict[str, list[str]] = {
    "bridge": ["disagg_county", "disagg_functional_class", "disagg_subtype"],
    "pavement": ["disagg_functional_class", "disagg_subtype"],
}

# Statistical vocabulary to exclude from plain-language interpretations.
STATISTICAL_JARGON: set[str] = {
    "coefficient", "determination", "residual", "variance", "regression",
    "null hypothesis", "p-value", "chi-squared", "standard deviation",
    "confidence interval", "statistically significant", "degrees of freedom",
}


# ---------------------------------------------------------------------------
# MetricValue dataclass — every metric carries its row count and can be
# unavailable (R26.13, R26.16).
# ---------------------------------------------------------------------------


@dataclass
class MetricValue:
    """A single reported metric with provenance and availability metadata."""

    name: str
    value: float | None
    unit: str | None  # "iri" | "rating_points" | "percent" | None
    evaluation_rows: int
    available: bool = True
    unavailable_reason: str | None = None  # Metric_Unavailable_Reason
    low_confidence: bool = False
    plain_language: str | None = None  # R26.15

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-safe dictionary."""
        d: dict[str, Any] = {
            "name": self.name,
            "value": self.value,
            "unit": self.unit,
            "evaluation_rows": self.evaluation_rows,
            "available": self.available,
        }
        if self.unavailable_reason is not None:
            d["unavailable_reason"] = self.unavailable_reason
        if self.low_confidence:
            d["low_confidence"] = True
        if self.plain_language is not None:
            d["plain_language"] = self.plain_language
        return d


# ---------------------------------------------------------------------------
# ConfusionMatrix dataclass
# ---------------------------------------------------------------------------


@dataclass
class ConfusionMatrix:
    """Confusion matrix with counts and row-normalized percentages."""

    true_negatives: int
    false_positives: int
    false_negatives: int
    true_positives: int
    tn_pct: float
    fp_pct: float
    fn_pct: float
    tp_pct: float
    total: int
    threshold: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-safe dictionary."""
        return {
            "true_negatives": self.true_negatives,
            "false_positives": self.false_positives,
            "false_negatives": self.false_negatives,
            "true_positives": self.true_positives,
            "tn_pct": self.tn_pct,
            "fp_pct": self.fp_pct,
            "fn_pct": self.fn_pct,
            "tp_pct": self.tp_pct,
            "total": self.total,
            "threshold": self.threshold,
        }


# ---------------------------------------------------------------------------
# BaselineLift dataclass
# ---------------------------------------------------------------------------


@dataclass
class BaselineLift:
    """Lift of a model metric over a baseline."""

    metric_name: str
    model_value: float
    baseline_name: str
    baseline_value: float
    lift_pct: float | None
    available: bool = True
    unavailable_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-safe dictionary."""
        d: dict[str, Any] = {
            "metric_name": self.metric_name,
            "model_value": self.model_value,
            "baseline_name": self.baseline_name,
            "baseline_value": self.baseline_value,
            "lift_pct": self.lift_pct,
            "available": self.available,
        }
        if self.unavailable_reason is not None:
            d["unavailable_reason"] = self.unavailable_reason
        return d


# ---------------------------------------------------------------------------
# GroupMetrics dataclass
# ---------------------------------------------------------------------------


@dataclass
class GroupMetrics:
    """Metrics for a single disaggregation group."""

    group_column: str
    group_value: str
    evaluation_rows: int
    low_confidence: bool
    metrics: dict[str, MetricValue] = field(default_factory=dict)
    available: bool = True
    unavailable_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-safe dictionary."""
        d: dict[str, Any] = {
            "group_column": self.group_column,
            "group_value": self.group_value,
            "evaluation_rows": self.evaluation_rows,
            "low_confidence": self.low_confidence,
            "available": self.available,
        }
        if self.unavailable_reason is not None:
            d["unavailable_reason"] = self.unavailable_reason
        if self.metrics:
            d["metrics"] = {k: v.to_dict() for k, v in self.metrics.items()}
        return d


# ---------------------------------------------------------------------------
# MetricsReport — top-level report written as JSON.
# ---------------------------------------------------------------------------


@dataclass
class MetricsReport:
    """Top-level metrics report written to JSON per asset class."""

    asset_class: str
    evaluation_rows: int
    regression_metrics: dict[str, Any] = field(default_factory=dict)
    classification_metrics: dict[str, Any] = field(default_factory=dict)
    disaggregation: list[dict[str, Any]] = field(default_factory=list)
    unavailable_metrics: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-safe dictionary."""
        return {
            "asset_class": self.asset_class,
            "evaluation_rows": self.evaluation_rows,
            "regression_metrics": self.regression_metrics,
            "classification_metrics": self.classification_metrics,
            "disaggregation": self.disaggregation,
            "unavailable_metrics": self.unavailable_metrics,
        }


# ---------------------------------------------------------------------------
# ModelValidator — the shared validation orchestrator.
# ---------------------------------------------------------------------------


class ModelValidator:
    """Computes R26 metrics for one asset class from its uniform artifact.

    Parameters
    ----------
    asset_class : str
        ``"bridge"`` or ``"pavement"``.
    config_path : str
        Path to the prioritization config YAML (default
        ``configs/prioritization.yaml``).
    """

    def __init__(
        self,
        asset_class: str,
        config_path: str = "configs/prioritization.yaml",
    ) -> None:
        if asset_class not in ("bridge", "pavement"):
            raise ValueError(
                f"asset_class must be 'bridge' or 'pavement', got {asset_class!r}"
            )

        self.asset_class = asset_class
        self.config_path = Path(config_path)

        # Resolve config relative to project root if not absolute.
        resolved_config = self.config_path
        if not resolved_config.is_absolute():
            resolved_config = PROJECT_ROOT / resolved_config

        with open(resolved_config) as f:
            full_config = yaml.safe_load(f)

        validation_block = full_config.get("validation", {})

        # --- mape_floor ---
        mape_floor_map = validation_block.get("mape_floor", {})
        self.mape_floor: float = float(mape_floor_map.get(asset_class, 0.0))

        # --- tolerance ---
        # Bridge tolerance is hardcoded at 1.0 (R26.6).
        # Pavement reads validation.iri_tolerance from config.
        if asset_class == "bridge":
            self.tolerance: float = TOLERANCE["bridge"]
        else:
            self.tolerance = float(validation_block.get("iri_tolerance", 10.0))

        # --- iri_tolerance (stored for reference) ---
        self.iri_tolerance: float = float(
            validation_block.get("iri_tolerance", 10.0)
        )

        # Store paths for later use.
        self.predictions_path: str = VALIDATION_PREDICTIONS[asset_class]
        self.report_path: str = METRICS_REPORT[asset_class]

        logger.info(
            "ModelValidator initialized for %s: mape_floor=%.1f, tolerance=%.1f",
            asset_class,
            self.mape_floor,
            self.tolerance,
        )

    # -----------------------------------------------------------------------
    # Regression metrics — R26.1 through R26.7
    # -----------------------------------------------------------------------

    def r_squared(
        self, y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series
    ) -> MetricValue:
        """Compute R² (coefficient of determination).

        Reports both the decimal value and a plain-language interpretation
        stating the percentage of variance explained.

        Args:
            y_true: True target values.
            y_pred: Predicted values.

        Returns:
            MetricValue with R² value and plain-language explanation.
        """
        y_true_arr = np.asarray(y_true, dtype=float)
        y_pred_arr = np.asarray(y_pred, dtype=float)
        n = len(y_true_arr)

        if n < 2:
            return MetricValue(
                name="r_squared",
                value=None,
                unit=None,
                evaluation_rows=n,
                available=False,
                unavailable_reason="Fewer than 2 evaluation observations",
            )

        # Check for zero variance in true values
        if np.std(y_true_arr) == 0.0:
            return MetricValue(
                name="r_squared",
                value=None,
                unit=None,
                evaluation_rows=n,
                available=False,
                unavailable_reason="All true values are identical; R-squared is undefined",
            )

        ss_res = float(np.sum((y_true_arr - y_pred_arr) ** 2))
        ss_tot = float(np.sum((y_true_arr - np.mean(y_true_arr)) ** 2))
        r2 = 1.0 - ss_res / ss_tot

        pct_explained = round(r2 * 100.0, 1)
        plain = self.plain_language("r_squared", r2)

        return MetricValue(
            name="r_squared",
            value=round(r2, 6),
            unit="percent",
            evaluation_rows=n,
            plain_language=plain,
        )

    def adjusted_r_squared(
        self, r2: float, n: int, p: int
    ) -> MetricValue:
        """Compute adjusted R² from R², sample count, and feature count.

        Formula: 1 - (1 - R²) * (n - 1) / (n - p - 1)

        Args:
            r2: R-squared value (decimal).
            n: Number of evaluation observations.
            p: Number of model features.

        Returns:
            MetricValue with adjusted R².
        """
        if n <= p + 1:
            return MetricValue(
                name="adjusted_r_squared",
                value=None,
                unit=None,
                evaluation_rows=n,
                available=False,
                unavailable_reason=(
                    f"Cannot compute adjusted R-squared: n ({n}) must exceed "
                    f"p + 1 ({p + 1})"
                ),
            )

        adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / (n - p - 1)

        return MetricValue(
            name="adjusted_r_squared",
            value=round(adj_r2, 6),
            unit=None,
            evaluation_rows=n,
        )

    def read_rmse_mae(self, fallback_eval_rows: int = 0) -> dict[str, MetricValue]:
        """Read RMSE and MAE from pre-computed reports — never recomputes.

        For pavement: reads from pavement_regression_metrics.json.
        For bridge: reads from training_report.json at regression_lgb.metrics.

        Args:
            fallback_eval_rows: Row count to use if the metrics file does
                not include one (e.g. from the loaded validation artifact).

        Returns:
            Dict with keys 'rmse' and 'mae', each a MetricValue.
        """
        metrics_file = REGRESSION_METRICS_FILES[self.asset_class]
        abs_path = PROJECT_ROOT / metrics_file

        if not abs_path.exists():
            reason = f"Metrics file not found: {metrics_file}"
            return {
                "rmse": MetricValue(
                    name="rmse", value=None, unit=None, evaluation_rows=0,
                    available=False, unavailable_reason=reason,
                ),
                "mae": MetricValue(
                    name="mae", value=None, unit=None, evaluation_rows=0,
                    available=False, unavailable_reason=reason,
                ),
            }

        with open(abs_path) as f:
            data = json.load(f)

        if self.asset_class == "bridge":
            # Bridge: training_report.json -> regression_lgb.metrics
            reg_block = data.get("regression_lgb", {}).get("metrics", {})
            rmse_val = reg_block.get("rmse")
            mae_val = reg_block.get("mae")
            # Try to get evaluation rows from the report
            eval_rows = reg_block.get("evaluation_rows", 0)
            if eval_rows == 0:
                eval_rows = data.get("regression_lgb", {}).get(
                    "evaluation_rows", 0
                )
            if eval_rows == 0:
                eval_rows = fallback_eval_rows
            unit = "rating_points"
        else:
            # Pavement: pavement_regression_metrics.json -> metrics
            metrics_block = data.get("metrics", {})
            rmse_val = metrics_block.get("rmse")
            mae_val = metrics_block.get("mae")
            eval_rows = metrics_block.get("evaluation_rows", 0)
            if eval_rows == 0:
                eval_rows = data.get("evaluation_rows", 0)
            if eval_rows == 0:
                eval_rows = fallback_eval_rows
            unit = "iri"

        result: dict[str, MetricValue] = {}

        if rmse_val is not None:
            result["rmse"] = MetricValue(
                name="rmse",
                value=round(float(rmse_val), 4),
                unit=unit,
                evaluation_rows=int(eval_rows),
            )
        else:
            result["rmse"] = MetricValue(
                name="rmse",
                value=None,
                unit=unit,
                evaluation_rows=int(eval_rows),
                available=False,
                unavailable_reason="RMSE not available in metrics file",
            )

        if mae_val is not None:
            result["mae"] = MetricValue(
                name="mae",
                value=round(float(mae_val), 4),
                unit=unit,
                evaluation_rows=int(eval_rows),
            )
        else:
            result["mae"] = MetricValue(
                name="mae",
                value=None,
                unit=unit,
                evaluation_rows=int(eval_rows),
                available=False,
                unavailable_reason="MAE not available in metrics file",
            )

        return result

    def mape(
        self,
        y_true: np.ndarray | pd.Series,
        y_pred: np.ndarray | pd.Series,
        floor: float | None = None,
    ) -> MetricValue:
        """Compute MAPE excluding true values below the floor.

        Reports the floor, the excluded count, and the included count.

        Args:
            y_true: True target values.
            y_pred: Predicted values.
            floor: Minimum true value for inclusion. Defaults to
                self.mape_floor.

        Returns:
            MetricValue with MAPE percentage.
        """
        if floor is None:
            floor = self.mape_floor

        y_true_arr = np.asarray(y_true, dtype=float)
        y_pred_arr = np.asarray(y_pred, dtype=float)

        total = len(y_true_arr)
        mask = y_true_arr >= floor
        included_count = int(mask.sum())
        excluded_count = total - included_count

        if included_count == 0:
            return MetricValue(
                name="mape",
                value=None,
                unit="percent",
                evaluation_rows=total,
                available=False,
                unavailable_reason=(
                    f"All {total} true values are below the MAPE floor ({floor})"
                ),
            )

        ape = np.abs(
            (y_true_arr[mask] - y_pred_arr[mask]) / y_true_arr[mask]
        )
        mape_val = float(np.mean(ape)) * 100.0

        return MetricValue(
            name="mape",
            value=round(mape_val, 2),
            unit="percent",
            evaluation_rows=total,
            plain_language=(
                f"MAPE is {mape_val:.1f}% computed on {included_count} "
                f"observations (excluded {excluded_count} with true value "
                f"below {floor})."
            ),
        )

    def within_tolerance_pct(
        self,
        y_true: np.ndarray | pd.Series,
        y_pred: np.ndarray | pd.Series,
        tol: float | None = None,
    ) -> MetricValue:
        """Compute percentage of predictions within tolerance.

        A prediction is within tolerance when |y_pred - y_true| <= tol.

        Args:
            y_true: True target values.
            y_pred: Predicted values.
            tol: Tolerance value. Defaults to self.tolerance.

        Returns:
            MetricValue with within-tolerance percentage.
        """
        if tol is None:
            tol = self.tolerance

        y_true_arr = np.asarray(y_true, dtype=float)
        y_pred_arr = np.asarray(y_pred, dtype=float)
        n = len(y_true_arr)

        if n == 0:
            return MetricValue(
                name="within_tolerance_pct",
                value=None,
                unit="percent",
                evaluation_rows=0,
                available=False,
                unavailable_reason="No evaluation observations",
            )

        within = np.abs(y_pred_arr - y_true_arr) <= tol
        pct = float(np.mean(within)) * 100.0

        plain = self.plain_language("within_tolerance_pct", pct)

        return MetricValue(
            name="within_tolerance_pct",
            value=round(pct, 1),
            unit="percent",
            evaluation_rows=n,
            plain_language=plain,
        )

    def interval_coverage(
        self,
        y_true: np.ndarray | pd.Series,
        lower: np.ndarray | pd.Series,
        upper: np.ndarray | pd.Series,
        nominal: float,
    ) -> MetricValue:
        """Compute empirical interval coverage.

        Reports empirical %, nominal %, and the signed difference
        (empirical - nominal). Boundary equality counts as covered.

        Args:
            y_true: True target values.
            lower: Lower prediction interval bounds.
            upper: Upper prediction interval bounds.
            nominal: Stated nominal coverage (e.g. 0.90 for 90%).

        Returns:
            MetricValue with coverage details.
        """
        y_true_arr = np.asarray(y_true, dtype=float)
        lower_arr = np.asarray(lower, dtype=float)
        upper_arr = np.asarray(upper, dtype=float)
        n = len(y_true_arr)

        if n == 0:
            return MetricValue(
                name="interval_coverage",
                value=None,
                unit="percent",
                evaluation_rows=0,
                available=False,
                unavailable_reason="No evaluation observations",
            )

        # Check for valid intervals
        valid_mask = ~(np.isnan(lower_arr) | np.isnan(upper_arr) | np.isnan(y_true_arr))
        valid_count = int(valid_mask.sum())

        if valid_count == 0:
            return MetricValue(
                name="interval_coverage",
                value=None,
                unit="percent",
                evaluation_rows=n,
                available=False,
                unavailable_reason="No valid prediction intervals available",
            )

        # Boundary equality counts as covered
        covered = (
            (y_true_arr[valid_mask] >= lower_arr[valid_mask])
            & (y_true_arr[valid_mask] <= upper_arr[valid_mask])
        )
        empirical_pct = float(np.mean(covered)) * 100.0
        nominal_pct = nominal * 100.0
        difference = empirical_pct - nominal_pct

        plain = self.plain_language("interval_coverage", empirical_pct)

        return MetricValue(
            name="interval_coverage",
            value=round(empirical_pct, 1),
            unit="percent",
            evaluation_rows=valid_count,
            plain_language=(
                f"The prediction interval covers {empirical_pct:.1f}% of actual "
                f"values (nominal {nominal_pct:.1f}%, "
                f"difference {difference:+.1f} percentage points). "
                f"{plain}"
            ),
        )

    # -----------------------------------------------------------------------
    # Classification metrics — R26.8 through R26.12
    # -----------------------------------------------------------------------

    def read_classification_headline(self) -> dict[str, MetricValue]:
        """Read AUC-ROC, PR-AUC, and F1 from pre-computed classification reports.

        For pavement: pavement_classification_metrics.json.
        For bridge: bridge_classification_metrics.json.

        Returns:
            Dict with keys 'auc_roc', 'pr_auc', 'f1', each a MetricValue.
        """
        metrics_file = CLASSIFICATION_METRICS_FILES[self.asset_class]
        abs_path = PROJECT_ROOT / metrics_file

        if not abs_path.exists():
            reason = f"Classification metrics file not found: {metrics_file}"
            return {
                "auc_roc": MetricValue(
                    name="auc_roc", value=None, unit=None, evaluation_rows=0,
                    available=False, unavailable_reason=reason,
                ),
                "pr_auc": MetricValue(
                    name="pr_auc", value=None, unit=None, evaluation_rows=0,
                    available=False, unavailable_reason=reason,
                ),
                "f1": MetricValue(
                    name="f1", value=None, unit=None, evaluation_rows=0,
                    available=False, unavailable_reason=reason,
                ),
            }

        with open(abs_path) as f:
            data = json.load(f)

        # Try to find metrics in different possible structures
        # Structure 1: single_split_metrics block
        single_split = data.get("single_split_metrics", {})
        # Structure 2: cross_validated_metrics block
        cv_metrics = data.get("cross_validated_metrics", {})

        # Prefer single_split for headline values
        auc_roc = single_split.get("auc_roc") or cv_metrics.get("auc_roc_mean")
        pr_auc = single_split.get("pr_auc") or cv_metrics.get("pr_auc_mean")
        f1 = single_split.get("f1") or cv_metrics.get("f1_mean")

        # Try to get evaluation rows
        eval_rows = data.get("evaluation_rows", 0)
        if eval_rows == 0:
            prevalence = data.get("prevalence", {}).get("whole_label", {})
            eval_rows = prevalence.get("total", 0)

        result: dict[str, MetricValue] = {}

        for name, val in [("auc_roc", auc_roc), ("pr_auc", pr_auc), ("f1", f1)]:
            if val is not None:
                result[name] = MetricValue(
                    name=name,
                    value=round(float(val), 4),
                    unit=None,
                    evaluation_rows=int(eval_rows),
                )
            else:
                result[name] = MetricValue(
                    name=name,
                    value=None,
                    unit=None,
                    evaluation_rows=int(eval_rows),
                    available=False,
                    unavailable_reason=f"{name} not available in classification metrics",
                )

        return result

    def threshold_metrics(
        self,
        y_true: np.ndarray | pd.Series,
        y_prob: np.ndarray | pd.Series,
        threshold: float,
    ) -> dict[str, MetricValue]:
        """Compute threshold-dependent classification metrics.

        Returns balanced accuracy, precision, recall, and specificity
        at the given decision threshold.

        Args:
            y_true: True binary labels (0 or 1).
            y_prob: Predicted probabilities for positive class.
            threshold: Decision threshold for binary classification.

        Returns:
            Dict with keys 'balanced_accuracy', 'precision', 'recall',
            'specificity', each a MetricValue.
        """
        y_true_arr = np.asarray(y_true, dtype=int)
        y_prob_arr = np.asarray(y_prob, dtype=float)
        n = len(y_true_arr)

        y_pred = (y_prob_arr >= threshold).astype(int)

        # True positives, false positives, true negatives, false negatives
        tp = int(np.sum((y_pred == 1) & (y_true_arr == 1)))
        fp = int(np.sum((y_pred == 1) & (y_true_arr == 0)))
        tn = int(np.sum((y_pred == 0) & (y_true_arr == 0)))
        fn = int(np.sum((y_pred == 0) & (y_true_arr == 1)))

        # Precision
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        # Recall (sensitivity)
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        # Specificity
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        # Balanced accuracy
        balanced_acc = (recall + specificity) / 2.0

        result: dict[str, MetricValue] = {
            "balanced_accuracy": MetricValue(
                name="balanced_accuracy",
                value=round(balanced_acc, 4),
                unit=None,
                evaluation_rows=n,
                plain_language=(
                    f"Balanced accuracy is {balanced_acc:.1%} at "
                    f"threshold {threshold:.2f}."
                ),
            ),
            "precision": MetricValue(
                name="precision",
                value=round(precision, 4),
                unit=None,
                evaluation_rows=n,
            ),
            "recall": MetricValue(
                name="recall",
                value=round(recall, 4),
                unit=None,
                evaluation_rows=n,
            ),
            "specificity": MetricValue(
                name="specificity",
                value=round(specificity, 4),
                unit=None,
                evaluation_rows=n,
            ),
        }

        return result

    def brier_score(
        self,
        y_true: np.ndarray | pd.Series,
        y_prob: np.ndarray | pd.Series,
    ) -> MetricValue:
        """Compute Brier score (mean squared probability error).

        Args:
            y_true: True binary labels (0 or 1).
            y_prob: Predicted probabilities for positive class.

        Returns:
            MetricValue with Brier score.
        """
        y_true_arr = np.asarray(y_true, dtype=float)
        y_prob_arr = np.asarray(y_prob, dtype=float)
        n = len(y_true_arr)

        if n == 0:
            return MetricValue(
                name="brier_score",
                value=None,
                unit=None,
                evaluation_rows=0,
                available=False,
                unavailable_reason="No evaluation observations",
            )

        brier = float(np.mean((y_prob_arr - y_true_arr) ** 2))

        return MetricValue(
            name="brier_score",
            value=round(brier, 6),
            unit=None,
            evaluation_rows=n,
        )

    def confusion_matrix(
        self,
        y_true: np.ndarray | pd.Series,
        y_prob: np.ndarray | pd.Series,
        threshold: float,
    ) -> ConfusionMatrix:
        """Compute confusion matrix with counts and row-normalized percentages.

        Row-normalized means each row sums to 100.0% (within 0.1 tolerance).

        Args:
            y_true: True binary labels (0 or 1).
            y_prob: Predicted probabilities for positive class.
            threshold: Decision threshold for binary classification.

        Returns:
            ConfusionMatrix dataclass.
        """
        y_true_arr = np.asarray(y_true, dtype=int)
        y_prob_arr = np.asarray(y_prob, dtype=float)

        y_pred = (y_prob_arr >= threshold).astype(int)

        tp = int(np.sum((y_pred == 1) & (y_true_arr == 1)))
        fp = int(np.sum((y_pred == 1) & (y_true_arr == 0)))
        tn = int(np.sum((y_pred == 0) & (y_true_arr == 0)))
        fn = int(np.sum((y_pred == 0) & (y_true_arr == 1)))

        total = tp + fp + tn + fn

        # Row-normalized percentages to 1 dp
        neg_row = tn + fp
        pos_row = fn + tp

        if neg_row > 0:
            tn_pct = round(tn / neg_row * 100.0, 1)
            fp_pct = round(fp / neg_row * 100.0, 1)
        else:
            tn_pct = 0.0
            fp_pct = 0.0

        if pos_row > 0:
            fn_pct = round(fn / pos_row * 100.0, 1)
            tp_pct = round(tp / pos_row * 100.0, 1)
        else:
            fn_pct = 0.0
            tp_pct = 0.0

        return ConfusionMatrix(
            true_negatives=tn,
            false_positives=fp,
            false_negatives=fn,
            true_positives=tp,
            tn_pct=tn_pct,
            fp_pct=fp_pct,
            fn_pct=fn_pct,
            tp_pct=tp_pct,
            total=total,
            threshold=threshold,
        )

    def baseline_lift(
        self,
        model_value: float,
        baseline_value: float,
        baseline_name: str,
        metric_name: str,
    ) -> BaselineLift:
        """Compute percentage lift of model over a baseline.

        Lift = (model_value - baseline_value) / baseline_value * 100.

        A zero baseline is reported unavailable rather than dividing.

        Args:
            model_value: Model's metric value.
            baseline_value: Baseline's metric value.
            baseline_name: Name of the baseline (e.g. "Majority_Class_Baseline").
            metric_name: Name of the metric being compared.

        Returns:
            BaselineLift dataclass.
        """
        if baseline_value == 0.0:
            return BaselineLift(
                metric_name=metric_name,
                model_value=model_value,
                baseline_name=baseline_name,
                baseline_value=baseline_value,
                lift_pct=None,
                available=False,
                unavailable_reason=(
                    f"Baseline value is zero for {baseline_name}; "
                    f"lift percentage is undefined"
                ),
            )

        lift = (model_value - baseline_value) / abs(baseline_value) * 100.0

        return BaselineLift(
            metric_name=metric_name,
            model_value=model_value,
            baseline_name=baseline_name,
            baseline_value=baseline_value,
            lift_pct=round(lift, 2),
        )

    # -----------------------------------------------------------------------
    # Disaggregation — R26.17, R18.6, R18.7
    # -----------------------------------------------------------------------

    def disaggregate(
        self, df: pd.DataFrame, group_col: str
    ) -> list[GroupMetrics]:
        """Compute per-group regression metrics.

        Groups the dataframe by the given column and computes RMSE and MAE
        within each group. Groups with fewer than LOW_CONFIDENCE_MIN_ROWS
        are flagged low-confidence.

        For pavement county: recorded unavailable per OQ-5.

        Args:
            df: Validation predictions dataframe with y_true, y_pred columns.
            group_col: Column name to group by.

        Returns:
            List of GroupMetrics, one per group value.
        """
        # Handle the pavement county unavailability (OQ-5)
        if self.asset_class == "pavement" and group_col == "disagg_county":
            return [
                GroupMetrics(
                    group_column="county",
                    group_value="all",
                    evaluation_rows=len(df),
                    low_confidence=False,
                    available=False,
                    unavailable_reason=(
                        "no county field present in HPMS pavement source"
                    ),
                )
            ]

        if group_col not in df.columns:
            return [
                GroupMetrics(
                    group_column=group_col,
                    group_value="all",
                    evaluation_rows=len(df),
                    low_confidence=False,
                    available=False,
                    unavailable_reason=f"Column {group_col} not present in data",
                )
            ]

        results: list[GroupMetrics] = []

        for group_val, group_df in df.groupby(group_col, dropna=False):
            group_val_str = str(group_val) if not pd.isna(group_val) else "missing"
            n = len(group_df)
            low_confidence = n < LOW_CONFIDENCE_MIN_ROWS

            group_metrics: dict[str, MetricValue] = {}

            y_true = group_df["y_true"].values
            y_pred = group_df["y_pred"].values

            # RMSE
            rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
            group_metrics["rmse"] = MetricValue(
                name="rmse",
                value=round(rmse, 4),
                unit="iri" if self.asset_class == "pavement" else "rating_points",
                evaluation_rows=n,
                low_confidence=low_confidence,
            )

            # MAE
            mae = float(np.mean(np.abs(y_true - y_pred)))
            group_metrics["mae"] = MetricValue(
                name="mae",
                value=round(mae, 4),
                unit="iri" if self.asset_class == "pavement" else "rating_points",
                evaluation_rows=n,
                low_confidence=low_confidence,
            )

            # Clean up group_column name for display (remove disagg_ prefix)
            display_col = group_col.replace("disagg_", "")

            results.append(
                GroupMetrics(
                    group_column=display_col,
                    group_value=group_val_str,
                    evaluation_rows=n,
                    low_confidence=low_confidence,
                    metrics=group_metrics,
                )
            )

        return results

    # -----------------------------------------------------------------------
    # Plain-language interpretation — R26.15
    # -----------------------------------------------------------------------

    def plain_language(self, metric: str, value: float) -> str:
        """Produce a one-sentence plain-language interpretation.

        No statistical vocabulary is used. The sentence states the numeric
        value and what it means for prediction quality.

        Args:
            metric: Name of the metric being interpreted.
            value: Numeric value of the metric.

        Returns:
            A single sentence with no jargon.
        """
        if metric == "r_squared":
            pct = round(value * 100.0, 1)
            return (
                f"The model explains {pct}% of the variation in observed "
                f"outcomes."
            )
        elif metric == "within_tolerance_pct":
            return (
                f"{value:.1f}% of predictions land within the acceptable "
                f"error margin of the actual value."
            )
        elif metric == "interval_coverage":
            return (
                f"The predicted range captures the actual value "
                f"{value:.1f}% of the time."
            )
        elif metric == "mape":
            return (
                f"On average, predictions differ from actual values by "
                f"{value:.1f}% of the actual value."
            )
        elif metric == "brier_score":
            return (
                f"The predicted probabilities have an average squared "
                f"error of {value:.4f} from the actual outcomes."
            )
        else:
            return f"The {metric} value is {value}."

    # -----------------------------------------------------------------------
    # validate() — writes the Metrics_Report. R26.14
    # -----------------------------------------------------------------------

    def validate(self) -> MetricsReport:
        """Run full validation and write the metrics report.

        Reads the validation predictions artifact, computes all regression
        and classification metrics, performs disaggregation, generates
        plain-language interpretations, and writes the report JSON.

        Returns:
            MetricsReport dataclass.
        """
        # Load the validation predictions artifact
        pred_path = PROJECT_ROOT / self.predictions_path
        if not pred_path.exists():
            logger.warning(
                "Validation predictions not found at %s", pred_path
            )
            report = MetricsReport(
                asset_class=self.asset_class,
                evaluation_rows=0,
                unavailable_metrics=[{
                    "reason": f"Validation predictions file not found: {self.predictions_path}",
                }],
            )
            self._write_report(report)
            return report

        df = pd.read_parquet(pred_path)
        n = len(df)
        logger.info("Loaded %d validation predictions for %s", n, self.asset_class)

        unavailable_metrics: list[dict[str, Any]] = []

        # === REGRESSION METRICS ===
        regression: dict[str, Any] = {}

        y_true = df["y_true"].values
        y_pred = df["y_pred"].values

        # R-squared
        r2_metric = self.r_squared(y_true, y_pred)
        regression["r_squared"] = r2_metric.to_dict()

        # Adjusted R-squared — estimate feature count from data
        # We don't have exact feature count, use a reasonable default
        # Read it from the regression metrics file if available
        p = self._get_feature_count()
        if r2_metric.available and r2_metric.value is not None:
            adj_r2_metric = self.adjusted_r_squared(r2_metric.value, n, p)
            regression["adjusted_r_squared"] = adj_r2_metric.to_dict()
        else:
            adj_r2_metric = MetricValue(
                name="adjusted_r_squared",
                value=None,
                unit=None,
                evaluation_rows=n,
                available=False,
                unavailable_reason="R-squared unavailable; cannot compute adjusted R-squared",
            )
            regression["adjusted_r_squared"] = adj_r2_metric.to_dict()

        # Read RMSE and MAE from pre-computed reports
        rmse_mae = self.read_rmse_mae(fallback_eval_rows=n)
        regression["rmse"] = rmse_mae["rmse"].to_dict()
        regression["mae"] = rmse_mae["mae"].to_dict()

        # MAPE
        mape_metric = self.mape(y_true, y_pred)
        regression["mape"] = mape_metric.to_dict()

        # Within tolerance percentage
        wt_metric = self.within_tolerance_pct(y_true, y_pred)
        regression["within_tolerance_pct"] = wt_metric.to_dict()

        # Interval coverage
        if "pi_lower" in df.columns and "pi_upper" in df.columns:
            pi_lower = df["pi_lower"].values
            pi_upper = df["pi_upper"].values
            # Get nominal coverage from the data or default to 0.90
            nominal = df["nominal_coverage"].iloc[0] if "nominal_coverage" in df.columns else 0.90
            ic_metric = self.interval_coverage(y_true, pi_lower, pi_upper, nominal)
            regression["interval_coverage"] = ic_metric.to_dict()
        else:
            ic_metric = MetricValue(
                name="interval_coverage",
                value=None,
                unit="percent",
                evaluation_rows=n,
                available=False,
                unavailable_reason="No prediction interval columns (pi_lower, pi_upper) in data",
            )
            regression["interval_coverage"] = ic_metric.to_dict()
            unavailable_metrics.append({
                "metric": "interval_coverage",
                "reason": ic_metric.unavailable_reason,
            })

        # === CLASSIFICATION METRICS ===
        classification: dict[str, Any] = {}

        # Read headline metrics from pre-computed reports
        headline = self.read_classification_headline()
        classification["headline"] = {k: v.to_dict() for k, v in headline.items()}

        # Threshold-dependent metrics
        if "y_true_class" in df.columns and "y_prob" in df.columns:
            y_true_class = df["y_true_class"].values
            y_prob = df["y_prob"].values
            threshold = float(df["threshold"].iloc[0]) if "threshold" in df.columns else 0.5

            # Threshold metrics
            thresh_metrics = self.threshold_metrics(y_true_class, y_prob, threshold)
            classification["threshold_metrics"] = {
                k: v.to_dict() for k, v in thresh_metrics.items()
            }
            classification["decision_threshold"] = threshold

            # Brier score
            brier = self.brier_score(y_true_class, y_prob)
            classification["brier_score"] = brier.to_dict()

            # Confusion matrix
            cm = self.confusion_matrix(y_true_class, y_prob, threshold)
            classification["confusion_matrix"] = cm.to_dict()

            # Baseline lifts
            baselines: list[dict[str, Any]] = []

            # Majority class baseline
            majority_class = int(np.argmax(np.bincount(y_true_class.astype(int))))
            majority_preds = np.full_like(y_prob, float(majority_class))
            # For majority class baseline, compute the metric we're comparing
            # Use F1 as the comparison metric
            from sklearn.metrics import f1_score as sk_f1

            majority_f1 = float(
                sk_f1(y_true_class, majority_preds >= threshold)
            )
            model_f1 = headline.get("f1")
            if model_f1 and model_f1.available and model_f1.value is not None:
                majority_lift = self.baseline_lift(
                    model_f1.value, majority_f1, "Majority_Class_Baseline", "f1"
                )
                baselines.append(majority_lift.to_dict())

            # Persistence baseline
            if "persistence_pred" in df.columns:
                persistence_preds = df["persistence_pred"].values
                persistence_mae = float(
                    np.mean(np.abs(y_true - persistence_preds))
                )
                model_mae = float(np.mean(np.abs(y_true - y_pred)))
                persistence_lift = self.baseline_lift(
                    model_mae, persistence_mae, "Persistence_Baseline", "mae"
                )
                baselines.append(persistence_lift.to_dict())

            classification["baseline_lifts"] = baselines
        else:
            classification["threshold_metrics"] = {}
            classification["brier_score"] = MetricValue(
                name="brier_score", value=None, unit=None, evaluation_rows=n,
                available=False,
                unavailable_reason="No classification columns (y_true_class, y_prob) in data",
            ).to_dict()
            classification["confusion_matrix"] = {}
            classification["baseline_lifts"] = []
            unavailable_metrics.append({
                "metric": "classification_threshold_metrics",
                "reason": "No classification columns in validation data",
            })

        # === DISAGGREGATION ===
        disagg_results: list[dict[str, Any]] = []

        # Get the disaggregation groups for this asset class
        groups = DISAGG_GROUPS.get(self.asset_class, [])

        for group_col in groups:
            group_metrics = self.disaggregate(df, group_col)
            for gm in group_metrics:
                disagg_results.append(gm.to_dict())

        # Add pavement county as unavailable (OQ-5)
        if self.asset_class == "pavement":
            county_group = self.disaggregate(df, "disagg_county")
            for gm in county_group:
                disagg_results.append(gm.to_dict())

        # === ASSEMBLE REPORT ===
        report = MetricsReport(
            asset_class=self.asset_class,
            evaluation_rows=n,
            regression_metrics=regression,
            classification_metrics=classification,
            disaggregation=disagg_results,
            unavailable_metrics=unavailable_metrics,
        )

        self._write_report(report)
        return report

    def _get_feature_count(self) -> int:
        """Estimate the feature count for adjusted R-squared.

        Reads from the regression metrics file if available, else uses
        a reasonable default.
        """
        metrics_file = REGRESSION_METRICS_FILES[self.asset_class]
        abs_path = PROJECT_ROOT / metrics_file

        if abs_path.exists():
            with open(abs_path) as f:
                data = json.load(f)
            if self.asset_class == "bridge":
                return data.get("regression_lgb", {}).get("feature_count", 20)
            else:
                return data.get("feature_count", 28)

        # Default feature counts
        return 28 if self.asset_class == "pavement" else 20

    def _write_report(self, report: MetricsReport) -> None:
        """Write the metrics report to the configured output path."""
        output_path = PROJECT_ROOT / self.report_path
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w") as f:
            json.dump(report.to_dict(), f, indent=2, default=_json_serializer)

        logger.info("Wrote metrics report to %s", output_path)


# ---------------------------------------------------------------------------
# JSON serialization helper
# ---------------------------------------------------------------------------


def _json_serializer(obj: Any) -> Any:
    """Handle numpy types and other non-serializable objects."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if pd.isna(obj):
        return None
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """Run model validation for one asset class.

    Usage: python -m src.models.validation_metrics --asset {bridge|pavement}
    """
    parser = argparse.ArgumentParser(
        description="Compute model validation metrics for an asset class."
    )
    parser.add_argument(
        "--asset",
        choices=["bridge", "pavement"],
        required=True,
        help="Asset class to validate.",
    )
    parser.add_argument(
        "--config",
        default="configs/prioritization.yaml",
        help="Path to prioritization config YAML.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s — %(name)s — %(levelname)s — %(message)s",
    )

    validator = ModelValidator(args.asset, args.config)
    report = validator.validate()

    logger.info(
        "Validation complete for %s: %d evaluation rows",
        args.asset,
        report.evaluation_rows,
    )


if __name__ == "__main__":
    main()
