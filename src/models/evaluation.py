"""Model evaluation for regression and classification tasks.

Regression evaluation: RMSE, MAE, R² on validation data with per-condition-class
breakdowns (Good: rating >= 7, Fair: 5-6, Poor: <= 4).

Classification evaluation: AUC-ROC, PR-AUC, F1-score, and confusion matrix for
binary deterioration prediction.

Both evaluators are model-agnostic:
- Regression: works with any model implementing `predict(X) -> np.ndarray`
- Classification: works with any model implementing `predict_proba(X) -> np.ndarray`
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    auc,
    confusion_matrix as sk_confusion_matrix,
    f1_score as sk_f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_curve,
    r2_score,
    roc_auc_score,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Condition class definitions (NBI standard)
# ---------------------------------------------------------------------------
CONDITION_CLASSES: dict[str, tuple[float, float]] = {
    "Good": (7.0, 9.0),   # rating >= 7
    "Fair": (5.0, 6.0),   # rating 5-6
    "Poor": (0.0, 4.0),   # rating <= 4
}


def _assign_condition_class(ratings: np.ndarray) -> np.ndarray:
    """Assign each true rating to a condition class label.

    Args:
        ratings: Array of true rating values (0-9 scale).

    Returns:
        Array of string labels ('Good', 'Fair', 'Poor').
    """
    classes = np.empty(len(ratings), dtype=object)
    ratings_arr = np.asarray(ratings, dtype=float)

    classes[ratings_arr >= 7.0] = "Good"
    classes[(ratings_arr >= 5.0) & (ratings_arr < 7.0)] = "Fair"
    classes[ratings_arr < 5.0] = "Poor"

    return classes


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class ConditionClassMetrics:
    """Metrics for a single condition class."""

    condition_class: str
    n_samples: int
    rmse: float
    mae: float
    r2: float


@dataclass
class EvaluationReport:
    """Structured evaluation report with overall and per-class metrics."""

    overall_rmse: float
    overall_mae: float
    overall_r2: float
    per_class: list[ConditionClassMetrics] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Convert report to a flat dictionary for logging/serialization."""
        result: dict[str, Any] = {
            "overall_rmse": self.overall_rmse,
            "overall_mae": self.overall_mae,
            "overall_r2": self.overall_r2,
            "per_class": {},
        }
        for cm in self.per_class:
            result["per_class"][cm.condition_class] = {
                "n_samples": cm.n_samples,
                "rmse": cm.rmse,
                "mae": cm.mae,
                "r2": cm.r2,
            }
        return result


# ---------------------------------------------------------------------------
# RegressionEvaluator class
# ---------------------------------------------------------------------------

class RegressionEvaluator:
    """Evaluates regression model predictions against true values.

    Computes overall RMSE, MAE, R² and per-condition-class breakdowns.
    Condition classes are defined by the TRUE values:
        - Good: rating >= 7
        - Fair: rating 5-6
        - Poor: rating <= 4
    """

    def __init__(self) -> None:
        """Initialize the evaluator."""
        pass

    def compute_overall_metrics(
        self,
        y_true: np.ndarray | pd.Series,
        y_pred: np.ndarray | pd.Series,
    ) -> dict[str, float]:
        """Compute RMSE, MAE, R² on all samples.

        Args:
            y_true: True rating values.
            y_pred: Predicted rating values.

        Returns:
            Dict with keys 'rmse', 'mae', 'r2'.
        """
        y_true = np.asarray(y_true, dtype=float)
        y_pred = np.asarray(y_pred, dtype=float)

        rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        mae = float(mean_absolute_error(y_true, y_pred))
        r2 = float(r2_score(y_true, y_pred))

        return {"rmse": rmse, "mae": mae, "r2": r2}

    def compute_per_class_metrics(
        self,
        y_true: np.ndarray | pd.Series,
        y_pred: np.ndarray | pd.Series,
    ) -> list[ConditionClassMetrics]:
        """Compute metrics within each condition class group.

        Groups observations by the TRUE value's condition class, then
        computes RMSE, MAE, R² within each group.

        Args:
            y_true: True rating values.
            y_pred: Predicted rating values.

        Returns:
            List of ConditionClassMetrics, one per class with >= 2 samples.
        """
        y_true = np.asarray(y_true, dtype=float)
        y_pred = np.asarray(y_pred, dtype=float)

        classes = _assign_condition_class(y_true)
        results: list[ConditionClassMetrics] = []

        for class_name in ["Good", "Fair", "Poor"]:
            mask = classes == class_name
            n_samples = int(mask.sum())

            if n_samples < 2:
                # R² undefined with fewer than 2 samples; skip or report NaN
                if n_samples == 1:
                    rmse = float(np.sqrt(mean_squared_error(y_true[mask], y_pred[mask])))
                    mae = float(mean_absolute_error(y_true[mask], y_pred[mask]))
                    results.append(
                        ConditionClassMetrics(
                            condition_class=class_name,
                            n_samples=n_samples,
                            rmse=rmse,
                            mae=mae,
                            r2=float("nan"),
                        )
                    )
                # n_samples == 0: skip entirely
                continue

            y_true_class = y_true[mask]
            y_pred_class = y_pred[mask]

            rmse = float(np.sqrt(mean_squared_error(y_true_class, y_pred_class)))
            mae = float(mean_absolute_error(y_true_class, y_pred_class))
            r2 = float(r2_score(y_true_class, y_pred_class))

            results.append(
                ConditionClassMetrics(
                    condition_class=class_name,
                    n_samples=n_samples,
                    rmse=rmse,
                    mae=mae,
                    r2=r2,
                )
            )

        return results

    def evaluate(
        self,
        y_true: np.ndarray | pd.Series,
        y_pred: np.ndarray | pd.Series,
    ) -> EvaluationReport:
        """Full evaluation: overall + per-condition-class metrics.

        Args:
            y_true: True rating values.
            y_pred: Predicted rating values.

        Returns:
            EvaluationReport with overall and per-class metrics.
        """
        overall = self.compute_overall_metrics(y_true, y_pred)
        per_class = self.compute_per_class_metrics(y_true, y_pred)

        report = EvaluationReport(
            overall_rmse=overall["rmse"],
            overall_mae=overall["mae"],
            overall_r2=overall["r2"],
            per_class=per_class,
        )

        # Log results
        logger.info(
            "Overall — RMSE: %.4f, MAE: %.4f, R²: %.4f",
            report.overall_rmse,
            report.overall_mae,
            report.overall_r2,
        )
        for cm in per_class:
            logger.info(
                "  %s (n=%d) — RMSE: %.4f, MAE: %.4f, R²: %.4f",
                cm.condition_class,
                cm.n_samples,
                cm.rmse,
                cm.mae,
                cm.r2,
            )

        return report


# ---------------------------------------------------------------------------
# Convenience function: evaluate_regression_model
# ---------------------------------------------------------------------------

def evaluate_regression_model(
    model: Any,
    X_val: pd.DataFrame | np.ndarray,
    y_val: pd.Series | np.ndarray,
) -> dict[str, Any]:
    """Evaluate a regression model on a validation set.

    Gets predictions from the model (must implement `predict(X) -> np.ndarray`),
    computes overall and per-condition-class metrics, logs results, and returns
    a structured report dict.

    This function works with both LightGBM and XGBoost models since they
    share the same `predict()` interface.

    Args:
        model: A trained model with a `predict(X) -> np.ndarray` method.
        X_val: Validation features.
        y_val: Validation true targets (next_lowest_applicable_rating, 0-9).

    Returns:
        Dict with:
            - overall_rmse: float
            - overall_mae: float
            - overall_r2: float
            - per_class: dict mapping class name to {n_samples, rmse, mae, r2}
            - predictions: np.ndarray of model predictions (for downstream use)
    """
    # Get predictions
    y_pred = model.predict(X_val)

    # Evaluate
    evaluator = RegressionEvaluator()
    report = evaluator.evaluate(y_val, y_pred)

    # Build result dict
    result = report.to_dict()
    result["predictions"] = y_pred

    logger.info("Evaluation complete for model: %s", type(model).__name__)

    return result


# ---------------------------------------------------------------------------
# Classification evaluation data structures
# ---------------------------------------------------------------------------

@dataclass
class ClassificationEvaluationReport:
    """Structured classification evaluation report."""

    auc_roc: float
    auc_pr: float
    f1: float
    decision_threshold: float
    confusion_matrix: list[list[int]]
    true_negatives: int
    false_positives: int
    false_negatives: int
    true_positives: int

    def to_dict(self) -> dict[str, Any]:
        """Convert report to a dictionary for logging/serialization."""
        return {
            "auc_roc": self.auc_roc,
            "auc_pr": self.auc_pr,
            "f1_score": self.f1,
            "decision_threshold": self.decision_threshold,
            "confusion_matrix": self.confusion_matrix,
            "true_negatives": self.true_negatives,
            "false_positives": self.false_positives,
            "false_negatives": self.false_negatives,
            "true_positives": self.true_positives,
        }

    def format_confusion_matrix(self) -> str:
        """Return a human-readable confusion matrix string."""
        lines = [
            "Confusion Matrix:",
            "                  Predicted Neg  Predicted Pos",
            f"  Actual Neg      {self.true_negatives:>12}  {self.false_positives:>12}",
            f"  Actual Pos      {self.false_negatives:>12}  {self.true_positives:>12}",
        ]
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# ClassificationEvaluator class
# ---------------------------------------------------------------------------

class ClassificationEvaluator:
    """Evaluates binary classification model predictions.

    Computes AUC-ROC, Precision-Recall AUC, F1-score at a given threshold,
    and confusion matrix. Model-agnostic — works with any model providing
    `predict_proba(X) -> np.ndarray` returning P(positive class).

    This evaluator is designed for the deterioration classification task:
        - Positive class (1): bridge will deteriorate at next inspection
        - Negative class (0): bridge will not deteriorate
    """

    def __init__(self, decision_threshold: float = 0.5) -> None:
        """Initialize the evaluator.

        Args:
            decision_threshold: Probability threshold for converting
                probabilities to binary predictions. Default 0.5.
        """
        self.decision_threshold = decision_threshold

    def compute_metrics(
        self,
        y_true: np.ndarray | pd.Series,
        y_proba: np.ndarray | pd.Series,
    ) -> ClassificationEvaluationReport:
        """Compute all classification metrics.

        Args:
            y_true: True binary labels (0 or 1).
            y_proba: Predicted probabilities for the positive class.

        Returns:
            ClassificationEvaluationReport with all metrics.

        Raises:
            ValueError: If y_true contains fewer than 2 classes.
        """
        y_true_arr = np.asarray(y_true, dtype=int)
        y_proba_arr = np.asarray(y_proba, dtype=float)

        # Validate inputs
        unique_classes = np.unique(y_true_arr)
        if len(unique_classes) < 2:
            raise ValueError(
                f"y_true must contain both positive and negative samples. "
                f"Found only classes: {unique_classes.tolist()}"
            )

        # Binary predictions at decision threshold
        y_pred = (y_proba_arr >= self.decision_threshold).astype(int)

        # AUC-ROC
        auc_roc_val = float(roc_auc_score(y_true_arr, y_proba_arr))

        # Precision-Recall AUC
        precision, recall, _ = precision_recall_curve(y_true_arr, y_proba_arr)
        auc_pr_val = float(auc(recall, precision))

        # F1-score at decision threshold
        f1_val = float(sk_f1_score(y_true_arr, y_pred))

        # Confusion matrix
        cm = sk_confusion_matrix(y_true_arr, y_pred)
        tn, fp, fn, tp = cm.ravel()

        report = ClassificationEvaluationReport(
            auc_roc=auc_roc_val,
            auc_pr=auc_pr_val,
            f1=f1_val,
            decision_threshold=self.decision_threshold,
            confusion_matrix=cm.tolist(),
            true_negatives=int(tn),
            false_positives=int(fp),
            false_negatives=int(fn),
            true_positives=int(tp),
        )

        # Log results
        logger.info(
            "Classification — AUC-ROC: %.4f, PR-AUC: %.4f, F1: %.4f (threshold=%.2f)",
            report.auc_roc,
            report.auc_pr,
            report.f1,
            report.decision_threshold,
        )
        logger.info(
            "  Confusion: TN=%d, FP=%d, FN=%d, TP=%d",
            report.true_negatives,
            report.false_positives,
            report.false_negatives,
            report.true_positives,
        )

        return report


# ---------------------------------------------------------------------------
# Convenience function: evaluate_classification_model
# ---------------------------------------------------------------------------

def evaluate_classification_model(
    model: Any,
    X_val: pd.DataFrame | np.ndarray,
    y_val: pd.Series | np.ndarray,
    decision_threshold: float = 0.5,
) -> dict[str, Any]:
    """Evaluate a classification model on a validation set.

    Gets predicted probabilities from the model (must implement
    `predict_proba(X) -> np.ndarray` returning P(positive class)),
    computes AUC-ROC, PR-AUC, F1-score, and confusion matrix.

    This function works with both DeteriorationClassifier and XGBoostClassifier
    since they share the same `predict_proba()` interface. Also works with any
    model where `predict_proba(X)` returns a 1-D array of positive-class probs.

    Args:
        model: A trained model with a `predict_proba(X) -> np.ndarray` method
            that returns P(positive class) as a 1-D array.
        X_val: Validation features.
        y_val: Validation true targets (binary: 0 or 1).
        decision_threshold: Probability threshold for binary predictions.

    Returns:
        Dict with:
            - auc_roc: float
            - auc_pr: float
            - f1_score: float
            - decision_threshold: float
            - confusion_matrix: 2x2 nested list
            - true_negatives: int
            - false_positives: int
            - false_negatives: int
            - true_positives: int
            - confusion_matrix_report: str (human-readable format)
            - probabilities: np.ndarray of predicted probabilities
    """
    # Get predicted probabilities from model
    y_proba = model.predict_proba(X_val)

    # Evaluate
    evaluator = ClassificationEvaluator(decision_threshold=decision_threshold)
    report = evaluator.compute_metrics(y_val, y_proba)

    # Build result dict
    result = report.to_dict()
    result["confusion_matrix_report"] = report.format_confusion_matrix()
    result["probabilities"] = y_proba

    logger.info("Classification evaluation complete for model: %s", type(model).__name__)

    return result
