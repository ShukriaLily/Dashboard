"""Deterioration Classification Models using LightGBM and XGBoost.

Implements LightGBM and XGBoost classifiers for predicting `deteriorated_next_inspection`
(binary target: 1 = bridge will deteriorate at next inspection, 0 = no deterioration).
Both models handle class imbalance via `scale_pos_weight` computed from training prevalence,
and train with early stopping on validation AUC.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import (
    auc,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)

try:
    import lightgbm as lgb
except ImportError as e:
    raise ImportError("LightGBM is required: pip install lightgbm") from e

try:
    import xgboost as xgb
except ImportError as e:
    raise ImportError("XGBoost is required: pip install xgboost") from e

logger = logging.getLogger(__name__)

# Path to the classification config file (relative to project root).
_CONFIG_PATH = Path("configs/model_classification.yaml")


def _load_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load model hyperparameters from YAML config.

    Falls back to sensible defaults if the config file is unavailable.

    Args:
        config_path: Path to the YAML config. If None, uses default location.

    Returns:
        Dict with classification hyperparameters.
    """
    path = config_path or _CONFIG_PATH
    try:
        with open(path) as f:
            config = yaml.safe_load(f)
        logger.info("Loaded classification config from %s", path)
        return config
    except FileNotFoundError:
        logger.warning("Config file %s not found; using default hyperparameters", path)
        return {}


def _compute_scale_pos_weight(y: np.ndarray | pd.Series) -> float:
    """Compute scale_pos_weight from training label distribution.

    scale_pos_weight = n_negative / n_positive

    This compensates for class imbalance by weighting the positive class
    so that the model pays more attention to the minority (deteriorated) class.

    Args:
        y: Binary target array (0 or 1).

    Returns:
        Float weight for the positive class.

    Raises:
        ValueError: If no positive or no negative samples exist.
    """
    y_arr = np.asarray(y)
    n_positive = int(np.sum(y_arr == 1))
    n_negative = int(np.sum(y_arr == 0))

    if n_positive == 0:
        raise ValueError("No positive samples in training data — cannot compute scale_pos_weight.")
    if n_negative == 0:
        raise ValueError("No negative samples in training data — cannot compute scale_pos_weight.")

    weight = n_negative / n_positive
    logger.info(
        "Class distribution: %d negative, %d positive (prevalence=%.3f) → scale_pos_weight=%.3f",
        n_negative,
        n_positive,
        n_positive / (n_positive + n_negative),
        weight,
    )
    return weight


class DeteriorationClassifier:
    """LightGBM classifier for deteriorated_next_inspection prediction.

    Uses binary cross-entropy with AUC as the evaluation metric.
    Handles class imbalance via scale_pos_weight computed from training
    data prevalence (n_negative / n_positive). Trains with early stopping
    on validation AUC.

    Attributes:
        model: The trained LGBMClassifier (None before training).
        params: LightGBM hyperparameters dict.
        best_iteration: Best boosting round from early stopping.
        feature_names: List of feature names used during training.
        scale_pos_weight: Computed class weight for imbalance handling.
        calibrated_model: CalibratedClassifierCV wrapper (None until calibrate() called).
        decision_threshold: Probability threshold for binary classification.
    """

    def __init__(self, params: dict | None = None, config_path: Path | None = None):
        """Initialize with hyperparameters.

        Args:
            params: Optional dict of LightGBM parameters. Overrides config file
                values for any keys provided.
            config_path: Optional path to YAML config. Defaults to
                configs/model_classification.yaml.
        """
        # Load defaults from config file
        config = _load_config(config_path)
        lgb_config = config.get("lightgbm", {})

        # Default parameters — binary classification
        self._default_params: dict[str, Any] = {
            "objective": "binary",
            "metric": "auc",
            "n_estimators": 1000,
            "learning_rate": 0.05,
            "max_depth": 6,
            "num_leaves": 63,
            "min_child_samples": 20,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
            "verbose": -1,
            "random_state": config.get("random_seed", 42),
        }

        # Merge: defaults < config file < user params
        self.params = {**self._default_params}
        if lgb_config:
            self.params.update(lgb_config)
        if params:
            self.params.update(params)

        # Override metric to AUC for early stopping (design spec requirement)
        self.params["metric"] = "auc"

        # Early stopping configuration
        self.early_stopping_rounds: int = config.get("early_stopping_rounds", 50)

        # Decision threshold from config (default 0.5)
        self.decision_threshold: float = config.get("threshold", 0.5)

        # Calibration method from config
        self._calibration_method: str = config.get("calibration_method", "isotonic")

        # State attributes
        self.model: lgb.LGBMClassifier | None = None
        self.calibrated_model: CalibratedClassifierCV | None = None
        self.best_iteration: int | None = None
        self.feature_names: list[str] | None = None
        self.scale_pos_weight: float | None = None

    def train(
        self,
        X_train: pd.DataFrame | np.ndarray,
        y_train: pd.Series | np.ndarray,
        X_val: pd.DataFrame | np.ndarray,
        y_val: pd.Series | np.ndarray,
    ) -> dict[str, Any]:
        """Train with early stopping on validation AUC.

        Computes scale_pos_weight from training label distribution to handle
        class imbalance, then fits LightGBM with early stopping.

        Args:
            X_train: Training features.
            y_train: Training target (deteriorated_next_inspection, 0 or 1).
            X_val: Validation features.
            y_val: Validation target.

        Returns:
            Dict containing:
                - auc_roc: Validation AUC-ROC
                - auc_pr: Validation Precision-Recall AUC
                - f1_score: Validation F1 at decision threshold
                - positive_class_prevalence: Fraction of positive samples in training
                - decision_threshold: Probability threshold for classification
                - confusion_matrix: 2x2 confusion matrix as nested list
                - feature_importances: Dict mapping feature name to importance
                - best_iteration: Boosting round at which early stopping occurred
        """
        # Store feature names for later use
        if isinstance(X_train, pd.DataFrame):
            self.feature_names = list(X_train.columns)
        else:
            self.feature_names = [f"feature_{i}" for i in range(X_train.shape[1])]

        # Compute class imbalance weight from training data
        y_train_arr = np.asarray(y_train)
        self.scale_pos_weight = _compute_scale_pos_weight(y_train_arr)

        # Build model params with computed scale_pos_weight
        model_params = {k: v for k, v in self.params.items()}
        model_params["scale_pos_weight"] = self.scale_pos_weight

        # Remove is_unbalance if present (we use scale_pos_weight instead)
        model_params.pop("is_unbalance", None)

        # Create and fit the model
        self.model = lgb.LGBMClassifier(**model_params)

        # Fit with early stopping using eval_X/eval_y (LightGBM 4.x+ API)
        self.model.fit(
            X_train,
            y_train,
            eval_X=X_val,
            eval_y=y_val,
            eval_metric="auc",
            callbacks=[
                lgb.early_stopping(stopping_rounds=self.early_stopping_rounds, verbose=False),
                lgb.log_evaluation(period=0),  # Suppress per-iteration output
            ],
        )

        # Record best iteration
        self.best_iteration = self.model.best_iteration_

        # Compute validation metrics
        y_proba = self.model.predict_proba(X_val)[:, 1]
        y_pred = (y_proba >= self.decision_threshold).astype(int)

        # AUC-ROC
        auc_roc = float(roc_auc_score(y_val, y_proba))

        # Precision-Recall AUC
        precision, recall, _ = precision_recall_curve(y_val, y_proba)
        auc_pr = float(auc(recall, precision))

        # F1 at decision threshold
        f1 = float(f1_score(y_val, y_pred))

        # Confusion matrix
        cm = confusion_matrix(y_val, y_pred).tolist()

        # Positive class prevalence in training data
        n_positive = int(np.sum(y_train_arr == 1))
        prevalence = n_positive / len(y_train_arr)

        # Feature importances (gain-based)
        importances = self.model.feature_importances_
        feature_importances = dict(zip(self.feature_names, importances.tolist()))

        logger.info(
            "Training complete — best iteration: %d, val AUC-ROC: %.4f, PR-AUC: %.4f, F1: %.4f",
            self.best_iteration,
            auc_roc,
            auc_pr,
            f1,
        )
        logger.info(
            "Positive class prevalence: %.3f, scale_pos_weight: %.3f, threshold: %.2f",
            prevalence,
            self.scale_pos_weight,
            self.decision_threshold,
        )

        return {
            "auc_roc": auc_roc,
            "auc_pr": auc_pr,
            "f1_score": f1,
            "positive_class_prevalence": prevalence,
            "decision_threshold": self.decision_threshold,
            "confusion_matrix": cm,
            "feature_importances": feature_importances,
            "best_iteration": self.best_iteration,
        }

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Return probability of deterioration (positive class).

        Uses the calibrated model if available, otherwise the raw model.

        Args:
            X: Features for prediction.

        Returns:
            1-D numpy array of probabilities in [0, 1].

        Raises:
            RuntimeError: If model has not been trained yet.
        """
        if self.model is None:
            raise RuntimeError("Model has not been trained. Call train() first.")

        if self.calibrated_model is not None:
            probas = self.calibrated_model.predict_proba(X)[:, 1]
        else:
            probas = self.model.predict_proba(X)[:, 1]

        return np.asarray(probas)

    def calibrate(self, X_val: pd.DataFrame | np.ndarray, y_val: pd.Series | np.ndarray) -> None:
        """Calibrate predicted probabilities using isotonic regression.

        Wraps the trained model with sklearn's CalibratedClassifierCV to fit
        an isotonic calibration mapping on the 30% validation set. Uses
        FrozenEstimator to prevent re-fitting the underlying model during
        calibration cross-validation — only the isotonic calibration curve
        is learned.

        After calling this method, subsequent predict_proba() calls will
        return well-calibrated probabilities via the isotonic mapping.

        Args:
            X_val: Validation features for calibration fitting.
            y_val: Validation targets for calibration fitting.

        Raises:
            RuntimeError: If model has not been trained yet.
        """
        if self.model is None:
            raise RuntimeError("Model has not been trained. Call train() first.")

        self.calibrated_model = CalibratedClassifierCV(
            estimator=FrozenEstimator(self.model),
            method=self._calibration_method,
            cv=2,
        )
        self.calibrated_model.fit(X_val, y_val)

        logger.info(
            "Probability calibration applied using '%s' method on %d validation samples.",
            self._calibration_method,
            len(y_val),
        )


class XGBoostClassifier:
    """XGBoost classifier for deteriorated_next_inspection prediction.

    Uses binary logistic objective with AUC evaluation. Handles class imbalance
    via scale_pos_weight computed from training prevalence. Provides the same
    interface as DeteriorationClassifier for seamless use in the ensemble combiner.

    Attributes:
        model: The trained XGBClassifier (None before training).
        params: XGBoost hyperparameters dict.
        best_iteration: Best boosting round from early stopping.
        feature_names: List of feature names used during training.
        scale_pos_weight: Computed class weight for imbalance handling.
        calibrated_model: CalibratedClassifierCV wrapper (None until calibrate() called).
        decision_threshold: Probability threshold for binary classification.
    """

    def __init__(self, params: dict | None = None, config_path: Path | None = None):
        """Initialize with hyperparameters.

        Args:
            params: Optional dict of XGBoost parameters. Overrides config file
                values for any keys provided.
            config_path: Optional path to YAML config. Defaults to
                configs/model_classification.yaml.
        """
        # Load defaults from config file
        config = _load_config(config_path)
        xgb_config = config.get("xgboost", {})

        # Default parameters — binary classification
        self._default_params: dict[str, Any] = {
            "objective": "binary:logistic",
            "eval_metric": "auc",
            "n_estimators": 1000,
            "learning_rate": 0.05,
            "max_depth": 6,
            "min_child_weight": 20,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
            "verbosity": 0,
            "random_state": config.get("random_seed", 42),
        }

        # Merge: defaults < config file < user params
        self.params = {**self._default_params}
        if xgb_config:
            self.params.update(xgb_config)
        if params:
            self.params.update(params)

        # Override eval_metric to AUC for early stopping
        self.params["eval_metric"] = "auc"

        # Early stopping configuration
        self.early_stopping_rounds: int = config.get("early_stopping_rounds", 50)

        # Decision threshold from config (default 0.5)
        self.decision_threshold: float = config.get("threshold", 0.5)

        # Calibration method from config
        self._calibration_method: str = config.get("calibration_method", "isotonic")

        # State attributes
        self.model: xgb.XGBClassifier | None = None
        self.calibrated_model: CalibratedClassifierCV | None = None
        self.best_iteration: int | None = None
        self.feature_names: list[str] | None = None
        self.scale_pos_weight: float | None = None

    def train(
        self,
        X_train: pd.DataFrame | np.ndarray,
        y_train: pd.Series | np.ndarray,
        X_val: pd.DataFrame | np.ndarray,
        y_val: pd.Series | np.ndarray,
    ) -> dict[str, Any]:
        """Train with early stopping on validation AUC.

        Computes scale_pos_weight from training label distribution to handle
        class imbalance, then fits XGBoost with early stopping.

        Args:
            X_train: Training features.
            y_train: Training target (deteriorated_next_inspection, 0 or 1).
            X_val: Validation features.
            y_val: Validation target.

        Returns:
            Dict containing:
                - auc_roc: Validation AUC-ROC
                - auc_pr: Validation Precision-Recall AUC
                - f1_score: Validation F1 at decision threshold
                - positive_class_prevalence: Fraction of positive samples in training
                - decision_threshold: Probability threshold for classification
                - confusion_matrix: 2x2 confusion matrix as nested list
                - feature_importances: Dict mapping feature name to importance
                - best_iteration: Boosting round at which early stopping occurred
        """
        # Store feature names for later use
        if isinstance(X_train, pd.DataFrame):
            self.feature_names = list(X_train.columns)
        else:
            self.feature_names = [f"feature_{i}" for i in range(X_train.shape[1])]

        # Compute class imbalance weight from training data
        y_train_arr = np.asarray(y_train)
        self.scale_pos_weight = _compute_scale_pos_weight(y_train_arr)

        # Build model params with computed scale_pos_weight
        model_params = {k: v for k, v in self.params.items()}
        model_params["scale_pos_weight"] = self.scale_pos_weight

        # Add early stopping rounds to the constructor params (XGBoost 2.0+ API)
        model_params["early_stopping_rounds"] = self.early_stopping_rounds

        # Create and fit the model
        self.model = xgb.XGBClassifier(**model_params)

        self.model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )

        # Record best iteration
        self.best_iteration = self.model.best_iteration

        # Compute validation metrics
        y_proba = self.model.predict_proba(X_val)[:, 1]
        y_pred = (y_proba >= self.decision_threshold).astype(int)

        # AUC-ROC
        auc_roc = float(roc_auc_score(y_val, y_proba))

        # Precision-Recall AUC
        precision, recall, _ = precision_recall_curve(y_val, y_proba)
        auc_pr = float(auc(recall, precision))

        # F1 at decision threshold
        f1 = float(f1_score(y_val, y_pred))

        # Confusion matrix
        cm = confusion_matrix(y_val, y_pred).tolist()

        # Positive class prevalence in training data
        n_positive = int(np.sum(y_train_arr == 1))
        prevalence = n_positive / len(y_train_arr)

        # Feature importances (gain-based)
        importances = self.model.feature_importances_
        feature_importances = dict(zip(self.feature_names, importances.tolist()))

        logger.info(
            "XGBoost training complete — best iter: %d, "
            "val AUC-ROC: %.4f, PR-AUC: %.4f, F1: %.4f",
            self.best_iteration,
            auc_roc,
            auc_pr,
            f1,
        )
        logger.info(
            "Positive class prevalence: %.3f, scale_pos_weight: %.3f, "
            "threshold: %.2f",
            prevalence,
            self.scale_pos_weight,
            self.decision_threshold,
        )

        return {
            "auc_roc": auc_roc,
            "auc_pr": auc_pr,
            "f1_score": f1,
            "positive_class_prevalence": prevalence,
            "decision_threshold": self.decision_threshold,
            "confusion_matrix": cm,
            "feature_importances": feature_importances,
            "best_iteration": self.best_iteration,
        }

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Return probability of deterioration (positive class).

        Uses the calibrated model if available, otherwise the raw model.

        Args:
            X: Features for prediction.

        Returns:
            1-D numpy array of probabilities in [0, 1].

        Raises:
            RuntimeError: If model has not been trained yet.
        """
        if self.model is None:
            raise RuntimeError("Model has not been trained. Call train() first.")

        if self.calibrated_model is not None:
            probas = self.calibrated_model.predict_proba(X)[:, 1]
        else:
            probas = self.model.predict_proba(X)[:, 1]

        return np.asarray(probas)

    def calibrate(
        self, X_val: pd.DataFrame | np.ndarray, y_val: pd.Series | np.ndarray
    ) -> None:
        """Calibrate predicted probabilities using isotonic regression.

        Wraps the trained model with sklearn's CalibratedClassifierCV to fit
        an isotonic calibration mapping on the 30% validation set. Uses
        FrozenEstimator to prevent re-fitting the underlying model during
        calibration cross-validation — only the isotonic calibration curve
        is learned.

        After calling this method, subsequent predict_proba() calls will
        return well-calibrated probabilities via the isotonic mapping.

        Args:
            X_val: Validation features for calibration fitting.
            y_val: Validation targets for calibration fitting.

        Raises:
            RuntimeError: If model has not been trained yet.
        """
        if self.model is None:
            raise RuntimeError("Model has not been trained. Call train() first.")

        self.calibrated_model = CalibratedClassifierCV(
            estimator=FrozenEstimator(self.model),
            method=self._calibration_method,
            cv=2,
        )
        self.calibrated_model.fit(X_val, y_val)

        logger.info(
            "XGBoost probability calibration applied using '%s' method "
            "on %d validation samples.",
            self._calibration_method,
            len(y_val),
        )


def optimize_threshold(
    y_val: np.ndarray | pd.Series,
    y_proba: np.ndarray | pd.Series,
) -> dict[str, float]:
    """Find the decision threshold that maximizes F1 from the precision-recall curve.

    Sweeps the thresholds implied by the precision-recall curve and selects the
    one that yields the highest F1-score on the validation set. This is an
    optional alternative to the default 0.5 threshold; it is most useful when the
    positive class is rare and the default threshold produces poor recall.

    Args:
        y_val: True binary labels (0 or 1) for the validation set.
        y_proba: Predicted probabilities of the positive class in [0, 1].

    Returns:
        Dict containing:
            - optimal_threshold: Probability threshold maximizing F1.
            - best_f1: F1-score achieved at the optimal threshold.
            - precision_at_optimal: Precision at the optimal threshold.
            - recall_at_optimal: Recall at the optimal threshold.

    Raises:
        ValueError: If y_val contains no positive samples (F1 is undefined).
    """
    y_true = np.asarray(y_val)
    proba = np.asarray(y_proba)

    if int(np.sum(y_true == 1)) == 0:
        raise ValueError(
            "Cannot optimize threshold: validation set contains no positive samples."
        )

    precision, recall, thresholds = precision_recall_curve(y_true, proba)

    # precision_recall_curve returns arrays of length n_thresholds + 1;
    # the final precision/recall pair (1.0, 0.0) has no corresponding threshold.
    precision = precision[:-1]
    recall = recall[:-1]

    # Guard against divide-by-zero when precision + recall == 0.
    denom = precision + recall
    with np.errstate(divide="ignore", invalid="ignore"):
        f1_scores = np.where(denom > 0, 2 * precision * recall / denom, 0.0)

    if len(f1_scores) == 0:
        # Degenerate case: fall back to the default threshold.
        return {
            "optimal_threshold": 0.5,
            "best_f1": 0.0,
            "precision_at_optimal": 0.0,
            "recall_at_optimal": 0.0,
        }

    best_idx = int(np.argmax(f1_scores))
    result = {
        "optimal_threshold": float(thresholds[best_idx]),
        "best_f1": float(f1_scores[best_idx]),
        "precision_at_optimal": float(precision[best_idx]),
        "recall_at_optimal": float(recall[best_idx]),
    }

    logger.info(
        "Optimized threshold via PR curve: threshold=%.3f (F1=%.3f, "
        "precision=%.3f, recall=%.3f)",
        result["optimal_threshold"],
        result["best_f1"],
        result["precision_at_optimal"],
        result["recall_at_optimal"],
    )
    return result


def _build_threshold_justification(
    prevalence: float,
    decision_threshold: float,
    optimized: dict[str, float] | None,
) -> str:
    """Construct a human-readable justification for the chosen decision threshold.

    Explains the positive class prevalence, why the threshold is appropriate, the
    recall/false-alarm trade-off, and the decision-support rationale for favoring
    recall when missing a deteriorating bridge is costlier than an extra inspection.

    Args:
        prevalence: Positive class prevalence in the training data (fraction).
        decision_threshold: The threshold actually chosen for classification.
        optimized: Optional dict from optimize_threshold() if PR-curve optimization
            was performed; None if the default threshold is used.

    Returns:
        A multi-sentence justification string.
    """
    prevalence_pct = prevalence * 100.0

    parts: list[str] = []
    parts.append(
        f"The positive class (deteriorated_next_inspection = 1) represents "
        f"{prevalence:.4f} ({prevalence_pct:.1f}%) of the training data, making this "
        f"a substantially imbalanced problem where the majority of bridges do not "
        f"deteriorate at their next inspection."
    )

    if optimized is None:
        parts.append(
            f"A default decision threshold of {decision_threshold:.2f} is used. "
            f"Because the model is trained with scale_pos_weight to counteract the "
            f"class imbalance and its probabilities are isotonically calibrated, the "
            f"0.5 cut point remains a defensible, interpretable default that treats a "
            f"predicted probability above one-half as a deterioration alert."
        )
    else:
        parts.append(
            f"Rather than the default 0.5 cut point, the decision threshold was "
            f"optimized to {decision_threshold:.3f} by sweeping the precision-recall "
            f"curve on the validation set and selecting the value that maximizes F1 "
            f"(F1={optimized['best_f1']:.3f}, precision="
            f"{optimized['precision_at_optimal']:.3f}, recall="
            f"{optimized['recall_at_optimal']:.3f}). With a rare positive class, the "
            f"F1-optimal threshold typically falls below 0.5, improving recall on the "
            f"minority deterioration class."
        )

    parts.append(
        "Trade-off: lowering the threshold catches more deteriorating bridges "
        "(higher recall) but generates more false alarms (lower precision), which "
        "translates into additional inspections of bridges that would not have "
        "deteriorated. Raising the threshold reduces false alarms but risks missing "
        "genuinely deteriorating structures."
    )
    parts.append(
        "For a decision-support system in which missing a deteriorating bridge is "
        "worse than performing an unnecessary inspection, a threshold at or below the "
        f"positive class prevalence ({prevalence:.4f}) may be preferred to bias the "
        "system toward recall. Any such threshold change should be reviewed by "
        "planners, since predictions are inspection-planning aids and never a "
        "safe/unsafe determination."
    )

    return " ".join(parts)


def generate_threshold_report(
    y_train: np.ndarray | pd.Series,
    decision_threshold: float = 0.5,
    y_val: np.ndarray | pd.Series | None = None,
    y_proba: np.ndarray | pd.Series | None = None,
    optimize: bool = False,
    output_path: str | Path = "outputs/reports/classification_threshold_report.json",
) -> dict[str, Any]:
    """Build and persist the classification threshold report.

    Documents the positive class prevalence in the training data, the chosen
    decision threshold, and a justification for that choice (Requirement 4.5).
    Optionally optimizes the threshold from the validation precision-recall curve.

    Args:
        y_train: Training binary labels used to compute positive class prevalence.
        decision_threshold: The default threshold (0.5) or a pre-selected value.
            Ignored when ``optimize`` is True and validation data is provided.
        y_val: Optional validation labels (required when ``optimize`` is True).
        y_proba: Optional validation probabilities (required when ``optimize`` is True).
        optimize: If True and validation data is provided, optimize the threshold
            via the PR curve and use the F1-maximizing value.
        output_path: Where to write the JSON report.

    Returns:
        The report dict that was written to disk.

    Raises:
        ValueError: If optimize is True but y_val/y_proba are not both provided.
    """
    y_train_arr = np.asarray(y_train)
    n_total = len(y_train_arr)
    n_positive = int(np.sum(y_train_arr == 1))
    n_negative = int(np.sum(y_train_arr == 0))
    prevalence = n_positive / n_total if n_total > 0 else 0.0

    optimized: dict[str, float] | None = None
    chosen_threshold = float(decision_threshold)
    threshold_source = "default (0.5)"

    if optimize:
        if y_val is None or y_proba is None:
            raise ValueError(
                "optimize=True requires both y_val and y_proba to be provided."
            )
        optimized = optimize_threshold(y_val, y_proba)
        chosen_threshold = optimized["optimal_threshold"]
        threshold_source = "optimized via precision-recall curve (max F1)"

    justification = _build_threshold_justification(
        prevalence=prevalence,
        decision_threshold=chosen_threshold,
        optimized=optimized,
    )

    report: dict[str, Any] = {
        "positive_class_prevalence": prevalence,
        "decision_threshold": chosen_threshold,
        "threshold_source": threshold_source,
        "threshold_justification": justification,
        "training_class_counts": {
            "total": n_total,
            "positive": n_positive,
            "negative": n_negative,
        },
    }

    if optimized is not None:
        report["pr_curve_optimization"] = optimized

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)

    logger.info(
        "Wrote classification threshold report to %s "
        "(prevalence=%.4f, threshold=%.3f, source=%s)",
        out_path,
        prevalence,
        chosen_threshold,
        threshold_source,
    )
    return report


# ---------------------------------------------------------------------------
# Training pipeline: train, calibrate, and save both classifiers
# ---------------------------------------------------------------------------


def train_and_save_classifiers(
    project_root: Path | str | None = None,
    config_path: Path | None = None,
) -> dict[str, Any]:
    """Train both LightGBM and XGBoost classifiers, calibrate, and save as .joblib.

    Orchestrates the full classification training pipeline:
    1. Loads cleaned training data from outputs/artifacts/cleaned_train.parquet
       (or features_train.parquet if available)
    2. Applies the 70/30 GroupShuffleSplit by challenge_bridge_id
    3. Trains both DeteriorationClassifier (LightGBM) and XGBoostClassifier
    4. Calibrates probabilities using isotonic regression on validation data
    5. Saves both trained (calibrated) models to outputs/artifacts/ using model_io

    Args:
        project_root: Root directory of the project. Defaults to cwd.
        config_path: Path to model_classification.yaml. Defaults to
            configs/model_classification.yaml relative to project_root.

    Returns:
        Dict containing training metrics for both models and paths to saved artifacts.
    """
    from src.models.model_io import save_model
    from src.models.split import create_train_val_split

    # Resolve project root
    root = Path(project_root) if project_root else Path.cwd()

    logger.info("=" * 60)
    logger.info("CLASSIFICATION TRAINING PIPELINE")
    logger.info("=" * 60)

    # --- Step 1: Load training data ---
    # Prefer engineered features if available; fallback to cleaned data.
    features_path = root / "outputs" / "artifacts" / "features_train.parquet"
    cleaned_path = root / "outputs" / "artifacts" / "cleaned_train.parquet"

    if features_path.exists():
        data_path = features_path
        logger.info("Using engineered features from %s", data_path)
    elif cleaned_path.exists():
        data_path = cleaned_path
        logger.info("Features file not found; using cleaned data from %s", data_path)
    else:
        raise FileNotFoundError(
            f"No training data found. Expected one of:\n"
            f"  {features_path}\n"
            f"  {cleaned_path}\n"
            "Run the data cleaning pipeline first (make data)."
        )

    train_df = pd.read_parquet(data_path)
    logger.info("Loaded training data: %d rows × %d columns", *train_df.shape)

    # --- Step 2: Verify target column exists ---
    target_col = "deteriorated_next_inspection"
    if target_col not in train_df.columns:
        raise ValueError(
            f"Target column '{target_col}' not found in training data. "
            "Ensure the labels have been joined during data cleaning."
        )

    # Drop rows where target is missing
    n_before = len(train_df)
    train_df = train_df.dropna(subset=[target_col])
    n_dropped = n_before - len(train_df)
    if n_dropped > 0:
        logger.warning("Dropped %d rows with missing target '%s'", n_dropped, target_col)

    # --- Step 3: Split data ---
    X_train, X_val, y_train, y_val, _, _ = create_train_val_split(
        df=train_df,
        target_col=target_col,
        group_col="challenge_bridge_id",
        val_fraction=0.3,
        random_state=42,
    )

    logger.info("Train set: %d rows, Val set: %d rows", len(X_train), len(X_val))

    # --- Step 4: Train LightGBM Classifier ---
    logger.info("-" * 40)
    logger.info("Training LightGBM Classifier...")
    lgb_clf = DeteriorationClassifier(config_path=config_path)
    lgb_metrics = lgb_clf.train(X_train, y_train, X_val, y_val)
    logger.info(
        "LightGBM — AUC-ROC: %.4f, PR-AUC: %.4f, F1: %.4f",
        lgb_metrics["auc_roc"],
        lgb_metrics["auc_pr"],
        lgb_metrics["f1_score"],
    )

    # Calibrate LightGBM
    lgb_clf.calibrate(X_val, y_val)
    logger.info("LightGBM calibrated.")

    # --- Step 5: Train XGBoost Classifier ---
    logger.info("-" * 40)
    logger.info("Training XGBoost Classifier...")
    xgb_clf = XGBoostClassifier(config_path=config_path)
    xgb_metrics = xgb_clf.train(X_train, y_train, X_val, y_val)
    logger.info(
        "XGBoost — AUC-ROC: %.4f, PR-AUC: %.4f, F1: %.4f",
        xgb_metrics["auc_roc"],
        xgb_metrics["auc_pr"],
        xgb_metrics["f1_score"],
    )

    # Calibrate XGBoost
    xgb_clf.calibrate(X_val, y_val)
    logger.info("XGBoost calibrated.")

    # --- Step 6: Save both models ---
    # Save as dicts containing the underlying sklearn/lgb/xgb model objects and
    # metadata. This avoids pickle issues with custom wrapper classes when the
    # module is invoked as __main__.
    lgb_artifact = {
        "model": lgb_clf.model,
        "calibrated_model": lgb_clf.calibrated_model,
        "feature_names": lgb_clf.feature_names,
        "scale_pos_weight": lgb_clf.scale_pos_weight,
        "decision_threshold": lgb_clf.decision_threshold,
        "best_iteration": lgb_clf.best_iteration,
        "params": lgb_clf.params,
        "model_type": "DeteriorationClassifier",
    }
    xgb_artifact = {
        "model": xgb_clf.model,
        "calibrated_model": xgb_clf.calibrated_model,
        "feature_names": xgb_clf.feature_names,
        "scale_pos_weight": xgb_clf.scale_pos_weight,
        "decision_threshold": xgb_clf.decision_threshold,
        "best_iteration": xgb_clf.best_iteration,
        "params": xgb_clf.params,
        "model_type": "XGBoostClassifier",
    }

    output_dir = str(root / "outputs" / "artifacts")
    lgb_path = save_model(lgb_artifact, "lgb_classifier", output_dir=output_dir)
    xgb_path = save_model(xgb_artifact, "xgb_classifier", output_dir=output_dir)

    logger.info("=" * 60)
    logger.info("CLASSIFICATION TRAINING COMPLETE")
    logger.info("  LightGBM saved → %s", lgb_path)
    logger.info("  XGBoost  saved → %s", xgb_path)
    logger.info("=" * 60)

    return {
        "lgb_metrics": lgb_metrics,
        "xgb_metrics": xgb_metrics,
        "lgb_model_path": str(lgb_path),
        "xgb_model_path": str(xgb_path),
    }


# ---------------------------------------------------------------------------
# CLI entry point: python -m src.models.classification
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    import sys

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    parser = argparse.ArgumentParser(
        description="Train deterioration classifiers (LightGBM + XGBoost), "
        "calibrate probabilities, and save to outputs/artifacts/."
    )
    parser.add_argument(
        "--project-root",
        type=str,
        default=None,
        help="Project root directory (defaults to current working directory)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to model_classification.yaml config file",
    )
    args = parser.parse_args()

    try:
        results = train_and_save_classifiers(
            project_root=args.project_root,
            config_path=Path(args.config) if args.config else None,
        )
        print("\n" + "=" * 60)
        print("RESULTS SUMMARY")
        print("=" * 60)
        print(f"  LightGBM AUC-ROC: {results['lgb_metrics']['auc_roc']:.4f}")
        print(f"  LightGBM PR-AUC:  {results['lgb_metrics']['auc_pr']:.4f}")
        print(f"  LightGBM F1:      {results['lgb_metrics']['f1_score']:.4f}")
        print(f"  XGBoost  AUC-ROC: {results['xgb_metrics']['auc_roc']:.4f}")
        print(f"  XGBoost  PR-AUC:  {results['xgb_metrics']['auc_pr']:.4f}")
        print(f"  XGBoost  F1:      {results['xgb_metrics']['f1_score']:.4f}")
        print(f"\n  Saved: {results['lgb_model_path']}")
        print(f"  Saved: {results['xgb_model_path']}")
        print("=" * 60)
    except Exception as e:
        logger.error("Classification training failed: %s", e, exc_info=True)
        sys.exit(1)
