"""Ensemble combiners for bridge deterioration prediction.

Implements:
- EnsembleRegressor: Weighted average of regression model predictions (LightGBM +
  XGBoost + optional survival hazard). Weights are computed from inverse validation
  RMSE so that better models contribute more.
- ClassificationEnsemble: Weighted average of calibrated probabilities from multiple
  classifiers.

Both ensembles gracefully handle missing models (e.g., survival model absent).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Protocols for type-safe duck typing
# ---------------------------------------------------------------------------


class RegressionModelProtocol(Protocol):
    """Protocol for regression models used in the ensemble."""

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray: ...


class QuantileModelProtocol(Protocol):
    """Protocol for models that support quantile prediction."""

    def predict_quantiles(
        self, X: pd.DataFrame | np.ndarray, quantiles: tuple[float, ...]
    ) -> dict[float, np.ndarray]: ...


class ClassifierProtocol(Protocol):
    """Protocol for classification models used in the ensemble."""

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray: ...


# ---------------------------------------------------------------------------
# EnsembleRegressor
# ---------------------------------------------------------------------------


class EnsembleRegressor:
    """Weighted ensemble of regression models.

    Combines predictions from multiple regression models (LightGBM, XGBoost,
    and optionally survival hazard) using inverse-RMSE weighting. Better
    performing models (lower RMSE) receive higher weight.

    Key features:
    - Weighted average of model predictions
    - Inverse RMSE weight computation: weight_i = (1/rmse_i) / sum(1/rmse_j)
    - Prediction intervals from component quantile models
    - Graceful handling of missing survival model
    - Predictions clipped to valid [0, 9] NBI rating range

    Attributes:
        models: List of trained regression models with a predict() method.
        weights: Normalized weights for each model (sum to 1.0).
        model_names: Optional descriptive names for each model.
    """

    def __init__(
        self,
        models: list[Any],
        weights: list[float] | None = None,
        model_names: list[str] | None = None,
    ):
        """Initialize with list of trained models and optional weights.

        Args:
            models: List of trained regression models. Each must have a
                predict(X) method returning a 1-D numpy array.
            weights: Optional normalized weights (must sum to 1.0 and have
                same length as models). If None, equal weights are used until
                compute_weights_from_rmse() is called.
            model_names: Optional names for logging and reporting.

        Raises:
            ValueError: If models list is empty, or weights length doesn't match.
        """
        if not models:
            raise ValueError("At least one model is required for the ensemble.")

        self.models = models
        self.model_names = model_names or [
            f"model_{i}" for i in range(len(models))
        ]

        if weights is not None:
            if len(weights) != len(models):
                raise ValueError(
                    f"Number of weights ({len(weights)}) must match number of "
                    f"models ({len(models)})."
                )
            # Normalize weights to sum to 1.0
            total = sum(weights)
            if total <= 0:
                raise ValueError("Sum of weights must be positive.")
            self.weights = [w / total for w in weights]
        else:
            # Equal weights by default
            n = len(models)
            self.weights = [1.0 / n] * n

        logger.info(
            "EnsembleRegressor initialized with %d models: %s",
            len(self.models),
            list(zip(self.model_names, [f"{w:.3f}" for w in self.weights])),
        )

    def compute_weights_from_rmse(self, rmse_scores: list[float]) -> list[float]:
        """Auto-compute weights from inverse validation RMSE.

        Better models (lower RMSE) receive higher weight:
            weight_i = (1/rmse_i) / sum(1/rmse_j for all j)

        Args:
            rmse_scores: Validation RMSE for each model (same order as models).
                Must be positive values.

        Returns:
            Normalized weights (sum to 1.0).

        Raises:
            ValueError: If length doesn't match models, or any RMSE <= 0.
        """
        if len(rmse_scores) != len(self.models):
            raise ValueError(
                f"Number of RMSE scores ({len(rmse_scores)}) must match "
                f"number of models ({len(self.models)})."
            )

        if any(r <= 0 for r in rmse_scores):
            raise ValueError("All RMSE scores must be positive (> 0).")

        # Compute inverse RMSE
        inverse_rmse = [1.0 / r for r in rmse_scores]
        total_inverse = sum(inverse_rmse)

        # Normalize
        self.weights = [inv / total_inverse for inv in inverse_rmse]

        logger.info(
            "Weights computed from inverse RMSE: %s",
            list(
                zip(
                    self.model_names,
                    [f"RMSE={r:.4f} → w={w:.3f}" for r, w in zip(rmse_scores, self.weights)],
                )
            ),
        )

        return self.weights

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Return weighted ensemble prediction, clipped to [0, 9].

        Computes the weighted average of predictions from all component models.
        Final predictions are clipped to the valid NBI rating range [0, 9].

        Args:
            X: Features for prediction.

        Returns:
            1-D numpy array of ensemble predictions in [0, 9].
        """
        predictions = []
        for i, model in enumerate(self.models):
            try:
                pred = model.predict(X)
                predictions.append(np.asarray(pred, dtype=np.float64))
            except Exception as e:
                logger.warning(
                    "Model '%s' failed to predict: %s. Skipping.",
                    self.model_names[i],
                    str(e),
                )

        if not predictions:
            raise RuntimeError(
                "All models failed to produce predictions. Cannot compute ensemble."
            )

        # Recompute weights for available models if some failed
        if len(predictions) < len(self.models):
            available_weights = [
                self.weights[i]
                for i in range(len(self.models))
                if i < len(predictions)  # simplified fallback
            ]
            # Actually track which models succeeded
            logger.warning(
                "Using equal weights for %d available models (some models failed).",
                len(predictions),
            )
            available_weights = [1.0 / len(predictions)] * len(predictions)
        else:
            available_weights = self.weights

        # Weighted average
        ensemble_pred = np.zeros_like(predictions[0])
        for pred, weight in zip(predictions, available_weights):
            ensemble_pred += weight * pred

        # Clip to valid [0, 9] range
        n_below = int(np.sum(ensemble_pred < 0))
        n_above = int(np.sum(ensemble_pred > 9))
        if n_below + n_above > 0:
            logger.info(
                "Clipping ensemble predictions: %d below 0, %d above 9 (of %d total)",
                n_below,
                n_above,
                len(ensemble_pred),
            )

        ensemble_pred = np.clip(ensemble_pred, 0.0, 9.0)

        return ensemble_pred

    def predict_with_intervals(
        self,
        X: pd.DataFrame | np.ndarray,
        quantiles: tuple[float, ...] = (0.1, 0.9),
    ) -> pd.DataFrame:
        """Return predictions with quantile intervals from component models.

        Computes ensemble point prediction and aggregates prediction intervals
        from component models that support quantile regression. The interval
        bounds are the union (min of lowers, max of uppers) across all models
        that provide quantile predictions.

        Args:
            X: Features for prediction.
            quantiles: Tuple of quantile levels for interval bounds.
                Default (0.1, 0.9) gives an 80% prediction interval.

        Returns:
            DataFrame with columns:
                - predicted_next_rating: Ensemble point prediction
                - prediction_interval_lower: Lower bound (clipped to [0, 9])
                - prediction_interval_upper: Upper bound (clipped to [0, 9])
        """
        # Point prediction
        point_pred = self.predict(X)

        # Collect quantile predictions from models that support them
        lower_bounds: list[np.ndarray] = []
        upper_bounds: list[np.ndarray] = []

        lower_q = min(quantiles)
        upper_q = max(quantiles)

        for i, model in enumerate(self.models):
            if hasattr(model, "predict_quantiles"):
                try:
                    q_preds = model.predict_quantiles(X, quantiles=quantiles)
                    if lower_q in q_preds:
                        lower_bounds.append(np.asarray(q_preds[lower_q]))
                    if upper_q in q_preds:
                        upper_bounds.append(np.asarray(q_preds[upper_q]))
                except Exception as e:
                    logger.warning(
                        "Model '%s' quantile prediction failed: %s",
                        self.model_names[i],
                        str(e),
                    )

        # Compute interval bounds: union of all component intervals
        if lower_bounds:
            # Conservative: take the minimum lower bound across models
            interval_lower = np.minimum.reduce(lower_bounds)
        else:
            # Fallback: point prediction - 1.0 (heuristic)
            interval_lower = point_pred - 1.0

        if upper_bounds:
            # Conservative: take the maximum upper bound across models
            interval_upper = np.maximum.reduce(upper_bounds)
        else:
            # Fallback: point prediction + 1.0 (heuristic)
            interval_upper = point_pred + 1.0

        # Ensure interval contains the point estimate
        interval_lower = np.minimum(interval_lower, point_pred)
        interval_upper = np.maximum(interval_upper, point_pred)

        # Clip to valid [0, 9] range
        interval_lower = np.clip(interval_lower, 0.0, 9.0)
        interval_upper = np.clip(interval_upper, 0.0, 9.0)

        result = pd.DataFrame(
            {
                "predicted_next_rating": point_pred,
                "prediction_interval_lower": interval_lower,
                "prediction_interval_upper": interval_upper,
            }
        )

        logger.info(
            "Ensemble predictions with intervals: mean=%.3f, "
            "mean_interval_width=%.3f",
            float(np.mean(point_pred)),
            float(np.mean(interval_upper - interval_lower)),
        )

        return result


# ---------------------------------------------------------------------------
# ClassificationEnsemble
# ---------------------------------------------------------------------------


class ClassificationEnsemble:
    """Average calibrated probabilities from multiple classifiers.

    Combines predictions from multiple classification models (LightGBM,
    XGBoost classifiers) using weighted averaging of predicted probabilities.

    Key features:
    - Weighted average of calibrated probability predictions
    - Support for inverse-error weighting (from 1 - AUC or similar)
    - All output probabilities guaranteed in [0, 1]

    Attributes:
        models: List of trained classifiers with a predict_proba() method.
        weights: Normalized weights for each model (sum to 1.0).
        model_names: Optional descriptive names for each model.
    """

    def __init__(
        self,
        models: list[Any],
        weights: list[float] | None = None,
        model_names: list[str] | None = None,
    ):
        """Initialize with list of trained classifiers.

        Args:
            models: List of trained classifiers. Each must have a
                predict_proba(X) method returning a 1-D numpy array of
                probabilities for the positive class.
            weights: Optional normalized weights (must sum to 1.0 and have
                same length as models). If None, equal weights are used.
            model_names: Optional names for logging and reporting.

        Raises:
            ValueError: If models list is empty, or weights length doesn't match.
        """
        if not models:
            raise ValueError(
                "At least one classifier is required for the ensemble."
            )

        self.models = models
        self.model_names = model_names or [
            f"classifier_{i}" for i in range(len(models))
        ]

        if weights is not None:
            if len(weights) != len(models):
                raise ValueError(
                    f"Number of weights ({len(weights)}) must match number of "
                    f"models ({len(models)})."
                )
            total = sum(weights)
            if total <= 0:
                raise ValueError("Sum of weights must be positive.")
            self.weights = [w / total for w in weights]
        else:
            n = len(models)
            self.weights = [1.0 / n] * n

        logger.info(
            "ClassificationEnsemble initialized with %d classifiers: %s",
            len(self.models),
            list(zip(self.model_names, [f"{w:.3f}" for w in self.weights])),
        )

    def compute_weights_from_auc(self, auc_scores: list[float]) -> list[float]:
        """Compute weights from AUC-ROC scores (higher AUC = higher weight).

        Uses direct AUC proportional weighting:
            weight_i = auc_i / sum(auc_j for all j)

        Args:
            auc_scores: Validation AUC-ROC for each classifier.
                Must be positive values (typically between 0.5 and 1.0).

        Returns:
            Normalized weights (sum to 1.0).

        Raises:
            ValueError: If length doesn't match models, or any AUC <= 0.
        """
        if len(auc_scores) != len(self.models):
            raise ValueError(
                f"Number of AUC scores ({len(auc_scores)}) must match "
                f"number of models ({len(self.models)})."
            )

        if any(a <= 0 for a in auc_scores):
            raise ValueError("All AUC scores must be positive (> 0).")

        total_auc = sum(auc_scores)
        self.weights = [a / total_auc for a in auc_scores]

        logger.info(
            "Classification weights from AUC: %s",
            list(
                zip(
                    self.model_names,
                    [f"AUC={a:.4f} → w={w:.3f}" for a, w in zip(auc_scores, self.weights)],
                )
            ),
        )

        return self.weights

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Return averaged probability predictions.

        Computes the weighted average of predicted probabilities from all
        component classifiers. Output is guaranteed to be in [0, 1].

        Args:
            X: Features for prediction.

        Returns:
            1-D numpy array of averaged probabilities in [0, 1].
        """
        probas = []
        for i, model in enumerate(self.models):
            try:
                proba = model.predict_proba(X)
                probas.append(np.asarray(proba, dtype=np.float64))
            except Exception as e:
                logger.warning(
                    "Classifier '%s' failed to predict: %s. Skipping.",
                    self.model_names[i],
                    str(e),
                )

        if not probas:
            raise RuntimeError(
                "All classifiers failed to produce predictions. "
                "Cannot compute ensemble."
            )

        # Recompute weights for available models if some failed
        if len(probas) < len(self.models):
            logger.warning(
                "Using equal weights for %d available classifiers (some failed).",
                len(probas),
            )
            available_weights = [1.0 / len(probas)] * len(probas)
        else:
            available_weights = self.weights

        # Weighted average
        ensemble_proba = np.zeros_like(probas[0])
        for proba, weight in zip(probas, available_weights):
            ensemble_proba += weight * proba

        # Ensure probabilities are in [0, 1]
        ensemble_proba = np.clip(ensemble_proba, 0.0, 1.0)

        return ensemble_proba

    def predict(
        self, X: pd.DataFrame | np.ndarray, threshold: float = 0.5
    ) -> np.ndarray:
        """Return binary predictions at the given threshold.

        Args:
            X: Features for prediction.
            threshold: Probability threshold for positive class.

        Returns:
            1-D numpy array of binary predictions (0 or 1).
        """
        proba = self.predict_proba(X)
        return (proba >= threshold).astype(int)


# ---------------------------------------------------------------------------
# Utility: Load survival hazard scores if available
# ---------------------------------------------------------------------------


def load_survival_hazard(
    predictions_dir: Path | str = "outputs/predictions",
) -> pd.DataFrame | None:
    """Load survival hazard predictions if available.

    Checks for the survival_predictions.csv file produced by the survival
    model (Task 6). Returns None if the file doesn't exist, allowing the
    ensemble to gracefully exclude survival features.

    Args:
        predictions_dir: Directory containing survival_predictions.csv.

    Returns:
        DataFrame with survival predictions, or None if not available.
    """
    path = Path(predictions_dir) / "survival_predictions.csv"
    if path.exists():
        df = pd.read_csv(path)
        logger.info(
            "Loaded survival hazard predictions: %d rows from %s",
            len(df),
            path,
        )
        return df
    else:
        logger.info(
            "Survival predictions not found at %s — ensemble will use "
            "only regression models.",
            path,
        )
        return None
