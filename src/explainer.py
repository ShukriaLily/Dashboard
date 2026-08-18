"""SHAP-based model explainability for bridge deterioration models.

Provides global and local feature importance using SHAP TreeExplainer
for tree-based models (LightGBM, XGBoost). Supports both regression
(next_lowest_applicable_rating) and classification (deteriorated_next_inspection).

**Validates**: Requirement 5 (Model Explainability)
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

try:
    import shap
except ImportError as e:
    raise ImportError("SHAP is required: pip install shap") from e

logger = logging.getLogger(__name__)

# Features that should not be important — potential data leakage indicators
_LEAKAGE_SUSPECT_FEATURES = [
    "inspection_observation_id",
    "inspection_sequence",
    "challenge_bridge_id",
    "snapshot_year",
]


class ModelExplainer:
    """SHAP-based model explainability for bridge deterioration models.

    Uses SHAP TreeExplainer for exact Shapley value computation on
    tree-based models (LightGBM, XGBoost). Supports both regression
    and classification model types.

    Attributes:
        model: The trained tree-based model.
        model_type: Either "regression" or "classification".
        explainer: The SHAP TreeExplainer instance.
    """

    def __init__(self, model: Any, model_type: str = "regression"):
        """Initialize with a trained model.

        Args:
            model: Trained LightGBM or XGBoost model (e.g., LGBMRegressor,
                LGBMClassifier, XGBRegressor, XGBClassifier).
            model_type: "regression" or "classification". For classification,
                SHAP values are computed for the positive class probability.

        Raises:
            ValueError: If model_type is not "regression" or "classification".
        """
        if model_type not in ("regression", "classification"):
            raise ValueError(
                f"model_type must be 'regression' or 'classification', got '{model_type}'"
            )

        self.model = model
        self.model_type = model_type
        self.explainer = shap.TreeExplainer(model)
        logger.info("Initialized ModelExplainer (model_type=%s)", model_type)

    def compute_global_importance(self, X: pd.DataFrame) -> dict[str, float]:
        """Compute global feature importance via mean |SHAP|.

        Calculates SHAP values for all observations and returns the mean
        absolute SHAP value per feature, representing each feature's average
        contribution magnitude across the dataset.

        Args:
            X: Feature DataFrame for which to compute SHAP values.

        Returns:
            Dict mapping feature name to mean |SHAP value|, sorted by
            importance descending.
        """
        shap_values = self._compute_shap_values(X)

        # Mean absolute SHAP value per feature
        mean_abs_shap = np.mean(np.abs(shap_values), axis=0)

        # Build importance dict sorted by value descending
        feature_names = list(X.columns)
        importance = dict(zip(feature_names, mean_abs_shap.tolist()))
        importance = dict(sorted(importance.items(), key=lambda item: item[1], reverse=True))

        logger.info(
            "Computed global importance for %d features across %d observations",
            len(feature_names),
            len(X),
        )
        return importance

    def explain_prediction(self, observation: pd.DataFrame) -> dict[str, Any]:
        """Explain a single prediction with SHAP values.

        Args:
            observation: A single-row DataFrame containing the observation
                features.

        Returns:
            Dict containing:
                - base_value: The expected model output (baseline prediction).
                - shap_values: Dict mapping feature name to its SHAP value.
                - prediction: The model's prediction for this observation.
        """
        if len(observation) != 1:
            raise ValueError(
                f"explain_prediction expects a single-row DataFrame, got {len(observation)} rows"
            )

        shap_values = self._compute_shap_values(observation)
        shap_row = shap_values[0]

        # Get base value from the explainer
        base_value = self._get_base_value()

        # Compute the model's prediction
        prediction = self._get_prediction(observation)

        feature_names = list(observation.columns)
        shap_dict = dict(zip(feature_names, shap_row.tolist()))

        return {
            "base_value": float(base_value),
            "shap_values": shap_dict,
            "prediction": float(prediction),
        }

    def explain_batch(self, X: pd.DataFrame) -> pd.DataFrame:
        """Compute SHAP values for a batch of observations.

        Args:
            X: Feature DataFrame with multiple observations.

        Returns:
            DataFrame with same index as X and columns corresponding to
            feature names, containing SHAP values for each observation.
        """
        shap_values = self._compute_shap_values(X)

        result = pd.DataFrame(shap_values, index=X.index, columns=X.columns)
        logger.info("Computed batch SHAP values for %d observations", len(X))
        return result

    def get_top_features(self, observation: pd.DataFrame, k: int = 5) -> list[dict]:
        """Return top k contributing features sorted by |SHAP| descending.

        Args:
            observation: A single-row DataFrame containing the observation
                features.
            k: Number of top features to return (default 5).

        Returns:
            List of exactly k dicts, each with keys:
                - "feature": Feature name.
                - "shap_value": The SHAP value for that feature.
            Sorted by absolute SHAP value descending.
        """
        if len(observation) != 1:
            raise ValueError(
                f"get_top_features expects a single-row DataFrame, got {len(observation)} rows"
            )

        shap_values = self._compute_shap_values(observation)
        shap_row = shap_values[0]
        feature_names = list(observation.columns)

        # Sort by |SHAP value| descending
        abs_shap = np.abs(shap_row)
        top_indices = np.argsort(abs_shap)[::-1][:k]

        return [
            {"feature": feature_names[i], "shap_value": float(shap_row[i])}
            for i in top_indices
        ]

    def flag_unexpected_importance(self, global_importance: dict[str, float]) -> list[str]:
        """Flag features that shouldn't be important (potential leakage indicators).

        Checks if any features from the leakage suspect list appear in the
        top 10 most important features. Their presence may indicate data
        leakage or improper feature construction.

        Args:
            global_importance: Dict mapping feature name to importance score
                (e.g., from compute_global_importance()).

        Returns:
            List of suspicious feature names found in top 10 importance.
        """
        # Get top 10 features by importance
        sorted_features = sorted(global_importance.items(), key=lambda x: x[1], reverse=True)
        top_10_names = [name for name, _ in sorted_features[:10]]

        # Check which suspect features appear in top 10
        flagged = [
            feat for feat in _LEAKAGE_SUSPECT_FEATURES if feat in top_10_names
        ]

        if flagged:
            logger.warning(
                "Potential leakage: suspect features in top 10 importance: %s", flagged
            )
        else:
            logger.info("No leakage suspects found in top 10 features")

        return flagged

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _compute_shap_values(self, X: pd.DataFrame) -> np.ndarray:
        """Compute SHAP values, handling classification vs regression.

        For classification models, returns SHAP values for the positive class
        (class index 1). For regression, returns the single-output SHAP values.

        Args:
            X: Feature DataFrame.

        Returns:
            2-D numpy array of shape (n_observations, n_features).
        """
        shap_values = self.explainer.shap_values(X)

        if self.model_type == "classification":
            # For classification, shap_values may be a list [class_0, class_1]
            # or a 3-D array with shape (n_samples, n_features, n_classes)
            if isinstance(shap_values, list):
                # Use positive class (index 1)
                shap_values = shap_values[1]
            elif isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
                # Shape: (n_samples, n_features, n_classes) — take class 1
                shap_values = shap_values[:, :, 1]

        return np.asarray(shap_values)

    def _get_base_value(self) -> float:
        """Extract the base value (expected value) from the explainer.

        Returns:
            Scalar base value. For classification, returns the positive class
            base value.
        """
        base_value = self.explainer.expected_value

        if self.model_type == "classification":
            if isinstance(base_value, (list, np.ndarray)):
                # Take positive class base value
                return float(base_value[1])

        if isinstance(base_value, (list, np.ndarray)):
            return float(base_value[0]) if len(base_value) > 0 else 0.0

        return float(base_value)

    def _get_prediction(self, observation: pd.DataFrame) -> float:
        """Get model prediction for a single observation.

        Args:
            observation: Single-row DataFrame.

        Returns:
            Scalar prediction value. For classification, returns positive
            class probability.
        """
        if self.model_type == "classification":
            # predict_proba returns shape (n_samples, n_classes)
            proba = self.model.predict_proba(observation)
            return float(proba[0, 1])
        else:
            pred = self.model.predict(observation)
            return float(pred[0])
