"""Pavement model explainability — SHAP contributions and feature labeling.

Computes per-prediction contributing factors for pavement models using SHAP
via the existing ``ModelExplainer``, with a permutation-importance fallback
for model families where TreeExplainer is unavailable.

**Validates**: Requirements 5.5, 5.6, 5.7
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import yaml

from src.dashboard.components.charts import format_feature_name
from src.explainer import ModelExplainer

logger = logging.getLogger(__name__)


@dataclass
class ContributingFactor:
    """A single contributing factor for one prediction.

    Attributes:
        name: Human-readable feature label.
        raw_name: Original feature name as used by the model.
        contribution: Signed contribution value (positive = pushes prediction up).
        method: Attribution method used — "shap" or "permutation_importance".
    """

    name: str
    raw_name: str
    contribution: float
    method: str


def load_feature_label_map(path: str) -> dict[str, str]:
    """Load the feature-to-label mapping from a YAML file.

    The path is expected to come from the Bedrock_Config
    ``feature_label_map_path`` value rather than being hardcoded.

    Parameters
    ----------
    path : str
        Path to the YAML file containing feature label mappings.

    Returns
    -------
    dict[str, str]
        Mapping from raw feature names to human-readable labels.
    """
    with open(path, "r") as f:
        label_map = yaml.safe_load(f)

    if label_map is None:
        label_map = {}

    logger.info("Loaded feature label map with %d entries from %s", len(label_map), path)
    return label_map


def humanize(raw_name: str, label_map: dict[str, str]) -> str:
    """Return the human-readable label for a feature name.

    Looks up ``raw_name`` in the provided label map. If found, returns the
    mapped label. Otherwise, falls back to the shared ``format_feature_name``
    utility which converts snake_case to Title Case with spaces.

    Parameters
    ----------
    raw_name : str
        Raw feature name (e.g., ``aadt_log``).
    label_map : dict[str, str]
        Mapping from raw feature names to human-readable labels.

    Returns
    -------
    str
        Human-readable label (e.g., "Traffic Volume (log)").
    """
    if raw_name in label_map:
        return label_map[raw_name]
    return format_feature_name(raw_name)


def top_contributing_factors(
    model: Any,
    X: pd.DataFrame,
    k: int = 5,
    label_map: dict[str, str] | None = None,
) -> list[list[ContributingFactor]]:
    """Compute the top-k contributing factors for each observation.

    Uses SHAP TreeExplainer via ``ModelExplainer`` for tree-based models
    (LightGBM, XGBoost). Falls back to permutation importance where
    TreeExplainer is unavailable, and records the attribution method used.

    Parameters
    ----------
    model : Any
        A trained model object (e.g., LGBMRegressor, LGBMClassifier).
    X : pd.DataFrame
        Feature DataFrame — one row per observation to explain.
    k : int, optional
        Number of top contributing factors to return per observation.
        Default is 5.
    label_map : dict[str, str] or None, optional
        Mapping from raw feature names to human-readable labels.
        If None, ``format_feature_name`` is used for all labels.

    Returns
    -------
    list[list[ContributingFactor]]
        Outer list: one entry per row in X.
        Inner list: exactly min(k, n_features) ContributingFactor entries,
        sorted by absolute contribution descending.
    """
    if label_map is None:
        label_map = {}

    method = "shap"
    shap_values = _try_shap(model, X)

    if shap_values is None:
        # Fallback to permutation importance
        method = "permutation_importance"
        shap_values = _compute_permutation_importance(model, X)

    feature_names = list(X.columns)
    n_features = len(feature_names)
    actual_k = min(k, n_features)

    results: list[list[ContributingFactor]] = []

    for row_idx in range(len(X)):
        row_values = shap_values[row_idx]
        abs_values = np.abs(row_values)

        # Get indices of top-k by absolute value, descending
        top_indices = np.argsort(abs_values)[::-1][:actual_k]

        factors = []
        for idx in top_indices:
            raw_name = feature_names[idx]
            factors.append(
                ContributingFactor(
                    name=humanize(raw_name, label_map),
                    raw_name=raw_name,
                    contribution=float(row_values[idx]),
                    method=method,
                )
            )
        results.append(factors)

    logger.info(
        "Computed top-%d contributing factors for %d observations (method=%s)",
        actual_k,
        len(X),
        method,
    )
    return results


def _try_shap(model: Any, X: pd.DataFrame) -> np.ndarray | None:
    """Attempt SHAP TreeExplainer via ModelExplainer.

    Parameters
    ----------
    model : Any
        Trained model.
    X : pd.DataFrame
        Feature DataFrame.

    Returns
    -------
    np.ndarray or None
        2-D array of shape (n_observations, n_features) with SHAP values,
        or None if TreeExplainer cannot handle the model.
    """
    try:
        explainer = ModelExplainer(model, model_type="regression")
        shap_df = explainer.explain_batch(X)
        return shap_df.values
    except Exception as e:
        logger.warning(
            "SHAP TreeExplainer unavailable for model type %s: %s. "
            "Falling back to permutation importance.",
            type(model).__name__,
            e,
        )
        return None


def _compute_permutation_importance(
    model: Any, X: pd.DataFrame, n_repeats: int = 5
) -> np.ndarray:
    """Compute permutation-based feature importance as a fallback.

    Shuffles each feature column and measures the change in prediction.
    Returns a per-row importance matrix approximated by distributing
    the global permutation importance proportionally to each prediction's
    deviation from the mean.

    Parameters
    ----------
    model : Any
        Trained model with a ``predict`` method.
    X : pd.DataFrame
        Feature DataFrame.
    n_repeats : int, optional
        Number of shuffling repeats. Default 5.

    Returns
    -------
    np.ndarray
        2-D array of shape (n_observations, n_features) with signed
        importance values.
    """
    from sklearn.inspection import permutation_importance

    # Use a simple scoring approach: compute global permutation importance
    # and distribute to each row based on feature values relative to the mean
    baseline_preds = model.predict(X)

    n_obs = len(X)
    n_features = X.shape[1]
    importance_matrix = np.zeros((n_obs, n_features))

    for feat_idx in range(n_features):
        col = X.columns[feat_idx]
        col_values = X[col].values.astype(float)
        col_mean = np.nanmean(col_values)
        col_std = np.nanstd(col_values)

        # Shuffle column and measure prediction change
        total_importance = 0.0
        for _ in range(n_repeats):
            X_permuted = X.copy()
            X_permuted[col] = np.random.permutation(col_values)
            permuted_preds = model.predict(X_permuted)
            total_importance += np.mean(np.abs(baseline_preds - permuted_preds))

        avg_importance = total_importance / n_repeats

        # Distribute signed importance per row based on feature deviation
        if col_std > 0:
            deviations = (col_values - col_mean) / col_std
        else:
            deviations = np.zeros(n_obs)

        # Sign: positive deviation from mean = positive contribution
        importance_matrix[:, feat_idx] = avg_importance * np.sign(deviations)
        # Where deviation is 0, assign a small positive contribution
        zero_mask = deviations == 0
        importance_matrix[zero_mask, feat_idx] = avg_importance * 0.01

    return importance_matrix
