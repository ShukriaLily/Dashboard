"""Unit tests for src/explainer.py — ModelExplainer using SHAP TreeExplainer.

Tests the explainer with real LightGBM models (regression and classification)
trained on synthetic data to verify SHAP integration works correctly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMClassifier, LGBMRegressor

from src.explainer import ModelExplainer


# ---------------------------------------------------------------------------
# Fixtures: Train lightweight LightGBM models on synthetic data
# ---------------------------------------------------------------------------


@pytest.fixture()
def synthetic_features() -> pd.DataFrame:
    """Create a synthetic feature DataFrame with 100 observations and 10 features."""
    rng = np.random.default_rng(42)
    n_samples = 100
    feature_names = [
        "bridge_age",
        "aadt",
        "deck_condition",
        "superstructure_condition",
        "substructure_condition",
        "operating_rating",
        "inspection_sequence",
        "months_since_previous",
        "rate_of_change_deck",
        "scour_risk",
    ]
    data = rng.standard_normal((n_samples, len(feature_names)))
    return pd.DataFrame(data, columns=feature_names)


@pytest.fixture()
def trained_regression_model(synthetic_features: pd.DataFrame) -> LGBMRegressor:
    """Train a minimal LightGBM regressor on synthetic data."""
    rng = np.random.default_rng(42)
    y = rng.uniform(0, 9, size=len(synthetic_features))

    model = LGBMRegressor(
        n_estimators=10,
        max_depth=3,
        num_leaves=8,
        verbose=-1,
        random_state=42,
    )
    model.fit(synthetic_features, y)
    return model


@pytest.fixture()
def trained_classification_model(synthetic_features: pd.DataFrame) -> LGBMClassifier:
    """Train a minimal LightGBM classifier on synthetic data."""
    rng = np.random.default_rng(42)
    y = rng.integers(0, 2, size=len(synthetic_features))

    model = LGBMClassifier(
        n_estimators=10,
        max_depth=3,
        num_leaves=8,
        verbose=-1,
        random_state=42,
    )
    model.fit(synthetic_features, y)
    return model


@pytest.fixture()
def regression_explainer(
    trained_regression_model: LGBMRegressor,
) -> ModelExplainer:
    """Create a ModelExplainer for the regression model."""
    return ModelExplainer(trained_regression_model, model_type="regression")


@pytest.fixture()
def classification_explainer(
    trained_classification_model: LGBMClassifier,
) -> ModelExplainer:
    """Create a ModelExplainer for the classification model."""
    return ModelExplainer(trained_classification_model, model_type="classification")


# ---------------------------------------------------------------------------
# Tests: Initialization
# ---------------------------------------------------------------------------


class TestModelExplainerInit:
    """Tests for ModelExplainer initialization."""

    def test_invalid_model_type_raises(self, trained_regression_model: LGBMRegressor) -> None:
        """Invalid model_type should raise ValueError."""
        with pytest.raises(ValueError, match="model_type must be"):
            ModelExplainer(trained_regression_model, model_type="invalid")

    def test_regression_init(self, regression_explainer: ModelExplainer) -> None:
        """Regression explainer should initialize correctly."""
        assert regression_explainer.model_type == "regression"
        assert regression_explainer.explainer is not None

    def test_classification_init(self, classification_explainer: ModelExplainer) -> None:
        """Classification explainer should initialize correctly."""
        assert classification_explainer.model_type == "classification"
        assert classification_explainer.explainer is not None


# ---------------------------------------------------------------------------
# Tests: compute_global_importance
# ---------------------------------------------------------------------------


class TestComputeGlobalImportance:
    """Tests for compute_global_importance."""

    def test_returns_dict_with_all_features(
        self,
        regression_explainer: ModelExplainer,
        synthetic_features: pd.DataFrame,
    ) -> None:
        """Should return importance for all features."""
        importance = regression_explainer.compute_global_importance(synthetic_features)
        assert isinstance(importance, dict)
        assert set(importance.keys()) == set(synthetic_features.columns)

    def test_values_are_nonnegative(
        self,
        regression_explainer: ModelExplainer,
        synthetic_features: pd.DataFrame,
    ) -> None:
        """Mean |SHAP| values should all be non-negative."""
        importance = regression_explainer.compute_global_importance(synthetic_features)
        for value in importance.values():
            assert value >= 0.0

    def test_sorted_descending(
        self,
        regression_explainer: ModelExplainer,
        synthetic_features: pd.DataFrame,
    ) -> None:
        """Importance dict should be sorted by value descending."""
        importance = regression_explainer.compute_global_importance(synthetic_features)
        values = list(importance.values())
        for i in range(len(values) - 1):
            assert values[i] >= values[i + 1]

    def test_classification_importance(
        self,
        classification_explainer: ModelExplainer,
        synthetic_features: pd.DataFrame,
    ) -> None:
        """Classification model should produce valid global importance."""
        importance = classification_explainer.compute_global_importance(synthetic_features)
        assert isinstance(importance, dict)
        assert len(importance) == len(synthetic_features.columns)
        for value in importance.values():
            assert value >= 0.0


# ---------------------------------------------------------------------------
# Tests: explain_prediction
# ---------------------------------------------------------------------------


class TestExplainPrediction:
    """Tests for explain_prediction."""

    def test_returns_expected_keys(
        self,
        regression_explainer: ModelExplainer,
        synthetic_features: pd.DataFrame,
    ) -> None:
        """Explanation should have base_value, shap_values, and prediction."""
        obs = synthetic_features.iloc[[0]]
        explanation = regression_explainer.explain_prediction(obs)
        assert "base_value" in explanation
        assert "shap_values" in explanation
        assert "prediction" in explanation

    def test_shap_values_cover_all_features(
        self,
        regression_explainer: ModelExplainer,
        synthetic_features: pd.DataFrame,
    ) -> None:
        """SHAP values dict should have one entry per feature."""
        obs = synthetic_features.iloc[[0]]
        explanation = regression_explainer.explain_prediction(obs)
        assert set(explanation["shap_values"].keys()) == set(synthetic_features.columns)

    def test_multi_row_raises(
        self,
        regression_explainer: ModelExplainer,
        synthetic_features: pd.DataFrame,
    ) -> None:
        """Passing multiple rows should raise ValueError."""
        multi = synthetic_features.iloc[:5]
        with pytest.raises(ValueError, match="single-row"):
            regression_explainer.explain_prediction(multi)

    def test_classification_explain(
        self,
        classification_explainer: ModelExplainer,
        synthetic_features: pd.DataFrame,
    ) -> None:
        """Classification explanation should return probability prediction."""
        obs = synthetic_features.iloc[[0]]
        explanation = classification_explainer.explain_prediction(obs)
        # Probability should be in [0, 1]
        assert 0.0 <= explanation["prediction"] <= 1.0


# ---------------------------------------------------------------------------
# Tests: explain_batch
# ---------------------------------------------------------------------------


class TestExplainBatch:
    """Tests for explain_batch."""

    def test_returns_dataframe_same_shape(
        self,
        regression_explainer: ModelExplainer,
        synthetic_features: pd.DataFrame,
    ) -> None:
        """Batch explanation should return DataFrame with same shape as input."""
        result = regression_explainer.explain_batch(synthetic_features)
        assert isinstance(result, pd.DataFrame)
        assert result.shape == synthetic_features.shape

    def test_columns_match_input(
        self,
        regression_explainer: ModelExplainer,
        synthetic_features: pd.DataFrame,
    ) -> None:
        """Columns of SHAP DataFrame should match input feature columns."""
        result = regression_explainer.explain_batch(synthetic_features)
        assert list(result.columns) == list(synthetic_features.columns)

    def test_index_preserved(
        self,
        regression_explainer: ModelExplainer,
        synthetic_features: pd.DataFrame,
    ) -> None:
        """Index of SHAP DataFrame should match input index."""
        result = regression_explainer.explain_batch(synthetic_features)
        assert list(result.index) == list(synthetic_features.index)


# ---------------------------------------------------------------------------
# Tests: get_top_features
# ---------------------------------------------------------------------------


class TestGetTopFeatures:
    """Tests for get_top_features."""

    def test_returns_exactly_k(
        self,
        regression_explainer: ModelExplainer,
        synthetic_features: pd.DataFrame,
    ) -> None:
        """Should return exactly k=5 features."""
        obs = synthetic_features.iloc[[0]]
        result = regression_explainer.get_top_features(obs, k=5)
        assert len(result) == 5

    def test_sorted_by_abs_shap_descending(
        self,
        regression_explainer: ModelExplainer,
        synthetic_features: pd.DataFrame,
    ) -> None:
        """Features should be sorted by |SHAP value| descending."""
        obs = synthetic_features.iloc[[0]]
        result = regression_explainer.get_top_features(obs, k=5)
        abs_values = [abs(entry["shap_value"]) for entry in result]
        for i in range(len(abs_values) - 1):
            assert abs_values[i] >= abs_values[i + 1]

    def test_dict_keys(
        self,
        regression_explainer: ModelExplainer,
        synthetic_features: pd.DataFrame,
    ) -> None:
        """Each entry should have 'feature' and 'shap_value' keys."""
        obs = synthetic_features.iloc[[0]]
        result = regression_explainer.get_top_features(obs, k=5)
        for entry in result:
            assert "feature" in entry
            assert "shap_value" in entry
            assert isinstance(entry["feature"], str)
            assert isinstance(entry["shap_value"], float)

    def test_custom_k(
        self,
        regression_explainer: ModelExplainer,
        synthetic_features: pd.DataFrame,
    ) -> None:
        """Should respect custom k value."""
        obs = synthetic_features.iloc[[0]]
        result = regression_explainer.get_top_features(obs, k=3)
        assert len(result) == 3

    def test_multi_row_raises(
        self,
        regression_explainer: ModelExplainer,
        synthetic_features: pd.DataFrame,
    ) -> None:
        """Passing multiple rows should raise ValueError."""
        multi = synthetic_features.iloc[:5]
        with pytest.raises(ValueError, match="single-row"):
            regression_explainer.get_top_features(multi)


# ---------------------------------------------------------------------------
# Tests: flag_unexpected_importance
# ---------------------------------------------------------------------------


class TestFlagUnexpectedImportance:
    """Tests for flag_unexpected_importance."""

    def test_no_flags_for_clean_features(
        self,
        regression_explainer: ModelExplainer,
    ) -> None:
        """Normal feature importance should not flag anything."""
        importance = {
            "bridge_age": 0.5,
            "aadt": 0.4,
            "deck_condition": 0.3,
            "superstructure_condition": 0.25,
            "substructure_condition": 0.2,
            "operating_rating": 0.15,
            "rate_of_change_deck": 0.1,
            "scour_risk": 0.08,
            "months_since_previous": 0.05,
            "interaction_age_traffic": 0.02,
        }
        flagged = regression_explainer.flag_unexpected_importance(importance)
        assert flagged == []

    def test_flags_leakage_suspects(
        self,
        regression_explainer: ModelExplainer,
    ) -> None:
        """Should flag inspection_observation_id if in top 10."""
        importance = {
            "inspection_observation_id": 0.9,
            "bridge_age": 0.5,
            "aadt": 0.4,
            "deck_condition": 0.3,
            "superstructure_condition": 0.25,
            "substructure_condition": 0.2,
            "operating_rating": 0.15,
            "rate_of_change_deck": 0.1,
            "scour_risk": 0.08,
            "months_since_previous": 0.05,
        }
        flagged = regression_explainer.flag_unexpected_importance(importance)
        assert "inspection_observation_id" in flagged

    def test_flags_inspection_sequence(
        self,
        regression_explainer: ModelExplainer,
    ) -> None:
        """Should flag inspection_sequence if in top 10."""
        importance = {
            "inspection_sequence": 0.8,
            "bridge_age": 0.5,
            "aadt": 0.4,
            "deck_condition": 0.3,
            "superstructure_condition": 0.25,
            "substructure_condition": 0.2,
            "operating_rating": 0.15,
            "rate_of_change_deck": 0.1,
            "scour_risk": 0.08,
            "months_since_previous": 0.05,
        }
        flagged = regression_explainer.flag_unexpected_importance(importance)
        assert "inspection_sequence" in flagged

    def test_no_flag_when_suspect_outside_top10(
        self,
        regression_explainer: ModelExplainer,
    ) -> None:
        """Should not flag suspects that are outside the top 10."""
        # Create importance with 12 features; suspect at position 11
        importance = {
            f"feature_{i}": 1.0 - i * 0.08 for i in range(11)
        }
        importance["inspection_observation_id"] = 0.01  # Low importance, outside top 10
        flagged = regression_explainer.flag_unexpected_importance(importance)
        assert "inspection_observation_id" not in flagged
