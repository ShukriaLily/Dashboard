"""Unit tests for src/models/ensemble module.

Verifies:
- EnsembleRegressor initializes with models and optional weights
- Inverse RMSE weight computation is correct
- Weighted ensemble prediction returns expected values
- Predictions are clipped to [0, 9] range
- predict_with_intervals returns valid intervals containing the point estimate
- Graceful handling of failing models
- ClassificationEnsemble averages probabilities correctly
- Output probabilities are in [0, 1]
- AUC-based weight computation for classifiers
- Edge cases: single model, equal weights, zero-weight scenarios
"""

import numpy as np
import pandas as pd
import pytest

from src.models.ensemble import (
    ClassificationEnsemble,
    EnsembleRegressor,
    load_survival_hazard,
)


# =============================================================================
# Mock models for testing
# =============================================================================


class MockRegressor:
    """Mock regression model that returns fixed predictions."""

    def __init__(self, predictions: np.ndarray):
        self._predictions = np.asarray(predictions)

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        # Return the fixed predictions (same length as input rows)
        n = len(X) if hasattr(X, "__len__") else X.shape[0]
        if len(self._predictions) == n:
            return self._predictions.copy()
        # Repeat to match input length
        return np.tile(self._predictions, (n // len(self._predictions) + 1))[:n]


class MockRegressorWithQuantiles(MockRegressor):
    """Mock regression model that also supports quantile predictions."""

    def __init__(
        self,
        predictions: np.ndarray,
        lower: np.ndarray,
        upper: np.ndarray,
    ):
        super().__init__(predictions)
        self._lower = np.asarray(lower)
        self._upper = np.asarray(upper)

    def predict_quantiles(
        self, X: pd.DataFrame | np.ndarray, quantiles: tuple[float, ...] = (0.1, 0.9)
    ) -> dict[float, np.ndarray]:
        n = len(X) if hasattr(X, "__len__") else X.shape[0]
        lower_q = min(quantiles)
        upper_q = max(quantiles)
        result = {}
        if lower_q in quantiles:
            result[lower_q] = np.tile(self._lower, (n // len(self._lower) + 1))[:n]
        if upper_q in quantiles:
            result[upper_q] = np.tile(self._upper, (n // len(self._upper) + 1))[:n]
        return result


class MockClassifier:
    """Mock classifier that returns fixed probabilities."""

    def __init__(self, probabilities: np.ndarray):
        self._probas = np.asarray(probabilities)

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        n = len(X) if hasattr(X, "__len__") else X.shape[0]
        if len(self._probas) == n:
            return self._probas.copy()
        return np.tile(self._probas, (n // len(self._probas) + 1))[:n]


class FailingModel:
    """Mock model that raises an exception on predict."""

    def predict(self, X):
        raise RuntimeError("Model failed")

    def predict_proba(self, X):
        raise RuntimeError("Classifier failed")


# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def sample_features() -> pd.DataFrame:
    """Create sample feature DataFrame with 5 rows."""
    return pd.DataFrame(
        {
            "bridge_age": [20, 40, 60, 30, 50],
            "aadt": [5000, 15000, 3000, 25000, 8000],
            "deck_condition": [7.0, 5.0, 4.0, 6.0, 8.0],
        }
    )


@pytest.fixture
def two_regressors() -> list[MockRegressor]:
    """Two mock regressors with different predictions."""
    return [
        MockRegressor(np.array([6.0, 5.0, 4.0, 6.5, 7.0])),
        MockRegressor(np.array([6.5, 4.5, 3.5, 7.0, 7.5])),
    ]


@pytest.fixture
def two_classifiers() -> list[MockClassifier]:
    """Two mock classifiers with different probability predictions."""
    return [
        MockClassifier(np.array([0.3, 0.7, 0.8, 0.2, 0.5])),
        MockClassifier(np.array([0.4, 0.6, 0.9, 0.1, 0.4])),
    ]


# =============================================================================
# EnsembleRegressor Tests
# =============================================================================


class TestEnsembleRegressorInit:
    """Test EnsembleRegressor initialization."""

    def test_init_with_equal_weights(self, two_regressors):
        ensemble = EnsembleRegressor(two_regressors)
        assert ensemble.weights == [0.5, 0.5]
        assert len(ensemble.models) == 2

    def test_init_with_custom_weights(self, two_regressors):
        ensemble = EnsembleRegressor(two_regressors, weights=[0.7, 0.3])
        assert abs(ensemble.weights[0] - 0.7) < 1e-10
        assert abs(ensemble.weights[1] - 0.3) < 1e-10

    def test_init_weights_normalized(self, two_regressors):
        """Non-normalized weights should be auto-normalized."""
        ensemble = EnsembleRegressor(two_regressors, weights=[2.0, 1.0])
        assert abs(sum(ensemble.weights) - 1.0) < 1e-10
        assert abs(ensemble.weights[0] - 2.0 / 3.0) < 1e-10

    def test_init_empty_models_raises(self):
        with pytest.raises(ValueError, match="At least one model"):
            EnsembleRegressor([])

    def test_init_weight_length_mismatch_raises(self, two_regressors):
        with pytest.raises(ValueError, match="must match"):
            EnsembleRegressor(two_regressors, weights=[0.5])

    def test_init_zero_weight_sum_raises(self, two_regressors):
        with pytest.raises(ValueError, match="must be positive"):
            EnsembleRegressor(two_regressors, weights=[0.0, 0.0])

    def test_init_with_model_names(self, two_regressors):
        ensemble = EnsembleRegressor(
            two_regressors, model_names=["lgbm", "xgb"]
        )
        assert ensemble.model_names == ["lgbm", "xgb"]

    def test_init_single_model(self):
        model = MockRegressor(np.array([5.0, 6.0, 7.0]))
        ensemble = EnsembleRegressor([model])
        assert ensemble.weights == [1.0]


class TestComputeWeightsFromRMSE:
    """Test inverse RMSE weight computation."""

    def test_basic_inverse_rmse(self, two_regressors):
        ensemble = EnsembleRegressor(two_regressors)
        weights = ensemble.compute_weights_from_rmse([1.0, 2.0])

        # 1/1.0 = 1.0, 1/2.0 = 0.5, total = 1.5
        # w0 = 1.0/1.5 = 2/3, w1 = 0.5/1.5 = 1/3
        assert abs(weights[0] - 2.0 / 3.0) < 1e-10
        assert abs(weights[1] - 1.0 / 3.0) < 1e-10

    def test_equal_rmse_gives_equal_weights(self, two_regressors):
        ensemble = EnsembleRegressor(two_regressors)
        weights = ensemble.compute_weights_from_rmse([0.8, 0.8])
        assert abs(weights[0] - 0.5) < 1e-10
        assert abs(weights[1] - 0.5) < 1e-10

    def test_better_model_gets_higher_weight(self, two_regressors):
        ensemble = EnsembleRegressor(two_regressors)
        weights = ensemble.compute_weights_from_rmse([0.5, 1.5])
        # Lower RMSE → higher weight
        assert weights[0] > weights[1]

    def test_weights_sum_to_one(self, two_regressors):
        ensemble = EnsembleRegressor(two_regressors)
        weights = ensemble.compute_weights_from_rmse([0.7, 1.2])
        assert abs(sum(weights) - 1.0) < 1e-10

    def test_length_mismatch_raises(self, two_regressors):
        ensemble = EnsembleRegressor(two_regressors)
        with pytest.raises(ValueError, match="must match"):
            ensemble.compute_weights_from_rmse([1.0])

    def test_zero_rmse_raises(self, two_regressors):
        ensemble = EnsembleRegressor(two_regressors)
        with pytest.raises(ValueError, match="must be positive"):
            ensemble.compute_weights_from_rmse([0.0, 1.0])

    def test_negative_rmse_raises(self, two_regressors):
        ensemble = EnsembleRegressor(two_regressors)
        with pytest.raises(ValueError, match="must be positive"):
            ensemble.compute_weights_from_rmse([-0.5, 1.0])


class TestEnsembleRegressorPredict:
    """Test ensemble prediction."""

    def test_equal_weight_prediction(self, two_regressors, sample_features):
        ensemble = EnsembleRegressor(two_regressors)
        pred = ensemble.predict(sample_features)

        # Equal weights: average of the two models
        expected = np.array([6.25, 4.75, 3.75, 6.75, 7.25])
        np.testing.assert_allclose(pred, expected, atol=1e-10)

    def test_weighted_prediction(self, two_regressors, sample_features):
        ensemble = EnsembleRegressor(two_regressors, weights=[0.75, 0.25])
        pred = ensemble.predict(sample_features)

        # 0.75*model1 + 0.25*model2
        m1 = np.array([6.0, 5.0, 4.0, 6.5, 7.0])
        m2 = np.array([6.5, 4.5, 3.5, 7.0, 7.5])
        expected = 0.75 * m1 + 0.25 * m2
        np.testing.assert_allclose(pred, expected, atol=1e-10)

    def test_predictions_clipped_to_0_9(self, sample_features):
        """Predictions outside [0,9] are clipped."""
        model_high = MockRegressor(np.array([10.0, 9.5, 8.0, 11.0, 9.0]))
        model_low = MockRegressor(np.array([-1.0, -0.5, 0.0, -2.0, 1.0]))
        ensemble = EnsembleRegressor([model_high, model_low])
        pred = ensemble.predict(sample_features)

        assert np.all(pred >= 0.0)
        assert np.all(pred <= 9.0)

    def test_single_model_prediction(self, sample_features):
        model = MockRegressor(np.array([5.0, 6.0, 7.0, 4.0, 8.0]))
        ensemble = EnsembleRegressor([model])
        pred = ensemble.predict(sample_features)
        expected = np.array([5.0, 6.0, 7.0, 4.0, 8.0])
        np.testing.assert_allclose(pred, expected, atol=1e-10)

    def test_failing_model_skipped(self, sample_features):
        """If one model fails, ensemble uses remaining models."""
        good_model = MockRegressor(np.array([5.0, 6.0, 7.0, 4.0, 8.0]))
        bad_model = FailingModel()
        ensemble = EnsembleRegressor([good_model, bad_model])
        pred = ensemble.predict(sample_features)
        # Should still produce predictions from the good model
        assert len(pred) == 5

    def test_all_models_fail_raises(self, sample_features):
        ensemble = EnsembleRegressor([FailingModel(), FailingModel()])
        with pytest.raises(RuntimeError, match="All models failed"):
            ensemble.predict(sample_features)

    def test_prediction_length_matches_input(self, sample_features, two_regressors):
        ensemble = EnsembleRegressor(two_regressors)
        pred = ensemble.predict(sample_features)
        assert len(pred) == len(sample_features)


class TestEnsembleRegressorPredictWithIntervals:
    """Test ensemble prediction with intervals."""

    def test_intervals_contain_point_estimate(self, sample_features):
        model = MockRegressorWithQuantiles(
            predictions=np.array([5.0, 6.0, 7.0, 4.0, 8.0]),
            lower=np.array([4.0, 5.0, 6.0, 3.0, 7.0]),
            upper=np.array([6.0, 7.0, 8.0, 5.0, 9.0]),
        )
        ensemble = EnsembleRegressor([model])
        result = ensemble.predict_with_intervals(sample_features)

        assert "predicted_next_rating" in result.columns
        assert "prediction_interval_lower" in result.columns
        assert "prediction_interval_upper" in result.columns

        # Interval must contain the point estimate
        assert np.all(
            result["prediction_interval_lower"] <= result["predicted_next_rating"]
        )
        assert np.all(
            result["prediction_interval_upper"] >= result["predicted_next_rating"]
        )

    def test_intervals_clipped_to_valid_range(self, sample_features):
        model = MockRegressorWithQuantiles(
            predictions=np.array([1.0, 2.0, 8.0, 0.5, 9.0]),
            lower=np.array([-1.0, 0.0, 6.0, -2.0, 7.0]),
            upper=np.array([3.0, 4.0, 10.5, 2.0, 11.0]),
        )
        ensemble = EnsembleRegressor([model])
        result = ensemble.predict_with_intervals(sample_features)

        assert np.all(result["prediction_interval_lower"] >= 0.0)
        assert np.all(result["prediction_interval_upper"] <= 9.0)

    def test_fallback_intervals_when_no_quantile_support(self, sample_features):
        """Models without quantile support get heuristic intervals."""
        model = MockRegressor(np.array([5.0, 6.0, 7.0, 4.0, 8.0]))
        ensemble = EnsembleRegressor([model])
        result = ensemble.predict_with_intervals(sample_features)

        # Should still produce intervals (heuristic fallback)
        assert len(result) == 5
        assert np.all(
            result["prediction_interval_lower"] <= result["predicted_next_rating"]
        )
        assert np.all(
            result["prediction_interval_upper"] >= result["predicted_next_rating"]
        )


# =============================================================================
# ClassificationEnsemble Tests
# =============================================================================


class TestClassificationEnsembleInit:
    """Test ClassificationEnsemble initialization."""

    def test_init_with_equal_weights(self, two_classifiers):
        ensemble = ClassificationEnsemble(two_classifiers)
        assert ensemble.weights == [0.5, 0.5]

    def test_init_empty_models_raises(self):
        with pytest.raises(ValueError, match="At least one classifier"):
            ClassificationEnsemble([])

    def test_init_weight_mismatch_raises(self, two_classifiers):
        with pytest.raises(ValueError, match="must match"):
            ClassificationEnsemble(two_classifiers, weights=[0.5])


class TestClassificationEnsemblePredictProba:
    """Test classification ensemble probability predictions."""

    def test_equal_weight_probabilities(self, two_classifiers, sample_features):
        ensemble = ClassificationEnsemble(two_classifiers)
        proba = ensemble.predict_proba(sample_features)

        # Average of two classifiers
        c1 = np.array([0.3, 0.7, 0.8, 0.2, 0.5])
        c2 = np.array([0.4, 0.6, 0.9, 0.1, 0.4])
        expected = (c1 + c2) / 2
        np.testing.assert_allclose(proba, expected, atol=1e-10)

    def test_weighted_probabilities(self, two_classifiers, sample_features):
        ensemble = ClassificationEnsemble(two_classifiers, weights=[0.6, 0.4])
        proba = ensemble.predict_proba(sample_features)

        c1 = np.array([0.3, 0.7, 0.8, 0.2, 0.5])
        c2 = np.array([0.4, 0.6, 0.9, 0.1, 0.4])
        expected = 0.6 * c1 + 0.4 * c2
        np.testing.assert_allclose(proba, expected, atol=1e-10)

    def test_probabilities_in_0_1(self, two_classifiers, sample_features):
        ensemble = ClassificationEnsemble(two_classifiers)
        proba = ensemble.predict_proba(sample_features)
        assert np.all(proba >= 0.0)
        assert np.all(proba <= 1.0)

    def test_failing_classifier_skipped(self, sample_features):
        good = MockClassifier(np.array([0.5, 0.6, 0.7, 0.3, 0.8]))
        bad = FailingModel()
        ensemble = ClassificationEnsemble([good, bad])
        proba = ensemble.predict_proba(sample_features)
        assert len(proba) == 5

    def test_all_classifiers_fail_raises(self, sample_features):
        ensemble = ClassificationEnsemble([FailingModel(), FailingModel()])
        with pytest.raises(RuntimeError, match="All classifiers failed"):
            ensemble.predict_proba(sample_features)


class TestClassificationEnsemblePredict:
    """Test binary prediction at threshold."""

    def test_default_threshold(self, two_classifiers, sample_features):
        ensemble = ClassificationEnsemble(two_classifiers)
        pred = ensemble.predict(sample_features)

        # Average probabilities: [0.35, 0.65, 0.85, 0.15, 0.45]
        # At threshold 0.5: [0, 1, 1, 0, 0]
        expected = np.array([0, 1, 1, 0, 0])
        np.testing.assert_array_equal(pred, expected)

    def test_custom_threshold(self, two_classifiers, sample_features):
        ensemble = ClassificationEnsemble(two_classifiers)
        pred = ensemble.predict(sample_features, threshold=0.3)

        # Average probabilities: [0.35, 0.65, 0.85, 0.15, 0.45]
        # At threshold 0.3: [1, 1, 1, 0, 1]
        expected = np.array([1, 1, 1, 0, 1])
        np.testing.assert_array_equal(pred, expected)


class TestComputeWeightsFromAUC:
    """Test AUC-based weight computation for classifiers."""

    def test_basic_auc_weights(self, two_classifiers):
        ensemble = ClassificationEnsemble(two_classifiers)
        weights = ensemble.compute_weights_from_auc([0.85, 0.75])

        # 0.85/(0.85+0.75) = 0.85/1.6, 0.75/1.6
        assert abs(weights[0] - 0.85 / 1.6) < 1e-10
        assert abs(weights[1] - 0.75 / 1.6) < 1e-10

    def test_equal_auc_gives_equal_weights(self, two_classifiers):
        ensemble = ClassificationEnsemble(two_classifiers)
        weights = ensemble.compute_weights_from_auc([0.8, 0.8])
        assert abs(weights[0] - 0.5) < 1e-10

    def test_higher_auc_gets_higher_weight(self, two_classifiers):
        ensemble = ClassificationEnsemble(two_classifiers)
        weights = ensemble.compute_weights_from_auc([0.9, 0.6])
        assert weights[0] > weights[1]

    def test_weights_sum_to_one(self, two_classifiers):
        ensemble = ClassificationEnsemble(two_classifiers)
        weights = ensemble.compute_weights_from_auc([0.78, 0.82])
        assert abs(sum(weights) - 1.0) < 1e-10

    def test_zero_auc_raises(self, two_classifiers):
        ensemble = ClassificationEnsemble(two_classifiers)
        with pytest.raises(ValueError, match="must be positive"):
            ensemble.compute_weights_from_auc([0.0, 0.8])


# =============================================================================
# Utility Tests
# =============================================================================


class TestLoadSurvivalHazard:
    """Test load_survival_hazard utility."""

    def test_returns_none_when_file_missing(self, tmp_path):
        result = load_survival_hazard(tmp_path)
        assert result is None

    def test_loads_existing_file(self, tmp_path):
        csv_path = tmp_path / "survival_predictions.csv"
        df = pd.DataFrame(
            {
                "inspection_observation_id": [1, 2, 3],
                "survival_hazard_score": [0.5, 0.7, 0.3],
            }
        )
        df.to_csv(csv_path, index=False)

        result = load_survival_hazard(tmp_path)
        assert result is not None
        assert len(result) == 3
        assert "survival_hazard_score" in result.columns
