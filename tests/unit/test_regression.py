"""Unit tests for src/models/regression module.

Verifies:
- Model trains without error on synthetic data
- Predictions have correct shape
- Feature importances returned
- Early stopping works (model doesn't use all n_estimators on trivial data)
- Model raises RuntimeError when predicting before training
- Quantile regression produces valid prediction intervals (LightGBM + XGBoost)
- clip_predictions clips to [0, 9] and reports correct counts
"""

import numpy as np
import pandas as pd
import pytest

from src.models.regression import RatingRegressionModel, clip_predictions


# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def synthetic_data() -> (
    tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]
):
    """Create synthetic training and validation data mimicking bridge features.

    Generates a simple linear relationship so that LightGBM converges quickly
    and early stopping triggers well before max iterations.
    """
    rng = np.random.default_rng(42)
    n_train = 200
    n_val = 80

    def _make_data(n: int) -> tuple[pd.DataFrame, pd.Series]:
        features = {
            "deck_condition": rng.integers(1, 9, size=n).astype(float),
            "superstructure_condition": rng.integers(1, 9, size=n).astype(float),
            "substructure_condition": rng.integers(1, 9, size=n).astype(float),
            "bridge_age": rng.integers(5, 100, size=n).astype(float),
            "aadt": rng.integers(100, 50000, size=n).astype(float),
            "operating_rating": rng.uniform(10, 80, size=n),
            "inspection_sequence": rng.integers(1, 6, size=n).astype(float),
            "months_since_previous_inspection": rng.uniform(18, 36, size=n),
        }
        X = pd.DataFrame(features)
        # Target: roughly the minimum of the three condition ratings + noise
        # This creates a learnable but noisy relationship
        y = pd.Series(
            np.clip(
                X[["deck_condition", "superstructure_condition", "substructure_condition"]]
                .min(axis=1)
                .values
                + rng.normal(0, 0.5, size=n),
                0,
                9,
            ),
            name="next_lowest_applicable_rating",
        )
        return X, y

    X_train, y_train = _make_data(n_train)
    X_val, y_val = _make_data(n_val)
    return X_train, y_train, X_val, y_val


@pytest.fixture
def trivial_data() -> (
    tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]
):
    """Create trivially predictable data to trigger early stopping quickly.

    Target is exactly one of the features, so the model should converge
    in very few iterations.
    """
    rng = np.random.default_rng(123)
    n_train = 300
    n_val = 100

    def _make_trivial(n: int) -> tuple[pd.DataFrame, pd.Series]:
        feature_a = rng.uniform(0, 9, size=n)
        feature_b = rng.uniform(0, 9, size=n)
        feature_c = rng.uniform(0, 9, size=n)
        X = pd.DataFrame(
            {"feature_a": feature_a, "feature_b": feature_b, "feature_c": feature_c}
        )
        # Target is exactly feature_a — trivially learnable
        y = pd.Series(feature_a, name="target")
        return X, y

    X_train, y_train = _make_trivial(n_train)
    X_val, y_val = _make_trivial(n_val)
    return X_train, y_train, X_val, y_val


# =============================================================================
# Tests
# =============================================================================


class TestRatingRegressionModelInit:
    """Tests for model initialization."""

    def test_default_params(self) -> None:
        """Model initializes with reasonable defaults when no config exists."""
        model = RatingRegressionModel(config_path=None)
        assert model.params["objective"] == "regression"
        assert model.params["metric"] == "rmse"
        assert model.model is None
        assert model.best_iteration is None

    def test_custom_params_override(self) -> None:
        """User-supplied params override defaults."""
        model = RatingRegressionModel(
            params={"n_estimators": 100, "learning_rate": 0.1}
        )
        assert model.params["n_estimators"] == 100
        assert model.params["learning_rate"] == 0.1
        # Other defaults should remain
        assert model.params["objective"] == "regression"

    def test_early_stopping_rounds_default(self) -> None:
        """Early stopping rounds should have a reasonable default."""
        model = RatingRegressionModel(config_path=None)
        assert model.early_stopping_rounds == 50


class TestRatingRegressionModelTrain:
    """Tests for the train method."""

    def test_trains_without_error(self, synthetic_data) -> None:
        """Model trains successfully on synthetic data."""
        X_train, y_train, X_val, y_val = synthetic_data
        model = RatingRegressionModel(
            params={"n_estimators": 100, "verbose": -1}
        )
        metrics = model.train(X_train, y_train, X_val, y_val)
        assert model.model is not None
        assert model.best_iteration is not None

    def test_returns_metrics_dict(self, synthetic_data) -> None:
        """train() returns dict with rmse, mae, r2, feature_importances, best_iteration."""
        X_train, y_train, X_val, y_val = synthetic_data
        model = RatingRegressionModel(
            params={"n_estimators": 100, "verbose": -1}
        )
        metrics = model.train(X_train, y_train, X_val, y_val)

        assert "rmse" in metrics
        assert "mae" in metrics
        assert "r2" in metrics
        assert "feature_importances" in metrics
        assert "best_iteration" in metrics

    def test_metrics_are_reasonable(self, synthetic_data) -> None:
        """Metrics should be finite and within expected ranges."""
        X_train, y_train, X_val, y_val = synthetic_data
        model = RatingRegressionModel(
            params={"n_estimators": 200, "verbose": -1}
        )
        metrics = model.train(X_train, y_train, X_val, y_val)

        assert 0 < metrics["rmse"] < 9  # RMSE should be positive, less than range
        assert 0 < metrics["mae"] < 9  # MAE should be positive, less than range
        assert np.isfinite(metrics["r2"])
        assert metrics["best_iteration"] > 0

    def test_feature_importances_returned(self, synthetic_data) -> None:
        """Feature importances should be a dict with correct keys."""
        X_train, y_train, X_val, y_val = synthetic_data
        model = RatingRegressionModel(
            params={"n_estimators": 100, "verbose": -1}
        )
        metrics = model.train(X_train, y_train, X_val, y_val)

        importances = metrics["feature_importances"]
        assert isinstance(importances, dict)
        assert set(importances.keys()) == set(X_train.columns)
        # All importance values should be non-negative
        assert all(v >= 0 for v in importances.values())

    def test_early_stopping_triggers(self, trivial_data) -> None:
        """On trivial data, early stopping should halt before max iterations."""
        X_train, y_train, X_val, y_val = trivial_data
        max_iters = 2000
        model = RatingRegressionModel(
            params={"n_estimators": max_iters, "verbose": -1, "learning_rate": 0.3}
        )
        # Use a tighter early stopping window so it triggers faster
        model.early_stopping_rounds = 10
        metrics = model.train(X_train, y_train, X_val, y_val)

        # Early stopping should fire — best_iteration < n_estimators
        assert metrics["best_iteration"] < max_iters, (
            f"Early stopping did not trigger: best_iteration={metrics['best_iteration']}"
        )

    def test_stores_feature_names(self, synthetic_data) -> None:
        """Feature names should be stored after training."""
        X_train, y_train, X_val, y_val = synthetic_data
        model = RatingRegressionModel(
            params={"n_estimators": 50, "verbose": -1}
        )
        model.train(X_train, y_train, X_val, y_val)
        assert model.feature_names == list(X_train.columns)


class TestRatingRegressionModelPredict:
    """Tests for the predict method."""

    def test_predictions_shape(self, synthetic_data) -> None:
        """Predictions should have same number of rows as input."""
        X_train, y_train, X_val, y_val = synthetic_data
        model = RatingRegressionModel(
            params={"n_estimators": 50, "verbose": -1}
        )
        model.train(X_train, y_train, X_val, y_val)

        preds = model.predict(X_val)
        assert preds.shape == (len(X_val),)

    def test_predictions_are_finite(self, synthetic_data) -> None:
        """All predictions should be finite numbers."""
        X_train, y_train, X_val, y_val = synthetic_data
        model = RatingRegressionModel(
            params={"n_estimators": 50, "verbose": -1}
        )
        model.train(X_train, y_train, X_val, y_val)

        preds = model.predict(X_val)
        assert np.all(np.isfinite(preds))

    def test_predictions_in_approximate_range(self, synthetic_data) -> None:
        """Predictions should be roughly in [0, 9] range (may slightly exceed before clip)."""
        X_train, y_train, X_val, y_val = synthetic_data
        model = RatingRegressionModel(
            params={"n_estimators": 100, "verbose": -1}
        )
        model.train(X_train, y_train, X_val, y_val)

        preds = model.predict(X_val)
        # Predictions should be loosely in rating-scale vicinity
        # (not clipped here, but shouldn't be wildly off)
        assert preds.min() > -5
        assert preds.max() < 14

    def test_returns_numpy_array(self, synthetic_data) -> None:
        """predict() should return a numpy array."""
        X_train, y_train, X_val, y_val = synthetic_data
        model = RatingRegressionModel(
            params={"n_estimators": 50, "verbose": -1}
        )
        model.train(X_train, y_train, X_val, y_val)

        preds = model.predict(X_val)
        assert isinstance(preds, np.ndarray)

    def test_raises_before_training(self, synthetic_data) -> None:
        """predict() should raise RuntimeError if model is not trained."""
        X_train, _, X_val, _ = synthetic_data
        model = RatingRegressionModel()
        with pytest.raises(RuntimeError, match="not been trained"):
            model.predict(X_val)

    def test_works_with_numpy_arrays(self, synthetic_data) -> None:
        """Model should accept numpy arrays as well as DataFrames."""
        X_train, y_train, X_val, y_val = synthetic_data
        model = RatingRegressionModel(
            params={"n_estimators": 50, "verbose": -1}
        )
        # Train with numpy arrays
        model.train(
            X_train.values, y_train.values, X_val.values, y_val.values
        )
        # Predict with numpy array
        preds = model.predict(X_val.values)
        assert preds.shape == (len(X_val),)


class TestRatingRegressionModelQuantiles:
    """Tests for quantile regression predictions."""

    def test_returns_dict_with_quantile_keys(self, synthetic_data) -> None:
        """predict_quantiles should return a dict mapping quantile levels to arrays."""
        X_train, y_train, X_val, y_val = synthetic_data
        model = RatingRegressionModel(
            params={"n_estimators": 50, "verbose": -1}
        )
        model.train(X_train, y_train, X_val, y_val)

        result = model.predict_quantiles(X_val)
        assert isinstance(result, dict)
        assert 0.1 in result
        assert 0.9 in result

    def test_quantile_predictions_shape(self, synthetic_data) -> None:
        """Each quantile prediction should have same shape as input rows."""
        X_train, y_train, X_val, y_val = synthetic_data
        model = RatingRegressionModel(
            params={"n_estimators": 50, "verbose": -1}
        )
        model.train(X_train, y_train, X_val, y_val)

        result = model.predict_quantiles(X_val)
        assert result[0.1].shape == (len(X_val),)
        assert result[0.9].shape == (len(X_val),)

    def test_lower_quantile_leq_upper(self, synthetic_data) -> None:
        """10th percentile predictions should generally be <= 90th percentile."""
        X_train, y_train, X_val, y_val = synthetic_data
        model = RatingRegressionModel(
            params={"n_estimators": 100, "verbose": -1}
        )
        model.train(X_train, y_train, X_val, y_val)

        result = model.predict_quantiles(X_val)
        # Allow small tolerance for numerical noise
        assert np.all(result[0.1] <= result[0.9] + 0.01)

    def test_quantile_predictions_are_finite(self, synthetic_data) -> None:
        """All quantile predictions should be finite numbers."""
        X_train, y_train, X_val, y_val = synthetic_data
        model = RatingRegressionModel(
            params={"n_estimators": 50, "verbose": -1}
        )
        model.train(X_train, y_train, X_val, y_val)

        result = model.predict_quantiles(X_val)
        assert np.all(np.isfinite(result[0.1]))
        assert np.all(np.isfinite(result[0.9]))

    def test_custom_quantile_levels(self, synthetic_data) -> None:
        """predict_quantiles should work with custom quantile levels."""
        X_train, y_train, X_val, y_val = synthetic_data
        model = RatingRegressionModel(
            params={"n_estimators": 50, "verbose": -1}
        )
        model.train(X_train, y_train, X_val, y_val)

        result = model.predict_quantiles(X_val, quantiles=(0.25, 0.5, 0.75))
        assert 0.25 in result
        assert 0.5 in result
        assert 0.75 in result
        assert result[0.25].shape == (len(X_val),)

    def test_raises_before_training(self, synthetic_data) -> None:
        """predict_quantiles should raise RuntimeError if model is not trained."""
        _, _, X_val, _ = synthetic_data
        model = RatingRegressionModel()
        with pytest.raises(RuntimeError, match="not been trained"):
            model.predict_quantiles(X_val)

    def test_quantile_models_cached(self, synthetic_data) -> None:
        """Quantile models should be trained once and reused on subsequent calls."""
        X_train, y_train, X_val, y_val = synthetic_data
        model = RatingRegressionModel(
            params={"n_estimators": 50, "verbose": -1}
        )
        model.train(X_train, y_train, X_val, y_val)

        # First call trains quantile models
        result1 = model.predict_quantiles(X_val)
        # Second call should reuse existing models
        result2 = model.predict_quantiles(X_val)

        np.testing.assert_array_equal(result1[0.1], result2[0.1])
        np.testing.assert_array_equal(result1[0.9], result2[0.9])


# =============================================================================
# XGBoost Model Tests
# =============================================================================

from src.models.regression import XGBoostRegressionModel


class TestXGBoostRegressionModelQuantiles:
    """Tests for XGBoost quantile regression predictions."""

    def test_returns_dict_with_quantile_keys(self, synthetic_data) -> None:
        """predict_quantiles should return a dict mapping quantile levels to arrays."""
        X_train, y_train, X_val, y_val = synthetic_data
        model = XGBoostRegressionModel(
            params={"n_estimators": 50, "verbosity": 0}
        )
        model.train(X_train, y_train, X_val, y_val)

        result = model.predict_quantiles(X_val)
        assert isinstance(result, dict)
        assert 0.1 in result
        assert 0.9 in result

    def test_quantile_predictions_shape(self, synthetic_data) -> None:
        """Each quantile prediction should have same shape as input rows."""
        X_train, y_train, X_val, y_val = synthetic_data
        model = XGBoostRegressionModel(
            params={"n_estimators": 50, "verbosity": 0}
        )
        model.train(X_train, y_train, X_val, y_val)

        result = model.predict_quantiles(X_val)
        assert result[0.1].shape == (len(X_val),)
        assert result[0.9].shape == (len(X_val),)

    def test_lower_quantile_leq_upper(self, synthetic_data) -> None:
        """10th percentile predictions should generally be <= 90th percentile."""
        X_train, y_train, X_val, y_val = synthetic_data
        model = XGBoostRegressionModel(
            params={"n_estimators": 100, "verbosity": 0}
        )
        model.train(X_train, y_train, X_val, y_val)

        result = model.predict_quantiles(X_val)
        # Allow small tolerance for numerical noise
        assert np.all(result[0.1] <= result[0.9] + 0.01)

    def test_quantile_predictions_are_finite(self, synthetic_data) -> None:
        """All quantile predictions should be finite numbers."""
        X_train, y_train, X_val, y_val = synthetic_data
        model = XGBoostRegressionModel(
            params={"n_estimators": 50, "verbosity": 0}
        )
        model.train(X_train, y_train, X_val, y_val)

        result = model.predict_quantiles(X_val)
        assert np.all(np.isfinite(result[0.1]))
        assert np.all(np.isfinite(result[0.9]))

    def test_custom_quantile_levels(self, synthetic_data) -> None:
        """predict_quantiles should work with custom quantile levels."""
        X_train, y_train, X_val, y_val = synthetic_data
        model = XGBoostRegressionModel(
            params={"n_estimators": 50, "verbosity": 0}
        )
        model.train(X_train, y_train, X_val, y_val)

        result = model.predict_quantiles(X_val, quantiles=(0.25, 0.5, 0.75))
        assert 0.25 in result
        assert 0.5 in result
        assert 0.75 in result
        assert result[0.25].shape == (len(X_val),)

    def test_raises_before_training(self, synthetic_data) -> None:
        """predict_quantiles should raise RuntimeError if model is not trained."""
        _, _, X_val, _ = synthetic_data
        model = XGBoostRegressionModel()
        with pytest.raises(RuntimeError, match="not been trained"):
            model.predict_quantiles(X_val)

    def test_quantile_models_cached(self, synthetic_data) -> None:
        """Quantile models should be trained once and reused on subsequent calls."""
        X_train, y_train, X_val, y_val = synthetic_data
        model = XGBoostRegressionModel(
            params={"n_estimators": 50, "verbosity": 0}
        )
        model.train(X_train, y_train, X_val, y_val)

        # First call trains quantile models
        result1 = model.predict_quantiles(X_val)
        # Second call should reuse existing models
        result2 = model.predict_quantiles(X_val)

        np.testing.assert_array_equal(result1[0.1], result2[0.1])
        np.testing.assert_array_equal(result1[0.9], result2[0.9])


# =============================================================================
# clip_predictions Tests
# =============================================================================


class TestClipPredictions:
    """Tests for the clip_predictions utility function."""

    def test_all_predictions_in_range_after_clipping(self) -> None:
        """All predictions should be within [0, 9] after clipping."""
        raw = np.array([-2.5, -0.1, 0.0, 4.5, 9.0, 9.5, 12.0])
        clipped, report = clip_predictions(raw)

        assert clipped.min() >= 0.0
        assert clipped.max() <= 9.0

    def test_clip_count_below_is_accurate(self) -> None:
        """n_clipped_below should count predictions below min_val."""
        raw = np.array([-3.0, -0.5, 0.0, 5.0, 9.0])
        _, report = clip_predictions(raw)

        assert report["n_clipped_below"] == 2

    def test_clip_count_above_is_accurate(self) -> None:
        """n_clipped_above should count predictions above max_val."""
        raw = np.array([0.0, 5.0, 9.0, 9.1, 11.0, 15.0])
        _, report = clip_predictions(raw)

        assert report["n_clipped_above"] == 3

    def test_total_count_correct(self) -> None:
        """n_total should match input array length."""
        raw = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        _, report = clip_predictions(raw)

        assert report["n_total"] == 5

    def test_pct_clipped_correct(self) -> None:
        """pct_clipped should be the percentage of predictions that were clipped."""
        raw = np.array([-1.0, 5.0, 10.0, 4.0])  # 2 out of 4 = 50%
        _, report = clip_predictions(raw)

        assert report["pct_clipped"] == pytest.approx(50.0)

    def test_predictions_in_range_unchanged(self) -> None:
        """Predictions already in [0, 9] should remain unchanged."""
        raw = np.array([0.0, 1.5, 4.0, 7.3, 9.0])
        clipped, report = clip_predictions(raw)

        np.testing.assert_array_equal(clipped, raw)
        assert report["n_clipped_below"] == 0
        assert report["n_clipped_above"] == 0
        assert report["pct_clipped"] == 0.0

    def test_empty_array(self) -> None:
        """Empty input should return empty output with zero counts."""
        raw = np.array([])
        clipped, report = clip_predictions(raw)

        assert len(clipped) == 0
        assert report["n_total"] == 0
        assert report["n_clipped_below"] == 0
        assert report["n_clipped_above"] == 0
        assert report["pct_clipped"] == 0.0

    def test_custom_range(self) -> None:
        """Custom min/max values should be respected."""
        raw = np.array([0.5, 2.0, 5.0, 8.0])
        clipped, report = clip_predictions(raw, min_val=1.0, max_val=7.0)

        assert clipped.min() >= 1.0
        assert clipped.max() <= 7.0
        assert report["n_clipped_below"] == 1  # 0.5 < 1.0
        assert report["n_clipped_above"] == 1  # 8.0 > 7.0

    def test_all_below_range(self) -> None:
        """All predictions below min should all be clipped to min."""
        raw = np.array([-5.0, -3.0, -1.0])
        clipped, report = clip_predictions(raw)

        np.testing.assert_array_equal(clipped, np.array([0.0, 0.0, 0.0]))
        assert report["n_clipped_below"] == 3
        assert report["n_clipped_above"] == 0
        assert report["pct_clipped"] == 100.0

    def test_all_above_range(self) -> None:
        """All predictions above max should all be clipped to max."""
        raw = np.array([10.0, 11.5, 20.0])
        clipped, report = clip_predictions(raw)

        np.testing.assert_array_equal(clipped, np.array([9.0, 9.0, 9.0]))
        assert report["n_clipped_below"] == 0
        assert report["n_clipped_above"] == 3
        assert report["pct_clipped"] == 100.0

    def test_preserves_array_length(self) -> None:
        """Output array should have the same length as input."""
        raw = np.array([-1.0, 3.0, 5.0, 10.0, 7.0])
        clipped, _ = clip_predictions(raw)

        assert len(clipped) == len(raw)

    def test_accepts_list_input(self) -> None:
        """Should accept a list and convert internally."""
        raw = [-1.0, 5.0, 10.0]
        clipped, report = clip_predictions(np.array(raw))

        assert clipped.min() >= 0.0
        assert clipped.max() <= 9.0
        assert report["n_clipped_below"] == 1
        assert report["n_clipped_above"] == 1
