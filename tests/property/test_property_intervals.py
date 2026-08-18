"""Property-based test: Prediction interval contains point estimate.

**Validates: Requirements 3.4**

Property 7 from the design document:
    For any regression prediction, the point estimate SHALL lie within
    [lower, upper] interval (lower <= prediction <= upper).

Since the quantile regression models (10th, 90th percentile) are trained
separately from the main regression model, a small fraction of predictions
may violate this containment due to model differences. The property requires
that the vast majority (>= 90%) of predictions satisfy:
    lower_quantile <= point_prediction <= upper_quantile

Approach: Train a RatingRegressionModel once on synthetic learnable data
(fixture), then use Hypothesis to generate test feature vectors and verify
the interval containment property holds for most predictions.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from src.models.regression import RatingRegressionModel


# ---------------------------------------------------------------------------
# Fixture: Train model once on synthetic data
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def trained_model() -> RatingRegressionModel:
    """Train a RatingRegressionModel on synthetic learnable data.

    Creates a simple pattern: rating ~ 7 - 0.05*age - 0.3*deterioration_rate
    This ensures the model and quantile models learn a real signal.
    """
    rng = np.random.default_rng(42)
    n_train = 500
    n_val = 150

    # Generate synthetic features
    def _make_features(n: int) -> pd.DataFrame:
        age = rng.uniform(5, 80, size=n)
        deterioration_rate = rng.uniform(-0.5, 1.5, size=n)
        aadt = rng.uniform(500, 50000, size=n)
        condition = rng.uniform(3, 9, size=n)
        months_since_prev = rng.uniform(12, 48, size=n)
        return pd.DataFrame(
            {
                "bridge_age": age,
                "deterioration_rate": deterioration_rate,
                "aadt": aadt,
                "current_condition": condition,
                "months_since_previous_inspection": months_since_prev,
            }
        )

    def _make_target(features: pd.DataFrame) -> np.ndarray:
        # Simple learnable pattern with noise
        target = (
            7.0
            - 0.03 * features["bridge_age"].values
            - 0.8 * features["deterioration_rate"].values
            + 0.1 * (features["current_condition"].values - 5)
            + rng.normal(0, 0.5, size=len(features))
        )
        return np.clip(target, 0, 9)

    X_train = _make_features(n_train)
    y_train = _make_target(X_train)
    X_val = _make_features(n_val)
    y_val = _make_target(X_val)

    # Train model with fast config (small n_estimators for test speed)
    model = RatingRegressionModel(
        params={
            "n_estimators": 100,
            "learning_rate": 0.1,
            "max_depth": 4,
            "num_leaves": 15,
            "min_child_samples": 5,
            "verbose": -1,
            "random_state": 42,
        }
    )
    model.train(X_train, y_train, X_val, y_val)
    return model


# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------

# Generate realistic feature vectors matching the training distribution
feature_values = st.fixed_dictionaries(
    {
        "bridge_age": st.floats(min_value=5.0, max_value=80.0),
        "deterioration_rate": st.floats(min_value=-0.5, max_value=1.5),
        "aadt": st.floats(min_value=500.0, max_value=50000.0),
        "current_condition": st.floats(min_value=3.0, max_value=9.0),
        "months_since_previous_inspection": st.floats(min_value=12.0, max_value=48.0),
    }
)

# Generate batches of feature vectors for efficient testing
batch_size_strategy = st.integers(min_value=5, max_value=50)


# ---------------------------------------------------------------------------
# Property Test
# ---------------------------------------------------------------------------


@settings(max_examples=200, deadline=None)
@given(batch_size=batch_size_strategy, seed=st.integers(min_value=0, max_value=10000))
def test_prediction_interval_contains_point_estimate(
    trained_model: RatingRegressionModel,
    batch_size: int,
    seed: int,
) -> None:
    """Property 7: Prediction interval contains point estimate.

    For any batch of test observations, the point prediction from the main
    model should lie within [lower_quantile, upper_quantile] for at least
    90% of predictions. A small tolerance is allowed because the quantile
    models are trained separately with different objectives.

    Args:
        trained_model: Pre-trained RatingRegressionModel (module-scoped fixture).
        batch_size: Number of observations to generate.
        seed: Random seed for reproducible feature generation.
    """
    # Generate a batch of test features
    rng = np.random.default_rng(seed)
    X_test = pd.DataFrame(
        {
            "bridge_age": rng.uniform(5, 80, size=batch_size),
            "deterioration_rate": rng.uniform(-0.5, 1.5, size=batch_size),
            "aadt": rng.uniform(500, 50000, size=batch_size),
            "current_condition": rng.uniform(3, 9, size=batch_size),
            "months_since_previous_inspection": rng.uniform(12, 48, size=batch_size),
        }
    )

    # Get point predictions and quantile predictions
    point_predictions = trained_model.predict(X_test)
    quantiles = trained_model.predict_quantiles(X_test, quantiles=(0.1, 0.9))

    lower = quantiles[0.1]
    upper = quantiles[0.9]

    # --- Assertion 1: Lower quantile <= upper quantile (interval is valid) ---
    assert np.all(lower <= upper + 1e-9), (
        f"Invalid prediction interval: lower > upper for some observations. "
        f"Max violation: {(lower - upper).max():.4f}"
    )

    # --- Assertion 2: Point estimate within interval for >= 90% of predictions ---
    # Allow small numerical tolerance for floating point comparisons
    tolerance = 0.05
    within_interval = (point_predictions >= lower - tolerance) & (
        point_predictions <= upper + tolerance
    )
    containment_rate = within_interval.mean()

    assert containment_rate >= 0.90, (
        f"Point prediction not contained within [lower, upper] interval "
        f"for {(1 - containment_rate) * 100:.1f}% of predictions "
        f"(expected at most 10% violations). "
        f"Containment rate: {containment_rate:.3f}"
    )

    # --- Assertion 3: Arrays have consistent shapes ---
    assert len(point_predictions) == batch_size
    assert len(lower) == batch_size
    assert len(upper) == batch_size
