"""Property-based tests: Prediction bounds for regression and classification.

**Validates: Requirements 3.5, 4.3**

Property 3 from the design document:
    For any test observation, the predicted next_lowest_applicable_rating
    SHALL be in [0, 9] after clipping.

Property 8 from the design document:
    For any observation, classifier output SHALL be in [0, 1].
"""

from __future__ import annotations

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from src.models.regression import clip_predictions


# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------

# Generate arrays of prediction values in a wide range (well beyond [0, 9])
# to exercise clipping logic on negative values, values above 9, and values
# already within bounds.
prediction_arrays = arrays(
    dtype=np.float64,
    shape=st.integers(min_value=1, max_value=1000),
    elements=st.floats(min_value=-5.0, max_value=14.0, allow_nan=False, allow_infinity=False),
)


# ---------------------------------------------------------------------------
# Property Test
# ---------------------------------------------------------------------------


@settings(max_examples=200, deadline=None)
@given(predictions=prediction_arrays)
def test_clipped_predictions_bounded_0_to_9(predictions: np.ndarray) -> None:
    """Property 3: After clipping, all predicted ratings are in [0, 9].

    For any generated array of prediction values (floats in range -5 to 14,
    arrays of length 1 to 1000), applying clip_predictions SHALL produce
    an array where:
      1. The minimum value is >= 0
      2. The maximum value is <= 9
      3. The output array has the same length as the input
    """
    clipped, report = clip_predictions(predictions)

    # --- Assertion 1: All values >= 0 ---
    assert clipped.min() >= 0, (
        f"Clipped predictions contain values below 0: min = {clipped.min()}"
    )

    # --- Assertion 2: All values <= 9 ---
    assert clipped.max() <= 9, (
        f"Clipped predictions contain values above 9: max = {clipped.max()}"
    )

    # --- Assertion 3: Length preserved ---
    assert len(clipped) == len(predictions), (
        f"Array length changed: input had {len(predictions)} elements, "
        f"output has {len(clipped)} elements"
    )

    # --- Assertion 4: Clip report counts are consistent ---
    assert report["n_total"] == len(predictions)
    assert report["n_clipped_below"] + report["n_clipped_above"] <= report["n_total"]


# ===========================================================================
# Property 8: Classification probability in [0, 1] for all observations
# ===========================================================================
#
# **Validates: Requirements 4.3**
#
# Property 8 from the design document:
#     For any observation, classifier output SHALL be in [0, 1].
#
# Strategy:
#   - Train a DeteriorationClassifier ONCE on synthetic data (module-level).
#   - Use Hypothesis to generate diverse feature arrays (varying values).
#   - Feed each generated array to predict_proba() and verify all outputs
#     are in [0, 1].
# ---------------------------------------------------------------------------

import pandas as pd

from src.models.classification import DeteriorationClassifier, XGBoostClassifier


# ---------------------------------------------------------------------------
# Module-level trained classifiers (trained once, reused across all examples)
# ---------------------------------------------------------------------------

_N_FEATURES = 10
_N_TRAIN = 200
_N_VAL = 60

# Reproducible synthetic training data
_rng = np.random.default_rng(42)
_X_train_synth = _rng.standard_normal((_N_TRAIN, _N_FEATURES))
_y_train_synth = (_X_train_synth[:, 0] + _rng.standard_normal(_N_TRAIN) > 0).astype(int)
_X_val_synth = _rng.standard_normal((_N_VAL, _N_FEATURES))
_y_val_synth = (_X_val_synth[:, 0] + _rng.standard_normal(_N_VAL) > 0).astype(int)

# Ensure both classes are present in train/val
_y_train_synth[0] = 0
_y_train_synth[1] = 1
_y_val_synth[0] = 0
_y_val_synth[1] = 1

# Train the LightGBM classifier once
_lgb_classifier = DeteriorationClassifier(
    params={"n_estimators": 50, "num_leaves": 8, "verbose": -1}
)
_lgb_classifier.train(
    pd.DataFrame(_X_train_synth, columns=[f"f{i}" for i in range(_N_FEATURES)]),
    _y_train_synth,
    pd.DataFrame(_X_val_synth, columns=[f"f{i}" for i in range(_N_FEATURES)]),
    _y_val_synth,
)

# Train the XGBoost classifier once
_xgb_classifier = XGBoostClassifier(
    params={"n_estimators": 50, "max_depth": 4, "verbosity": 0}
)
_xgb_classifier.train(
    pd.DataFrame(_X_train_synth, columns=[f"f{i}" for i in range(_N_FEATURES)]),
    _y_train_synth,
    pd.DataFrame(_X_val_synth, columns=[f"f{i}" for i in range(_N_FEATURES)]),
    _y_val_synth,
)


# ---------------------------------------------------------------------------
# Strategies for Property 8
# ---------------------------------------------------------------------------

# Generate diverse feature arrays with varying number of observations (rows)
# and the fixed number of features matching training. Values span a wide range
# including negatives, zeros, and large positives to stress-test the classifier.
classification_input_arrays = arrays(
    dtype=np.float64,
    shape=st.tuples(
        st.integers(min_value=1, max_value=100),  # n_observations
        st.just(_N_FEATURES),  # must match training feature count
    ),
    elements=st.floats(min_value=-100.0, max_value=100.0, allow_nan=False, allow_infinity=False),
)


# ---------------------------------------------------------------------------
# Property 8 Tests
# ---------------------------------------------------------------------------


@settings(max_examples=200, deadline=None)
@given(X=classification_input_arrays)
def test_lgb_classifier_probabilities_in_0_1(X: np.ndarray) -> None:
    """Property 8: DeteriorationClassifier probabilities are in [0, 1].

    For any generated feature array (1-100 rows, 10 features, values in
    [-100, 100]), calling predict_proba() on the trained LightGBM classifier
    SHALL produce an array where:
      1. All values >= 0
      2. All values <= 1
      3. Output length matches input row count
    """
    X_df = pd.DataFrame(X, columns=[f"f{i}" for i in range(_N_FEATURES)])
    probas = _lgb_classifier.predict_proba(X_df)

    # --- Assertion 1: All probabilities >= 0 ---
    assert probas.min() >= 0.0, (
        f"LightGBM classifier produced probabilities below 0: min = {probas.min()}"
    )

    # --- Assertion 2: All probabilities <= 1 ---
    assert probas.max() <= 1.0, (
        f"LightGBM classifier produced probabilities above 1: max = {probas.max()}"
    )

    # --- Assertion 3: Output length matches input ---
    assert len(probas) == X.shape[0], (
        f"Output length {len(probas)} != input rows {X.shape[0]}"
    )


@settings(max_examples=200, deadline=None)
@given(X=classification_input_arrays)
def test_xgb_classifier_probabilities_in_0_1(X: np.ndarray) -> None:
    """Property 8: XGBoostClassifier probabilities are in [0, 1].

    For any generated feature array (1-100 rows, 10 features, values in
    [-100, 100]), calling predict_proba() on the trained XGBoost classifier
    SHALL produce an array where:
      1. All values >= 0
      2. All values <= 1
      3. Output length matches input row count
    """
    X_df = pd.DataFrame(X, columns=[f"f{i}" for i in range(_N_FEATURES)])
    probas = _xgb_classifier.predict_proba(X_df)

    # --- Assertion 1: All probabilities >= 0 ---
    assert probas.min() >= 0.0, (
        f"XGBoost classifier produced probabilities below 0: min = {probas.min()}"
    )

    # --- Assertion 2: All probabilities <= 1 ---
    assert probas.max() <= 1.0, (
        f"XGBoost classifier produced probabilities above 1: max = {probas.max()}"
    )

    # --- Assertion 3: Output length matches input ---
    assert len(probas) == X.shape[0], (
        f"Output length {len(probas)} != input rows {X.shape[0]}"
    )
