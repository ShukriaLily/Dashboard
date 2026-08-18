"""Property-based tests: Top-k features returns exactly k=5 features sorted by |SHAP| descending.

**Validates: Requirements 5.3**

Property 12 from the design document:
    For any prediction explanation, exactly k=5 features SHALL be returned
    sorted by |SHAP| descending.
"""

from __future__ import annotations

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st


# ---------------------------------------------------------------------------
# Implementation of get_top_k_features (inline until Task 8 builds the explainer)
# ---------------------------------------------------------------------------


def get_top_k_features(
    shap_values: np.ndarray, feature_names: list[str], k: int = 5
) -> list[dict]:
    """Return top-k features sorted by |SHAP value| descending.

    Parameters
    ----------
    shap_values : np.ndarray
        Array of SHAP values for a single observation (one per feature).
    feature_names : list[str]
        Names corresponding to each SHAP value.
    k : int
        Number of top features to return.

    Returns
    -------
    list[dict]
        List of dicts with keys "feature" and "shap_value", sorted by
        absolute SHAP value descending, with exactly k entries.
    """
    abs_shap = np.abs(shap_values)
    top_indices = np.argsort(abs_shap)[::-1][:k]
    return [
        {"feature": feature_names[i], "shap_value": float(shap_values[i])}
        for i in top_indices
    ]


# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------

# Number of features: between 10 and 50
num_features_strategy = st.integers(min_value=10, max_value=50)


@st.composite
def shap_data_strategy(draw: st.DrawFn) -> tuple[np.ndarray, list[str]]:
    """Generate random SHAP values and matching feature names.

    Produces an array of n_features SHAP values (floats in [-5, 5]) and
    a list of n_features unique feature names.
    """
    n_features = draw(num_features_strategy)
    shap_values = draw(
        st.lists(
            st.floats(min_value=-5.0, max_value=5.0, allow_nan=False, allow_infinity=False),
            min_size=n_features,
            max_size=n_features,
        )
    )
    feature_names = [f"feature_{i}" for i in range(n_features)]
    return np.array(shap_values), feature_names


# ---------------------------------------------------------------------------
# Property Test
# ---------------------------------------------------------------------------


@settings(max_examples=200, deadline=None)
@given(data=shap_data_strategy())
def test_top_k_features_count_and_sort_order(
    data: tuple[np.ndarray, list[str]],
) -> None:
    """Property 12: Top-k features returns exactly k=5 features sorted by |SHAP| descending.

    For any generated set of SHAP values (10-50 features, values in [-5, 5]):
      1. Exactly k=5 features SHALL be returned.
      2. The returned features SHALL be sorted by |SHAP value| descending.
    """
    shap_values, feature_names = data
    k = 5

    result = get_top_k_features(shap_values, feature_names, k=k)

    # --- Assertion 1: Exactly k features returned ---
    assert len(result) == k, (
        f"Expected exactly {k} features, got {len(result)}. "
        f"Input had {len(shap_values)} features."
    )

    # --- Assertion 2: Sorted by |SHAP value| descending ---
    abs_values = [abs(entry["shap_value"]) for entry in result]
    for i in range(len(abs_values) - 1):
        assert abs_values[i] >= abs_values[i + 1], (
            f"Features not sorted by |SHAP| descending at index {i}: "
            f"|{abs_values[i]}| < |{abs_values[i + 1]}|. "
            f"Full result: {result}"
        )
