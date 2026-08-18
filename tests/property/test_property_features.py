"""Property-based test: First observation gets default months_since_previous_inspection = 24.0.

**Validates: Requirements 2.6**

Property 5 from the design document:
    For any observation with inspection_sequence=1,
    months_since_previous_inspection SHALL equal the documented default (24.0).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from hypothesis import given, settings
from hypothesis import strategies as st

from src.feature_engine import FeatureConfig, FeatureEngine

# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------

# Generate realistic bridge IDs
bridge_id_strategy = st.text(
    alphabet=st.characters(whitelist_categories=("Lu", "Nd")),
    min_size=4,
    max_size=10,
).map(lambda s: f"BR-{s}")

# Strategy for generating a single bridge observation with inspection_sequence=1
# (first observation). months_since_previous_inspection is NaN for first obs.
first_observation_strategy = st.fixed_dictionaries(
    {
        "challenge_bridge_id": bridge_id_strategy,
        "inspection_sequence": st.just(1),
        # First observations should have NaN for months_since_previous_inspection
        # since there is no prior inspection to measure against.
        "months_since_previous_inspection": st.just(float("nan")),
    }
)

# Strategy for generating subsequent observations (inspection_sequence > 1)
# with known months_since_previous values
subsequent_observation_strategy = st.fixed_dictionaries(
    {
        "challenge_bridge_id": bridge_id_strategy,
        "inspection_sequence": st.integers(min_value=2, max_value=10),
        "months_since_previous_inspection": st.floats(
            min_value=6.0, max_value=60.0, allow_nan=False
        ),
    }
)


@st.composite
def bridge_observations_with_first_obs(draw: st.DrawFn) -> pd.DataFrame:
    """Generate a DataFrame containing at least one first-observation row.

    Produces a mix of first observations (inspection_sequence=1 with NaN
    months_since_previous_inspection) and optionally subsequent observations
    (inspection_sequence > 1 with valid numeric months_since_previous_inspection).
    """
    # Draw 1-10 first observations (inspection_sequence=1)
    n_first = draw(st.integers(min_value=1, max_value=10))
    first_obs = [draw(first_observation_strategy) for _ in range(n_first)]

    # Draw 0-10 subsequent observations (inspection_sequence > 1)
    n_subsequent = draw(st.integers(min_value=0, max_value=10))
    subsequent_obs = [draw(subsequent_observation_strategy) for _ in range(n_subsequent)]

    all_obs = first_obs + subsequent_obs
    df = pd.DataFrame(all_obs)

    # Ensure correct dtypes
    df["inspection_sequence"] = df["inspection_sequence"].astype("float64")
    df["months_since_previous_inspection"] = df[
        "months_since_previous_inspection"
    ].astype("float64")

    return df


# ---------------------------------------------------------------------------
# Property Test
# ---------------------------------------------------------------------------


@settings(max_examples=200, deadline=None)
@given(df=bridge_observations_with_first_obs())
def test_first_observation_gets_default_months_since_previous(
    df: pd.DataFrame,
) -> None:
    """Property 5: first observation gets default months_since_previous_inspection = 24.0.

    For any generated DataFrame containing observations with inspection_sequence=1
    (first observations for a bridge), after calling
    FeatureEngine.compute_inspection_features():
      1. All rows with inspection_sequence == 1 SHALL have
         months_since_previous_inspection == 24.0 (the documented default).
      2. Rows with inspection_sequence > 1 that had valid (non-NaN) values
         SHALL retain their original months_since_previous_inspection.
    """
    config = FeatureConfig(default_months_since_previous=24.0)
    engine = FeatureEngine(config)

    # Capture original non-NaN values for subsequent observations
    subsequent_mask_before = df["inspection_sequence"] > 1
    original_subsequent_values = df.loc[
        subsequent_mask_before & df["months_since_previous_inspection"].notna(),
        "months_since_previous_inspection",
    ].copy()

    # Apply inspection feature computation
    result = engine.compute_inspection_features(df)

    # --- Assertion 1: All first observations get default 24.0 ---
    first_obs_mask = result["inspection_sequence"] == 1.0
    first_obs_months = result.loc[first_obs_mask, "months_since_previous_inspection"]

    assert first_obs_mask.any(), "Test data should contain at least one first observation"

    for idx in first_obs_months.index:
        value = first_obs_months.loc[idx]
        assert value == 24.0, (
            f"Row {idx} has inspection_sequence=1 but "
            f"months_since_previous_inspection={value}, expected 24.0"
        )

    # --- Assertion 2: Subsequent observations with non-NaN retain original values ---
    if not original_subsequent_values.empty:
        for idx in original_subsequent_values.index:
            if idx in result.index:
                original_val = original_subsequent_values.loc[idx]
                result_val = result.loc[idx, "months_since_previous_inspection"]
                assert result_val == original_val, (
                    f"Row {idx} had inspection_sequence>1 with original "
                    f"months_since_previous_inspection={original_val}, "
                    f"but after compute it became {result_val}"
                )


# ---------------------------------------------------------------------------
# Property 4: Rate-of-change produces N-1 valid values for N inspections
# ---------------------------------------------------------------------------

# **Validates: Requirements 2.1**
#
# Property 4 from the design document:
#     For any bridge with N inspections (N>=2), the Feature_Engine SHALL produce
#     N-1 valid rate-of-change values and 1 null/default for the first observation.


@st.composite
def multi_bridge_inspection_dataframes(draw: st.DrawFn) -> pd.DataFrame:
    """Generate DataFrames with multiple bridges, each having N inspections (2-10).

    Each bridge has:
    - A unique challenge_bridge_id
    - inspection_sequence from 1 to N
    - Valid rating values (0-9) for deck_condition, superstructure_condition,
      substructure_condition, and lowest_applicable_rating
    """
    n_bridges = draw(st.integers(min_value=1, max_value=5))

    rows: list[dict] = []
    for bridge_idx in range(n_bridges):
        bridge_id = f"BR-{bridge_idx:04d}"
        n_inspections = draw(st.integers(min_value=2, max_value=10))

        for seq in range(1, n_inspections + 1):
            row = {
                "challenge_bridge_id": bridge_id,
                "inspection_sequence": seq,
                "deck_condition": float(draw(st.integers(min_value=0, max_value=9))),
                "superstructure_condition": float(
                    draw(st.integers(min_value=0, max_value=9))
                ),
                "substructure_condition": float(
                    draw(st.integers(min_value=0, max_value=9))
                ),
                "lowest_applicable_rating": float(
                    draw(st.integers(min_value=0, max_value=9))
                ),
            }
            rows.append(row)

    return pd.DataFrame(rows)


@settings(max_examples=200, deadline=None)
@given(df=multi_bridge_inspection_dataframes())
def test_rate_of_change_produces_n_minus_1_valid_values(df: pd.DataFrame) -> None:
    """Property 4: For N inspections per bridge, exactly N-1 non-null rate-of-change values.

    **Validates: Requirements 2.1**

    For any generated DataFrame with multiple bridges each having N inspections
    (N from 2 to 10), after calling FeatureEngine.compute_rate_of_change():
      1. For each bridge with N inspections, exactly N-1 rate-of-change values
         are valid computed deltas (non-null, in positions after the first).
      2. The first observation for each bridge has rate-of-change == 0.0
         (the documented default for the first observation).
    """
    config = FeatureConfig(
        rate_of_change_columns=[
            "deck_condition",
            "superstructure_condition",
            "substructure_condition",
            "lowest_applicable_rating",
        ]
    )
    engine = FeatureEngine(config)

    # Apply rate-of-change computation
    result = engine.compute_rate_of_change(df)

    # Determine expected inspection counts per bridge from input
    bridge_inspection_counts = (
        df.groupby("challenge_bridge_id")["inspection_sequence"].count().to_dict()
    )

    # Check each rate-of-change column
    roc_columns = [f"{col}_roc" for col in config.rate_of_change_columns]

    for roc_col in roc_columns:
        assert roc_col in result.columns, (
            f"Expected column '{roc_col}' not found in result"
        )

        # Check per-bridge properties
        for bridge_id, n_inspections in bridge_inspection_counts.items():
            bridge_data = result[result["challenge_bridge_id"] == bridge_id]

            assert len(bridge_data) == n_inspections, (
                f"Bridge {bridge_id}: expected {n_inspections} rows, "
                f"got {len(bridge_data)}"
            )

            # Sort by inspection_sequence to identify first observation
            bridge_sorted = bridge_data.sort_values("inspection_sequence")
            roc_values = bridge_sorted[roc_col]

            # --- Assertion 1: First observation has 0.0 (the default) ---
            first_value = roc_values.iloc[0]
            assert first_value == 0.0, (
                f"Bridge {bridge_id}, column '{roc_col}': first observation "
                f"rate-of-change should be 0.0, got {first_value}"
            )

            # --- Assertion 2: Exactly N-1 valid (non-null) deltas after first ---
            subsequent_values = roc_values.iloc[1:]
            n_valid_deltas = int(subsequent_values.notna().sum())

            expected_valid_deltas = n_inspections - 1
            assert n_valid_deltas == expected_valid_deltas, (
                f"Bridge {bridge_id}, column '{roc_col}': expected "
                f"{expected_valid_deltas} valid rate-of-change deltas "
                f"(N-1 for N={n_inspections} inspections), got {n_valid_deltas}"
            )
