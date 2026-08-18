"""Property-based test: Imputation preserves row count and removes NaN values.

**Validates: Requirements 1.3**

Property 1 from the design document:
    For any input DataFrame with missing values, imputation SHALL produce a
    DataFrame with the same row count and zero nulls in imputed columns.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra.pandas import column, data_frames

from src.data_cleaner import CleaningConfig, DataCleaner

# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------

# Realistic value ranges for bridge inspection numeric columns
CONDITION_RANGE = st.floats(min_value=0.0, max_value=9.0, allow_nan=False)
AADT_RANGE = st.floats(min_value=0.0, max_value=200_000.0, allow_nan=False)
RATING_RANGE = st.floats(min_value=0.0, max_value=100.0, allow_nan=False)


def _nullable(strategy: st.SearchStrategy) -> st.SearchStrategy:
    """Wrap a strategy to produce NaN values roughly 30% of the time."""
    return st.one_of(strategy, st.just(float("nan")))


# Strategy that generates DataFrames matching the expected imputation schema
# with random NaN values interspersed
bridge_dataframes = data_frames(
    columns=[
        column("deck_condition", elements=_nullable(CONDITION_RANGE), dtype=float),
        column("superstructure_condition", elements=_nullable(CONDITION_RANGE), dtype=float),
        column("substructure_condition", elements=_nullable(CONDITION_RANGE), dtype=float),
        column("culvert_condition", elements=_nullable(CONDITION_RANGE), dtype=float),
        column("aadt", elements=_nullable(AADT_RANGE), dtype=float),
        column("operating_rating", elements=_nullable(RATING_RANGE), dtype=float),
        column("inventory_rating", elements=_nullable(RATING_RANGE), dtype=float),
    ],
    # Generate DataFrames with 1-50 rows to exercise diverse sizes
    index=st.integers(min_value=1, max_value=50).flatmap(
        lambda n: st.just(pd.RangeIndex(n))
    ),
)


# ---------------------------------------------------------------------------
# Property Test
# ---------------------------------------------------------------------------


@settings(max_examples=200, deadline=None)
@given(df=bridge_dataframes)
def test_imputation_preserves_row_count_and_removes_nans(df: pd.DataFrame) -> None:
    """Property 1: impute_missing preserves row count and eliminates NaN in imputed cols.

    For any generated DataFrame with random missing values in the expected
    numeric columns, after calling DataCleaner.impute_missing():
      1. The output DataFrame has the same number of rows as the input.
      2. All columns specified in numeric_columns_to_impute have zero NaN values
         (unless the entire column was NaN, in which case imputation cannot compute
         a fill value and the column remains unchanged — this is a valid edge case).
    """
    config = CleaningConfig(imputation_strategy="median")
    cleaner = DataCleaner(config)

    original_row_count = len(df)

    # Apply imputation
    result_df, report = cleaner.impute_missing(df)

    # --- Assertion 1: Row count preserved ---
    assert len(result_df) == original_row_count, (
        f"Row count changed: input had {original_row_count} rows, "
        f"output has {len(result_df)} rows"
    )

    # --- Assertion 2: No NaN in imputed columns (when imputation was possible) ---
    for col in config.numeric_columns_to_impute:
        if col not in result_df.columns:
            continue

        # If the original column was entirely NaN, median is undefined and
        # imputation correctly leaves it unchanged. Skip that edge case.
        if df[col].isna().all():
            continue

        nan_count = int(result_df[col].isna().sum())
        assert nan_count == 0, (
            f"Column '{col}' still has {nan_count} NaN values after imputation "
            f"(original had {int(df[col].isna().sum())} NaN values)"
        )
