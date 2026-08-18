"""Unit tests for FeatureEngine.compute_inspection_features().

Tests cover:
- First observation default fill for months_since_previous_inspection
- inspection_sequence remains numeric
- inspection_frequency_months remains numeric
- Multiple bridges with mixed first/subsequent observations
- Missing columns handled gracefully
- Property 5: first observation (inspection_sequence=1) gets default=24.0
"""

import numpy as np
import pandas as pd
import pytest

from src.feature_engine import FeatureConfig, FeatureEngine


@pytest.fixture
def default_config() -> FeatureConfig:
    """Create a default FeatureConfig for testing."""
    return FeatureConfig()


@pytest.fixture
def engine(default_config: FeatureConfig) -> FeatureEngine:
    """Create a FeatureEngine with default config."""
    return FeatureEngine(default_config)


class TestComputeInspectionFeatures:
    """Tests for FeatureEngine.compute_inspection_features()."""

    def test_first_observation_gets_default_months(self, engine: FeatureEngine):
        """First observation (inspection_sequence=1) with NaN months_since_previous
        should get the default value of 24.0."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-001", "BR-001"],
                "inspection_sequence": [1, 2, 3],
                "months_since_previous_inspection": [np.nan, 24.0, 26.0],
                "inspection_frequency_months": [24.0, 24.0, 24.0],
            }
        )

        result = engine.compute_inspection_features(df)

        # First observation should have default 24.0
        first_row = result[result["inspection_sequence"] == 1.0].iloc[0]
        assert first_row["months_since_previous_inspection"] == 24.0

        # Subsequent observations should retain their original values
        assert result[result["inspection_sequence"] == 2.0].iloc[0][
            "months_since_previous_inspection"
        ] == 24.0
        assert result[result["inspection_sequence"] == 3.0].iloc[0][
            "months_since_previous_inspection"
        ] == 26.0

    def test_property_5_default_applied_for_all_first_obs(self, engine: FeatureEngine):
        """Property 5: For any observation with inspection_sequence=1,
        months_since_previous_inspection SHALL equal the documented default (24.0)."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-A", "BR-A", "BR-B", "BR-B", "BR-C"],
                "inspection_sequence": [1, 2, 1, 2, 1],
                "months_since_previous_inspection": [np.nan, 25.0, np.nan, 22.0, np.nan],
                "inspection_frequency_months": [24.0, 24.0, 24.0, 24.0, 24.0],
            }
        )

        result = engine.compute_inspection_features(df)

        # All first observations should have the default
        first_obs = result[result["inspection_sequence"] == 1.0]
        assert (first_obs["months_since_previous_inspection"] == 24.0).all()

    def test_custom_default_months(self):
        """A custom default_months_since_previous config should be applied."""
        config = FeatureConfig(default_months_since_previous=30.0)
        engine = FeatureEngine(config)

        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001"],
                "inspection_sequence": [1],
                "months_since_previous_inspection": [np.nan],
                "inspection_frequency_months": [24.0],
            }
        )

        result = engine.compute_inspection_features(df)

        assert result["months_since_previous_inspection"].iloc[0] == 30.0

    def test_inspection_sequence_is_float64(self, engine: FeatureEngine):
        """inspection_sequence should be converted to float64."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-001"],
                "inspection_sequence": pd.array([1, 2], dtype="Int64"),
                "months_since_previous_inspection": [np.nan, 24.0],
                "inspection_frequency_months": [24.0, 24.0],
            }
        )

        result = engine.compute_inspection_features(df)

        assert result["inspection_sequence"].dtype == np.float64

    def test_inspection_frequency_months_is_float64(self, engine: FeatureEngine):
        """inspection_frequency_months should be converted to float64."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-001"],
                "inspection_sequence": [1, 2],
                "months_since_previous_inspection": [np.nan, 24.0],
                "inspection_frequency_months": pd.array([24, 24], dtype="Int64"),
            }
        )

        result = engine.compute_inspection_features(df)

        assert result["inspection_frequency_months"].dtype == np.float64

    def test_preserves_row_count(self, engine: FeatureEngine):
        """Output should have the same number of rows as input."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-A", "BR-A", "BR-B", "BR-B", "BR-B"],
                "inspection_sequence": [1, 2, 1, 2, 3],
                "months_since_previous_inspection": [np.nan, 24.0, np.nan, 22.0, 26.0],
                "inspection_frequency_months": [24.0, 24.0, 24.0, 24.0, 24.0],
            }
        )

        result = engine.compute_inspection_features(df)
        assert len(result) == len(df)

    def test_preserves_original_columns(self, engine: FeatureEngine):
        """Original columns should not be removed."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-001"],
                "inspection_sequence": [1, 2],
                "months_since_previous_inspection": [np.nan, 24.0],
                "inspection_frequency_months": [24.0, 24.0],
                "extra_column": ["a", "b"],
            }
        )

        result = engine.compute_inspection_features(df)

        for col in df.columns:
            assert col in result.columns, f"Original column {col} should be preserved"

    def test_non_first_obs_nan_not_filled(self, engine: FeatureEngine):
        """NaN in months_since_previous_inspection for non-first observations
        should NOT be filled with default."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-001", "BR-001"],
                "inspection_sequence": [1, 2, 3],
                "months_since_previous_inspection": [np.nan, np.nan, 26.0],
                "inspection_frequency_months": [24.0, 24.0, 24.0],
            }
        )

        result = engine.compute_inspection_features(df)

        # First obs gets default
        assert result[result["inspection_sequence"] == 1.0].iloc[0][
            "months_since_previous_inspection"
        ] == 24.0

        # Second obs (non-first) NaN stays NaN
        second_val = result[result["inspection_sequence"] == 2.0].iloc[0][
            "months_since_previous_inspection"
        ]
        assert pd.isna(second_val)

    def test_missing_months_column_creates_all_defaults(self, engine: FeatureEngine):
        """If months_since_previous_inspection column is missing entirely,
        all rows should get the default value."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-001"],
                "inspection_sequence": [1, 2],
                "inspection_frequency_months": [24.0, 24.0],
            }
        )

        result = engine.compute_inspection_features(df)

        assert "months_since_previous_inspection" in result.columns
        assert (result["months_since_previous_inspection"] == 24.0).all()

    def test_missing_inspection_frequency_column(self, engine: FeatureEngine):
        """If inspection_frequency_months is missing, method should still work."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-001"],
                "inspection_sequence": [1, 2],
                "months_since_previous_inspection": [np.nan, 24.0],
            }
        )

        result = engine.compute_inspection_features(df)

        # Should not crash; column just won't be present
        assert "inspection_frequency_months" not in result.columns

    def test_single_inspection_bridge(self, engine: FeatureEngine):
        """A bridge with only one inspection should get the default."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-SINGLE"],
                "inspection_sequence": [1],
                "months_since_previous_inspection": [np.nan],
                "inspection_frequency_months": [24.0],
            }
        )

        result = engine.compute_inspection_features(df)

        assert result["months_since_previous_inspection"].iloc[0] == 24.0

    def test_already_filled_first_obs_not_overwritten(self, engine: FeatureEngine):
        """If months_since_previous_inspection is already filled for first obs,
        it should NOT be overwritten."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-001"],
                "inspection_sequence": [1, 2],
                "months_since_previous_inspection": [30.0, 24.0],
                "inspection_frequency_months": [24.0, 24.0],
            }
        )

        result = engine.compute_inspection_features(df)

        # Already has 30.0 (not NaN), so should keep 30.0
        assert result[result["inspection_sequence"] == 1.0].iloc[0][
            "months_since_previous_inspection"
        ] == 30.0
