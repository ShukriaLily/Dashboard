"""Unit tests for FeatureEngine.compute_multi_component_indicator().

Tests cover:
- Basic multi-component average with all _roc columns present
- Partial NaN (culvert-type bridges with missing deck/super/sub)
- All-NaN row produces NaN indicator
- Preserves original columns and row count
- Missing _roc columns handled gracefully
- Single _roc column available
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


class TestComputeMultiComponentIndicator:
    """Tests for FeatureEngine.compute_multi_component_indicator()."""

    def test_all_roc_columns_present_computes_mean(self, engine: FeatureEngine):
        """When all _roc columns are present, indicator is the row-wise mean."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-002"],
                "deck_condition_roc": [-1.0, -2.0],
                "superstructure_condition_roc": [-1.0, 0.0],
                "substructure_condition_roc": [0.0, -1.0],
                "lowest_applicable_rating_roc": [-1.0, -1.0],
            }
        )

        result = engine.compute_multi_component_indicator(df)

        assert "multi_component_deterioration_indicator" in result.columns
        # BR-001: mean(-1, -1, 0, -1) = -0.75
        assert result.loc[0, "multi_component_deterioration_indicator"] == pytest.approx(-0.75)
        # BR-002: mean(-2, 0, -1, -1) = -1.0
        assert result.loc[1, "multi_component_deterioration_indicator"] == pytest.approx(-1.0)

    def test_culvert_with_nan_deck_super_sub_averages_only_available(
        self, engine: FeatureEngine
    ):
        """Culvert-type bridges with NaN deck/super/sub _roc should average only available values."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-CULV"],
                "deck_condition_roc": [np.nan],
                "superstructure_condition_roc": [np.nan],
                "substructure_condition_roc": [np.nan],
                "lowest_applicable_rating_roc": [-2.0],
            }
        )

        result = engine.compute_multi_component_indicator(df)

        # Only lowest_applicable_rating_roc is non-NaN → mean = -2.0
        assert result.loc[0, "multi_component_deterioration_indicator"] == pytest.approx(-2.0)

    def test_all_nan_row_produces_nan_indicator(self, engine: FeatureEngine):
        """If all _roc values are NaN for a row, the indicator should be NaN."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-ALL-NAN"],
                "deck_condition_roc": [np.nan],
                "superstructure_condition_roc": [np.nan],
                "substructure_condition_roc": [np.nan],
                "lowest_applicable_rating_roc": [np.nan],
            }
        )

        result = engine.compute_multi_component_indicator(df)

        assert pd.isna(result.loc[0, "multi_component_deterioration_indicator"])

    def test_preserves_original_columns_and_row_count(self, engine: FeatureEngine):
        """All original columns and row count must be preserved."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-002", "BR-003"],
                "extra_column": [10, 20, 30],
                "deck_condition_roc": [-1.0, 0.0, -2.0],
                "superstructure_condition_roc": [0.0, 0.0, -1.0],
                "substructure_condition_roc": [-1.0, 0.0, 0.0],
                "lowest_applicable_rating_roc": [-1.0, 0.0, -2.0],
            }
        )

        result = engine.compute_multi_component_indicator(df)

        # Row count preserved
        assert len(result) == 3
        # Original columns preserved
        assert "challenge_bridge_id" in result.columns
        assert "extra_column" in result.columns
        assert "deck_condition_roc" in result.columns
        # New column added
        assert "multi_component_deterioration_indicator" in result.columns

    def test_no_roc_columns_sets_all_nan(self, engine: FeatureEngine):
        """If no _roc columns exist, indicator should be NaN for all rows."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-002"],
                "some_other_column": [1, 2],
            }
        )

        result = engine.compute_multi_component_indicator(df)

        assert "multi_component_deterioration_indicator" in result.columns
        assert result["multi_component_deterioration_indicator"].isna().all()

    def test_partial_roc_columns_uses_only_available(self, engine: FeatureEngine):
        """If only some _roc columns are present, use only those available."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001"],
                "deck_condition_roc": [-2.0],
                "lowest_applicable_rating_roc": [-4.0],
                # superstructure_condition_roc and substructure_condition_roc missing
            }
        )

        result = engine.compute_multi_component_indicator(df)

        # Only 2 columns available: mean(-2, -4) = -3.0
        assert result.loc[0, "multi_component_deterioration_indicator"] == pytest.approx(-3.0)

    def test_mixed_nan_and_valid_per_row(self, engine: FeatureEngine):
        """Mixed NaN across different rows computes correct per-row averages."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-002", "BR-003"],
                "deck_condition_roc": [-1.0, np.nan, -2.0],
                "superstructure_condition_roc": [-1.0, np.nan, np.nan],
                "substructure_condition_roc": [0.0, np.nan, 0.0],
                "lowest_applicable_rating_roc": [-1.0, -1.0, -1.0],
            }
        )

        result = engine.compute_multi_component_indicator(df)

        # BR-001: mean(-1, -1, 0, -1) = -0.75
        assert result.loc[0, "multi_component_deterioration_indicator"] == pytest.approx(-0.75)
        # BR-002: only lowest_applicable_rating_roc = -1.0
        assert result.loc[1, "multi_component_deterioration_indicator"] == pytest.approx(-1.0)
        # BR-003: mean(-2, 0, -1) = -1.0
        assert result.loc[2, "multi_component_deterioration_indicator"] == pytest.approx(-1.0)

    def test_zero_roc_values_produce_zero_indicator(self, engine: FeatureEngine):
        """When all _roc values are 0.0, indicator should be 0.0."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-STABLE"],
                "deck_condition_roc": [0.0],
                "superstructure_condition_roc": [0.0],
                "substructure_condition_roc": [0.0],
                "lowest_applicable_rating_roc": [0.0],
            }
        )

        result = engine.compute_multi_component_indicator(df)

        assert result.loc[0, "multi_component_deterioration_indicator"] == pytest.approx(0.0)

    def test_empty_dataframe_returns_empty_with_column(self, engine: FeatureEngine):
        """Empty DataFrame should return empty with the new column."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": pd.Series([], dtype="str"),
                "deck_condition_roc": pd.Series([], dtype="float64"),
                "superstructure_condition_roc": pd.Series([], dtype="float64"),
                "substructure_condition_roc": pd.Series([], dtype="float64"),
                "lowest_applicable_rating_roc": pd.Series([], dtype="float64"),
            }
        )

        result = engine.compute_multi_component_indicator(df)

        assert len(result) == 0
        assert "multi_component_deterioration_indicator" in result.columns
