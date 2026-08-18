"""Unit tests for GeographicFeatureEngine.identify_clusters().

Tests cover:
- Basic clustering by county + bridge_functional_class
- cluster_id format: "county_functionalClass" string
- Missing county values replaced with "Unknown"
- Missing bridge_functional_class values replaced with "Unknown"
- Both group_by columns missing from DataFrame
- Same bridge in same county/class gets same cluster_id
- Preserves all original columns and row count
- Empty DataFrame handled gracefully
- Multiple unique clusters are correctly identified
"""

import numpy as np
import pandas as pd
import pytest

from src.feature_engine import GeographicClusterConfig, GeographicFeatureEngine


@pytest.fixture
def default_config() -> GeographicClusterConfig:
    """Create a default GeographicClusterConfig."""
    return GeographicClusterConfig(
        group_by=["county", "bridge_functional_class"],
        deterioration_threshold=3,
        cluster_stats=["mean_rating", "deterioration_rate", "poor_proportion"],
    )


@pytest.fixture
def engine(default_config: GeographicClusterConfig) -> GeographicFeatureEngine:
    """Create a GeographicFeatureEngine with default config."""
    return GeographicFeatureEngine(default_config)


class TestIdentifyClusters:
    """Tests for GeographicFeatureEngine.identify_clusters()."""

    def test_basic_clustering(self, engine: GeographicFeatureEngine):
        """Should assign cluster_id as county_functionalClass."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-002", "BR-003"],
                "county": ["NewCastle", "Kent", "NewCastle"],
                "bridge_functional_class": ["02", "07", "02"],
                "deck_condition": [7.0, 5.0, 6.0],
            }
        )

        result = engine.identify_clusters(df)

        assert "cluster_id" in result.columns
        assert result["cluster_id"].iloc[0] == "NewCastle_02"
        assert result["cluster_id"].iloc[1] == "Kent_07"
        assert result["cluster_id"].iloc[2] == "NewCastle_02"

    def test_same_bridge_same_cluster(self, engine: GeographicFeatureEngine):
        """Multiple observations from same bridge in same county/class get same cluster_id."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-001", "BR-001"],
                "county": ["NewCastle", "NewCastle", "NewCastle"],
                "bridge_functional_class": ["02", "02", "02"],
                "inspection_sequence": [1, 2, 3],
            }
        )

        result = engine.identify_clusters(df)

        # All three observations should have the same cluster_id
        assert result["cluster_id"].nunique() == 1
        assert result["cluster_id"].iloc[0] == "NewCastle_02"

    def test_missing_county_uses_unknown(self, engine: GeographicFeatureEngine):
        """NaN county should be replaced with 'Unknown' in cluster_id."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-002"],
                "county": [None, "Kent"],
                "bridge_functional_class": ["02", "07"],
            }
        )

        result = engine.identify_clusters(df)

        assert result["cluster_id"].iloc[0] == "Unknown_02"
        assert result["cluster_id"].iloc[1] == "Kent_07"

    def test_missing_functional_class_uses_unknown(self, engine: GeographicFeatureEngine):
        """NaN bridge_functional_class should be replaced with 'Unknown' in cluster_id."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-002"],
                "county": ["NewCastle", "Kent"],
                "bridge_functional_class": [None, "07"],
            }
        )

        result = engine.identify_clusters(df)

        assert result["cluster_id"].iloc[0] == "NewCastle_Unknown"
        assert result["cluster_id"].iloc[1] == "Kent_07"

    def test_both_group_by_values_missing(self, engine: GeographicFeatureEngine):
        """Both county and functional_class NaN → 'Unknown_Unknown'."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001"],
                "county": [None],
                "bridge_functional_class": [None],
            }
        )

        result = engine.identify_clusters(df)

        assert result["cluster_id"].iloc[0] == "Unknown_Unknown"

    def test_group_by_columns_missing_from_dataframe(self, engine: GeographicFeatureEngine):
        """If group_by columns don't exist in DataFrame, use 'Unknown' for those columns."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-002"],
                "deck_condition": [7.0, 5.0],
                # county and bridge_functional_class columns are absent
            }
        )

        result = engine.identify_clusters(df)

        assert "cluster_id" in result.columns
        # Both columns missing → "Unknown_Unknown" for all rows
        assert result["cluster_id"].iloc[0] == "Unknown_Unknown"
        assert result["cluster_id"].iloc[1] == "Unknown_Unknown"

    def test_preserves_original_columns(self, engine: GeographicFeatureEngine):
        """identify_clusters should not remove any original columns."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-002"],
                "county": ["NewCastle", "Kent"],
                "bridge_functional_class": ["02", "07"],
                "deck_condition": [7.0, 5.0],
                "extra_column": ["test1", "test2"],
            }
        )

        result = engine.identify_clusters(df)

        for col in df.columns:
            assert col in result.columns, f"Original column '{col}' should be preserved"

    def test_preserves_row_count(self, engine: GeographicFeatureEngine):
        """Output should have the same number of rows as input."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-002", "BR-003", "BR-004"],
                "county": ["NewCastle", "Kent", "Sussex", "NewCastle"],
                "bridge_functional_class": ["02", "07", "14", "02"],
            }
        )

        result = engine.identify_clusters(df)

        assert len(result) == len(df)

    def test_empty_dataframe(self, engine: GeographicFeatureEngine):
        """Should handle empty DataFrame gracefully."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": pd.Series([], dtype=str),
                "county": pd.Series([], dtype=str),
                "bridge_functional_class": pd.Series([], dtype=str),
            }
        )

        result = engine.identify_clusters(df)

        assert len(result) == 0
        assert "cluster_id" in result.columns

    def test_multiple_unique_clusters(self, engine: GeographicFeatureEngine):
        """Should correctly identify the number of unique clusters."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": [
                    "BR-001", "BR-002", "BR-003", "BR-004", "BR-005"
                ],
                "county": ["NewCastle", "NewCastle", "Kent", "Kent", "Sussex"],
                "bridge_functional_class": ["02", "07", "02", "07", "14"],
            }
        )

        result = engine.identify_clusters(df)

        # 5 unique combinations: NewCastle_02, NewCastle_07, Kent_02, Kent_07, Sussex_14
        assert result["cluster_id"].nunique() == 5

    def test_cluster_id_is_string_type(self, engine: GeographicFeatureEngine):
        """cluster_id should be a string-like column."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-002"],
                "county": ["NewCastle", "Kent"],
                "bridge_functional_class": ["02", "07"],
            }
        )

        result = engine.identify_clusters(df)

        # Should be a string-compatible dtype (object or StringDtype)
        assert pd.api.types.is_string_dtype(result["cluster_id"])

    def test_numeric_functional_class_converted_to_string(
        self, engine: GeographicFeatureEngine
    ):
        """Numeric bridge_functional_class values should be converted to string in cluster_id."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-002"],
                "county": ["NewCastle", "Kent"],
                "bridge_functional_class": [2, 7],  # numeric, not string
            }
        )

        result = engine.identify_clusters(df)

        assert result["cluster_id"].iloc[0] == "NewCastle_2"
        assert result["cluster_id"].iloc[1] == "Kent_7"

    def test_custom_group_by_config(self):
        """Should work with a custom group_by configuration."""
        config = GeographicClusterConfig(
            group_by=["county"],
            deterioration_threshold=3,
        )
        engine = GeographicFeatureEngine(config)

        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-002", "BR-003"],
                "county": ["NewCastle", "Kent", "NewCastle"],
                "bridge_functional_class": ["02", "07", "14"],
            }
        )

        result = engine.identify_clusters(df)

        # With only county as group_by, cluster_id is just county
        assert result["cluster_id"].iloc[0] == "NewCastle"
        assert result["cluster_id"].iloc[1] == "Kent"
        assert result["cluster_id"].iloc[2] == "NewCastle"
        assert result["cluster_id"].nunique() == 2

    def test_nan_float_column_handled(self, engine: GeographicFeatureEngine):
        """NaN in numeric columns (np.nan) should be handled as 'Unknown'."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-002"],
                "county": ["NewCastle", np.nan],
                "bridge_functional_class": [np.nan, "07"],
            }
        )

        result = engine.identify_clusters(df)

        assert result["cluster_id"].iloc[0] == "NewCastle_Unknown"
        assert result["cluster_id"].iloc[1] == "Unknown_07"

    def test_bridges_from_different_clusters(self, engine: GeographicFeatureEngine):
        """Two bridges in different counties but same functional class get different cluster_ids."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-002"],
                "county": ["NewCastle", "Kent"],
                "bridge_functional_class": ["02", "02"],
            }
        )

        result = engine.identify_clusters(df)

        assert result["cluster_id"].iloc[0] != result["cluster_id"].iloc[1]
        assert result["cluster_id"].iloc[0] == "NewCastle_02"
        assert result["cluster_id"].iloc[1] == "Kent_02"
