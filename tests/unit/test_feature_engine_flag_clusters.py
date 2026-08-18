"""Unit tests for GeographicFeatureEngine.flag_deterioration_clusters().

Tests cover:
- Basic counting of unique deteriorating bridges per cluster
- cluster_flagged is True when count >= threshold
- Only unique bridges counted (multiple observations from same bridge = 1)
- NaN roc values excluded from deteriorating count
- Missing cluster_id → n_nearby_deteriorating=0, cluster_flagged=False
- Missing lowest_applicable_rating_roc → n_nearby_deteriorating=0, cluster_flagged=False
- Threshold parameter override
- Preserves all original columns and row count
- Empty DataFrame handled gracefully
- Current bridge included in count if it deteriorated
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


class TestFlagDeteriorationClusters:
    """Tests for GeographicFeatureEngine.flag_deterioration_clusters()."""

    def test_basic_count_and_flagging(self, engine: GeographicFeatureEngine):
        """Counts unique deteriorating bridges per cluster and flags threshold."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-002", "BR-003", "BR-004"],
                "cluster_id": ["C1", "C1", "C1", "C2"],
                "lowest_applicable_rating_roc": [-1.0, -0.5, -2.0, -1.0],
            }
        )

        result = engine.flag_deterioration_clusters(df)

        assert "n_nearby_deteriorating" in result.columns
        assert "cluster_flagged" in result.columns

        # Cluster C1 has 3 unique deteriorating bridges → flagged (threshold=3)
        c1_rows = result[result["cluster_id"] == "C1"]
        assert (c1_rows["n_nearby_deteriorating"] == 3).all()
        assert (c1_rows["cluster_flagged"] == True).all()  # noqa: E712

        # Cluster C2 has 1 unique deteriorating bridge → not flagged
        c2_rows = result[result["cluster_id"] == "C2"]
        assert (c2_rows["n_nearby_deteriorating"] == 1).all()
        assert (c2_rows["cluster_flagged"] == False).all()  # noqa: E712

    def test_unique_bridges_not_observations(self, engine: GeographicFeatureEngine):
        """Multiple observations from same bridge count as 1 deteriorating bridge."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": [
                    "BR-001", "BR-001", "BR-001", "BR-002",
                ],
                "cluster_id": ["C1", "C1", "C1", "C1"],
                "lowest_applicable_rating_roc": [-1.0, -2.0, -0.5, 0.0],
            }
        )

        result = engine.flag_deterioration_clusters(df)

        # Only BR-001 deteriorated (3 obs but 1 unique bridge)
        # BR-002 did not deteriorate (roc=0.0)
        assert (result["n_nearby_deteriorating"] == 1).all()
        assert (result["cluster_flagged"] == False).all()  # noqa: E712

    def test_nan_roc_excluded(self, engine: GeographicFeatureEngine):
        """NaN roc values should not be counted as deteriorating."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-002", "BR-003"],
                "cluster_id": ["C1", "C1", "C1"],
                "lowest_applicable_rating_roc": [-1.0, np.nan, np.nan],
            }
        )

        result = engine.flag_deterioration_clusters(df)

        # Only BR-001 has roc<0; NaN values for BR-002 and BR-003 are excluded
        assert (result["n_nearby_deteriorating"] == 1).all()
        assert (result["cluster_flagged"] == False).all()  # noqa: E712

    def test_missing_cluster_id_column(self, engine: GeographicFeatureEngine):
        """Missing cluster_id → n_nearby_deteriorating=0, cluster_flagged=False."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-002"],
                "lowest_applicable_rating_roc": [-1.0, -2.0],
            }
        )

        result = engine.flag_deterioration_clusters(df)

        assert (result["n_nearby_deteriorating"] == 0).all()
        assert (result["cluster_flagged"] == False).all()  # noqa: E712

    def test_missing_roc_column(self, engine: GeographicFeatureEngine):
        """Missing lowest_applicable_rating_roc → n_nearby_deteriorating=0."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-002"],
                "cluster_id": ["C1", "C1"],
            }
        )

        result = engine.flag_deterioration_clusters(df)

        assert (result["n_nearby_deteriorating"] == 0).all()
        assert (result["cluster_flagged"] == False).all()  # noqa: E712

    def test_threshold_parameter_override(self, engine: GeographicFeatureEngine):
        """The threshold parameter should override config.deterioration_threshold."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-002"],
                "cluster_id": ["C1", "C1"],
                "lowest_applicable_rating_roc": [-1.0, -2.0],
            }
        )

        # Default threshold is 3; with 2 deteriorating bridges, not flagged
        result_default = engine.flag_deterioration_clusters(df)
        assert (result_default["cluster_flagged"] == False).all()  # noqa: E712

        # Override threshold to 2 → should be flagged
        result_override = engine.flag_deterioration_clusters(df, threshold=2)
        assert (result_override["cluster_flagged"] == True).all()  # noqa: E712

    def test_preserves_row_count(self, engine: GeographicFeatureEngine):
        """Output should have the same number of rows as input."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-002", "BR-003", "BR-004", "BR-005"],
                "cluster_id": ["C1", "C1", "C2", "C2", "C2"],
                "lowest_applicable_rating_roc": [-1.0, 0.0, -1.0, -2.0, -0.5],
            }
        )

        result = engine.flag_deterioration_clusters(df)
        assert len(result) == len(df)

    def test_preserves_original_columns(self, engine: GeographicFeatureEngine):
        """Should not remove any original columns."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-002"],
                "cluster_id": ["C1", "C1"],
                "lowest_applicable_rating_roc": [-1.0, 0.0],
                "extra_column": ["val1", "val2"],
            }
        )

        result = engine.flag_deterioration_clusters(df)

        for col in df.columns:
            assert col in result.columns, f"Original column '{col}' should be preserved"

    def test_empty_dataframe(self, engine: GeographicFeatureEngine):
        """Should handle empty DataFrame gracefully."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": pd.Series([], dtype=str),
                "cluster_id": pd.Series([], dtype=str),
                "lowest_applicable_rating_roc": pd.Series([], dtype=float),
            }
        )

        result = engine.flag_deterioration_clusters(df)

        assert len(result) == 0
        assert "n_nearby_deteriorating" in result.columns
        assert "cluster_flagged" in result.columns

    def test_no_deterioration_anywhere(self, engine: GeographicFeatureEngine):
        """All positive or zero roc → n_nearby_deteriorating=0 everywhere."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-002", "BR-003"],
                "cluster_id": ["C1", "C1", "C2"],
                "lowest_applicable_rating_roc": [0.0, 1.0, 0.5],
            }
        )

        result = engine.flag_deterioration_clusters(df)

        assert (result["n_nearby_deteriorating"] == 0).all()
        assert (result["cluster_flagged"] == False).all()  # noqa: E712

    def test_current_bridge_included_in_count(self, engine: GeographicFeatureEngine):
        """The current bridge is included in count if it deteriorated."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-002", "BR-003"],
                "cluster_id": ["C1", "C1", "C1"],
                "lowest_applicable_rating_roc": [-1.0, -2.0, -0.5],
            }
        )

        result = engine.flag_deterioration_clusters(df)

        # All 3 unique bridges deteriorated → count is 3 for everyone including themselves
        assert (result["n_nearby_deteriorating"] == 3).all()
        assert (result["cluster_flagged"] == True).all()  # noqa: E712

    def test_n_nearby_deteriorating_is_int(self, engine: GeographicFeatureEngine):
        """n_nearby_deteriorating should be integer dtype."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-002"],
                "cluster_id": ["C1", "C2"],
                "lowest_applicable_rating_roc": [-1.0, 0.0],
            }
        )

        result = engine.flag_deterioration_clusters(df)

        assert pd.api.types.is_integer_dtype(result["n_nearby_deteriorating"])

    def test_cluster_flagged_is_bool(self, engine: GeographicFeatureEngine):
        """cluster_flagged should be boolean dtype."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-002"],
                "cluster_id": ["C1", "C2"],
                "lowest_applicable_rating_roc": [-1.0, 0.0],
            }
        )

        result = engine.flag_deterioration_clusters(df)

        assert result["cluster_flagged"].dtype == bool

    def test_mixed_deterioration_across_clusters(self, engine: GeographicFeatureEngine):
        """Different clusters can have different counts and flagging status."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": [
                    "BR-001", "BR-002", "BR-003",  # Cluster C1: 3 deteriorating
                    "BR-004", "BR-005",             # Cluster C2: 2 deteriorating
                    "BR-006",                       # Cluster C3: 0 deteriorating
                ],
                "cluster_id": ["C1", "C1", "C1", "C2", "C2", "C3"],
                "lowest_applicable_rating_roc": [-1.0, -0.5, -2.0, -1.0, -0.5, 1.0],
            }
        )

        result = engine.flag_deterioration_clusters(df)

        # C1: 3 unique deteriorating → flagged
        c1 = result[result["cluster_id"] == "C1"]
        assert (c1["n_nearby_deteriorating"] == 3).all()
        assert (c1["cluster_flagged"] == True).all()  # noqa: E712

        # C2: 2 unique deteriorating → not flagged (threshold=3)
        c2 = result[result["cluster_id"] == "C2"]
        assert (c2["n_nearby_deteriorating"] == 2).all()
        assert (c2["cluster_flagged"] == False).all()  # noqa: E712

        # C3: 0 deteriorating → not flagged
        c3 = result[result["cluster_id"] == "C3"]
        assert (c3["n_nearby_deteriorating"] == 0).all()
        assert (c3["cluster_flagged"] == False).all()  # noqa: E712
