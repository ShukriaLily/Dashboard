"""Unit tests for GeographicFeatureEngine.compute_cluster_stats().

Tests cover:
- Basic computation of cluster_mean_rating, cluster_deterioration_rate, cluster_poor_proportion
- Group-level stats merged back to each observation
- Missing cluster_id column → NaN for all stats
- Missing lowest_applicable_rating column → NaN for cluster_mean_rating
- Missing lowest_applicable_rating_roc column → NaN for cluster_deterioration_rate
- Missing both condition_class and rating → NaN for cluster_poor_proportion
- Cluster with only 1 observation
- All NaN ratings in a cluster
- condition_class == "Poor" detection
- Fallback to rating <= 4 when condition_class is absent
- Preserves all original columns and row count
- Empty DataFrame handled gracefully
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


class TestComputeClusterStats:
    """Tests for GeographicFeatureEngine.compute_cluster_stats()."""

    def test_basic_cluster_mean_rating(self, engine: GeographicFeatureEngine):
        """Should compute mean of lowest_applicable_rating per cluster."""
        df = pd.DataFrame(
            {
                "cluster_id": ["A", "A", "A", "B", "B"],
                "lowest_applicable_rating": [6.0, 8.0, 4.0, 3.0, 5.0],
                "lowest_applicable_rating_roc": [-1.0, 0.0, -2.0, -1.0, 1.0],
                "condition_class": ["Fair", "Good", "Poor", "Poor", "Fair"],
            }
        )

        result = engine.compute_cluster_stats(df)

        # Cluster A: mean(6, 8, 4) = 6.0
        assert result.loc[result["cluster_id"] == "A", "cluster_mean_rating"].iloc[0] == pytest.approx(6.0)
        # Cluster B: mean(3, 5) = 4.0
        assert result.loc[result["cluster_id"] == "B", "cluster_mean_rating"].iloc[0] == pytest.approx(4.0)

    def test_basic_cluster_deterioration_rate(self, engine: GeographicFeatureEngine):
        """Should compute proportion of negative roc per cluster."""
        df = pd.DataFrame(
            {
                "cluster_id": ["A", "A", "A", "B", "B"],
                "lowest_applicable_rating": [6.0, 8.0, 4.0, 3.0, 5.0],
                "lowest_applicable_rating_roc": [-1.0, 0.0, -2.0, -1.0, 1.0],
                "condition_class": ["Fair", "Good", "Poor", "Poor", "Fair"],
            }
        )

        result = engine.compute_cluster_stats(df)

        # Cluster A: 2 out of 3 have roc < 0 → 2/3
        assert result.loc[result["cluster_id"] == "A", "cluster_deterioration_rate"].iloc[0] == pytest.approx(2.0 / 3.0)
        # Cluster B: 1 out of 2 have roc < 0 → 0.5
        assert result.loc[result["cluster_id"] == "B", "cluster_deterioration_rate"].iloc[0] == pytest.approx(0.5)

    def test_basic_cluster_poor_proportion(self, engine: GeographicFeatureEngine):
        """Should compute proportion of Poor observations per cluster."""
        df = pd.DataFrame(
            {
                "cluster_id": ["A", "A", "A", "B", "B"],
                "lowest_applicable_rating": [6.0, 8.0, 4.0, 3.0, 5.0],
                "lowest_applicable_rating_roc": [-1.0, 0.0, -2.0, -1.0, 1.0],
                "condition_class": ["Fair", "Good", "Poor", "Poor", "Fair"],
            }
        )

        result = engine.compute_cluster_stats(df)

        # Cluster A: 1 out of 3 is Poor → 1/3
        assert result.loc[result["cluster_id"] == "A", "cluster_poor_proportion"].iloc[0] == pytest.approx(1.0 / 3.0)
        # Cluster B: 1 out of 2 is Poor → 0.5
        assert result.loc[result["cluster_id"] == "B", "cluster_poor_proportion"].iloc[0] == pytest.approx(0.5)

    def test_stats_merged_to_all_observations(self, engine: GeographicFeatureEngine):
        """All observations in same cluster should get same stat values."""
        df = pd.DataFrame(
            {
                "cluster_id": ["A", "A", "A"],
                "lowest_applicable_rating": [6.0, 8.0, 4.0],
                "lowest_applicable_rating_roc": [-1.0, 0.0, -2.0],
                "condition_class": ["Fair", "Good", "Poor"],
            }
        )

        result = engine.compute_cluster_stats(df)

        # All rows in cluster A should have the same stats
        assert result["cluster_mean_rating"].nunique() == 1
        assert result["cluster_deterioration_rate"].nunique() == 1
        assert result["cluster_poor_proportion"].nunique() == 1

    def test_missing_cluster_id_sets_nan(self, engine: GeographicFeatureEngine):
        """If cluster_id is missing, all stats should be NaN."""
        df = pd.DataFrame(
            {
                "lowest_applicable_rating": [6.0, 8.0],
                "lowest_applicable_rating_roc": [-1.0, 0.0],
            }
        )

        result = engine.compute_cluster_stats(df)

        assert "cluster_mean_rating" in result.columns
        assert "cluster_deterioration_rate" in result.columns
        assert "cluster_poor_proportion" in result.columns
        assert result["cluster_mean_rating"].isna().all()
        assert result["cluster_deterioration_rate"].isna().all()
        assert result["cluster_poor_proportion"].isna().all()

    def test_missing_rating_column(self, engine: GeographicFeatureEngine):
        """Missing lowest_applicable_rating → cluster_mean_rating is NaN."""
        df = pd.DataFrame(
            {
                "cluster_id": ["A", "A"],
                "lowest_applicable_rating_roc": [-1.0, 0.0],
                "condition_class": ["Poor", "Good"],
            }
        )

        result = engine.compute_cluster_stats(df)

        assert result["cluster_mean_rating"].isna().all()
        # Other stats should still be computed
        assert result["cluster_deterioration_rate"].notna().all()
        assert result["cluster_poor_proportion"].notna().all()

    def test_missing_roc_column(self, engine: GeographicFeatureEngine):
        """Missing lowest_applicable_rating_roc → cluster_deterioration_rate is NaN."""
        df = pd.DataFrame(
            {
                "cluster_id": ["A", "A"],
                "lowest_applicable_rating": [6.0, 4.0],
                "condition_class": ["Fair", "Poor"],
            }
        )

        result = engine.compute_cluster_stats(df)

        assert result["cluster_deterioration_rate"].isna().all()
        # Other stats should still be computed
        assert result["cluster_mean_rating"].notna().all()
        assert result["cluster_poor_proportion"].notna().all()

    def test_missing_both_condition_and_rating(self, engine: GeographicFeatureEngine):
        """Missing both condition_class and lowest_applicable_rating → cluster_poor_proportion is NaN."""
        df = pd.DataFrame(
            {
                "cluster_id": ["A", "A"],
                "lowest_applicable_rating_roc": [-1.0, 0.0],
            }
        )

        result = engine.compute_cluster_stats(df)

        assert result["cluster_poor_proportion"].isna().all()

    def test_cluster_with_single_observation(self, engine: GeographicFeatureEngine):
        """Cluster with 1 observation should still compute valid stats."""
        df = pd.DataFrame(
            {
                "cluster_id": ["A"],
                "lowest_applicable_rating": [7.0],
                "lowest_applicable_rating_roc": [-1.0],
                "condition_class": ["Good"],
            }
        )

        result = engine.compute_cluster_stats(df)

        assert result["cluster_mean_rating"].iloc[0] == pytest.approx(7.0)
        # 1 negative roc out of 1 → 1.0
        assert result["cluster_deterioration_rate"].iloc[0] == pytest.approx(1.0)
        # Not Poor → 0.0
        assert result["cluster_poor_proportion"].iloc[0] == pytest.approx(0.0)

    def test_all_nan_ratings_in_cluster(self, engine: GeographicFeatureEngine):
        """Cluster with all NaN lowest_applicable_rating → cluster_mean_rating is NaN."""
        df = pd.DataFrame(
            {
                "cluster_id": ["A", "A"],
                "lowest_applicable_rating": [np.nan, np.nan],
                "lowest_applicable_rating_roc": [np.nan, np.nan],
                "condition_class": [None, None],
            }
        )

        result = engine.compute_cluster_stats(df)

        assert pd.isna(result["cluster_mean_rating"].iloc[0])
        assert pd.isna(result["cluster_deterioration_rate"].iloc[0])
        assert pd.isna(result["cluster_poor_proportion"].iloc[0])

    def test_poor_proportion_uses_condition_class(self, engine: GeographicFeatureEngine):
        """condition_class == 'Poor' should be used for poor detection."""
        df = pd.DataFrame(
            {
                "cluster_id": ["A", "A", "A", "A"],
                "lowest_applicable_rating": [5.0, 5.0, 5.0, 5.0],  # All > 4
                "lowest_applicable_rating_roc": [0.0, 0.0, 0.0, 0.0],
                "condition_class": ["Poor", "Poor", "Good", "Fair"],  # 2 Poor
            }
        )

        result = engine.compute_cluster_stats(df)

        # 2 out of 4 are Poor by condition_class → 0.5
        assert result["cluster_poor_proportion"].iloc[0] == pytest.approx(0.5)

    def test_poor_proportion_fallback_to_rating(self, engine: GeographicFeatureEngine):
        """When condition_class is absent, use lowest_applicable_rating <= 4."""
        df = pd.DataFrame(
            {
                "cluster_id": ["A", "A", "A", "A"],
                "lowest_applicable_rating": [3.0, 4.0, 5.0, 7.0],
                "lowest_applicable_rating_roc": [0.0, 0.0, 0.0, 0.0],
                # No condition_class column
            }
        )

        result = engine.compute_cluster_stats(df)

        # Ratings 3 and 4 are <= 4 → 2 out of 4 → 0.5
        assert result["cluster_poor_proportion"].iloc[0] == pytest.approx(0.5)

    def test_preserves_original_columns(self, engine: GeographicFeatureEngine):
        """compute_cluster_stats should not remove any original columns."""
        df = pd.DataFrame(
            {
                "cluster_id": ["A", "B"],
                "lowest_applicable_rating": [6.0, 4.0],
                "lowest_applicable_rating_roc": [-1.0, 0.0],
                "condition_class": ["Fair", "Poor"],
                "extra_col": ["x", "y"],
            }
        )

        result = engine.compute_cluster_stats(df)

        for col in df.columns:
            assert col in result.columns, f"Original column '{col}' should be preserved"

    def test_preserves_row_count(self, engine: GeographicFeatureEngine):
        """Output should have the same number of rows as input."""
        df = pd.DataFrame(
            {
                "cluster_id": ["A", "A", "B", "B", "B"],
                "lowest_applicable_rating": [6.0, 8.0, 4.0, 3.0, 5.0],
                "lowest_applicable_rating_roc": [-1.0, 0.0, -2.0, -1.0, 1.0],
                "condition_class": ["Fair", "Good", "Poor", "Poor", "Fair"],
            }
        )

        result = engine.compute_cluster_stats(df)

        assert len(result) == len(df)

    def test_empty_dataframe(self, engine: GeographicFeatureEngine):
        """Should handle empty DataFrame gracefully."""
        df = pd.DataFrame(
            {
                "cluster_id": pd.Series([], dtype=str),
                "lowest_applicable_rating": pd.Series([], dtype=float),
                "lowest_applicable_rating_roc": pd.Series([], dtype=float),
                "condition_class": pd.Series([], dtype=str),
            }
        )

        result = engine.compute_cluster_stats(df)

        assert len(result) == 0
        assert "cluster_mean_rating" in result.columns
        assert "cluster_deterioration_rate" in result.columns
        assert "cluster_poor_proportion" in result.columns

    def test_mixed_nan_and_valid_roc(self, engine: GeographicFeatureEngine):
        """NaN roc values should be excluded from deterioration rate calculation."""
        df = pd.DataFrame(
            {
                "cluster_id": ["A", "A", "A", "A"],
                "lowest_applicable_rating": [6.0, 5.0, 7.0, 4.0],
                "lowest_applicable_rating_roc": [-1.0, np.nan, 0.0, np.nan],
                "condition_class": ["Fair", "Fair", "Good", "Poor"],
            }
        )

        result = engine.compute_cluster_stats(df)

        # Only 2 valid roc values: -1.0, 0.0 → 1 negative out of 2 → 0.5
        assert result["cluster_deterioration_rate"].iloc[0] == pytest.approx(0.5)

    def test_zero_roc_not_counted_as_deterioration(self, engine: GeographicFeatureEngine):
        """roc == 0 should NOT be counted as deterioration (only roc < 0)."""
        df = pd.DataFrame(
            {
                "cluster_id": ["A", "A", "A"],
                "lowest_applicable_rating": [6.0, 6.0, 6.0],
                "lowest_applicable_rating_roc": [0.0, 0.0, 0.0],
                "condition_class": ["Fair", "Fair", "Fair"],
            }
        )

        result = engine.compute_cluster_stats(df)

        assert result["cluster_deterioration_rate"].iloc[0] == pytest.approx(0.0)

    def test_condition_class_nan_fallback_to_rating(self, engine: GeographicFeatureEngine):
        """When condition_class is NaN for some rows, fall back to rating <= 4."""
        df = pd.DataFrame(
            {
                "cluster_id": ["A", "A", "A"],
                "lowest_applicable_rating": [3.0, 7.0, 5.0],
                "lowest_applicable_rating_roc": [-1.0, 0.0, 0.0],
                "condition_class": [None, "Good", None],  # 1st row: NaN class, rating=3 → Poor
            }
        )

        result = engine.compute_cluster_stats(df)

        # Row 0: condition_class NaN, rating 3 <= 4 → Poor
        # Row 1: condition_class "Good" → not Poor
        # Row 2: condition_class NaN, rating 5 > 4 → not Poor
        # 1 out of 3 → 1/3
        assert result["cluster_poor_proportion"].iloc[0] == pytest.approx(1.0 / 3.0)
