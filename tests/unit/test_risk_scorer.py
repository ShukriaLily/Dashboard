"""Unit tests for the RiskScorer class in src/prioritization.py."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from src.prioritization import RiskScorer, _DEFAULT_HAZARD_SCORE


@pytest.fixture
def scorer() -> RiskScorer:
    """Create a RiskScorer instance."""
    return RiskScorer()


@pytest.fixture
def sample_predictions() -> pd.DataFrame:
    """Create a sample predictions DataFrame with all required columns."""
    return pd.DataFrame(
        {
            "predicted_next_rating": [8.0, 5.0, 2.0, 6.5, 3.5],
            "deterioration_probability": [0.1, 0.5, 0.9, 0.3, 0.7],
            "condition_class": ["Good", "Fair", "Poor", "Good", "Poor"],
            "aadt": [50000, 10000, 150000, 5000, 80000],
            "survival_hazard_score": [0.2, 0.5, 0.9, 0.3, 0.7],
            "cluster_factor": [0.1, 0.4, 0.8, 0.2, 0.6],
        }
    )


# =============================================================================
# Tests for compute_risk_score
# =============================================================================


class TestComputeRiskScore:
    """Tests for RiskScorer.compute_risk_score()."""

    def test_output_type_is_series(self, scorer, sample_predictions):
        """Returns a pandas Series."""
        result = scorer.compute_risk_score(sample_predictions)
        assert isinstance(result, pd.Series)

    def test_output_length_matches_input(self, scorer, sample_predictions):
        """Output has the same length as input DataFrame."""
        result = scorer.compute_risk_score(sample_predictions)
        assert len(result) == len(sample_predictions)

    def test_scores_bounded_0_to_1(self, scorer, sample_predictions):
        """All risk scores are in [0, 1]."""
        result = scorer.compute_risk_score(sample_predictions)
        assert (result >= 0.0).all()
        assert (result <= 1.0).all()

    def test_higher_risk_for_lower_rating(self, scorer):
        """A bridge with lower predicted rating should have higher risk (all else equal)."""
        base = {
            "deterioration_probability": [0.5, 0.5],
            "condition_class": ["Fair", "Fair"],
            "aadt": [10000, 10000],
            "survival_hazard_score": [0.5, 0.5],
            "cluster_factor": [0.5, 0.5],
        }
        df = pd.DataFrame(
            {**base, "predicted_next_rating": [3.0, 7.0]}
        )
        result = scorer.compute_risk_score(df)
        assert result.iloc[0] > result.iloc[1]

    def test_higher_risk_for_higher_deterioration_prob(self, scorer):
        """Higher deterioration probability gives higher risk (all else equal)."""
        base = {
            "predicted_next_rating": [5.0, 5.0],
            "condition_class": ["Fair", "Fair"],
            "aadt": [10000, 10000],
            "survival_hazard_score": [0.5, 0.5],
            "cluster_factor": [0.5, 0.5],
        }
        df = pd.DataFrame(
            {**base, "deterioration_probability": [0.9, 0.1]}
        )
        result = scorer.compute_risk_score(df)
        assert result.iloc[0] > result.iloc[1]

    def test_poor_condition_higher_risk_than_good(self, scorer):
        """Poor condition class results in higher risk than Good (all else equal)."""
        base = {
            "predicted_next_rating": [5.0, 5.0],
            "deterioration_probability": [0.5, 0.5],
            "aadt": [10000, 10000],
            "survival_hazard_score": [0.5, 0.5],
            "cluster_factor": [0.5, 0.5],
        }
        df = pd.DataFrame(
            {**base, "condition_class": ["Poor", "Good"]}
        )
        result = scorer.compute_risk_score(df)
        assert result.iloc[0] > result.iloc[1]

    def test_worst_case_score_near_1(self, scorer):
        """Worst-case bridge (rating=0, prob=1, Poor, max AADT, max hazard, max cluster)."""
        df = pd.DataFrame(
            {
                "predicted_next_rating": [0.0],
                "deterioration_probability": [1.0],
                "condition_class": ["Poor"],
                "aadt": [200_000],
                "survival_hazard_score": [1.0],
                "cluster_factor": [1.0],
            }
        )
        result = scorer.compute_risk_score(df)
        # All components are 1.0 -> score should be 1.0
        assert result.iloc[0] == pytest.approx(1.0, abs=0.01)

    def test_best_case_score_near_0(self, scorer):
        """Best-case bridge (rating=9, prob=0, Good, AADT=0, min hazard, min cluster)."""
        df = pd.DataFrame(
            {
                "predicted_next_rating": [9.0],
                "deterioration_probability": [0.0],
                "condition_class": ["Good"],
                "aadt": [0],
                "survival_hazard_score": [0.0],
                "cluster_factor": [0.0],
            }
        )
        result = scorer.compute_risk_score(df)
        assert result.iloc[0] == pytest.approx(0.0, abs=0.01)

    def test_missing_survival_hazard_uses_default(self, scorer):
        """Uses default 0.5 when survival_hazard_score column is absent."""
        df = pd.DataFrame(
            {
                "predicted_next_rating": [5.0],
                "deterioration_probability": [0.5],
                "condition_class": ["Fair"],
                "aadt": [10000],
                "cluster_factor": [0.5],
            }
        )
        result = scorer.compute_risk_score(df)
        assert len(result) == 1
        assert 0.0 <= result.iloc[0] <= 1.0

    def test_missing_cluster_factor_uses_default(self, scorer):
        """Uses default 0.5 when cluster_factor column is absent."""
        df = pd.DataFrame(
            {
                "predicted_next_rating": [5.0],
                "deterioration_probability": [0.5],
                "condition_class": ["Fair"],
                "aadt": [10000],
                "survival_hazard_score": [0.5],
            }
        )
        result = scorer.compute_risk_score(df)
        assert len(result) == 1
        assert 0.0 <= result.iloc[0] <= 1.0

    def test_current_rating_fallback_for_condition_class(self, scorer):
        """Uses current_rating to derive severity when condition_class is absent."""
        df = pd.DataFrame(
            {
                "predicted_next_rating": [5.0, 5.0, 5.0],
                "deterioration_probability": [0.5, 0.5, 0.5],
                "current_rating": [3.0, 5.5, 8.0],  # Poor, Fair, Good
                "aadt": [10000, 10000, 10000],
                "survival_hazard_score": [0.5, 0.5, 0.5],
                "cluster_factor": [0.5, 0.5, 0.5],
            }
        )
        result = scorer.compute_risk_score(df)
        # Poor (rating=3) should have highest risk, Good (rating=8) lowest
        assert result.iloc[0] > result.iloc[1]
        assert result.iloc[1] > result.iloc[2]

    def test_formula_components_manual_calculation(self, scorer):
        """Verify score matches manual formula calculation."""
        df = pd.DataFrame(
            {
                "predicted_next_rating": [6.0],
                "deterioration_probability": [0.4],
                "condition_class": ["Fair"],
                "aadt": [50000],
                "survival_hazard_score": [0.6],
                "cluster_factor": [0.3],
            }
        )
        result = scorer.compute_risk_score(df)

        # Manual calculation
        rating_risk = (9.0 - 6.0) / 9.0  # 0.3333
        det_prob = 0.4
        severity = 0.5  # Fair
        log_aadt_norm = math.log(50001) / math.log(200001)  # ~0.887
        survival = 0.6
        cluster = 0.3

        expected = (
            0.25 * rating_risk
            + 0.30 * det_prob
            + 0.15 * severity
            + 0.10 * log_aadt_norm
            + 0.10 * survival
            + 0.10 * cluster
        )

        assert result.iloc[0] == pytest.approx(expected, abs=1e-6)


# =============================================================================
# Tests for assign_priority_tier
# =============================================================================


class TestAssignPriorityTier:
    """Tests for RiskScorer.assign_priority_tier()."""

    def test_critical_tier(self, scorer):
        """Scores > 0.80 are Critical."""
        scores = pd.Series([0.85, 0.90, 0.95, 1.0])
        tiers = scorer.assign_priority_tier(scores)
        assert (tiers == "Critical").all()

    def test_high_tier(self, scorer):
        """Scores > 0.60 and <= 0.80 are High."""
        scores = pd.Series([0.61, 0.70, 0.75, 0.80])
        tiers = scorer.assign_priority_tier(scores)
        assert (tiers == "High").all()

    def test_medium_tier(self, scorer):
        """Scores > 0.35 and <= 0.60 are Medium."""
        scores = pd.Series([0.36, 0.45, 0.55, 0.60])
        tiers = scorer.assign_priority_tier(scores)
        assert (tiers == "Medium").all()

    def test_low_tier(self, scorer):
        """Scores <= 0.35 are Low."""
        scores = pd.Series([0.0, 0.10, 0.20, 0.35])
        tiers = scorer.assign_priority_tier(scores)
        assert (tiers == "Low").all()

    def test_boundary_values(self, scorer):
        """Test exact boundary values."""
        # Boundaries: >0.80 Critical, >0.60 High, >0.35 Medium, <=0.35 Low
        scores = pd.Series([0.35, 0.351, 0.60, 0.601, 0.80, 0.801])
        tiers = scorer.assign_priority_tier(scores)
        assert tiers.iloc[0] == "Low"       # 0.35 <= 0.35
        assert tiers.iloc[1] == "Medium"    # 0.351 > 0.35
        assert tiers.iloc[2] == "Medium"    # 0.60 > 0.35 but not > 0.60
        assert tiers.iloc[3] == "High"      # 0.601 > 0.60
        assert tiers.iloc[4] == "High"      # 0.80 > 0.60 but not > 0.80
        assert tiers.iloc[5] == "Critical"  # 0.801 > 0.80

    def test_monotonicity(self, scorer):
        """Higher risk score should get same or more severe tier."""
        scores = pd.Series([0.1, 0.3, 0.5, 0.7, 0.9])
        tiers = scorer.assign_priority_tier(scores)
        tier_order = {"Low": 0, "Medium": 1, "High": 2, "Critical": 3}
        tier_values = tiers.map(tier_order)
        # Should be non-decreasing
        for i in range(len(tier_values) - 1):
            assert tier_values.iloc[i] <= tier_values.iloc[i + 1]

    def test_empty_series(self, scorer):
        """Empty input returns empty output."""
        scores = pd.Series([], dtype=float)
        tiers = scorer.assign_priority_tier(scores)
        assert len(tiers) == 0


# =============================================================================
# Tests for rank_bridges
# =============================================================================


class TestRankBridges:
    """Tests for RiskScorer.rank_bridges()."""

    def test_sorted_descending_by_risk(self, scorer, sample_predictions):
        """Output is sorted by risk_score descending."""
        result = scorer.rank_bridges(sample_predictions)
        risk_scores = result["risk_score"].values
        for i in range(len(risk_scores) - 1):
            assert risk_scores[i] >= risk_scores[i + 1]

    def test_aadt_tiebreaker(self, scorer):
        """When risk scores are equal, higher AADT ranks first."""
        # Create two bridges with identical characteristics except AADT
        df = pd.DataFrame(
            {
                "predicted_next_rating": [5.0, 5.0],
                "deterioration_probability": [0.5, 0.5],
                "condition_class": ["Fair", "Fair"],
                "aadt": [100000, 50000],
                "survival_hazard_score": [0.5, 0.5],
                "cluster_factor": [0.5, 0.5],
                "bridge_id": ["A", "B"],
            }
        )
        result = scorer.rank_bridges(df)
        # Bridge A (AADT=100000) should rank higher (lower rank number)
        a_rank = result.loc[result["bridge_id"] == "A", "risk_rank"].iloc[0]
        b_rank = result.loc[result["bridge_id"] == "B", "risk_rank"].iloc[0]
        assert a_rank < b_rank

    def test_adds_risk_score_column(self, scorer, sample_predictions):
        """Output contains risk_score column."""
        result = scorer.rank_bridges(sample_predictions)
        assert "risk_score" in result.columns

    def test_adds_priority_tier_column(self, scorer, sample_predictions):
        """Output contains priority_tier column."""
        result = scorer.rank_bridges(sample_predictions)
        assert "priority_tier" in result.columns

    def test_adds_risk_rank_column(self, scorer, sample_predictions):
        """Output contains risk_rank column starting at 1."""
        result = scorer.rank_bridges(sample_predictions)
        assert "risk_rank" in result.columns
        assert result["risk_rank"].iloc[0] == 1
        assert result["risk_rank"].iloc[-1] == len(result)

    def test_preserves_original_columns(self, scorer, sample_predictions):
        """All original columns are preserved in output."""
        original_cols = set(sample_predictions.columns)
        result = scorer.rank_bridges(sample_predictions)
        for col in original_cols:
            assert col in result.columns

    def test_single_bridge(self, scorer):
        """Works with a single bridge."""
        df = pd.DataFrame(
            {
                "predicted_next_rating": [5.0],
                "deterioration_probability": [0.5],
                "condition_class": ["Fair"],
                "aadt": [10000],
            }
        )
        result = scorer.rank_bridges(df)
        assert len(result) == 1
        assert result["risk_rank"].iloc[0] == 1


# =============================================================================
# Tests for identify_priority_clusters
# =============================================================================


class TestIdentifyPriorityClusters:
    """Tests for RiskScorer.identify_priority_clusters()."""

    def test_basic_cluster_identification(self, scorer):
        """Identifies clusters with multiple high-risk bridges."""
        df = pd.DataFrame(
            {
                "county": ["Kent", "Kent", "Kent", "Kent", "Sussex", "Sussex"],
                "priority_tier": ["Critical", "High", "High", "Medium", "Low", "Low"],
                "risk_score": [0.85, 0.70, 0.65, 0.45, 0.20, 0.15],
            }
        )
        result = scorer.identify_priority_clusters(df)
        assert "county" in result.columns
        assert "n_high_risk_bridges" in result.columns
        assert "priority_cluster" in result.columns
        # Kent has 3 high-risk (Critical + 2 High) → priority_cluster = True
        kent_row = result[result["county"] == "Kent"]
        assert kent_row["n_high_risk_bridges"].iloc[0] == 3
        assert bool(kent_row["priority_cluster"].iloc[0]) is True
        # Sussex has 0 high-risk → priority_cluster = False
        sussex_row = result[result["county"] == "Sussex"]
        assert sussex_row["n_high_risk_bridges"].iloc[0] == 0
        assert bool(sussex_row["priority_cluster"].iloc[0]) is False

    def test_cluster_stats_columns(self, scorer):
        """Output contains expected statistics columns."""
        df = pd.DataFrame(
            {
                "county": ["A", "A", "B", "B"],
                "priority_tier": ["High", "Low", "Critical", "Medium"],
                "risk_score": [0.70, 0.30, 0.85, 0.50],
            }
        )
        result = scorer.identify_priority_clusters(df)
        expected_cols = [
            "county",
            "n_total_bridges",
            "n_high_risk_bridges",
            "mean_risk_score",
            "max_risk_score",
            "high_risk_proportion",
            "priority_cluster",
        ]
        for col in expected_cols:
            assert col in result.columns

    def test_sorted_by_high_risk_count(self, scorer):
        """Output is sorted by n_high_risk_bridges descending."""
        df = pd.DataFrame(
            {
                "county": ["A", "A", "B", "B", "B", "B", "C"],
                "priority_tier": ["Low", "Low", "High", "High", "High", "Medium", "Critical"],
                "risk_score": [0.20, 0.25, 0.70, 0.65, 0.75, 0.50, 0.90],
            }
        )
        result = scorer.identify_priority_clusters(df)
        counts = result["n_high_risk_bridges"].values
        for i in range(len(counts) - 1):
            assert counts[i] >= counts[i + 1]

    def test_no_county_column_fallback(self, scorer):
        """Falls back gracefully when no county column exists."""
        df = pd.DataFrame(
            {
                "priority_tier": ["High", "Low", "Critical"],
                "risk_score": [0.70, 0.20, 0.90],
            }
        )
        result = scorer.identify_priority_clusters(df)
        # Should still produce a result (single cluster)
        assert len(result) >= 1
        assert "county" in result.columns

    def test_threshold_for_priority_cluster(self, scorer):
        """Cluster needs >= 3 high-risk bridges to be flagged as priority."""
        df = pd.DataFrame(
            {
                "county": ["X", "X", "Y", "Y", "Y"],
                "priority_tier": ["High", "High", "High", "Critical", "High"],
                "risk_score": [0.70, 0.65, 0.75, 0.85, 0.62],
            }
        )
        result = scorer.identify_priority_clusters(df)
        # X has 2 high-risk → not priority
        x_row = result[result["county"] == "X"]
        assert bool(x_row["priority_cluster"].iloc[0]) is False
        # Y has 3 high-risk → priority
        y_row = result[result["county"] == "Y"]
        assert bool(y_row["priority_cluster"].iloc[0]) is True

    def test_high_risk_proportion_calculation(self, scorer):
        """high_risk_proportion is correctly computed."""
        df = pd.DataFrame(
            {
                "county": ["A", "A", "A", "A"],
                "priority_tier": ["Critical", "High", "Medium", "Low"],
                "risk_score": [0.85, 0.70, 0.50, 0.20],
            }
        )
        result = scorer.identify_priority_clusters(df)
        # 2 high-risk out of 4 total = 0.5
        assert result["high_risk_proportion"].iloc[0] == pytest.approx(0.5)


# =============================================================================
# Tests for _rating_to_severity (static helper)
# =============================================================================


class TestRatingToSeverity:
    """Tests for the _rating_to_severity static method."""

    def test_poor_rating(self):
        """Ratings <= 4 are Poor (severity 1.0)."""
        for rating in [0, 1, 2, 3, 4]:
            assert RiskScorer._rating_to_severity(float(rating)) == 1.0

    def test_fair_rating(self):
        """Ratings 5-6 are Fair (severity 0.5)."""
        for rating in [5, 5.5, 6]:
            assert RiskScorer._rating_to_severity(float(rating)) == 0.5

    def test_good_rating(self):
        """Ratings >= 7 are Good (severity 0.0)."""
        for rating in [7, 8, 9]:
            assert RiskScorer._rating_to_severity(float(rating)) == 0.0

    def test_nan_rating(self):
        """NaN rating returns 0.5 (unknown)."""
        assert RiskScorer._rating_to_severity(float("nan")) == 0.5
