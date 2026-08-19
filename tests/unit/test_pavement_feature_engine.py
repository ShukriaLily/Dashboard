"""Unit tests for PavementFeatureEngine condition and trend features.

Tests cover:
- IRI condition classification boundaries: 94 -> Good, 95 -> Fair, 170 -> Fair, 171 -> Poor
- distance_to_poor computation
- near_poor flag (0 < distance_to_poor <= 15)
- iri_extreme_flag for values outside [0, 400]
- Trend features: iri_change_prev, iri_change_per_month, iri_change_per_month_mean
- First observation in segment: trend features are pd.NA, n_prior_measurements = 0
- PavementFeatureConfig.from_schema loading from pavement_dashboard_schema.json

Requirements: 2.1, 2.2, 2.3, 2.4, 2.5, 2.6
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.pavement.feature_engine import PavementFeatureConfig, PavementFeatureEngine


@pytest.fixture
def config() -> PavementFeatureConfig:
    """Create a default PavementFeatureConfig."""
    return PavementFeatureConfig()


@pytest.fixture
def engine(config: PavementFeatureConfig) -> PavementFeatureEngine:
    """Create a PavementFeatureEngine with default config."""
    return PavementFeatureEngine(config)


# =============================================================================
# PavementFeatureConfig tests
# =============================================================================


class TestPavementFeatureConfig:
    """Tests for PavementFeatureConfig."""

    def test_default_thresholds(self):
        """Default thresholds match schema values."""
        cfg = PavementFeatureConfig()
        assert cfg.iri_good_below == 95.0
        assert cfg.iri_poor_above == 170.0
        assert cfg.iri_extreme_low == 0.0
        assert cfg.iri_extreme_high == 400.0
        assert cfg.near_poor_window == 15.0

    def test_default_feature_toggles(self):
        """Default feature toggles are all True."""
        cfg = PavementFeatureConfig()
        assert cfg.feature_toggles["condition_class"] is True
        assert cfg.feature_toggles["trend_features"] is True
        assert cfg.feature_toggles["distress_features"] is True
        assert cfg.feature_toggles["context_features"] is True
        assert cfg.feature_toggles["interaction_features"] is True

    def test_from_schema(self, tmp_path: Path):
        """from_schema reads iri_thresholds from a schema JSON file."""
        schema = {
            "iri_thresholds": {
                "good": "<95",
                "fair": "95-170",
                "poor": ">170",
            }
        }
        schema_path = tmp_path / "schema.json"
        schema_path.write_text(json.dumps(schema))

        cfg = PavementFeatureConfig.from_schema(schema_path)
        assert cfg.iri_good_below == 95.0
        assert cfg.iri_poor_above == 170.0

    def test_from_yaml(self, tmp_path: Path):
        """from_yaml reads configuration from a YAML file."""
        yaml_content = "iri_good_below: 100.0\niri_poor_above: 180.0\n"
        yaml_path = tmp_path / "config.yaml"
        yaml_path.write_text(yaml_content)

        cfg = PavementFeatureConfig.from_yaml(yaml_path)
        assert cfg.iri_good_below == 100.0
        assert cfg.iri_poor_above == 180.0


# =============================================================================
# Condition feature tests
# =============================================================================


class TestComputeConditionFeatures:
    """Tests for PavementFeatureEngine.compute_condition_features()."""

    def test_iri_94_is_good(self, engine: PavementFeatureEngine):
        """IRI 94 should classify as Good (below 95)."""
        df = pd.DataFrame({"iri": [94.0]})
        result = engine.compute_condition_features(df)
        assert result["current_condition"].iloc[0] == "Good"
        assert result["current_condition_ord"].iloc[0] == 0

    def test_iri_95_is_fair(self, engine: PavementFeatureEngine):
        """IRI 95 should classify as Fair (95-170 inclusive)."""
        df = pd.DataFrame({"iri": [95.0]})
        result = engine.compute_condition_features(df)
        assert result["current_condition"].iloc[0] == "Fair"
        assert result["current_condition_ord"].iloc[0] == 1

    def test_iri_170_is_fair(self, engine: PavementFeatureEngine):
        """IRI 170 should classify as Fair (95-170 inclusive)."""
        df = pd.DataFrame({"iri": [170.0]})
        result = engine.compute_condition_features(df)
        assert result["current_condition"].iloc[0] == "Fair"
        assert result["current_condition_ord"].iloc[0] == 1

    def test_iri_171_is_poor(self, engine: PavementFeatureEngine):
        """IRI 171 should classify as Poor (above 170)."""
        df = pd.DataFrame({"iri": [171.0]})
        result = engine.compute_condition_features(df)
        assert result["current_condition"].iloc[0] == "Poor"
        assert result["current_condition_ord"].iloc[0] == 2

    def test_current_iri_derived_from_iri(self, engine: PavementFeatureEngine):
        """current_iri should equal the iri column value."""
        df = pd.DataFrame({"iri": [123.4]})
        result = engine.compute_condition_features(df)
        assert result["current_iri"].iloc[0] == 123.4

    def test_distance_to_poor(self, engine: PavementFeatureEngine):
        """distance_to_poor = 170 - current_iri."""
        df = pd.DataFrame({"iri": [100.0, 170.0, 200.0]})
        result = engine.compute_condition_features(df)
        assert result["distance_to_poor"].iloc[0] == 70.0
        assert result["distance_to_poor"].iloc[1] == 0.0
        assert result["distance_to_poor"].iloc[2] == -30.0

    def test_near_poor_true_when_in_window(self, engine: PavementFeatureEngine):
        """near_poor is True when 0 < distance_to_poor <= 15."""
        # distance_to_poor = 170 - 160 = 10 -> near_poor = True
        df = pd.DataFrame({"iri": [160.0]})
        result = engine.compute_condition_features(df)
        assert bool(result["near_poor"].iloc[0]) is True

    def test_near_poor_false_when_exactly_zero(self, engine: PavementFeatureEngine):
        """near_poor is False when distance_to_poor == 0."""
        df = pd.DataFrame({"iri": [170.0]})
        result = engine.compute_condition_features(df)
        assert bool(result["near_poor"].iloc[0]) is False

    def test_near_poor_false_when_far(self, engine: PavementFeatureEngine):
        """near_poor is False when distance_to_poor > 15."""
        df = pd.DataFrame({"iri": [100.0]})
        result = engine.compute_condition_features(df)
        assert bool(result["near_poor"].iloc[0]) is False

    def test_near_poor_boundary_at_15(self, engine: PavementFeatureEngine):
        """near_poor is True when distance_to_poor == 15 (IRI = 155)."""
        df = pd.DataFrame({"iri": [155.0]})
        result = engine.compute_condition_features(df)
        assert result["distance_to_poor"].iloc[0] == 15.0
        assert bool(result["near_poor"].iloc[0]) is True

    def test_iri_extreme_flag_above_400(self, engine: PavementFeatureEngine):
        """IRI above 400 is flagged as extreme."""
        df = pd.DataFrame({"iri": [401.0]})
        result = engine.compute_condition_features(df)
        assert bool(result["iri_extreme_flag"].iloc[0]) is True

    def test_iri_extreme_flag_below_zero(self, engine: PavementFeatureEngine):
        """IRI below 0 is flagged as extreme."""
        df = pd.DataFrame({"iri": [-1.0]})
        result = engine.compute_condition_features(df)
        assert bool(result["iri_extreme_flag"].iloc[0]) is True

    def test_iri_extreme_flag_normal_range(self, engine: PavementFeatureEngine):
        """IRI within [0, 400] is not flagged."""
        df = pd.DataFrame({"iri": [0.0, 200.0, 400.0]})
        result = engine.compute_condition_features(df)
        assert not result["iri_extreme_flag"].any()

    def test_extreme_observations_retained(self, engine: PavementFeatureEngine):
        """Extreme IRI observations are retained (not dropped)."""
        df = pd.DataFrame({"iri": [50.0, 500.0, 100.0]})
        result = engine.compute_condition_features(df)
        assert len(result) == 3


# =============================================================================
# Trend feature tests
# =============================================================================


class TestComputeTrendFeatures:
    """Tests for PavementFeatureEngine.compute_trend_features()."""

    def _make_two_row_segment(self) -> pd.DataFrame:
        """Create a simple two-row segment for testing."""
        return pd.DataFrame({
            "challenge_segment_id": ["SEG-001", "SEG-001"],
            "measurement_sequence": [1, 2],
            "current_iri": [100.0, 120.0],
            "months_since_previous_measurement": [pd.NA, 12.0],
        })

    def test_first_observation_trend_features_are_na(self, engine: PavementFeatureEngine):
        """First observation of a segment has pd.NA trend features."""
        df = self._make_two_row_segment()
        result = engine.compute_trend_features(df)

        first_row = result[result["measurement_sequence"] == 1].iloc[0]
        assert pd.isna(first_row["iri_change_prev"])
        assert pd.isna(first_row["iri_change_per_month"])
        assert pd.isna(first_row["iri_change_per_month_mean"])

    def test_first_observation_n_prior_is_zero(self, engine: PavementFeatureEngine):
        """First observation of a segment has n_prior_measurements = 0."""
        df = self._make_two_row_segment()
        result = engine.compute_trend_features(df)

        first_row = result[result["measurement_sequence"] == 1].iloc[0]
        assert first_row["n_prior_measurements"] == 0

    def test_second_observation_has_valid_trend(self, engine: PavementFeatureEngine):
        """Second observation has computed trend features."""
        df = self._make_two_row_segment()
        result = engine.compute_trend_features(df)

        second_row = result[result["measurement_sequence"] == 2].iloc[0]
        # iri_change_prev = 120 - 100 = 20
        assert second_row["iri_change_prev"] == 20.0
        # iri_change_per_month = 20 / 12 ≈ 1.6667
        assert abs(second_row["iri_change_per_month"] - 20.0 / 12.0) < 1e-6
        # n_prior_measurements = 1
        assert second_row["n_prior_measurements"] == 1

    def test_expanding_mean_accumulates(self, engine: PavementFeatureEngine):
        """iri_change_per_month_mean is expanding mean over segment history."""
        df = pd.DataFrame({
            "challenge_segment_id": ["SEG-001"] * 3,
            "measurement_sequence": [1, 2, 3],
            "current_iri": [100.0, 112.0, 136.0],
            "months_since_previous_measurement": [pd.NA, 12.0, 6.0],
        })
        result = engine.compute_trend_features(df)

        # Row 1 (seq=1): all NaN
        assert pd.isna(result.iloc[0]["iri_change_per_month_mean"])

        # Row 2 (seq=2): change_per_month = 12/12 = 1.0, mean = 1.0
        # (expanding mean over [NaN, 1.0] -> mean of [1.0] = 1.0 since NaN is skipped)
        assert abs(result.iloc[1]["iri_change_per_month_mean"] - 1.0) < 1e-6

        # Row 3 (seq=3): change_per_month = 24/6 = 4.0, mean = (1.0+4.0)/2 = 2.5
        assert abs(result.iloc[2]["iri_change_per_month_mean"] - 2.5) < 1e-6

    def test_multiple_segments_independent(self, engine: PavementFeatureEngine):
        """Trend features are computed independently per segment."""
        df = pd.DataFrame({
            "challenge_segment_id": ["SEG-A", "SEG-A", "SEG-B", "SEG-B"],
            "measurement_sequence": [1, 2, 1, 2],
            "current_iri": [100.0, 110.0, 200.0, 220.0],
            "months_since_previous_measurement": [pd.NA, 6.0, pd.NA, 12.0],
        })
        result = engine.compute_trend_features(df)

        # SEG-A first row
        seg_a = result[result["challenge_segment_id"] == "SEG-A"]
        assert pd.isna(seg_a.iloc[0]["iri_change_prev"])
        assert seg_a.iloc[0]["n_prior_measurements"] == 0

        # SEG-A second row: change = 10, per_month = 10/6
        assert seg_a.iloc[1]["iri_change_prev"] == 10.0
        assert seg_a.iloc[1]["n_prior_measurements"] == 1

        # SEG-B first row
        seg_b = result[result["challenge_segment_id"] == "SEG-B"]
        assert pd.isna(seg_b.iloc[0]["iri_change_prev"])
        assert seg_b.iloc[0]["n_prior_measurements"] == 0

        # SEG-B second row: change = 20, per_month = 20/12
        assert seg_b.iloc[1]["iri_change_prev"] == 20.0
        assert seg_b.iloc[1]["n_prior_measurements"] == 1

    def test_sort_order_ascending(self, engine: PavementFeatureEngine):
        """Output is sorted by segment_id then measurement_sequence ascending."""
        # Input in wrong order
        df = pd.DataFrame({
            "challenge_segment_id": ["SEG-B", "SEG-A", "SEG-A", "SEG-B"],
            "measurement_sequence": [2, 2, 1, 1],
            "current_iri": [220.0, 110.0, 100.0, 200.0],
            "months_since_previous_measurement": [12.0, 6.0, pd.NA, pd.NA],
        })
        result = engine.compute_trend_features(df)

        # Should be sorted: SEG-A seq 1, SEG-A seq 2, SEG-B seq 1, SEG-B seq 2
        assert result.iloc[0]["challenge_segment_id"] == "SEG-A"
        assert result.iloc[0]["measurement_sequence"] == 1
        assert result.iloc[1]["challenge_segment_id"] == "SEG-A"
        assert result.iloc[1]["measurement_sequence"] == 2
        assert result.iloc[2]["challenge_segment_id"] == "SEG-B"
        assert result.iloc[2]["measurement_sequence"] == 1
        assert result.iloc[3]["challenge_segment_id"] == "SEG-B"
        assert result.iloc[3]["measurement_sequence"] == 2

    def test_no_imputation_of_na(self, engine: PavementFeatureEngine):
        """Per D2, NaN trend features are preserved — no imputation."""
        df = self._make_two_row_segment()
        result = engine.compute_trend_features(df)

        # First row must have actual NA, not 0 or any other fill value
        first_row = result.iloc[0]
        assert pd.isna(first_row["iri_change_prev"])
        assert pd.isna(first_row["iri_change_per_month"])
        # Confirm it's not zero (it's NA)
        assert first_row["iri_change_prev"] is pd.NA or pd.isna(first_row["iri_change_prev"])
