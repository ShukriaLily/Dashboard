"""Unit tests for FeatureEngine.compute_rate_of_change().

Tests cover:
- Basic 3-inspection bridge (N-1 valid deltas + 1 default)
- Single-inspection bridge (only default, no deltas)
- Multiple bridges with different inspection counts
- NaN handling in source columns
- Config-driven column selection
- First observation always gets 0.0 default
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


class TestComputeRateOfChange:
    """Tests for FeatureEngine.compute_rate_of_change()."""

    def test_three_inspection_bridge_produces_two_valid_deltas(self, engine: FeatureEngine):
        """A bridge with 3 inspections should have 2 valid deltas and 1 default."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-001", "BR-001"],
                "inspection_sequence": [1, 2, 3],
                "deck_condition": [7.0, 6.0, 5.0],
                "superstructure_condition": [8.0, 7.0, 7.0],
                "substructure_condition": [6.0, 6.0, 5.0],
                "lowest_applicable_rating": [6.0, 6.0, 5.0],
            }
        )

        result = engine.compute_rate_of_change(df)

        # First observation: default 0.0
        assert result.loc[result["inspection_sequence"] == 1, "deck_condition_roc"].iloc[0] == 0.0

        # Second observation: 6 - 7 = -1
        assert result.loc[result["inspection_sequence"] == 2, "deck_condition_roc"].iloc[0] == -1.0

        # Third observation: 5 - 6 = -1
        assert result.loc[result["inspection_sequence"] == 3, "deck_condition_roc"].iloc[0] == -1.0

    def test_first_observation_gets_zero_default(self, engine: FeatureEngine):
        """The first observation for every bridge should get 0.0 as the rate of change."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-001", "BR-002", "BR-002"],
                "inspection_sequence": [1, 2, 1, 2],
                "deck_condition": [7.0, 6.0, 8.0, 7.0],
                "superstructure_condition": [7.0, 7.0, 6.0, 5.0],
                "substructure_condition": [6.0, 5.0, 7.0, 7.0],
                "lowest_applicable_rating": [6.0, 5.0, 6.0, 5.0],
            }
        )

        result = engine.compute_rate_of_change(df)

        # All rate-of-change columns for first observations should be 0.0
        for col in ["deck_condition_roc", "superstructure_condition_roc",
                    "substructure_condition_roc", "lowest_applicable_rating_roc"]:
            first_obs = result.groupby("challenge_bridge_id").first()
            assert (first_obs[col] == 0.0).all(), (
                f"First observation for column {col} should be 0.0"
            )

    def test_single_inspection_bridge_only_default(self, engine: FeatureEngine):
        """A bridge with only 1 inspection should have only default 0.0 values."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-SINGLE"],
                "inspection_sequence": [1],
                "deck_condition": [7.0],
                "superstructure_condition": [8.0],
                "substructure_condition": [6.0],
                "lowest_applicable_rating": [6.0],
            }
        )

        result = engine.compute_rate_of_change(df)

        assert result["deck_condition_roc"].iloc[0] == 0.0
        assert result["superstructure_condition_roc"].iloc[0] == 0.0
        assert result["substructure_condition_roc"].iloc[0] == 0.0
        assert result["lowest_applicable_rating_roc"].iloc[0] == 0.0

    def test_multiple_bridges_independent_deltas(self, engine: FeatureEngine):
        """Rate-of-change computation should be independent per bridge."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-A", "BR-A", "BR-B", "BR-B", "BR-B"],
                "inspection_sequence": [1, 2, 1, 2, 3],
                "deck_condition": [9.0, 8.0, 5.0, 4.0, 3.0],
                "superstructure_condition": [9.0, 9.0, 6.0, 5.0, 4.0],
                "substructure_condition": [8.0, 7.0, 7.0, 6.0, 6.0],
                "lowest_applicable_rating": [8.0, 7.0, 5.0, 4.0, 3.0],
            }
        )

        result = engine.compute_rate_of_change(df)

        # BR-A: seq=1 -> 0.0, seq=2 -> 8-9=-1
        br_a = result[result["challenge_bridge_id"] == "BR-A"].sort_values("inspection_sequence")
        assert br_a["deck_condition_roc"].iloc[0] == 0.0
        assert br_a["deck_condition_roc"].iloc[1] == -1.0

        # BR-B: seq=1 -> 0.0, seq=2 -> 4-5=-1, seq=3 -> 3-4=-1
        br_b = result[result["challenge_bridge_id"] == "BR-B"].sort_values("inspection_sequence")
        assert br_b["deck_condition_roc"].iloc[0] == 0.0
        assert br_b["deck_condition_roc"].iloc[1] == -1.0
        assert br_b["deck_condition_roc"].iloc[2] == -1.0

    def test_nan_in_source_produces_nan_delta(self, engine: FeatureEngine):
        """If a source rating is NaN, the delta should be NaN (not 0.0)."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-001", "BR-001"],
                "inspection_sequence": [1, 2, 3],
                "deck_condition": [7.0, np.nan, 5.0],
                "superstructure_condition": [8.0, 7.0, 7.0],
                "substructure_condition": [6.0, 6.0, np.nan],
                "lowest_applicable_rating": [6.0, 6.0, 5.0],
            }
        )

        result = engine.compute_rate_of_change(df)
        result = result.sort_values("inspection_sequence").reset_index(drop=True)

        # deck_condition: [7, NaN, 5] -> diffs: [0.0, NaN-7=NaN, 5-NaN=NaN]
        assert result["deck_condition_roc"].iloc[0] == 0.0
        assert pd.isna(result["deck_condition_roc"].iloc[1])
        assert pd.isna(result["deck_condition_roc"].iloc[2])

        # substructure: [6, 6, NaN] -> diffs: [0.0, 0.0, NaN-6=NaN]
        assert result["substructure_condition_roc"].iloc[0] == 0.0
        assert result["substructure_condition_roc"].iloc[1] == 0.0
        assert pd.isna(result["substructure_condition_roc"].iloc[2])

    def test_positive_delta_when_condition_improves(self, engine: FeatureEngine):
        """When condition rating increases, delta should be positive."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-001"],
                "inspection_sequence": [1, 2],
                "deck_condition": [5.0, 7.0],
                "superstructure_condition": [6.0, 8.0],
                "substructure_condition": [4.0, 6.0],
                "lowest_applicable_rating": [4.0, 6.0],
            }
        )

        result = engine.compute_rate_of_change(df)
        result = result.sort_values("inspection_sequence").reset_index(drop=True)

        # Improvement: current - previous = positive
        assert result["deck_condition_roc"].iloc[1] == 2.0
        assert result["superstructure_condition_roc"].iloc[1] == 2.0
        assert result["substructure_condition_roc"].iloc[1] == 2.0
        assert result["lowest_applicable_rating_roc"].iloc[1] == 2.0

    def test_output_columns_named_correctly(self, engine: FeatureEngine):
        """Output should have _roc suffix columns for each configured column."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-001"],
                "inspection_sequence": [1, 2],
                "deck_condition": [7.0, 6.0],
                "superstructure_condition": [8.0, 7.0],
                "substructure_condition": [6.0, 5.0],
                "lowest_applicable_rating": [6.0, 5.0],
            }
        )

        result = engine.compute_rate_of_change(df)

        expected_roc_columns = [
            "deck_condition_roc",
            "superstructure_condition_roc",
            "substructure_condition_roc",
            "lowest_applicable_rating_roc",
        ]
        for col in expected_roc_columns:
            assert col in result.columns, f"Expected column {col} in output"

    def test_preserves_original_columns(self, engine: FeatureEngine):
        """compute_rate_of_change should not remove any original columns."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-001"],
                "inspection_sequence": [1, 2],
                "deck_condition": [7.0, 6.0],
                "superstructure_condition": [8.0, 7.0],
                "substructure_condition": [6.0, 5.0],
                "lowest_applicable_rating": [6.0, 5.0],
                "extra_column": ["a", "b"],
            }
        )

        result = engine.compute_rate_of_change(df)

        for col in df.columns:
            assert col in result.columns, f"Original column {col} should be preserved"

    def test_preserves_row_count(self, engine: FeatureEngine):
        """Output should have the same number of rows as input."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-A", "BR-A", "BR-B", "BR-B", "BR-B"],
                "inspection_sequence": [1, 2, 1, 2, 3],
                "deck_condition": [7.0, 6.0, 5.0, 4.0, 3.0],
                "superstructure_condition": [8.0, 7.0, 6.0, 5.0, 4.0],
                "substructure_condition": [7.0, 6.0, 7.0, 6.0, 5.0],
                "lowest_applicable_rating": [7.0, 6.0, 5.0, 4.0, 3.0],
            }
        )

        result = engine.compute_rate_of_change(df)
        assert len(result) == len(df)

    def test_unsorted_input_handled_correctly(self, engine: FeatureEngine):
        """Input that is not sorted by bridge/sequence should still produce correct deltas."""
        # Provide data out of order
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-002", "BR-001", "BR-002"],
                "inspection_sequence": [2, 1, 1, 2],
                "deck_condition": [6.0, 8.0, 7.0, 7.0],
                "superstructure_condition": [7.0, 6.0, 8.0, 5.0],
                "substructure_condition": [5.0, 7.0, 6.0, 7.0],
                "lowest_applicable_rating": [5.0, 6.0, 6.0, 5.0],
            }
        )

        result = engine.compute_rate_of_change(df)

        # BR-001: sorted seq [1,2], deck [7,6] -> roc [0, -1]
        br1 = result[result["challenge_bridge_id"] == "BR-001"].sort_values(
            "inspection_sequence"
        )
        assert br1["deck_condition_roc"].iloc[0] == 0.0
        assert br1["deck_condition_roc"].iloc[1] == -1.0

        # BR-002: sorted seq [1,2], deck [8,7] -> roc [0, -1]
        br2 = result[result["challenge_bridge_id"] == "BR-002"].sort_values(
            "inspection_sequence"
        )
        assert br2["deck_condition_roc"].iloc[0] == 0.0
        assert br2["deck_condition_roc"].iloc[1] == -1.0

    def test_custom_config_columns(self):
        """Rate-of-change should only compute for columns specified in config."""
        config = FeatureConfig(
            rate_of_change_columns=["deck_condition", "lowest_applicable_rating"]
        )
        engine = FeatureEngine(config)

        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-001"],
                "inspection_sequence": [1, 2],
                "deck_condition": [7.0, 6.0],
                "superstructure_condition": [8.0, 7.0],
                "substructure_condition": [6.0, 5.0],
                "lowest_applicable_rating": [6.0, 5.0],
            }
        )

        result = engine.compute_rate_of_change(df)

        # Only configured columns get _roc
        assert "deck_condition_roc" in result.columns
        assert "lowest_applicable_rating_roc" in result.columns
        # Not configured -> no _roc column
        assert "superstructure_condition_roc" not in result.columns
        assert "substructure_condition_roc" not in result.columns

    def test_missing_source_column_creates_zero_roc(self):
        """If a configured roc column doesn't exist in df, result is all zeros."""
        config = FeatureConfig(
            rate_of_change_columns=["deck_condition", "nonexistent_column"]
        )
        engine = FeatureEngine(config)

        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-001"],
                "inspection_sequence": [1, 2],
                "deck_condition": [7.0, 6.0],
            }
        )

        result = engine.compute_rate_of_change(df)

        assert "nonexistent_column_roc" in result.columns
        assert (result["nonexistent_column_roc"] == 0.0).all()

    def test_n_minus_1_valid_deltas_property(self, engine: FeatureEngine):
        """For N inspections, should produce exactly N-1 valid (non-default) deltas.

        This tests the core property from the design: for any bridge with N
        inspections (N>=2), produce N-1 valid rate-of-change values and 1 default.
        """
        # 5 inspections -> 4 valid deltas + 1 default (0.0) for first obs
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001"] * 5,
                "inspection_sequence": [1, 2, 3, 4, 5],
                "deck_condition": [9.0, 8.0, 7.0, 6.0, 5.0],
                "superstructure_condition": [9.0, 9.0, 8.0, 8.0, 7.0],
                "substructure_condition": [8.0, 8.0, 7.0, 7.0, 6.0],
                "lowest_applicable_rating": [8.0, 8.0, 7.0, 6.0, 5.0],
            }
        )

        result = engine.compute_rate_of_change(df)
        result = result.sort_values("inspection_sequence").reset_index(drop=True)

        # For deck_condition_roc:
        # First obs should be 0.0 (default)
        assert result["deck_condition_roc"].iloc[0] == 0.0

        # Remaining 4 should be valid deltas (not NaN, not artificially 0)
        valid_deltas = result["deck_condition_roc"].iloc[1:]
        assert valid_deltas.notna().all()
        # Each should be -1.0 (monotone decrease)
        assert (valid_deltas == -1.0).all()

    def test_load_config_from_yaml(self, tmp_path):
        """FeatureConfig.from_yaml should correctly parse the config file."""
        yaml_content = """
default_months_since_previous: 24.0
feature_toggles:
  rate_of_change: true
  age_features: false
rate_of_change_columns:
  - deck_condition
  - superstructure_condition
interaction_features:
  - name: "condition_x_age"
    col_a: "lowest_applicable_rating"
    col_b: "bridge_age"
geographic_clusters:
  group_by:
    - county
  deterioration_threshold: 5
  cluster_stats:
    - mean_rating
"""
        config_file = tmp_path / "features.yaml"
        config_file.write_text(yaml_content)

        config = FeatureConfig.from_yaml(config_file)

        assert config.default_months_since_previous == 24.0
        assert config.feature_toggles["rate_of_change"] is True
        assert config.feature_toggles["age_features"] is False
        assert config.rate_of_change_columns == ["deck_condition", "superstructure_condition"]
        assert len(config.interaction_features) == 1
        assert config.interaction_features[0].name == "condition_x_age"
        assert config.geographic_clusters.group_by == ["county"]
        assert config.geographic_clusters.deterioration_threshold == 5
