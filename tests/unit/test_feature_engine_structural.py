"""Unit tests for FeatureEngine.compute_structural_features().

Tests cover:
- Basic load_ratio computation (operating_rating / inventory_rating)
- Division-by-zero handling (inventory_rating == 0 → NaN)
- NaN inventory_rating produces NaN load_ratio
- NaN operating_rating produces NaN load_ratio
- structural_evaluation encoding to numeric
- Non-numeric structural_evaluation codes (e.g., "N") → NaN
- Missing columns handled gracefully
- Preserves original columns and row count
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


class TestComputeStructuralFeatures:
    """Tests for FeatureEngine.compute_structural_features()."""

    def test_basic_load_ratio_computation(self, engine: FeatureEngine):
        """load_ratio should equal operating_rating / inventory_rating."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-002", "BR-003"],
                "operating_rating": [40.0, 30.0, 50.0],
                "inventory_rating": [20.0, 15.0, 25.0],
                "structural_evaluation": ["7", "5", "3"],
            }
        )

        result = engine.compute_structural_features(df)

        assert "load_ratio" in result.columns
        assert result["load_ratio"].iloc[0] == pytest.approx(2.0)
        assert result["load_ratio"].iloc[1] == pytest.approx(2.0)
        assert result["load_ratio"].iloc[2] == pytest.approx(2.0)

    def test_load_ratio_non_uniform_values(self, engine: FeatureEngine):
        """load_ratio with non-uniform ratios."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-002"],
                "operating_rating": [36.0, 25.0],
                "inventory_rating": [24.0, 20.0],
                "structural_evaluation": ["6", "4"],
            }
        )

        result = engine.compute_structural_features(df)

        assert result["load_ratio"].iloc[0] == pytest.approx(1.5)
        assert result["load_ratio"].iloc[1] == pytest.approx(1.25)

    def test_division_by_zero_inventory_zero(self, engine: FeatureEngine):
        """When inventory_rating is 0, load_ratio should be NaN."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-002", "BR-003"],
                "operating_rating": [40.0, 30.0, 50.0],
                "inventory_rating": [0.0, 15.0, 0.0],
                "structural_evaluation": ["7", "5", "3"],
            }
        )

        result = engine.compute_structural_features(df)

        assert pd.isna(result["load_ratio"].iloc[0])
        assert result["load_ratio"].iloc[1] == pytest.approx(2.0)
        assert pd.isna(result["load_ratio"].iloc[2])

    def test_nan_inventory_rating_produces_nan_load_ratio(self, engine: FeatureEngine):
        """When inventory_rating is NaN, load_ratio should be NaN."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-002", "BR-003"],
                "operating_rating": [40.0, 30.0, 50.0],
                "inventory_rating": [20.0, np.nan, 25.0],
                "structural_evaluation": ["7", "5", "3"],
            }
        )

        result = engine.compute_structural_features(df)

        assert result["load_ratio"].iloc[0] == pytest.approx(2.0)
        assert pd.isna(result["load_ratio"].iloc[1])
        assert result["load_ratio"].iloc[2] == pytest.approx(2.0)

    def test_nan_operating_rating_produces_nan_load_ratio(self, engine: FeatureEngine):
        """When operating_rating is NaN, load_ratio should be NaN."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-002"],
                "operating_rating": [np.nan, 30.0],
                "inventory_rating": [20.0, 15.0],
                "structural_evaluation": ["7", "5"],
            }
        )

        result = engine.compute_structural_features(df)

        assert pd.isna(result["load_ratio"].iloc[0])
        assert result["load_ratio"].iloc[1] == pytest.approx(2.0)

    def test_both_ratings_nan(self, engine: FeatureEngine):
        """When both operating and inventory are NaN, load_ratio is NaN."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001"],
                "operating_rating": [np.nan],
                "inventory_rating": [np.nan],
                "structural_evaluation": ["5"],
            }
        )

        result = engine.compute_structural_features(df)

        assert pd.isna(result["load_ratio"].iloc[0])

    def test_structural_evaluation_numeric_encoding(self, engine: FeatureEngine):
        """Numeric string codes should be converted to float."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-002", "BR-003", "BR-004"],
                "operating_rating": [40.0, 30.0, 50.0, 20.0],
                "inventory_rating": [20.0, 15.0, 25.0, 10.0],
                "structural_evaluation": ["9", "7", "4", "0"],
            }
        )

        result = engine.compute_structural_features(df)

        assert "structural_evaluation_numeric" in result.columns
        assert result["structural_evaluation_numeric"].iloc[0] == 9.0
        assert result["structural_evaluation_numeric"].iloc[1] == 7.0
        assert result["structural_evaluation_numeric"].iloc[2] == 4.0
        assert result["structural_evaluation_numeric"].iloc[3] == 0.0

    def test_structural_evaluation_non_numeric_to_nan(self, engine: FeatureEngine):
        """Non-numeric codes like 'N' should be mapped to NaN."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-002", "BR-003"],
                "operating_rating": [40.0, 30.0, 50.0],
                "inventory_rating": [20.0, 15.0, 25.0],
                "structural_evaluation": ["7", "N", "5"],
            }
        )

        result = engine.compute_structural_features(df)

        assert result["structural_evaluation_numeric"].iloc[0] == 7.0
        assert pd.isna(result["structural_evaluation_numeric"].iloc[1])
        assert result["structural_evaluation_numeric"].iloc[2] == 5.0

    def test_structural_evaluation_nan_input(self, engine: FeatureEngine):
        """NaN structural_evaluation values produce NaN numeric encoding."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-002"],
                "operating_rating": [40.0, 30.0],
                "inventory_rating": [20.0, 15.0],
                "structural_evaluation": [np.nan, "6"],
            }
        )

        result = engine.compute_structural_features(df)

        assert pd.isna(result["structural_evaluation_numeric"].iloc[0])
        assert result["structural_evaluation_numeric"].iloc[1] == 6.0

    def test_missing_operating_rating_column(self, engine: FeatureEngine):
        """If operating_rating column is missing, load_ratio should be all NaN."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-002"],
                "inventory_rating": [20.0, 15.0],
                "structural_evaluation": ["7", "5"],
            }
        )

        result = engine.compute_structural_features(df)

        assert "load_ratio" in result.columns
        assert result["load_ratio"].isna().all()

    def test_missing_inventory_rating_column(self, engine: FeatureEngine):
        """If inventory_rating column is missing, load_ratio should be all NaN."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-002"],
                "operating_rating": [40.0, 30.0],
                "structural_evaluation": ["7", "5"],
            }
        )

        result = engine.compute_structural_features(df)

        assert "load_ratio" in result.columns
        assert result["load_ratio"].isna().all()

    def test_missing_structural_evaluation_column(self, engine: FeatureEngine):
        """If structural_evaluation column is missing, numeric version is all NaN."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-002"],
                "operating_rating": [40.0, 30.0],
                "inventory_rating": [20.0, 15.0],
            }
        )

        result = engine.compute_structural_features(df)

        assert "structural_evaluation_numeric" in result.columns
        assert result["structural_evaluation_numeric"].isna().all()

    def test_preserves_original_columns(self, engine: FeatureEngine):
        """compute_structural_features should not remove any original columns."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001"],
                "operating_rating": [40.0],
                "inventory_rating": [20.0],
                "structural_evaluation": ["7"],
                "extra_column": ["test"],
                "another_col": [123],
            }
        )

        result = engine.compute_structural_features(df)

        for col in df.columns:
            assert col in result.columns, f"Original column {col} should be preserved"

    def test_preserves_row_count(self, engine: FeatureEngine):
        """Output should have the same number of rows as input."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-002", "BR-003", "BR-004"],
                "operating_rating": [40.0, 30.0, 50.0, 20.0],
                "inventory_rating": [20.0, 15.0, 25.0, 10.0],
                "structural_evaluation": ["7", "5", "3", "N"],
            }
        )

        result = engine.compute_structural_features(df)
        assert len(result) == len(df)

    def test_empty_dataframe(self, engine: FeatureEngine):
        """Should handle empty DataFrame gracefully."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": pd.Series([], dtype=str),
                "operating_rating": pd.Series([], dtype=float),
                "inventory_rating": pd.Series([], dtype=float),
                "structural_evaluation": pd.Series([], dtype=str),
            }
        )

        result = engine.compute_structural_features(df)

        assert len(result) == 0
        assert "load_ratio" in result.columns
        assert "structural_evaluation_numeric" in result.columns

    def test_load_ratio_equal_ratings(self, engine: FeatureEngine):
        """When operating equals inventory, load_ratio should be 1.0."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001"],
                "operating_rating": [30.0],
                "inventory_rating": [30.0],
                "structural_evaluation": ["7"],
            }
        )

        result = engine.compute_structural_features(df)

        assert result["load_ratio"].iloc[0] == pytest.approx(1.0)

    def test_operating_rating_zero_with_nonzero_inventory(self, engine: FeatureEngine):
        """operating_rating=0, inventory_rating>0 → load_ratio=0.0 (valid)."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001"],
                "operating_rating": [0.0],
                "inventory_rating": [20.0],
                "structural_evaluation": ["5"],
            }
        )

        result = engine.compute_structural_features(df)

        assert result["load_ratio"].iloc[0] == pytest.approx(0.0)

    def test_no_runtime_warnings_on_division_by_zero(self, engine: FeatureEngine):
        """Division by zero should not produce runtime warnings."""
        import warnings

        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-002"],
                "operating_rating": [40.0, 30.0],
                "inventory_rating": [0.0, 0.0],
                "structural_evaluation": ["7", "5"],
            }
        )

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = engine.compute_structural_features(df)

        assert result["load_ratio"].isna().all()
