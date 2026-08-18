"""Unit tests for FeatureEngine.compute_age_features().

Tests cover:
- Basic bridge_age computation (snapshot_year - year_built)
- Fallback to bridge_year_built column when year_built is absent
- NaN handling for missing year_built or snapshot_year
- months_since_first_inspection presence verification
- Edge cases: missing columns, all-NaN columns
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


class TestComputeAgeFeatures:
    """Tests for FeatureEngine.compute_age_features()."""

    def test_basic_bridge_age_computation(self, engine: FeatureEngine):
        """bridge_age should equal snapshot_year - year_built."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-002", "BR-003"],
                "snapshot_year": [2024, 2024, 2022],
                "year_built": [1990, 2000, 1980],
                "months_since_first_inspection": [48.0, 24.0, 72.0],
            }
        )

        result = engine.compute_age_features(df)

        assert "bridge_age" in result.columns
        assert result["bridge_age"].iloc[0] == 34  # 2024 - 1990
        assert result["bridge_age"].iloc[1] == 24  # 2024 - 2000
        assert result["bridge_age"].iloc[2] == 42  # 2022 - 1980

    def test_uses_bridge_year_built_fallback(self, engine: FeatureEngine):
        """When year_built is missing but bridge_year_built is present, use it."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-002"],
                "snapshot_year": [2024, 2024],
                "bridge_year_built": [1995, 2005],
                "months_since_first_inspection": [48.0, 24.0],
            }
        )

        result = engine.compute_age_features(df)

        assert "bridge_age" in result.columns
        assert result["bridge_age"].iloc[0] == 29  # 2024 - 1995
        assert result["bridge_age"].iloc[1] == 19  # 2024 - 2005

    def test_prefers_year_built_over_bridge_year_built(self, engine: FeatureEngine):
        """When both year_built and bridge_year_built exist, prefer year_built."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001"],
                "snapshot_year": [2024],
                "year_built": [1990],
                "bridge_year_built": [1985],  # should be ignored
                "months_since_first_inspection": [48.0],
            }
        )

        result = engine.compute_age_features(df)

        # Should use year_built (1990), not bridge_year_built (1985)
        assert result["bridge_age"].iloc[0] == 34  # 2024 - 1990

    def test_nan_year_built_produces_nan_bridge_age(self, engine: FeatureEngine):
        """If year_built is NaN for a row, bridge_age should be NaN."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-002", "BR-003"],
                "snapshot_year": [2024, 2024, 2024],
                "year_built": [1990, np.nan, 2000],
                "months_since_first_inspection": [48.0, 24.0, 12.0],
            }
        )

        result = engine.compute_age_features(df)

        assert result["bridge_age"].iloc[0] == 34
        assert pd.isna(result["bridge_age"].iloc[1])
        assert result["bridge_age"].iloc[2] == 24

    def test_nan_snapshot_year_produces_nan_bridge_age(self, engine: FeatureEngine):
        """If snapshot_year is NaN for a row, bridge_age should be NaN."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-002"],
                "snapshot_year": [np.nan, 2024],
                "year_built": [1990, 2000],
                "months_since_first_inspection": [48.0, 24.0],
            }
        )

        result = engine.compute_age_features(df)

        assert pd.isna(result["bridge_age"].iloc[0])
        assert result["bridge_age"].iloc[1] == 24

    def test_no_year_built_columns_sets_all_nan(self, engine: FeatureEngine):
        """If neither year_built nor bridge_year_built exists, bridge_age is all NaN."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-002"],
                "snapshot_year": [2024, 2024],
                "months_since_first_inspection": [48.0, 24.0],
            }
        )

        result = engine.compute_age_features(df)

        assert "bridge_age" in result.columns
        assert result["bridge_age"].isna().all()

    def test_no_snapshot_year_column_sets_all_nan(self, engine: FeatureEngine):
        """If snapshot_year column is missing entirely, bridge_age is all NaN."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-002"],
                "year_built": [1990, 2000],
                "months_since_first_inspection": [48.0, 24.0],
            }
        )

        result = engine.compute_age_features(df)

        assert "bridge_age" in result.columns
        assert result["bridge_age"].isna().all()

    def test_months_since_first_inspection_preserved(self, engine: FeatureEngine):
        """months_since_first_inspection should remain untouched in the output."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-002"],
                "snapshot_year": [2024, 2024],
                "year_built": [1990, 2000],
                "months_since_first_inspection": [48.0, 24.0],
            }
        )

        result = engine.compute_age_features(df)

        assert "months_since_first_inspection" in result.columns
        assert result["months_since_first_inspection"].iloc[0] == 48.0
        assert result["months_since_first_inspection"].iloc[1] == 24.0

    def test_missing_months_since_first_inspection_no_error(self, engine: FeatureEngine):
        """If months_since_first_inspection is absent, no error is raised."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-002"],
                "snapshot_year": [2024, 2024],
                "year_built": [1990, 2000],
            }
        )

        # Should not raise — just logs a warning
        result = engine.compute_age_features(df)

        assert "bridge_age" in result.columns
        assert result["bridge_age"].iloc[0] == 34
        assert result["bridge_age"].iloc[1] == 24

    def test_preserves_original_columns(self, engine: FeatureEngine):
        """compute_age_features should not remove any original columns."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001"],
                "snapshot_year": [2024],
                "year_built": [1990],
                "months_since_first_inspection": [48.0],
                "extra_column": ["test"],
            }
        )

        result = engine.compute_age_features(df)

        for col in df.columns:
            assert col in result.columns, f"Original column {col} should be preserved"

    def test_preserves_row_count(self, engine: FeatureEngine):
        """Output should have the same number of rows as input."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-002", "BR-003", "BR-004"],
                "snapshot_year": [2024, 2024, 2022, 2020],
                "year_built": [1990, 2000, 1985, 1970],
                "months_since_first_inspection": [48.0, 24.0, 72.0, 96.0],
            }
        )

        result = engine.compute_age_features(df)
        assert len(result) == len(df)

    def test_zero_year_built_still_computes(self, engine: FeatureEngine):
        """year_built=0 or unreasonable values should still compute (downstream handles)."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001"],
                "snapshot_year": [2024],
                "year_built": [0],
                "months_since_first_inspection": [48.0],
            }
        )

        result = engine.compute_age_features(df)

        # 2024 - 0 = 2024 (unreasonable but computed)
        assert result["bridge_age"].iloc[0] == 2024

    def test_integer_types_handled(self, engine: FeatureEngine):
        """Should work with Int64 nullable integer types (from pandas)."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR-001", "BR-002"],
                "snapshot_year": pd.array([2024, 2024], dtype="Int64"),
                "year_built": pd.array([1990, pd.NA], dtype="Int64"),
                "months_since_first_inspection": [48.0, 24.0],
            }
        )

        result = engine.compute_age_features(df)

        assert result["bridge_age"].iloc[0] == 34
        assert pd.isna(result["bridge_age"].iloc[1])
