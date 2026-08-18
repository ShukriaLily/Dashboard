"""Unit tests for DataCleaner.validate_ratings()."""

import pandas as pd
import pytest

from src.data_cleaner import CleaningConfig, DataCleaner


@pytest.fixture
def cleaner_flag():
    """DataCleaner with 'flag' strategy."""
    config = CleaningConfig(invalid_rating_strategy="flag")
    return DataCleaner(config)


@pytest.fixture
def cleaner_exclude():
    """DataCleaner with 'exclude' strategy."""
    config = CleaningConfig(invalid_rating_strategy="exclude")
    return DataCleaner(config)


@pytest.fixture
def cleaner_impute():
    """DataCleaner with 'impute' strategy."""
    config = CleaningConfig(invalid_rating_strategy="impute")
    return DataCleaner(config)


@pytest.fixture
def sample_df():
    """DataFrame with a mix of valid, invalid, and NaN ratings."""
    return pd.DataFrame(
        {
            "deck_condition": [7.0, 5.0, -1.0, 9.0, float("nan")],
            "superstructure_condition": [6.0, 10.0, 4.0, 8.0, 3.0],
            "substructure_condition": [5.0, 5.0, 5.0, 5.0, 5.0],
            "culvert_condition": [float("nan"), float("nan"), float("nan"), float("nan"), 7.0],
            "lowest_applicable_rating": [5.0, 5.0, -1.0, 5.0, 3.0],
            "challenge_bridge_id": ["A", "B", "C", "D", "E"],
        }
    )


class TestValidateRatingsFlag:
    """Tests for the 'flag' strategy."""

    def test_adds_has_invalid_rating_column(self, cleaner_flag, sample_df):
        result = cleaner_flag.validate_ratings(sample_df)
        assert "has_invalid_rating" in result.columns

    def test_flags_rows_with_invalid_values(self, cleaner_flag, sample_df):
        result = cleaner_flag.validate_ratings(sample_df)
        # Row 0: all valid -> False
        assert result.loc[0, "has_invalid_rating"] is False or result.loc[0, "has_invalid_rating"] == False
        # Row 1: superstructure_condition=10 -> True
        assert result.loc[1, "has_invalid_rating"] == True
        # Row 2: deck_condition=-1 and lowest_applicable_rating=-1 -> True
        assert result.loc[2, "has_invalid_rating"] == True
        # Row 3: all valid -> False
        assert result.loc[3, "has_invalid_rating"] == False
        # Row 4: NaN deck (not invalid) + all others valid -> False
        assert result.loc[4, "has_invalid_rating"] == False

    def test_preserves_original_values(self, cleaner_flag, sample_df):
        result = cleaner_flag.validate_ratings(sample_df)
        # Invalid values are kept in the data when using 'flag'
        assert result.loc[2, "deck_condition"] == -1.0
        assert result.loc[1, "superstructure_condition"] == 10.0

    def test_preserves_row_count(self, cleaner_flag, sample_df):
        result = cleaner_flag.validate_ratings(sample_df)
        assert len(result) == len(sample_df)

    def test_does_not_modify_input(self, cleaner_flag, sample_df):
        original = sample_df.copy()
        cleaner_flag.validate_ratings(sample_df)
        pd.testing.assert_frame_equal(sample_df, original)

    def test_stores_invalid_counts(self, cleaner_flag, sample_df):
        cleaner_flag.validate_ratings(sample_df)
        counts = cleaner_flag._invalid_rating_counts
        assert counts["deck_condition"] == 1  # -1.0
        assert counts["superstructure_condition"] == 1  # 10.0
        assert counts["substructure_condition"] == 0
        assert counts["culvert_condition"] == 0
        assert counts["lowest_applicable_rating"] == 1  # -1.0

    def test_all_valid_no_flags(self, cleaner_flag):
        df = pd.DataFrame(
            {
                "deck_condition": [7.0, 5.0, 0.0, 9.0],
                "superstructure_condition": [6.0, 4.0, 3.0, 8.0],
                "substructure_condition": [5.0, 5.0, 5.0, 5.0],
                "culvert_condition": [float("nan"), float("nan"), float("nan"), float("nan")],
                "lowest_applicable_rating": [5.0, 4.0, 0.0, 5.0],
            }
        )
        result = cleaner_flag.validate_ratings(df)
        assert "has_invalid_rating" in result.columns
        assert result["has_invalid_rating"].sum() == 0

    def test_nan_not_treated_as_invalid(self, cleaner_flag):
        df = pd.DataFrame(
            {
                "deck_condition": [float("nan"), float("nan"), float("nan")],
                "superstructure_condition": [float("nan"), 5.0, float("nan")],
                "substructure_condition": [float("nan"), float("nan"), 7.0],
                "culvert_condition": [float("nan"), float("nan"), float("nan")],
                "lowest_applicable_rating": [float("nan"), float("nan"), float("nan")],
            }
        )
        result = cleaner_flag.validate_ratings(df)
        assert result["has_invalid_rating"].sum() == 0


class TestValidateRatingsExclude:
    """Tests for the 'exclude' strategy."""

    def test_removes_rows_with_invalid_ratings(self, cleaner_exclude, sample_df):
        result = cleaner_exclude.validate_ratings(sample_df)
        # Rows 1 (super=10) and 2 (deck=-1, lar=-1) should be excluded
        assert len(result) == 3

    def test_keeps_valid_rows(self, cleaner_exclude, sample_df):
        result = cleaner_exclude.validate_ratings(sample_df)
        # Rows 0, 3, 4 should remain
        remaining_ids = result["challenge_bridge_id"].tolist()
        assert "A" in remaining_ids
        assert "D" in remaining_ids
        assert "E" in remaining_ids

    def test_removes_invalid_rows(self, cleaner_exclude, sample_df):
        result = cleaner_exclude.validate_ratings(sample_df)
        remaining_ids = result["challenge_bridge_id"].tolist()
        assert "B" not in remaining_ids  # super=10
        assert "C" not in remaining_ids  # deck=-1

    def test_no_invalid_keeps_all_rows(self, cleaner_exclude):
        df = pd.DataFrame(
            {
                "deck_condition": [7.0, 5.0, 9.0],
                "superstructure_condition": [6.0, 4.0, 8.0],
                "substructure_condition": [5.0, 5.0, 5.0],
                "culvert_condition": [float("nan"), float("nan"), float("nan")],
                "lowest_applicable_rating": [5.0, 4.0, 5.0],
            }
        )
        result = cleaner_exclude.validate_ratings(df)
        assert len(result) == 3

    def test_stores_invalid_counts(self, cleaner_exclude, sample_df):
        cleaner_exclude.validate_ratings(sample_df)
        counts = cleaner_exclude._invalid_rating_counts
        assert counts["deck_condition"] == 1
        assert counts["superstructure_condition"] == 1


class TestValidateRatingsImpute:
    """Tests for the 'impute' strategy."""

    def test_replaces_invalid_with_median(self, cleaner_impute, sample_df):
        result = cleaner_impute.validate_ratings(sample_df)
        # deck_condition valid values: 7.0, 5.0, 9.0 -> median = 7.0
        # Row 2 had -1.0, should be replaced with 7.0
        assert result.loc[2, "deck_condition"] == 7.0

    def test_preserves_valid_values(self, cleaner_impute, sample_df):
        result = cleaner_impute.validate_ratings(sample_df)
        assert result.loc[0, "deck_condition"] == 7.0
        assert result.loc[1, "deck_condition"] == 5.0
        assert result.loc[3, "deck_condition"] == 9.0

    def test_preserves_nan_values(self, cleaner_impute, sample_df):
        result = cleaner_impute.validate_ratings(sample_df)
        # Row 4 has NaN deck_condition — should remain NaN (not treated as invalid)
        assert pd.isna(result.loc[4, "deck_condition"])

    def test_preserves_row_count(self, cleaner_impute, sample_df):
        result = cleaner_impute.validate_ratings(sample_df)
        assert len(result) == len(sample_df)

    def test_stores_invalid_counts(self, cleaner_impute, sample_df):
        cleaner_impute.validate_ratings(sample_df)
        counts = cleaner_impute._invalid_rating_counts
        assert counts["deck_condition"] == 1
        assert counts["superstructure_condition"] == 1
        assert counts["lowest_applicable_rating"] == 1


class TestValidateRatingsEdgeCases:
    """Edge case tests."""

    def test_empty_dataframe(self, cleaner_flag):
        df = pd.DataFrame(
            {
                "deck_condition": pd.Series(dtype="float64"),
                "superstructure_condition": pd.Series(dtype="float64"),
                "substructure_condition": pd.Series(dtype="float64"),
                "culvert_condition": pd.Series(dtype="float64"),
                "lowest_applicable_rating": pd.Series(dtype="float64"),
            }
        )
        result = cleaner_flag.validate_ratings(df)
        assert len(result) == 0
        assert "has_invalid_rating" in result.columns

    def test_boundary_values_valid(self, cleaner_flag):
        """Values exactly at 0 and 9 are valid."""
        df = pd.DataFrame(
            {
                "deck_condition": [0.0, 9.0],
                "superstructure_condition": [0.0, 9.0],
                "substructure_condition": [0.0, 9.0],
                "culvert_condition": [0.0, 9.0],
                "lowest_applicable_rating": [0.0, 9.0],
            }
        )
        result = cleaner_flag.validate_ratings(df)
        assert result["has_invalid_rating"].sum() == 0

    def test_boundary_values_invalid(self, cleaner_flag):
        """Values just outside 0 and 9 are invalid."""
        df = pd.DataFrame(
            {
                "deck_condition": [-0.1, 9.1],
                "superstructure_condition": [5.0, 5.0],
                "substructure_condition": [5.0, 5.0],
                "culvert_condition": [5.0, 5.0],
                "lowest_applicable_rating": [5.0, 5.0],
            }
        )
        result = cleaner_flag.validate_ratings(df)
        assert result["has_invalid_rating"].sum() == 2

    def test_missing_rating_columns(self, cleaner_flag):
        """Handles DataFrames that don't have all rating columns."""
        df = pd.DataFrame(
            {
                "deck_condition": [7.0, -1.0],
                "other_column": ["a", "b"],
            }
        )
        result = cleaner_flag.validate_ratings(df)
        assert "has_invalid_rating" in result.columns
        assert result.loc[1, "has_invalid_rating"] == True

    def test_all_nan_column(self, cleaner_impute):
        """Column with all NaN values — no invalid values to report."""
        df = pd.DataFrame(
            {
                "deck_condition": [float("nan"), float("nan"), float("nan")],
                "superstructure_condition": [5.0, 5.0, 5.0],
                "substructure_condition": [5.0, 5.0, 5.0],
                "culvert_condition": [float("nan"), float("nan"), float("nan")],
                "lowest_applicable_rating": [5.0, 5.0, 5.0],
            }
        )
        result = cleaner_impute.validate_ratings(df)
        assert len(result) == 3
