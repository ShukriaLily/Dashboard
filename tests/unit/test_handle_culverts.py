"""Unit tests for DataCleaner.handle_culverts() method."""

import numpy as np
import pandas as pd
import pytest

from src.data_cleaner import CleaningConfig, DataCleaner


@pytest.fixture
def default_cleaner():
    """DataCleaner with default 'separate' culvert handling."""
    config = CleaningConfig(handle_culverts="separate")
    return DataCleaner(config)


@pytest.fixture
def unified_cleaner():
    """DataCleaner with 'unified' culvert handling."""
    config = CleaningConfig(handle_culverts="unified")
    return DataCleaner(config)


def _make_df(rows: list[dict]) -> pd.DataFrame:
    """Helper to build a DataFrame from row dicts."""
    return pd.DataFrame(rows)


class TestCulvertIdentification:
    """Tests for correct identification of culvert-type structures."""

    def test_identifies_culvert_when_culvert_condition_populated_and_components_nan(
        self, default_cleaner
    ):
        """A culvert has culvert_condition populated and deck/super/sub all NaN."""
        df = _make_df(
            [
                {
                    "culvert_condition": 7.0,
                    "deck_condition": np.nan,
                    "superstructure_condition": np.nan,
                    "substructure_condition": np.nan,
                },
            ]
        )
        result = default_cleaner.handle_culverts(df)
        assert result["is_culvert"].iloc[0] is True or result["is_culvert"].iloc[0] == True

    def test_non_culvert_when_deck_populated(self, default_cleaner):
        """If deck_condition is populated, it's not a culvert."""
        df = _make_df(
            [
                {
                    "culvert_condition": np.nan,
                    "deck_condition": 6.0,
                    "superstructure_condition": 5.0,
                    "substructure_condition": 4.0,
                },
            ]
        )
        result = default_cleaner.handle_culverts(df)
        assert result["is_culvert"].iloc[0] == False

    def test_non_culvert_when_culvert_condition_populated_but_deck_also_present(
        self, default_cleaner
    ):
        """If both culvert_condition and deck_condition are populated, not a pure culvert."""
        df = _make_df(
            [
                {
                    "culvert_condition": 7.0,
                    "deck_condition": 6.0,
                    "superstructure_condition": np.nan,
                    "substructure_condition": np.nan,
                },
            ]
        )
        result = default_cleaner.handle_culverts(df)
        # Not all components are NaN, so not a culvert
        assert result["is_culvert"].iloc[0] == False

    def test_mixed_dataframe_identifies_correctly(self, default_cleaner):
        """Multiple rows: correctly identifies culverts vs non-culverts."""
        df = _make_df(
            [
                # Culvert
                {
                    "culvert_condition": 8.0,
                    "deck_condition": np.nan,
                    "superstructure_condition": np.nan,
                    "substructure_condition": np.nan,
                },
                # Non-culvert (regular bridge)
                {
                    "culvert_condition": np.nan,
                    "deck_condition": 7.0,
                    "superstructure_condition": 6.0,
                    "substructure_condition": 5.0,
                },
                # Culvert
                {
                    "culvert_condition": 5.0,
                    "deck_condition": np.nan,
                    "superstructure_condition": np.nan,
                    "substructure_condition": np.nan,
                },
            ]
        )
        result = default_cleaner.handle_culverts(df)
        assert result["is_culvert"].tolist() == [True, False, True]

    def test_all_nan_not_a_culvert(self, default_cleaner):
        """If culvert_condition is also NaN, not identified as culvert."""
        df = _make_df(
            [
                {
                    "culvert_condition": np.nan,
                    "deck_condition": np.nan,
                    "superstructure_condition": np.nan,
                    "substructure_condition": np.nan,
                },
            ]
        )
        result = default_cleaner.handle_culverts(df)
        assert result["is_culvert"].iloc[0] == False


class TestSeparateStrategy:
    """Tests for handle_culverts='separate' — keeps NaN for non-applicable."""

    def test_separate_keeps_nan_for_culvert_components(self, default_cleaner):
        """Separate strategy: deck/super/sub stay NaN for culverts."""
        df = _make_df(
            [
                {
                    "culvert_condition": 7.0,
                    "deck_condition": np.nan,
                    "superstructure_condition": np.nan,
                    "substructure_condition": np.nan,
                },
            ]
        )
        result = default_cleaner.handle_culverts(df)
        assert pd.isna(result["deck_condition"].iloc[0])
        assert pd.isna(result["superstructure_condition"].iloc[0])
        assert pd.isna(result["substructure_condition"].iloc[0])

    def test_separate_preserves_non_culvert_values(self, default_cleaner):
        """Separate strategy: non-culvert rows are unchanged."""
        df = _make_df(
            [
                {
                    "culvert_condition": np.nan,
                    "deck_condition": 7.0,
                    "superstructure_condition": 6.0,
                    "substructure_condition": 5.0,
                },
            ]
        )
        result = default_cleaner.handle_culverts(df)
        assert result["deck_condition"].iloc[0] == 7.0
        assert result["superstructure_condition"].iloc[0] == 6.0
        assert result["substructure_condition"].iloc[0] == 5.0


class TestUnifiedStrategy:
    """Tests for handle_culverts='unified' — uses culvert_condition as proxy."""

    def test_unified_fills_components_with_culvert_condition(self, unified_cleaner):
        """Unified strategy: deck/super/sub are filled with culvert_condition."""
        df = _make_df(
            [
                {
                    "culvert_condition": 7.0,
                    "deck_condition": np.nan,
                    "superstructure_condition": np.nan,
                    "substructure_condition": np.nan,
                },
            ]
        )
        result = unified_cleaner.handle_culverts(df)
        assert result["deck_condition"].iloc[0] == 7.0
        assert result["superstructure_condition"].iloc[0] == 7.0
        assert result["substructure_condition"].iloc[0] == 7.0

    def test_unified_does_not_change_non_culvert(self, unified_cleaner):
        """Unified strategy: non-culvert rows are unchanged."""
        df = _make_df(
            [
                {
                    "culvert_condition": np.nan,
                    "deck_condition": 7.0,
                    "superstructure_condition": 6.0,
                    "substructure_condition": 5.0,
                },
            ]
        )
        result = unified_cleaner.handle_culverts(df)
        assert result["deck_condition"].iloc[0] == 7.0
        assert result["superstructure_condition"].iloc[0] == 6.0
        assert result["substructure_condition"].iloc[0] == 5.0


class TestCulvertProportion:
    """Tests for _culvert_proportion attribute storage."""

    def test_stores_culvert_proportion(self, default_cleaner):
        """The method stores culvert proportion for quality reporting."""
        df = _make_df(
            [
                {
                    "culvert_condition": 7.0,
                    "deck_condition": np.nan,
                    "superstructure_condition": np.nan,
                    "substructure_condition": np.nan,
                },
                {
                    "culvert_condition": np.nan,
                    "deck_condition": 6.0,
                    "superstructure_condition": 5.0,
                    "substructure_condition": 4.0,
                },
            ]
        )
        default_cleaner.handle_culverts(df)
        assert default_cleaner._culvert_proportion == 0.5

    def test_zero_proportion_when_no_culverts(self, default_cleaner):
        """Proportion is 0 when no culverts are found."""
        df = _make_df(
            [
                {
                    "culvert_condition": np.nan,
                    "deck_condition": 6.0,
                    "superstructure_condition": 5.0,
                    "substructure_condition": 4.0,
                },
            ]
        )
        default_cleaner.handle_culverts(df)
        assert default_cleaner._culvert_proportion == 0.0


class TestEdgeCases:
    """Tests for edge cases."""

    def test_empty_dataframe(self, default_cleaner):
        """Empty DataFrame returns empty with is_culvert column."""
        df = pd.DataFrame(
            columns=[
                "culvert_condition",
                "deck_condition",
                "superstructure_condition",
                "substructure_condition",
            ]
        )
        result = default_cleaner.handle_culverts(df)
        assert "is_culvert" in result.columns
        assert len(result) == 0
        assert default_cleaner._culvert_proportion == 0.0

    def test_missing_culvert_indicator_column(self, default_cleaner):
        """If culvert_condition column is missing, all flagged as non-culvert."""
        df = _make_df(
            [
                {
                    "deck_condition": 7.0,
                    "superstructure_condition": 6.0,
                    "substructure_condition": 5.0,
                },
            ]
        )
        result = default_cleaner.handle_culverts(df)
        assert "is_culvert" in result.columns
        assert result["is_culvert"].iloc[0] == False

    def test_does_not_modify_original_dataframe(self, default_cleaner):
        """Method returns a copy, not modifying the original."""
        df = _make_df(
            [
                {
                    "culvert_condition": 7.0,
                    "deck_condition": np.nan,
                    "superstructure_condition": np.nan,
                    "substructure_condition": np.nan,
                },
            ]
        )
        original_cols = list(df.columns)
        default_cleaner.handle_culverts(df)
        assert list(df.columns) == original_cols
        assert "is_culvert" not in df.columns

    def test_row_count_preserved(self, default_cleaner):
        """Output has same number of rows as input."""
        df = _make_df(
            [
                {
                    "culvert_condition": 7.0,
                    "deck_condition": np.nan,
                    "superstructure_condition": np.nan,
                    "substructure_condition": np.nan,
                },
                {
                    "culvert_condition": np.nan,
                    "deck_condition": 6.0,
                    "superstructure_condition": 5.0,
                    "substructure_condition": 4.0,
                },
                {
                    "culvert_condition": 3.0,
                    "deck_condition": np.nan,
                    "superstructure_condition": np.nan,
                    "substructure_condition": np.nan,
                },
            ]
        )
        result = default_cleaner.handle_culverts(df)
        assert len(result) == 3
