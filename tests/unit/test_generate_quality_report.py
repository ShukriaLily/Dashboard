"""Unit tests for DataCleaner.generate_quality_report()."""

import pandas as pd
import pytest

from src.data_cleaner import CleaningConfig, DataCleaner, DataQualityReport


@pytest.fixture
def cleaner():
    """DataCleaner with default config."""
    config = CleaningConfig()
    return DataCleaner(config)


@pytest.fixture
def sample_df():
    """Sample DataFrame with some missing values and a bridge ID column."""
    return pd.DataFrame(
        {
            "challenge_bridge_id": ["B001", "B001", "B002", "B003", "B003"],
            "deck_condition": [7.0, 6.0, None, 5.0, 4.0],
            "superstructure_condition": [8.0, None, None, 7.0, 6.0],
            "substructure_condition": [6.0, 6.0, 5.0, None, 4.0],
            "culvert_condition": [None, None, 7.0, None, None],
            "aadt": [1000.0, 1000.0, 500.0, 2000.0, 2000.0],
        }
    )


class TestGenerateQualityReport:
    """Tests for DataCleaner.generate_quality_report()."""

    def test_returns_data_quality_report_instance(self, cleaner, sample_df):
        """Should return a DataQualityReport dataclass."""
        report = cleaner.generate_quality_report(sample_df)
        assert isinstance(report, DataQualityReport)

    def test_total_observations(self, cleaner, sample_df):
        """Should count total number of rows."""
        report = cleaner.generate_quality_report(sample_df)
        assert report.total_observations == 5

    def test_total_bridges(self, cleaner, sample_df):
        """Should count unique bridge IDs."""
        report = cleaner.generate_quality_report(sample_df)
        assert report.total_bridges == 3

    def test_missingness_rates_all_columns(self, cleaner, sample_df):
        """Should have a rate for every column in the DataFrame."""
        report = cleaner.generate_quality_report(sample_df)
        assert set(report.missingness_rates.keys()) == set(sample_df.columns)

    def test_missingness_rates_values(self, cleaner, sample_df):
        """Should correctly compute proportion of NaN per column."""
        report = cleaner.generate_quality_report(sample_df)
        # deck_condition has 1 NaN out of 5
        assert report.missingness_rates["deck_condition"] == pytest.approx(0.2)
        # superstructure_condition has 2 NaN out of 5
        assert report.missingness_rates["superstructure_condition"] == pytest.approx(0.4)
        # aadt has no NaN
        assert report.missingness_rates["aadt"] == pytest.approx(0.0)
        # culvert_condition has 4 NaN out of 5
        assert report.missingness_rates["culvert_condition"] == pytest.approx(0.8)

    def test_join_match_rate_default(self, cleaner, sample_df):
        """Should default to 0.0 when join_inventory hasn't been called."""
        report = cleaner.generate_quality_report(sample_df)
        assert report.join_match_rate == 0.0

    def test_join_match_rate_from_prior_call(self, cleaner, sample_df):
        """Should use cached _join_match_rate when set."""
        cleaner._join_match_rate = 0.95
        report = cleaner.generate_quality_report(sample_df)
        assert report.join_match_rate == pytest.approx(0.95)

    def test_invalid_value_counts_default(self, cleaner, sample_df):
        """Should default to empty dict when validate_ratings hasn't been called."""
        report = cleaner.generate_quality_report(sample_df)
        assert report.invalid_value_counts == {}

    def test_invalid_value_counts_from_prior_call(self, cleaner, sample_df):
        """Should use cached _invalid_rating_counts when set."""
        cleaner._invalid_rating_counts = {"deck_condition": 2, "substructure_condition": 1}
        report = cleaner.generate_quality_report(sample_df)
        assert report.invalid_value_counts == {"deck_condition": 2, "substructure_condition": 1}

    def test_culvert_proportion_default(self, cleaner, sample_df):
        """Should default to 0.0 when handle_culverts hasn't been called."""
        report = cleaner.generate_quality_report(sample_df)
        assert report.culvert_proportion == 0.0

    def test_culvert_proportion_from_prior_call(self, cleaner, sample_df):
        """Should use cached _culvert_proportion when set."""
        cleaner._culvert_proportion = 0.15
        report = cleaner.generate_quality_report(sample_df)
        assert report.culvert_proportion == pytest.approx(0.15)

    def test_imputation_decisions(self, cleaner, sample_df):
        """Should list the imputation strategy per numeric column from config."""
        report = cleaner.generate_quality_report(sample_df)
        # Default config imputes these columns with "median"
        for col in cleaner.config.numeric_columns_to_impute:
            assert report.imputation_decisions[col] == "median"

    def test_imputation_decisions_different_strategy(self, sample_df):
        """Should reflect the configured strategy."""
        config = CleaningConfig(imputation_strategy="forward_fill")
        cleaner = DataCleaner(config)
        report = cleaner.generate_quality_report(sample_df)
        for col in config.numeric_columns_to_impute:
            assert report.imputation_decisions[col] == "forward_fill"

    def test_empty_dataframe(self, cleaner):
        """Should handle an empty DataFrame without errors."""
        empty_df = pd.DataFrame({"challenge_bridge_id": [], "deck_condition": []})
        report = cleaner.generate_quality_report(empty_df)
        assert report.total_observations == 0
        assert report.total_bridges == 0
        assert report.missingness_rates["deck_condition"] == 0.0

    def test_no_bridge_id_column(self, cleaner):
        """Should return 0 bridges when join_key column is absent."""
        df = pd.DataFrame({"deck_condition": [7.0, 6.0, 5.0]})
        report = cleaner.generate_quality_report(df)
        assert report.total_bridges == 0
        assert report.total_observations == 3
