"""Comprehensive edge case tests for DataCleaner methods.

Tests tricky inputs across the full pipeline:
- Empty DataFrames
- All-NaN columns
- Culvert-only bridges
- Invalid rating values (extreme negatives, >9, very large)
- Missing files (FileNotFoundError)
- Zero-match joins
- Unknown categorical codes
- Quality report with no prior state
"""

import numpy as np
import pandas as pd
import pytest

from src.data_cleaner import CleaningConfig, DataCleaner, DataQualityReport


# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def cleaner():
    """DataCleaner with default config."""
    return DataCleaner(CleaningConfig())


@pytest.fixture
def cleaner_unified():
    """DataCleaner with unified culvert handling."""
    return DataCleaner(CleaningConfig(handle_culverts="unified"))


@pytest.fixture
def cleaner_exclude():
    """DataCleaner with exclude strategy for invalid ratings."""
    return DataCleaner(CleaningConfig(invalid_rating_strategy="exclude"))


@pytest.fixture
def cleaner_impute():
    """DataCleaner with impute strategy for invalid ratings."""
    return DataCleaner(CleaningConfig(invalid_rating_strategy="impute"))


@pytest.fixture
def empty_rated_df():
    """Empty DataFrame with all rating columns defined."""
    return pd.DataFrame(
        {
            "challenge_bridge_id": pd.Series(dtype="str"),
            "deck_condition": pd.Series(dtype="float64"),
            "superstructure_condition": pd.Series(dtype="float64"),
            "substructure_condition": pd.Series(dtype="float64"),
            "culvert_condition": pd.Series(dtype="float64"),
            "lowest_applicable_rating": pd.Series(dtype="float64"),
            "aadt": pd.Series(dtype="float64"),
            "operating_rating": pd.Series(dtype="float64"),
            "inventory_rating": pd.Series(dtype="float64"),
        }
    )


@pytest.fixture
def all_nan_df():
    """DataFrame where all numeric columns are entirely NaN."""
    n = 5
    return pd.DataFrame(
        {
            "challenge_bridge_id": [f"BR{i:03d}" for i in range(n)],
            "deck_condition": [np.nan] * n,
            "superstructure_condition": [np.nan] * n,
            "substructure_condition": [np.nan] * n,
            "culvert_condition": [np.nan] * n,
            "lowest_applicable_rating": [np.nan] * n,
            "aadt": [np.nan] * n,
            "operating_rating": [np.nan] * n,
            "inventory_rating": [np.nan] * n,
        }
    )


@pytest.fixture
def culvert_only_df():
    """DataFrame where ALL bridges are culverts (no deck/super/sub)."""
    return pd.DataFrame(
        {
            "challenge_bridge_id": ["C001", "C002", "C003", "C004"],
            "culvert_condition": [8.0, 6.0, 4.0, 7.0],
            "deck_condition": [np.nan, np.nan, np.nan, np.nan],
            "superstructure_condition": [np.nan, np.nan, np.nan, np.nan],
            "substructure_condition": [np.nan, np.nan, np.nan, np.nan],
            "lowest_applicable_rating": [8.0, 6.0, 4.0, 7.0],
            "aadt": [500.0, 1200.0, 3000.0, 800.0],
        }
    )


@pytest.fixture
def extreme_invalid_ratings_df():
    """DataFrame with extreme invalid rating values."""
    return pd.DataFrame(
        {
            "challenge_bridge_id": ["A", "B", "C", "D", "E"],
            "deck_condition": [-100.0, 999.0, -0.001, 9.001, 5.0],
            "superstructure_condition": [5.0, 5.0, 5.0, 5.0, 5.0],
            "substructure_condition": [5.0, 5.0, 5.0, 5.0, 5.0],
            "culvert_condition": [np.nan, np.nan, np.nan, np.nan, np.nan],
            "lowest_applicable_rating": [5.0, 5.0, -100.0, 999.0, 5.0],
        }
    )


# =============================================================================
# Test: load_raw_data with missing files
# =============================================================================


class TestLoadRawDataMissingFiles:
    """Tests for load_raw_data() when CSV files are missing."""

    def test_missing_inspection_file_raises_error(self, cleaner, tmp_path):
        """FileNotFoundError when inspection CSV doesn't exist."""
        fake_path = str(tmp_path / "nonexistent.csv")
        # Create the other files so only inspection is missing
        other = str(tmp_path / "other.csv")
        pd.DataFrame({"a": [1]}).to_csv(other, index=False)

        with pytest.raises((FileNotFoundError, OSError)):
            cleaner.load_raw_data(
                inspection_path=fake_path,
                inventory_path=other,
                labels_path=other,
                test_path=other,
            )

    def test_missing_inventory_file_raises_error(self, cleaner, tmp_path):
        """FileNotFoundError when inventory CSV doesn't exist."""
        # Create a minimal valid inspection CSV so load proceeds past it
        inspection_path = str(tmp_path / "inspections.csv")
        pd.DataFrame(
            {"challenge_bridge_id": ["BR001"], "inspection_observation_id": ["obs1"]}
        ).to_csv(inspection_path, index=False)
        fake_path = str(tmp_path / "no_inventory.csv")

        with pytest.raises((FileNotFoundError, OSError)):
            cleaner.load_raw_data(
                inspection_path=inspection_path,
                inventory_path=fake_path,
                labels_path=inspection_path,
                test_path=inspection_path,
            )

    def test_missing_labels_file_raises_error(self, cleaner, tmp_path):
        """FileNotFoundError when labels CSV doesn't exist."""
        # Create minimal valid inspection and inventory CSVs
        inspection_path = str(tmp_path / "inspections.csv")
        pd.DataFrame(
            {"challenge_bridge_id": ["BR001"], "inspection_observation_id": ["obs1"]}
        ).to_csv(inspection_path, index=False)
        inventory_path = str(tmp_path / "inventory.csv")
        pd.DataFrame({"challenge_bridge_id": ["BR001"]}).to_csv(
            inventory_path, index=False
        )
        fake_path = str(tmp_path / "no_labels.csv")

        with pytest.raises((FileNotFoundError, OSError)):
            cleaner.load_raw_data(
                inspection_path=inspection_path,
                inventory_path=inventory_path,
                labels_path=fake_path,
                test_path=inspection_path,
            )

    def test_missing_test_file_raises_error(self, cleaner, tmp_path):
        """FileNotFoundError when test observations CSV doesn't exist."""
        # Create minimal valid CSVs for earlier stages
        inspection_path = str(tmp_path / "inspections.csv")
        pd.DataFrame(
            {"challenge_bridge_id": ["BR001"], "inspection_observation_id": ["obs1"]}
        ).to_csv(inspection_path, index=False)
        inventory_path = str(tmp_path / "inventory.csv")
        pd.DataFrame({"challenge_bridge_id": ["BR001"]}).to_csv(
            inventory_path, index=False
        )
        labels_path = str(tmp_path / "labels.csv")
        pd.DataFrame({"inspection_observation_id": ["obs1"]}).to_csv(
            labels_path, index=False
        )
        fake_path = str(tmp_path / "no_test.csv")

        with pytest.raises((FileNotFoundError, OSError)):
            cleaner.load_raw_data(
                inspection_path=inspection_path,
                inventory_path=inventory_path,
                labels_path=labels_path,
                test_path=fake_path,
            )


# =============================================================================
# Test: join_inventory with zero matches
# =============================================================================


class TestJoinInventoryZeroMatches:
    """Tests for join_inventory() when no IDs match between datasets."""

    def test_zero_match_preserves_inspection_rows(self, cleaner):
        """All inspection rows are kept even with no inventory matches."""
        inspections = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR001", "BR002", "BR003"],
                "deck_condition": [7.0, 6.0, 5.0],
                "inspection_sequence": [1, 1, 1],
            }
        )
        # Inventory has completely different bridge IDs
        inventory = pd.DataFrame(
            {
                "challenge_bridge_id": ["XX001", "XX002"],
                "county": ["Kent", "Sussex"],
                "inspection_sequence": ["1", "1"],
            }
        )
        result = cleaner.join_inventory(inspections, inventory)
        assert len(result) == 3

    def test_zero_match_join_rate_is_zero(self, cleaner):
        """Join match rate is 0 when no IDs match."""
        inspections = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR001", "BR002"],
                "deck_condition": [7.0, 6.0],
                "inspection_sequence": [1, 1],
            }
        )
        inventory = pd.DataFrame(
            {
                "challenge_bridge_id": ["NOMATCH"],
                "county": ["Kent"],
                "inspection_sequence": ["1"],
            }
        )
        cleaner.join_inventory(inspections, inventory)
        assert cleaner._join_match_rate == 0.0

    def test_zero_match_inventory_columns_are_nan(self, cleaner):
        """Unmatched inventory columns are NaN in the result."""
        inspections = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR001"],
                "deck_condition": [7.0],
                "inspection_sequence": [1],
            }
        )
        inventory = pd.DataFrame(
            {
                "challenge_bridge_id": ["NOMATCH"],
                "county": ["Kent"],
                "bridge_functional_class": ["2"],
                "inspection_sequence": ["1"],
            }
        )
        result = cleaner.join_inventory(inspections, inventory)
        assert pd.isna(result["county"].iloc[0])


# =============================================================================
# Test: impute_missing with entirely NaN columns
# =============================================================================


class TestImputeMissingAllNaN:
    """Tests for impute_missing() with entirely NaN columns."""

    def test_all_nan_column_no_imputation_performed(self, cleaner, all_nan_df):
        """Columns with all NaN cannot compute median — imputation skipped."""
        result, report = cleaner.impute_missing(all_nan_df)
        # All values should still be NaN since median of all-NaN is NaN
        assert result["deck_condition"].isna().all()
        assert result["aadt"].isna().all()

    def test_all_nan_column_imputed_count_is_zero(self, cleaner, all_nan_df):
        """Imputed count is 0 for all-NaN columns (nothing to fill with)."""
        _, report = cleaner.impute_missing(all_nan_df)
        for col in ["deck_condition", "superstructure_condition", "aadt"]:
            assert report.imputed_counts.get(col, 0) == 0

    def test_all_nan_preserves_row_count(self, cleaner, all_nan_df):
        """Row count is unchanged even when all values are NaN."""
        result, _ = cleaner.impute_missing(all_nan_df)
        assert len(result) == len(all_nan_df)

    def test_partial_nan_column_imputes_missing_only(self, cleaner):
        """Column with some valid values imputes only the NaN entries."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["A", "B", "C", "D"],
                "deck_condition": [7.0, np.nan, np.nan, 5.0],
                "superstructure_condition": [np.nan, np.nan, np.nan, np.nan],
            }
        )
        result, report = cleaner.impute_missing(df)
        # deck_condition: median of [7.0, 5.0] = 6.0; 2 values imputed
        assert result["deck_condition"].isna().sum() == 0
        assert report.imputed_counts["deck_condition"] == 2
        # superstructure_condition: all NaN, cannot impute
        assert result["superstructure_condition"].isna().all()


class TestImputeMissingEmptyDataFrame:
    """Tests for impute_missing() with empty DataFrame (0 rows)."""

    def test_empty_df_returns_empty(self, cleaner, empty_rated_df):
        """Empty DataFrame returns empty with no error."""
        result, report = cleaner.impute_missing(empty_rated_df)
        assert len(result) == 0

    def test_empty_df_report_has_zero_counts(self, cleaner, empty_rated_df):
        """Report shows 0 imputed for all columns."""
        _, report = cleaner.impute_missing(empty_rated_df)
        for col, count in report.imputed_counts.items():
            assert count == 0

    def test_empty_df_strategy_recorded(self, cleaner, empty_rated_df):
        """Report correctly records the strategy used."""
        _, report = cleaner.impute_missing(empty_rated_df)
        assert report.strategy_used == "median"


class TestImputeMissingForwardFill:
    """Tests for forward-fill strategy edge cases."""

    def test_forward_fill_all_nan_remains_nan(self):
        """Forward fill on all-NaN column leaves values as NaN."""
        config = CleaningConfig(imputation_strategy="forward_fill")
        cleaner = DataCleaner(config)
        df = pd.DataFrame(
            {
                "deck_condition": [np.nan, np.nan, np.nan],
            }
        )
        result, report = cleaner.impute_missing(df)
        assert result["deck_condition"].isna().all()

    def test_forward_fill_leading_nans_not_filled(self):
        """Forward fill cannot fill leading NaN values."""
        config = CleaningConfig(imputation_strategy="forward_fill")
        cleaner = DataCleaner(config)
        df = pd.DataFrame(
            {
                "deck_condition": [np.nan, np.nan, 5.0, np.nan, np.nan],
            }
        )
        result, _ = cleaner.impute_missing(df)
        # Leading NaNs stay NaN; values after 5.0 get filled
        assert pd.isna(result["deck_condition"].iloc[0])
        assert pd.isna(result["deck_condition"].iloc[1])
        assert result["deck_condition"].iloc[2] == 5.0
        assert result["deck_condition"].iloc[3] == 5.0
        assert result["deck_condition"].iloc[4] == 5.0


# =============================================================================
# Test: handle_culverts when ALL bridges are culverts
# =============================================================================


class TestHandleCulvertsAllCulverts:
    """Tests for handle_culverts() when every bridge is a culvert."""

    def test_all_identified_as_culverts(self, cleaner, culvert_only_df):
        """Every row flagged as is_culvert=True."""
        result = cleaner.handle_culverts(culvert_only_df)
        assert result["is_culvert"].all()

    def test_culvert_proportion_is_one(self, cleaner, culvert_only_df):
        """Culvert proportion is 1.0 when all are culverts."""
        cleaner.handle_culverts(culvert_only_df)
        assert cleaner._culvert_proportion == 1.0

    def test_separate_strategy_keeps_nan_components(self, cleaner, culvert_only_df):
        """Separate strategy: deck/super/sub stay NaN for all rows."""
        result = cleaner.handle_culverts(culvert_only_df)
        assert result["deck_condition"].isna().all()
        assert result["superstructure_condition"].isna().all()
        assert result["substructure_condition"].isna().all()

    def test_unified_strategy_fills_all_components(self, cleaner_unified, culvert_only_df):
        """Unified strategy: all deck/super/sub filled with culvert_condition."""
        result = cleaner_unified.handle_culverts(culvert_only_df)
        for i in range(len(culvert_only_df)):
            expected = culvert_only_df["culvert_condition"].iloc[i]
            assert result["deck_condition"].iloc[i] == expected
            assert result["superstructure_condition"].iloc[i] == expected
            assert result["substructure_condition"].iloc[i] == expected

    def test_culvert_condition_values_preserved(self, cleaner, culvert_only_df):
        """Culvert condition values are not modified."""
        result = cleaner.handle_culverts(culvert_only_df)
        pd.testing.assert_series_equal(
            result["culvert_condition"],
            culvert_only_df["culvert_condition"],
            check_names=False,
        )

    def test_row_count_unchanged(self, cleaner, culvert_only_df):
        """Output row count matches input."""
        result = cleaner.handle_culverts(culvert_only_df)
        assert len(result) == len(culvert_only_df)


# =============================================================================
# Test: validate_ratings with extreme values
# =============================================================================


class TestValidateRatingsExtremeValues:
    """Tests for validate_ratings() with extreme invalid values (-100, 999)."""

    def test_flag_strategy_flags_extreme_negatives(self, cleaner, extreme_invalid_ratings_df):
        """Extremely negative values (-100) are flagged."""
        result = cleaner.validate_ratings(extreme_invalid_ratings_df)
        # Row 0: deck=-100 -> flagged
        assert result.loc[0, "has_invalid_rating"] == True

    def test_flag_strategy_flags_extreme_positives(self, cleaner, extreme_invalid_ratings_df):
        """Very large values (999) are flagged."""
        result = cleaner.validate_ratings(extreme_invalid_ratings_df)
        # Row 1: deck=999 -> flagged
        assert result.loc[1, "has_invalid_rating"] == True

    def test_flag_strategy_flags_barely_invalid(self, cleaner, extreme_invalid_ratings_df):
        """Values just outside range (-0.001, 9.001) are flagged."""
        result = cleaner.validate_ratings(extreme_invalid_ratings_df)
        # Row 2: deck=-0.001 -> flagged
        assert result.loc[2, "has_invalid_rating"] == True
        # Row 3: deck=9.001 -> flagged
        assert result.loc[3, "has_invalid_rating"] == True

    def test_flag_strategy_valid_row_not_flagged(self, cleaner, extreme_invalid_ratings_df):
        """Row with all valid values is not flagged."""
        result = cleaner.validate_ratings(extreme_invalid_ratings_df)
        # Row 4: all values valid
        assert result.loc[4, "has_invalid_rating"] == False

    def test_exclude_strategy_removes_extreme_rows(self, cleaner_exclude, extreme_invalid_ratings_df):
        """Exclude strategy removes rows with extreme values."""
        result = cleaner_exclude.validate_ratings(extreme_invalid_ratings_df)
        # Rows 0,1,2,3 all have invalid values; only row 4 remains
        assert len(result) == 1
        assert result.iloc[0]["challenge_bridge_id"] == "E"

    def test_impute_strategy_replaces_extreme_values(self, cleaner_impute, extreme_invalid_ratings_df):
        """Impute strategy replaces extreme values with median of valid values."""
        result = cleaner_impute.validate_ratings(extreme_invalid_ratings_df)
        # deck_condition valid values: only 5.0 (row 4), so median = 5.0
        assert result.loc[0, "deck_condition"] == 5.0
        assert result.loc[1, "deck_condition"] == 5.0
        assert result.loc[2, "deck_condition"] == 5.0
        assert result.loc[3, "deck_condition"] == 5.0
        # Valid value unchanged
        assert result.loc[4, "deck_condition"] == 5.0

    def test_invalid_counts_stored_correctly(self, cleaner, extreme_invalid_ratings_df):
        """Invalid counts correctly identify all extreme values."""
        cleaner.validate_ratings(extreme_invalid_ratings_df)
        counts = cleaner._invalid_rating_counts
        # deck: -100, 999, -0.001, 9.001 = 4 invalid
        assert counts["deck_condition"] == 4
        # lowest_applicable_rating: -100, 999 = 2 invalid
        assert counts["lowest_applicable_rating"] == 2

    def test_preserves_row_count_with_flag(self, cleaner, extreme_invalid_ratings_df):
        """Flag strategy preserves all rows."""
        result = cleaner.validate_ratings(extreme_invalid_ratings_df)
        assert len(result) == 5


# =============================================================================
# Test: decode_categoricals with completely unknown codes
# =============================================================================


class TestDecodeCategoricalsUnknownCodes:
    """Tests for decode_categoricals() with completely unknown codes."""

    def test_all_unknown_maintenance_responsibility(self, cleaner):
        """All unknown codes produce 'Unknown (code)' labels."""
        df = pd.DataFrame(
            {
                "maintenance_responsibility": ["ZZ", "999", "XX", "!!"],
            }
        )
        result = cleaner.decode_categoricals(df)
        labels = result["maintenance_responsibility_label"].tolist()
        assert labels == ["Unknown (ZZ)", "Unknown (999)", "Unknown (XX)", "Unknown (!!)"]

    def test_all_unknown_scour_critical(self, cleaner):
        """Unknown scour critical codes get Unknown label."""
        df = pd.DataFrame(
            {
                "scour_critical": ["Z", "X", "99"],
            }
        )
        result = cleaner.decode_categoricals(df)
        labels = result["scour_critical_label"].tolist()
        assert labels == ["Unknown (Z)", "Unknown (X)", "Unknown (99)"]

    def test_all_unknown_structure_type(self, cleaner):
        """Unknown structure type codes handled gracefully."""
        df = pd.DataFrame(
            {
                "structure_type_main": ["999", "000", "ZZZ"],
            }
        )
        result = cleaner.decode_categoricals(df)
        labels = result["structure_type_main_label"].tolist()
        assert all("Unknown" in label for label in labels)

    def test_all_unknown_material_type_without_desc(self, cleaner):
        """Unknown material type codes mapped to Unknown when no _desc."""
        df = pd.DataFrame(
            {
                "bridge_material_type": ["X", "99", "ZZ"],
            }
        )
        result = cleaner.decode_categoricals(df)
        labels = result["bridge_material_type_label"].tolist()
        assert all("Unknown" in label for label in labels)

    def test_mixed_unknown_and_nan(self, cleaner):
        """Mix of unknown codes and NaN values handled correctly."""
        df = pd.DataFrame(
            {
                "maintenance_responsibility": ["FAKE", None, "1", None, "ZZ"],
            }
        )
        result = cleaner.decode_categoricals(df)
        labels = result["maintenance_responsibility_label"].tolist()
        assert labels[0] == "Unknown (FAKE)"
        assert pd.isna(labels[1])
        assert labels[2] == "State Highway Agency"
        assert pd.isna(labels[3])
        assert labels[4] == "Unknown (ZZ)"


# =============================================================================
# Test: generate_quality_report with no prior method state
# =============================================================================


class TestQualityReportNoPriorState:
    """Tests for generate_quality_report() when no prior methods stored state."""

    def test_defaults_when_fresh_cleaner(self, cleaner):
        """Fresh cleaner has safe defaults for all cached values."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR001", "BR002"],
                "deck_condition": [7.0, 5.0],
            }
        )
        report = cleaner.generate_quality_report(df)
        assert report.join_match_rate == 0.0
        assert report.culvert_proportion == 0.0
        assert report.invalid_value_counts == {}

    def test_missingness_computed_regardless(self, cleaner):
        """Missingness rates are always computed from the DataFrame itself."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR001", "BR002", "BR003"],
                "deck_condition": [7.0, np.nan, 5.0],
                "aadt": [np.nan, np.nan, np.nan],
            }
        )
        report = cleaner.generate_quality_report(df)
        assert report.missingness_rates["deck_condition"] == pytest.approx(1 / 3)
        assert report.missingness_rates["aadt"] == pytest.approx(1.0)

    def test_total_observations_computed(self, cleaner):
        """Total observations always reflects DataFrame length."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["A", "B", "C", "D"],
                "deck_condition": [1.0, 2.0, 3.0, 4.0],
            }
        )
        report = cleaner.generate_quality_report(df)
        assert report.total_observations == 4
        assert report.total_bridges == 4

    def test_empty_df_quality_report(self, cleaner, empty_rated_df):
        """Empty DataFrame produces valid report with zeros."""
        report = cleaner.generate_quality_report(empty_rated_df)
        assert report.total_observations == 0
        assert report.total_bridges == 0
        assert report.join_match_rate == 0.0
        assert report.culvert_proportion == 0.0
        assert report.invalid_value_counts == {}


# =============================================================================
# Test: Combined edge cases — pipeline methods chained
# =============================================================================


class TestCombinedEdgeCases:
    """Tests that chain multiple methods with tricky data."""

    def test_culvert_only_then_impute(self, cleaner_unified, culvert_only_df):
        """Unified culvert handling followed by imputation works correctly."""
        # After unified handling, deck/super/sub are filled from culvert_condition
        culvert_result = cleaner_unified.handle_culverts(culvert_only_df)
        # Imputation should find no NaN in deck/super/sub anymore
        imputed, report = cleaner_unified.impute_missing(culvert_result)
        assert imputed["deck_condition"].notna().all()
        assert imputed["superstructure_condition"].notna().all()
        assert imputed["substructure_condition"].notna().all()

    def test_separate_culvert_then_impute_fills_culvert_nan(self, cleaner, culvert_only_df):
        """Separate culvert handling + imputation: deck/super/sub still NaN (all-NaN column)."""
        culvert_result = cleaner.handle_culverts(culvert_only_df)
        imputed, report = cleaner.impute_missing(culvert_result)
        # All-NaN columns cannot be imputed (median is NaN)
        assert imputed["deck_condition"].isna().all()
        assert imputed["superstructure_condition"].isna().all()
        assert imputed["substructure_condition"].isna().all()

    def test_validate_then_decode_on_empty_df(self, cleaner):
        """Validate ratings and decode categoricals on empty DataFrame."""
        df = pd.DataFrame(
            {
                "deck_condition": pd.Series(dtype="float64"),
                "superstructure_condition": pd.Series(dtype="float64"),
                "substructure_condition": pd.Series(dtype="float64"),
                "culvert_condition": pd.Series(dtype="float64"),
                "lowest_applicable_rating": pd.Series(dtype="float64"),
                "maintenance_responsibility": pd.Series(dtype="str"),
                "scour_critical": pd.Series(dtype="str"),
            }
        )
        validated = cleaner.validate_ratings(df)
        decoded = cleaner.decode_categoricals(validated)
        assert len(decoded) == 0
        assert "has_invalid_rating" in decoded.columns
        assert "maintenance_responsibility_label" in decoded.columns

    def test_all_invalid_ratings_then_quality_report(self, cleaner):
        """All rows have invalid ratings; quality report reflects this."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["A", "B", "C"],
                "deck_condition": [-5.0, 15.0, -1.0],
                "superstructure_condition": [10.0, 11.0, 12.0],
                "substructure_condition": [5.0, 5.0, 5.0],
                "culvert_condition": [np.nan, np.nan, np.nan],
                "lowest_applicable_rating": [5.0, 5.0, 5.0],
            }
        )
        cleaner.validate_ratings(df)
        report = cleaner.generate_quality_report(df)
        # All 3 rows have at least one invalid rating
        assert report.invalid_value_counts["deck_condition"] == 3
        assert report.invalid_value_counts["superstructure_condition"] == 3

    def test_handle_culverts_empty_then_quality_report(self, cleaner):
        """Handle culverts on empty df, then quality report works."""
        df = pd.DataFrame(
            columns=[
                "culvert_condition",
                "deck_condition",
                "superstructure_condition",
                "substructure_condition",
            ]
        )
        cleaner.handle_culverts(df)
        report = cleaner.generate_quality_report(df)
        assert report.culvert_proportion == 0.0
        assert report.total_observations == 0

    def test_join_impute_validate_on_single_row(self, cleaner):
        """Single row passes through join + impute + validate without error."""
        inspections = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR001"],
                "deck_condition": [np.nan],
                "superstructure_condition": [6.0],
                "substructure_condition": [5.0],
                "culvert_condition": [np.nan],
                "aadt": [np.nan],
                "operating_rating": [np.nan],
                "inventory_rating": [np.nan],
                "inspection_sequence": [1],
            }
        )
        inventory = pd.DataFrame(
            {
                "challenge_bridge_id": ["BR001"],
                "county": ["Kent"],
                "inspection_sequence": ["1"],
            }
        )
        joined = cleaner.join_inventory(inspections, inventory)
        imputed, _ = cleaner.impute_missing(joined)
        # deck_condition was the only NaN among its own values;
        # single value NaN -> median is NaN -> no imputation
        validated = cleaner.validate_ratings(imputed)
        assert len(validated) == 1


# =============================================================================
# Test: impute_missing with mode strategy on uniform values
# =============================================================================


class TestImputeMissingModeStrategy:
    """Tests for mode imputation edge cases."""

    def test_mode_all_same_value(self):
        """Mode imputation with all-same values fills with that value."""
        config = CleaningConfig(imputation_strategy="mode")
        cleaner = DataCleaner(config)
        df = pd.DataFrame(
            {
                "deck_condition": [7.0, 7.0, 7.0, np.nan, np.nan],
            }
        )
        result, report = cleaner.impute_missing(df)
        assert result["deck_condition"].iloc[3] == 7.0
        assert result["deck_condition"].iloc[4] == 7.0
        assert report.imputed_counts["deck_condition"] == 2


# =============================================================================
# Test: handle_culverts with missing culvert_condition column
# =============================================================================


class TestHandleCulvertsMissingColumn:
    """Tests for handle_culverts() when culvert_condition column is absent."""

    def test_missing_column_all_non_culvert(self, cleaner):
        """If culvert_condition column missing, all flagged as non-culvert."""
        df = pd.DataFrame(
            {
                "deck_condition": [7.0, 6.0],
                "superstructure_condition": [6.0, 5.0],
                "substructure_condition": [5.0, 4.0],
            }
        )
        result = cleaner.handle_culverts(df)
        assert (result["is_culvert"] == False).all()
        assert cleaner._culvert_proportion == 0.0

    def test_missing_nonapplicable_columns(self, cleaner):
        """If deck/super/sub columns missing, culvert detection by condition only."""
        df = pd.DataFrame(
            {
                "culvert_condition": [7.0, np.nan, 5.0],
            }
        )
        result = cleaner.handle_culverts(df)
        # With no deck/super/sub columns, culvert is identified solely by
        # having culvert_condition populated
        assert result["is_culvert"].iloc[0] == True
        assert result["is_culvert"].iloc[1] == False
        assert result["is_culvert"].iloc[2] == True


# =============================================================================
# Test: validate_ratings with only some rating columns present
# =============================================================================


class TestValidateRatingsPartialColumns:
    """Tests for validate_ratings() when not all rating columns exist."""

    def test_single_rating_column(self, cleaner):
        """Works with only one of the expected rating columns."""
        df = pd.DataFrame(
            {
                "deck_condition": [7.0, -5.0, 3.0],
                "other_col": ["a", "b", "c"],
            }
        )
        result = cleaner.validate_ratings(df)
        assert "has_invalid_rating" in result.columns
        assert result.loc[1, "has_invalid_rating"] == True
        assert result.loc[0, "has_invalid_rating"] == False
        assert result.loc[2, "has_invalid_rating"] == False

    def test_no_rating_columns_at_all(self, cleaner):
        """Works gracefully when no rating columns are present."""
        df = pd.DataFrame(
            {
                "other_col": ["a", "b", "c"],
                "value": [1.0, 2.0, 3.0],
            }
        )
        result = cleaner.validate_ratings(df)
        # No invalid ratings found -> all False
        assert "has_invalid_rating" in result.columns
        assert (result["has_invalid_rating"] == False).all()
