"""Unit tests for DataCleaner.decode_categoricals() method."""

import numpy as np
import pandas as pd
import pytest

from src.data_cleaner import CleaningConfig, DataCleaner


@pytest.fixture
def cleaner():
    """DataCleaner with default config."""
    config = CleaningConfig()
    return DataCleaner(config)


def _make_df(rows: list[dict]) -> pd.DataFrame:
    """Helper to build a DataFrame from row dicts."""
    return pd.DataFrame(rows)


class TestMaintenanceResponsibilityDecoding:
    """Tests for maintenance_responsibility NBI code decoding."""

    def test_known_codes_decoded_correctly(self, cleaner):
        """Known NBI codes map to correct labels."""
        df = _make_df([
            {"maintenance_responsibility": "1"},
            {"maintenance_responsibility": "4"},
            {"maintenance_responsibility": "11"},
            {"maintenance_responsibility": "26"},
            {"maintenance_responsibility": "32"},
            {"maintenance_responsibility": "70"},
        ])
        result = cleaner.decode_categoricals(df)
        expected = [
            "State Highway Agency",
            "City or Municipal Highway Agency",
            "State Park, Forest, or Reservation Agency",
            "Private (Other Than Railroad)",
            "Local Toll Authority",
            "Corps of Engineers (Civil)",
        ]
        assert result["maintenance_responsibility_label"].tolist() == expected

    def test_unknown_code_gets_unknown_label(self, cleaner):
        """Unknown codes are labeled as 'Unknown (<code>)'."""
        df = _make_df([{"maintenance_responsibility": "99"}])
        result = cleaner.decode_categoricals(df)
        assert result["maintenance_responsibility_label"].iloc[0] == "Unknown (99)"

    def test_nan_stays_nan(self, cleaner):
        """NaN values remain NaN in label column."""
        df = _make_df([{"maintenance_responsibility": None}])
        result = cleaner.decode_categoricals(df)
        assert pd.isna(result["maintenance_responsibility_label"].iloc[0])


class TestOwnerDecoding:
    """Tests for owner NBI code decoding."""

    def test_owner_uses_same_codes_as_maintenance_responsibility(self, cleaner):
        """Owner uses the same NBI code mapping as maintenance_responsibility."""
        df = _make_df([
            {"owner": "1"},
            {"owner": "27"},
            {"owner": "4"},
        ])
        result = cleaner.decode_categoricals(df)
        expected = [
            "State Highway Agency",
            "Railroad",
            "City or Municipal Highway Agency",
        ]
        assert result["owner_label"].tolist() == expected


class TestScourCriticalDecoding:
    """Tests for scour_critical NBI code decoding."""

    def test_known_codes_decoded(self, cleaner):
        """Standard NBI scour_critical codes decoded correctly."""
        df = _make_df([
            {"scour_critical": "N"},
            {"scour_critical": "9"},
            {"scour_critical": "8"},
            {"scour_critical": "5"},
            {"scour_critical": "3"},
            {"scour_critical": "0"},
        ])
        result = cleaner.decode_categoricals(df)
        expected = [
            "Bridge Not Over Waterway",
            "Foundations on Dry Land",
            "Stable (Foundations Above Scour)",
            "Low Risk (Stable, Within Limits)",
            "Serious (Unstable, Action Required)",
            "Bridge Has Failed",
        ]
        assert result["scour_critical_label"].tolist() == expected

    def test_u_and_t_codes(self, cleaner):
        """Special letter codes U and T are decoded."""
        df = _make_df([
            {"scour_critical": "U"},
            {"scour_critical": "T"},
        ])
        result = cleaner.decode_categoricals(df)
        assert result["scour_critical_label"].iloc[0] == "Unknown Foundation (Countermeasures Required)"
        assert result["scour_critical_label"].iloc[1] == "Over Tidal Waterway (Not Yet Evaluated)"


class TestStructureTypeMainDecoding:
    """Tests for structure_type_main decoding (combined material+design code)."""

    def test_known_combined_codes(self, cleaner):
        """Common NBI Item 43 combined codes decoded correctly."""
        df = _make_df([
            {"structure_type_main": "302"},
            {"structure_type_main": "502"},
            {"structure_type_main": "119"},
        ])
        result = cleaner.decode_categoricals(df)
        expected = [
            "Steel/Stringer",
            "Prestressed Concrete/Stringer",
            "Concrete/Culvert",
        ]
        assert result["structure_type_main_label"].tolist() == expected

    def test_all_nan_produces_all_nan_labels(self, cleaner):
        """When all values are NaN, all labels are NaN."""
        df = _make_df([
            {"structure_type_main": None},
            {"structure_type_main": None},
        ])
        result = cleaner.decode_categoricals(df)
        assert result["structure_type_main_label"].isna().all()


class TestInventoryColumnsWithDesc:
    """Tests for inventory columns that have paired _desc columns."""

    def test_uses_desc_column_when_available(self, cleaner):
        """When _desc column is present, it is used as the label source."""
        df = _make_df([
            {
                "bridge_functional_class": "2",
                "bridge_functional_class_desc": "PRINCIPAL ARTERIAL - OTHER (URBAN)",
            },
            {
                "bridge_functional_class": "7",
                "bridge_functional_class_desc": "MAJOR COLLECTOR (URBAN)",
            },
        ])
        result = cleaner.decode_categoricals(df)
        assert result["bridge_functional_class_label"].iloc[0] == "PRINCIPAL ARTERIAL - OTHER (URBAN)"
        assert result["bridge_functional_class_label"].iloc[1] == "MAJOR COLLECTOR (URBAN)"

    def test_falls_back_to_mapping_when_desc_is_nan(self, cleaner):
        """When _desc is NaN but code exists, falls back to mapping dict."""
        df = _make_df([
            {
                "bridge_functional_class": "0",
                "bridge_functional_class_desc": None,
            },
        ])
        result = cleaner.decode_categoricals(df)
        assert result["bridge_functional_class_label"].iloc[0] == "Not Classified"

    def test_uses_mapping_when_no_desc_column(self, cleaner):
        """When no _desc column exists, uses code mapping directly."""
        df = _make_df([
            {"bridge_material_type": "1"},
            {"bridge_material_type": "3"},
            {"bridge_material_type": "7"},
        ])
        result = cleaner.decode_categoricals(df)
        expected = ["Concrete", "Steel", "Timber"]
        assert result["bridge_material_type_label"].tolist() == expected

    def test_bridge_structure_type_with_desc(self, cleaner):
        """bridge_structure_type uses _desc column when available."""
        df = _make_df([
            {
                "bridge_structure_type": "2",
                "bridge_structure_type_desc": "STRINGER/MULTI-BEAM OR GIRDER",
            },
            {
                "bridge_structure_type": "19",
                "bridge_structure_type_desc": "CULVERT (INCLUDES FRAME CULVERTS)",
            },
        ])
        result = cleaner.decode_categoricals(df)
        assert result["bridge_structure_type_label"].iloc[0] == "STRINGER/MULTI-BEAM OR GIRDER"
        assert result["bridge_structure_type_label"].iloc[1] == "CULVERT (INCLUDES FRAME CULVERTS)"


class TestEdgeCases:
    """Tests for edge cases in decode_categoricals."""

    def test_empty_dataframe(self, cleaner):
        """Empty DataFrame produces empty result with label columns."""
        df = pd.DataFrame(columns=["maintenance_responsibility", "owner", "scour_critical"])
        result = cleaner.decode_categoricals(df)
        assert "maintenance_responsibility_label" in result.columns
        assert "owner_label" in result.columns
        assert "scour_critical_label" in result.columns
        assert len(result) == 0

    def test_no_categorical_columns_returns_unchanged(self, cleaner):
        """DataFrame with no known categorical columns is returned as-is."""
        df = _make_df([{"aadt": 5000, "deck_condition": 7.0}])
        result = cleaner.decode_categoricals(df)
        assert list(result.columns) == ["aadt", "deck_condition"]

    def test_does_not_modify_original_dataframe(self, cleaner):
        """Method returns a copy, not modifying the original."""
        df = _make_df([{"maintenance_responsibility": "1", "owner": "4"}])
        original_cols = list(df.columns)
        cleaner.decode_categoricals(df)
        assert list(df.columns) == original_cols
        assert "maintenance_responsibility_label" not in df.columns

    def test_row_count_preserved(self, cleaner):
        """Output has same number of rows as input."""
        df = _make_df([
            {"maintenance_responsibility": "1", "scour_critical": "N"},
            {"maintenance_responsibility": "4", "scour_critical": "8"},
            {"maintenance_responsibility": None, "scour_critical": None},
        ])
        result = cleaner.decode_categoricals(df)
        assert len(result) == 3

    def test_mixed_nan_and_valid_codes(self, cleaner):
        """Mix of NaN and valid codes handled correctly."""
        df = _make_df([
            {"maintenance_responsibility": "1"},
            {"maintenance_responsibility": None},
            {"maintenance_responsibility": "4"},
            {"maintenance_responsibility": None},
        ])
        result = cleaner.decode_categoricals(df)
        labels = result["maintenance_responsibility_label"].tolist()
        assert labels[0] == "State Highway Agency"
        assert pd.isna(labels[1])
        assert labels[2] == "City or Municipal Highway Agency"
        assert pd.isna(labels[3])

    def test_all_seven_columns_decoded_after_join(self, cleaner):
        """All 7 categorical columns produce labels when present."""
        df = _make_df([{
            "maintenance_responsibility": "1",
            "owner": "1",
            "scour_critical": "N",
            "structure_type_main": "302",
            "bridge_functional_class": "2",
            "bridge_material_type": "3",
            "bridge_structure_type": "2",
        }])
        result = cleaner.decode_categoricals(df)
        label_cols = [c for c in result.columns if c.endswith("_label")]
        assert len(label_cols) == 7
