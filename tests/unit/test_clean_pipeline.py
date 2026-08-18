"""Unit tests for DataCleaner.clean() — full pipeline orchestration."""

import json
import os
import tempfile
from pathlib import Path

import pandas as pd
import pytest

from src.data_cleaner import CleanedDataBundle, CleaningConfig, DataCleaner


@pytest.fixture
def temp_data_dir(tmp_path, monkeypatch):
    """Create temporary CSV files and set working directory for artifact output."""
    # Change working directory so outputs/artifacts/ is created in tmp_path
    monkeypatch.chdir(tmp_path)

    # --- Inspection History CSV ---
    inspections = pd.DataFrame(
        {
            "inspection_observation_id": ["obs_1", "obs_2", "obs_3", "obs_4", "obs_5"],
            "challenge_bridge_id": ["BR001", "BR001", "BR002", "BR002", "BR003"],
            "snapshot_year": [2020, 2022, 2020, 2022, 2022],
            "deck_condition": [7.0, 6.0, float("nan"), float("nan"), 5.0],
            "superstructure_condition": [6.0, 5.0, float("nan"), float("nan"), 4.0],
            "substructure_condition": [7.0, 6.0, float("nan"), float("nan"), 5.0],
            "culvert_condition": [float("nan"), float("nan"), 6.0, 5.0, float("nan")],
            "lowest_applicable_rating": [6.0, 5.0, 6.0, 5.0, 4.0],
            "condition_class": ["Fair", "Fair", "Fair", "Fair", "Poor"],
            "feature_intersected": ["I-95", "I-95", "US-13", "US-13", "SR-1"],
            "year_built": [1980, 1980, 1990, 1990, 1970],
            "aadt": [15000.0, 15000.0, 8000.0, 8000.0, float("nan")],
            "structure_type_main": ["302", "302", "119", "119", "502"],
            "maintenance_responsibility": ["1", "1", "2", "2", "1"],
            "owner": ["1", "1", "2", "2", "1"],
            "inspection_frequency_months": [24.0, 24.0, 24.0, 24.0, 24.0],
            "scour_critical": ["8", "8", "N", "N", "5"],
            "operating_rating": [40.0, 38.0, 35.0, 33.0, float("nan")],
            "inventory_rating": [35.0, 33.0, 30.0, 28.0, float("nan")],
            "structural_evaluation": ["6", "5", "6", "5", "4"],
            "inspection_sequence": [1, 2, 1, 2, 1],
            "months_since_previous_inspection": [float("nan"), 24.0, float("nan"), 24.0, float("nan")],
            "months_since_first_inspection": [0.0, 24.0, 0.0, 24.0, 0.0],
        }
    )
    inspection_path = tmp_path / "inspections.csv"
    inspections.to_csv(inspection_path, index=False)

    # --- Inventory CSV ---
    inventory = pd.DataFrame(
        {
            "challenge_bridge_id": ["BR001", "BR002", "BR003"],
            "inspection_sequence": ["1", "1", "1"],
            "county": ["New Castle", "Kent", "Sussex"],
            "bridge_functional_class": ["2", "7", "19"],
            "bridge_material_type": ["3", "1", "5"],
            "bridge_structure_type": ["2", "19", "2"],
            "bridge_year_built": ["1,980", "1,990", "1,970"],
            "no_of_spans": [3.0, 1.0, 2.0],
            "span_length": ["120", "50", "80"],
            "length_of_bridge": ["360", "50", "160"],
            "approx_latitude": [39.74, 39.16, 38.54],
            "approx_longitude": [-75.55, -75.52, -75.06],
            "no_lanes_on_bridge": [4.0, 2.0, 2.0],
            "curb_to_curb_width": [48.0, 28.0, 32.0],
        }
    )
    inventory_path = tmp_path / "inventory.csv"
    inventory.to_csv(inventory_path, index=False)

    # --- Training Labels CSV ---
    labels = pd.DataFrame(
        {
            "inspection_observation_id": ["obs_1", "obs_2", "obs_3"],
            "next_lowest_applicable_rating": [5.0, 4.0, 5.0],
            "next_condition_class": ["Fair", "Poor", "Fair"],
            "rating_change": [-1.0, -1.0, -1.0],
            "deteriorated_next_inspection": [1.0, 1.0, 1.0],
            "class_worsened_next_inspection": [0.0, 1.0, 0.0],
            "months_to_next_inspection": [24.0, 24.0, 24.0],
        }
    )
    labels_path = tmp_path / "labels.csv"
    labels.to_csv(labels_path, index=False)

    # --- Test Observations CSV ---
    test_obs = pd.DataFrame(
        {
            "inspection_observation_id": ["obs_4", "obs_5"],
            "challenge_bridge_id": ["BR002", "BR003"],
            "inspection_sequence": [2, 1],
            "months_since_previous_inspection": [24.0, float("nan")],
            "required_prediction": ["next_lowest_applicable_rating", "next_lowest_applicable_rating"],
        }
    )
    test_path = tmp_path / "test_obs.csv"
    test_obs.to_csv(test_path, index=False)

    return {
        "inspection_path": str(inspection_path),
        "inventory_path": str(inventory_path),
        "labels_path": str(labels_path),
        "test_path": str(test_path),
        "tmp_path": tmp_path,
    }


@pytest.fixture
def cleaner():
    """Default DataCleaner with standard config."""
    return DataCleaner(CleaningConfig())


class TestCleanPipeline:
    """Tests for DataCleaner.clean() orchestration."""

    def test_returns_cleaned_data_bundle(self, cleaner, temp_data_dir):
        """clean() returns a CleanedDataBundle with correct types."""
        result = cleaner.clean(**{k: v for k, v in temp_data_dir.items() if k != "tmp_path"})
        assert isinstance(result, CleanedDataBundle)
        assert isinstance(result.train_df, pd.DataFrame)
        assert isinstance(result.test_df, pd.DataFrame)

    def test_train_rows_match_labels(self, cleaner, temp_data_dir):
        """Training set has one row per matching label."""
        result = cleaner.clean(**{k: v for k, v in temp_data_dir.items() if k != "tmp_path"})
        # Labels have 3 obs: obs_1, obs_2, obs_3 — all present in inspections
        assert len(result.train_df) == 3

    def test_test_rows_match_test_observations(self, cleaner, temp_data_dir):
        """Test set has one row per matching test observation."""
        result = cleaner.clean(**{k: v for k, v in temp_data_dir.items() if k != "tmp_path"})
        # Test obs have 2 obs: obs_4, obs_5 — both present in inspections
        assert len(result.test_df) == 2

    def test_train_contains_label_columns(self, cleaner, temp_data_dir):
        """Training DataFrame includes label columns from training labels."""
        result = cleaner.clean(**{k: v for k, v in temp_data_dir.items() if k != "tmp_path"})
        assert "next_lowest_applicable_rating" in result.train_df.columns
        assert "deteriorated_next_inspection" in result.train_df.columns
        assert "rating_change" in result.train_df.columns

    def test_test_contains_required_prediction(self, cleaner, temp_data_dir):
        """Test DataFrame includes the required_prediction metadata column."""
        result = cleaner.clean(**{k: v for k, v in temp_data_dir.items() if k != "tmp_path"})
        assert "required_prediction" in result.test_df.columns

    def test_parquet_files_saved(self, cleaner, temp_data_dir):
        """Parquet files are created in outputs/artifacts/."""
        cleaner.clean(**{k: v for k, v in temp_data_dir.items() if k != "tmp_path"})
        artifacts_dir = temp_data_dir["tmp_path"] / "outputs" / "artifacts"
        assert (artifacts_dir / "cleaned_train.parquet").exists()
        assert (artifacts_dir / "cleaned_test.parquet").exists()

    def test_quality_report_json_saved(self, cleaner, temp_data_dir):
        """Quality report JSON is created and valid."""
        cleaner.clean(**{k: v for k, v in temp_data_dir.items() if k != "tmp_path"})
        report_path = temp_data_dir["tmp_path"] / "outputs" / "artifacts" / "quality_report.json"
        assert report_path.exists()

        with open(report_path) as f:
            report = json.load(f)

        assert "missingness_rates" in report
        assert "join_match_rate" in report
        assert "culvert_proportion" in report
        assert "total_observations" in report
        assert "total_bridges" in report
        assert report["total_observations"] == 5
        assert report["total_bridges"] == 3

    def test_quality_report_dataclass(self, cleaner, temp_data_dir):
        """Quality report in the bundle has correct values."""
        result = cleaner.clean(**{k: v for k, v in temp_data_dir.items() if k != "tmp_path"})
        report = result.quality_report
        assert report.total_observations == 5
        assert report.total_bridges == 3
        assert report.culvert_proportion > 0  # BR002 has 2 culvert observations

    def test_is_culvert_column_added(self, cleaner, temp_data_dir):
        """Culvert handling adds is_culvert column."""
        result = cleaner.clean(**{k: v for k, v in temp_data_dir.items() if k != "tmp_path"})
        assert "is_culvert" in result.train_df.columns
        assert "is_culvert" in result.test_df.columns

    def test_has_invalid_rating_column_with_flag_strategy(self, cleaner, temp_data_dir):
        """Flag strategy adds has_invalid_rating column."""
        result = cleaner.clean(**{k: v for k, v in temp_data_dir.items() if k != "tmp_path"})
        assert "has_invalid_rating" in result.train_df.columns

    def test_parquet_roundtrip_preserves_data(self, cleaner, temp_data_dir):
        """Saved parquet files can be loaded and contain expected data."""
        result = cleaner.clean(**{k: v for k, v in temp_data_dir.items() if k != "tmp_path"})
        artifacts_dir = temp_data_dir["tmp_path"] / "outputs" / "artifacts"

        loaded_train = pd.read_parquet(artifacts_dir / "cleaned_train.parquet")
        loaded_test = pd.read_parquet(artifacts_dir / "cleaned_test.parquet")

        assert len(loaded_train) == len(result.train_df)
        assert len(loaded_test) == len(result.test_df)
        assert list(loaded_train.columns) == list(result.train_df.columns)
