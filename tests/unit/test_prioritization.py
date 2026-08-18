"""Unit tests for the prioritization module — survival hazard loading and normalization."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.prioritization import (
    _DEFAULT_HAZARD_SCORE,
    _min_max_normalize,
    join_survival_hazard,
    load_survival_hazard,
)


# =============================================================================
# Tests for _min_max_normalize
# =============================================================================


class TestMinMaxNormalize:
    """Tests for the _min_max_normalize helper."""

    def test_basic_normalization(self):
        """Normalizes values to [0, 1] based on min and max."""
        s = pd.Series([2.0, 4.0, 6.0, 8.0, 10.0])
        result = _min_max_normalize(s)
        expected = pd.Series([0.0, 0.25, 0.5, 0.75, 1.0])
        pd.testing.assert_series_equal(result, expected, check_names=False)

    def test_all_same_values(self):
        """When all values are identical, returns 0.5."""
        s = pd.Series([5.0, 5.0, 5.0])
        result = _min_max_normalize(s)
        assert (result == _DEFAULT_HAZARD_SCORE).all()

    def test_nan_values_preserved(self):
        """NaN values remain NaN after normalization."""
        s = pd.Series([1.0, np.nan, 3.0, 5.0])
        result = _min_max_normalize(s)
        assert result.isna().sum() == 1
        assert np.isnan(result.iloc[1])
        # Non-NaN values should be in [0, 1]
        non_nan = result.dropna()
        assert non_nan.min() >= 0.0
        assert non_nan.max() <= 1.0

    def test_two_values(self):
        """Minimum maps to 0, maximum maps to 1."""
        s = pd.Series([3.0, 7.0])
        result = _min_max_normalize(s)
        assert result.iloc[0] == 0.0
        assert result.iloc[1] == 1.0

    def test_negative_values(self):
        """Works correctly with negative values."""
        s = pd.Series([-10.0, 0.0, 10.0])
        result = _min_max_normalize(s)
        expected = pd.Series([0.0, 0.5, 1.0])
        pd.testing.assert_series_equal(result, expected, check_names=False)


# =============================================================================
# Tests for load_survival_hazard
# =============================================================================


class TestLoadSurvivalHazard:
    """Tests for loading and normalizing survival hazard scores."""

    def test_loads_valid_csv(self, tmp_path):
        """Loads a valid survival predictions CSV and normalizes scores."""
        csv_content = (
            "inspection_observation_id,survival_hazard_score,predicted_months_to_class_change\n"
            "B-001,0.2,48.0\n"
            "B-002,0.6,36.0\n"
            "B-003,1.0,24.0\n"
        )
        predictions_dir = tmp_path / "predictions"
        predictions_dir.mkdir()
        (predictions_dir / "survival_predictions.csv").write_text(csv_content)

        result = load_survival_hazard(str(predictions_dir))

        assert len(result) == 3
        assert "inspection_observation_id" in result.columns
        assert "survival_hazard_score" in result.columns
        # Check normalization to [0, 1]
        assert result["survival_hazard_score"].min() == pytest.approx(0.0)
        assert result["survival_hazard_score"].max() == pytest.approx(1.0)

    def test_missing_file_returns_empty(self, tmp_path):
        """Returns empty DataFrame when file is missing."""
        result = load_survival_hazard(str(tmp_path / "nonexistent"))
        assert result.empty
        assert "inspection_observation_id" in result.columns
        assert "survival_hazard_score" in result.columns

    def test_empty_file_returns_empty(self, tmp_path):
        """Returns empty DataFrame when file exists but is empty."""
        predictions_dir = tmp_path / "predictions"
        predictions_dir.mkdir()
        csv_path = predictions_dir / "survival_predictions.csv"
        csv_path.write_text(
            "inspection_observation_id,survival_hazard_score,predicted_months_to_class_change\n"
        )

        result = load_survival_hazard(str(predictions_dir))
        assert result.empty

    def test_missing_hazard_column_returns_empty(self, tmp_path):
        """Returns empty DataFrame when required column is missing."""
        csv_content = "inspection_observation_id,some_other_column\nB-001,42\n"
        predictions_dir = tmp_path / "predictions"
        predictions_dir.mkdir()
        (predictions_dir / "survival_predictions.csv").write_text(csv_content)

        result = load_survival_hazard(str(predictions_dir))
        assert result.empty

    def test_normalization_produces_valid_range(self, tmp_path):
        """All normalized scores are in [0, 1]."""
        # Use diverse hazard scores
        ids = [f"B-{i:04d}" for i in range(100)]
        scores = np.random.default_rng(42).uniform(0.1, 2.5, size=100)
        df = pd.DataFrame(
            {
                "inspection_observation_id": ids,
                "survival_hazard_score": scores,
                "predicted_months_to_class_change": [56.0] * 100,
            }
        )
        predictions_dir = tmp_path / "predictions"
        predictions_dir.mkdir()
        df.to_csv(predictions_dir / "survival_predictions.csv", index=False)

        result = load_survival_hazard(str(predictions_dir))
        assert result["survival_hazard_score"].min() >= 0.0
        assert result["survival_hazard_score"].max() <= 1.0


# =============================================================================
# Tests for join_survival_hazard
# =============================================================================


class TestJoinSurvivalHazard:
    """Tests for joining survival hazard with other predictions."""

    def test_join_with_valid_data(self, tmp_path):
        """Joins survival hazard with predictions on observation ID."""
        # Create survival predictions
        csv_content = (
            "inspection_observation_id,survival_hazard_score,predicted_months_to_class_change\n"
            "B-001,0.3,48.0\n"
            "B-002,0.7,36.0\n"
            "B-003,1.1,24.0\n"
        )
        predictions_dir = tmp_path / "predictions"
        predictions_dir.mkdir()
        (predictions_dir / "survival_predictions.csv").write_text(csv_content)

        # Create prediction data to join with
        predictions = pd.DataFrame(
            {
                "inspection_observation_id": ["B-001", "B-002", "B-003"],
                "predicted_next_rating": [6.5, 5.2, 4.1],
            }
        )

        result = join_survival_hazard(predictions, str(predictions_dir))

        assert "survival_hazard_score" in result.columns
        assert len(result) == 3
        # All scores should be in [0, 1]
        assert result["survival_hazard_score"].between(0, 1).all()

    def test_missing_file_uses_default(self, tmp_path):
        """Uses default hazard score when survival file is missing."""
        predictions = pd.DataFrame(
            {
                "inspection_observation_id": ["B-001", "B-002"],
                "predicted_next_rating": [7.0, 5.0],
            }
        )

        result = join_survival_hazard(predictions, str(tmp_path / "nonexistent"))

        assert "survival_hazard_score" in result.columns
        assert (result["survival_hazard_score"] == _DEFAULT_HAZARD_SCORE).all()

    def test_partial_match_fills_default(self, tmp_path):
        """Observations without matching hazard get the default score."""
        csv_content = (
            "inspection_observation_id,survival_hazard_score,predicted_months_to_class_change\n"
            "B-001,0.5,48.0\n"
            "B-002,1.0,36.0\n"
        )
        predictions_dir = tmp_path / "predictions"
        predictions_dir.mkdir()
        (predictions_dir / "survival_predictions.csv").write_text(csv_content)

        predictions = pd.DataFrame(
            {
                "inspection_observation_id": ["B-001", "B-002", "B-999"],
                "predicted_next_rating": [6.0, 5.0, 4.0],
            }
        )

        result = join_survival_hazard(predictions, str(predictions_dir))

        assert len(result) == 3
        # B-999 should get default
        b999_score = result.loc[
            result["inspection_observation_id"] == "B-999", "survival_hazard_score"
        ].iloc[0]
        assert b999_score == _DEFAULT_HAZARD_SCORE

    def test_does_not_mutate_input(self, tmp_path):
        """Verifies input DataFrame is not modified."""
        predictions = pd.DataFrame(
            {
                "inspection_observation_id": ["B-001"],
                "predicted_next_rating": [7.0],
            }
        )
        original_cols = list(predictions.columns)

        join_survival_hazard(predictions, str(tmp_path / "nonexistent"))

        # Input should not have been modified
        assert list(predictions.columns) == original_cols
