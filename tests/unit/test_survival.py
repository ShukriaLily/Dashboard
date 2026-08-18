"""Unit tests for src/models/survival.py — survival target computation and model."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.models.survival import (
    SurvivalModel,
    _rating_to_condition_class,
    compute_survival_targets,
)


# --- Tests for _rating_to_condition_class ---


class TestRatingToConditionClass:
    def test_good_threshold(self):
        assert _rating_to_condition_class(7) == "Good"
        assert _rating_to_condition_class(8) == "Good"
        assert _rating_to_condition_class(9) == "Good"

    def test_fair_range(self):
        assert _rating_to_condition_class(5) == "Fair"
        assert _rating_to_condition_class(6) == "Fair"

    def test_poor_range(self):
        assert _rating_to_condition_class(0) == "Poor"
        assert _rating_to_condition_class(3) == "Poor"
        assert _rating_to_condition_class(4) == "Poor"

    def test_boundary_values(self):
        # Boundary between Fair and Good
        assert _rating_to_condition_class(6.9) == "Fair"
        assert _rating_to_condition_class(7.0) == "Good"
        # Boundary between Poor and Fair
        assert _rating_to_condition_class(4.9) == "Poor"
        assert _rating_to_condition_class(5.0) == "Fair"


# --- Tests for compute_survival_targets ---


class TestComputeSurvivalTargets:
    def test_missing_columns_raises(self):
        """Missing required columns should raise ValueError."""
        with pytest.raises(ValueError, match="Missing required columns"):
            compute_survival_targets(pd.DataFrame({"a": [1, 2]}))

    def test_single_inspection_excluded(self):
        """Bridges with only 1 inspection are excluded."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["A"],
                "inspection_sequence": [1],
                "lowest_applicable_rating": [7.0],
                "months_since_first_inspection": [0.0],
            }
        )
        result = compute_survival_targets(df)
        assert len(result) == 0

    def test_poor_bridge_excluded(self):
        """Poor bridges (rating <= 4) cannot worsen — excluded."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["P", "P"],
                "inspection_sequence": [1, 2],
                "lowest_applicable_rating": [4.0, 3.0],
                "months_since_first_inspection": [0.0, 24.0],
            }
        )
        result = compute_survival_targets(df)
        assert len(result) == 0

    def test_good_to_fair_event(self):
        """Good bridge dropping to Fair → event=1."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["A", "A"],
                "inspection_sequence": [1, 2],
                "lowest_applicable_rating": [7.0, 6.0],
                "months_since_first_inspection": [0.0, 24.0],
            }
        )
        result = compute_survival_targets(df)
        assert len(result) == 1
        row = result.iloc[0]
        assert row["event"] == 1
        assert row["time_to_event"] == 24.0
        assert row["initial_condition_class"] == "Good"

    def test_good_to_poor_event(self):
        """Good bridge dropping directly to Poor → event=1."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["A", "A"],
                "inspection_sequence": [1, 2],
                "lowest_applicable_rating": [8.0, 4.0],
                "months_since_first_inspection": [0.0, 30.0],
            }
        )
        result = compute_survival_targets(df)
        assert len(result) == 1
        row = result.iloc[0]
        assert row["event"] == 1
        assert row["time_to_event"] == 30.0
        assert row["initial_condition_class"] == "Good"

    def test_fair_to_poor_event(self):
        """Fair bridge dropping to Poor → event=1."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["B", "B", "B"],
                "inspection_sequence": [1, 2, 3],
                "lowest_applicable_rating": [5.0, 5.0, 4.0],
                "months_since_first_inspection": [0.0, 24.0, 48.0],
            }
        )
        result = compute_survival_targets(df)
        assert len(result) == 1
        row = result.iloc[0]
        assert row["event"] == 1
        assert row["time_to_event"] == 48.0
        assert row["initial_condition_class"] == "Fair"

    def test_censored_good_stays_good(self):
        """Good bridge remaining Good → event=0 (censored)."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["C", "C", "C"],
                "inspection_sequence": [1, 2, 3],
                "lowest_applicable_rating": [8.0, 7.0, 7.0],
                "months_since_first_inspection": [0.0, 24.0, 48.0],
            }
        )
        result = compute_survival_targets(df)
        assert len(result) == 1
        row = result.iloc[0]
        assert row["event"] == 0
        assert row["time_to_event"] == 48.0
        assert row["initial_condition_class"] == "Good"

    def test_censored_fair_stays_fair(self):
        """Fair bridge remaining Fair → event=0 (censored)."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["D", "D"],
                "inspection_sequence": [1, 2],
                "lowest_applicable_rating": [6.0, 5.0],
                "months_since_first_inspection": [0.0, 24.0],
            }
        )
        result = compute_survival_targets(df)
        assert len(result) == 1
        row = result.iloc[0]
        assert row["event"] == 0
        assert row["time_to_event"] == 24.0
        assert row["initial_condition_class"] == "Fair"

    def test_fallback_time_without_months_column(self):
        """Without months_since_first_inspection, estimates 24 months/cycle."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["E", "E", "E"],
                "inspection_sequence": [1, 2, 3],
                "lowest_applicable_rating": [7.0, 7.0, 6.0],
            }
        )
        result = compute_survival_targets(df)
        assert len(result) == 1
        row = result.iloc[0]
        assert row["event"] == 1
        # 2 cycles from start to worsening = 48 months
        assert row["time_to_event"] == 48.0

    def test_output_columns(self):
        """Verify output schema."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["X", "X"],
                "inspection_sequence": [1, 2],
                "lowest_applicable_rating": [7.0, 6.0],
                "months_since_first_inspection": [0.0, 24.0],
            }
        )
        result = compute_survival_targets(df)
        expected_cols = {
            "challenge_bridge_id",
            "time_to_event",
            "event",
            "initial_condition_class",
        }
        assert set(result.columns) == expected_cols

    def test_multiple_bridges(self):
        """Multiple bridges processed correctly."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["A", "A", "B", "B", "C", "C"],
                "inspection_sequence": [1, 2, 1, 2, 1, 2],
                "lowest_applicable_rating": [7.0, 6.0, 6.0, 6.0, 4.0, 3.0],
                "months_since_first_inspection": [
                    0.0, 24.0, 0.0, 24.0, 0.0, 24.0
                ],
            }
        )
        result = compute_survival_targets(df)
        # A: Good→Fair (event), B: Fair stays Fair (censored), C: Poor (excluded)
        assert len(result) == 2
        a_row = result[result["challenge_bridge_id"] == "A"].iloc[0]
        b_row = result[result["challenge_bridge_id"] == "B"].iloc[0]
        assert a_row["event"] == 1
        assert b_row["event"] == 0

    def test_time_to_event_always_positive(self):
        """time_to_event must always be > 0."""
        df = pd.DataFrame(
            {
                "challenge_bridge_id": ["Z", "Z"],
                "inspection_sequence": [1, 2],
                "lowest_applicable_rating": [7.0, 6.0],
                "months_since_first_inspection": [0.0, 0.0],  # Same timestamp
            }
        )
        result = compute_survival_targets(df)
        assert result.iloc[0]["time_to_event"] >= 1.0


# --- Tests for SurvivalModel ---


class TestSurvivalModel:
    def test_init_default_params(self):
        """Model initializes with sensible defaults."""
        model = SurvivalModel()
        assert model.model is None
        assert model.params["n_estimators"] == 200
        assert model.params["random_state"] == 42
        assert model.feature_names is None

    def test_init_custom_params(self):
        """Custom params override defaults."""
        model = SurvivalModel(params={"n_estimators": 100, "max_depth": 3})
        assert model.params["n_estimators"] == 100
        assert model.params["max_depth"] == 3

    def test_predict_before_train_raises(self):
        """Calling predict before train raises RuntimeError."""
        model = SurvivalModel()
        X = pd.DataFrame({"x": [1, 2, 3]})
        with pytest.raises(RuntimeError, match="not been trained"):
            model.predict_hazard(X)
        with pytest.raises(RuntimeError, match="not been trained"):
            model.predict_time_to_class_change(X)

    def test_train_and_predict(self):
        """Full train/predict cycle works."""
        np.random.seed(42)
        n = 50
        X = pd.DataFrame(
            {
                "age": np.random.randint(10, 80, n),
                "rating": np.random.uniform(5, 9, n),
            }
        )
        y_time = np.random.uniform(12, 60, n)
        y_event = np.random.binomial(1, 0.3, n)

        model = SurvivalModel(params={"n_estimators": 20, "max_depth": 2})
        result = model.train(X, y_time, y_event)

        assert "concordance_index" in result
        assert "n_samples" in result
        assert "n_events" in result
        assert result["n_samples"] == n

        # predict_hazard
        hazard = model.predict_hazard(X[:5])
        assert len(hazard) == 5
        assert hazard.name == "survival_hazard_score"

        # predict_time_to_class_change
        ttc = model.predict_time_to_class_change(X[:5])
        assert len(ttc) == 5
        assert ttc.name == "predicted_months_to_class_change"
        assert (ttc > 0).all()

    def test_feature_names_stored(self):
        """Feature names stored after training."""
        np.random.seed(42)
        X = pd.DataFrame({"feat_a": [1, 2, 3, 4, 5], "feat_b": [5, 4, 3, 2, 1]})
        y_time = np.array([12.0, 24.0, 36.0, 48.0, 60.0])
        y_event = np.array([1, 0, 1, 0, 1])

        model = SurvivalModel(params={"n_estimators": 10, "max_depth": 2})
        model.train(X, y_time, y_event)
        assert model.feature_names == ["feat_a", "feat_b"]


# --- Test for Concordance Index Validation (Task 6.4) ---


class TestConcordanceIndexValidation:
    """Verify trained survival model achieves C-index > 0.5 on validation set."""

    REPORT_PATH = Path("outputs/reports/survival_training_report.json")

    @pytest.mark.skipif(
        not Path("outputs/reports/survival_training_report.json").exists(),
        reason="Survival training report not found — run survival model training first",
    )
    def test_survival_concordance_above_random(self):
        """Verify trained survival model has C-index > 0.5 (better than random).

        Reads the survival training report produced by train_survival_model()
        and asserts that the validation concordance index exceeds the 0.5
        threshold, confirming the model discriminates better than chance.
        """
        with open(self.REPORT_PATH) as f:
            report = json.load(f)

        concordance_val = report["concordance_index_val"]
        assert concordance_val is not None, (
            "concordance_index_val is None — survival model may not have trained"
        )
        assert concordance_val > 0.5, (
            f"Validation C-index ({concordance_val:.4f}) must be > 0.5 "
            f"(better than random). Current model underperforms."
        )

    @pytest.mark.skipif(
        not Path("outputs/reports/survival_training_report.json").exists(),
        reason="Survival training report not found — run survival model training first",
    )
    def test_survival_concordance_train_above_val(self):
        """Training C-index should be >= validation C-index (no sign of error)."""
        with open(self.REPORT_PATH) as f:
            report = json.load(f)

        c_train = report["concordance_index_train"]
        c_val = report["concordance_index_val"]
        assert c_train is not None and c_val is not None
        # Train should generally be >= val (sanity check)
        assert c_train >= c_val * 0.9, (
            f"Training C-index ({c_train:.4f}) unexpectedly much lower than "
            f"validation ({c_val:.4f}) — potential data issue."
        )

    @pytest.mark.skipif(
        not Path("outputs/reports/survival_training_report.json").exists(),
        reason="Survival training report not found — run survival model training first",
    )
    def test_survival_report_has_required_fields(self):
        """Report must contain all expected fields for downstream consumption."""
        with open(self.REPORT_PATH) as f:
            report = json.load(f)

        required_fields = [
            "concordance_index_train",
            "concordance_index_val",
            "n_train",
            "n_val",
            "n_events_train",
            "n_events_val",
            "n_bridges_total",
            "n_bridges_eligible",
            "feature_names",
        ]
        for field in required_fields:
            assert field in report, f"Missing required field: {field}"
