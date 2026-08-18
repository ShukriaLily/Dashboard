"""Unit tests for training report generation."""

from __future__ import annotations

import json

from src.models.training_report import (
    _build_classification_section,
    _build_regression_section,
    _load_survival_report,
    _top_k_features,
    generate_training_report,
)


class TestTopKFeatures:
    """Tests for _top_k_features helper."""

    def test_returns_top_k_sorted_descending(self):
        importances = {"a": 10, "b": 50, "c": 30, "d": 20, "e": 40}
        result = _top_k_features(importances, k=3)
        assert len(result) == 3
        assert result[0] == {"feature": "b", "importance": 50}
        assert result[1] == {"feature": "e", "importance": 40}
        assert result[2] == {"feature": "c", "importance": 30}

    def test_returns_all_when_fewer_than_k(self):
        importances = {"x": 5, "y": 10}
        result = _top_k_features(importances, k=20)
        assert len(result) == 2
        assert result[0] == {"feature": "y", "importance": 10}

    def test_empty_dict_returns_empty_list(self):
        result = _top_k_features({}, k=5)
        assert result == []

    def test_default_k_is_20(self):
        importances = {f"feat_{i}": i for i in range(30)}
        result = _top_k_features(importances)
        assert len(result) == 20
        # First should be the highest
        assert result[0]["importance"] == 29


class TestBuildRegressionSection:
    """Tests for _build_regression_section."""

    def test_contains_all_required_fields(self):
        results = {
            "rmse": 0.85,
            "mae": 0.62,
            "r2": 0.78,
            "feature_importances": {"a": 100, "b": 50},
            "best_iteration": 120,
        }
        params = {"learning_rate": 0.05, "max_depth": 6}
        section = _build_regression_section(results, params)

        assert "hyperparameters" in section
        assert "metrics" in section
        assert "best_iteration" in section
        assert "feature_importances_top20" in section

    def test_metrics_extracted_correctly(self):
        results = {
            "rmse": 1.2,
            "mae": 0.9,
            "r2": 0.65,
            "feature_importances": {},
            "best_iteration": 50,
        }
        params = {}
        section = _build_regression_section(results, params)
        assert section["metrics"]["rmse"] == 1.2
        assert section["metrics"]["mae"] == 0.9
        assert section["metrics"]["r2"] == 0.65

    def test_feature_importances_limited_to_20(self):
        importances = {f"feat_{i}": float(i) for i in range(30)}
        results = {
            "rmse": 0.5,
            "mae": 0.3,
            "r2": 0.9,
            "feature_importances": importances,
            "best_iteration": 100,
        }
        params = {}
        section = _build_regression_section(results, params)
        assert len(section["feature_importances_top20"]) == 20


class TestBuildClassificationSection:
    """Tests for _build_classification_section."""

    def test_contains_all_required_fields(self):
        results = {
            "auc_roc": 0.89,
            "auc_pr": 0.72,
            "f1_score": 0.65,
            "positive_class_prevalence": 0.12,
            "decision_threshold": 0.5,
            "confusion_matrix": [[250, 10], [15, 32]],
            "feature_importances": {"a": 100},
            "best_iteration": 80,
        }
        params = {"objective": "binary"}
        section = _build_classification_section(results, params)

        assert "hyperparameters" in section
        assert "metrics" in section
        assert "best_iteration" in section
        assert "confusion_matrix" in section

    def test_metrics_mapped_correctly(self):
        results = {
            "auc_roc": 0.92,
            "auc_pr": 0.80,
            "f1_score": 0.70,
            "positive_class_prevalence": 0.15,
            "decision_threshold": 0.4,
            "confusion_matrix": [[200, 5], [10, 40]],
            "feature_importances": {},
            "best_iteration": 60,
        }
        params = {}
        section = _build_classification_section(results, params)
        assert section["metrics"]["auc_roc"] == 0.92
        assert section["metrics"]["f1"] == 0.70
        assert section["metrics"]["prevalence"] == 0.15
        assert section["metrics"]["threshold"] == 0.4


class TestLoadSurvivalReport:
    """Tests for _load_survival_report."""

    def test_returns_none_when_file_missing(self, tmp_path):
        result = _load_survival_report(tmp_path)
        assert result is None

    def test_loads_existing_report(self, tmp_path):
        # Create a fake survival report
        reports_dir = tmp_path / "outputs" / "reports"
        reports_dir.mkdir(parents=True)
        report_data = {
            "concordance_index_train": 0.95,
            "concordance_index_val": 0.72,
            "n_train": 485,
            "n_val": 209,
            "n_events_train": 20,
            "n_events_val": 13,
        }
        with open(reports_dir / "survival_training_report.json", "w") as f:
            json.dump(report_data, f)

        result = _load_survival_report(tmp_path)
        assert result is not None
        assert result["concordance_index_train"] == 0.95
        assert result["concordance_index_val"] == 0.72
        assert result["n_samples"] == 694
        assert result["n_events"] == 33


class TestGenerateTrainingReport:
    """Tests for the main generate_training_report function."""

    def test_generates_complete_report(self, tmp_path):
        # Create survival report to be consolidated
        reports_dir = tmp_path / "outputs" / "reports"
        reports_dir.mkdir(parents=True)
        survival_data = {
            "concordance_index_train": 0.90,
            "concordance_index_val": 0.70,
            "n_train": 400,
            "n_val": 200,
            "n_events_train": 15,
            "n_events_val": 10,
        }
        with open(reports_dir / "survival_training_report.json", "w") as f:
            json.dump(survival_data, f)

        output_file = tmp_path / "training_report.json"

        report = generate_training_report(
            regression_lgb_results={
                "rmse": 0.85,
                "mae": 0.62,
                "r2": 0.78,
                "feature_importances": {"a": 100},
                "best_iteration": 120,
            },
            regression_lgb_params={"learning_rate": 0.05},
            regression_xgb_results={
                "rmse": 0.88,
                "mae": 0.64,
                "r2": 0.76,
                "feature_importances": {"b": 90},
                "best_iteration": 150,
            },
            regression_xgb_params={"learning_rate": 0.05},
            classification_lgb_results={
                "auc_roc": 0.89,
                "auc_pr": 0.72,
                "f1_score": 0.65,
                "positive_class_prevalence": 0.12,
                "decision_threshold": 0.5,
                "confusion_matrix": [[250, 10], [15, 32]],
                "feature_importances": {"c": 80},
                "best_iteration": 80,
            },
            classification_lgb_params={"objective": "binary"},
            classification_xgb_results={
                "auc_roc": 0.87,
                "auc_pr": 0.70,
                "f1_score": 0.63,
                "positive_class_prevalence": 0.12,
                "decision_threshold": 0.5,
                "confusion_matrix": [[248, 12], [17, 30]],
                "feature_importances": {"d": 70},
                "best_iteration": 95,
            },
            classification_xgb_params={"objective": "binary:logistic"},
            data_split_info={
                "n_train": 718,
                "n_val": 307,
                "n_test": 875,
                "split_method": "GroupShuffleSplit",
                "group_column": "challenge_bridge_id",
            },
            project_root=tmp_path,
            output_path=output_file,
        )

        # Verify all sections present
        assert "regression_lgb" in report
        assert "regression_xgb" in report
        assert "classification_lgb" in report
        assert "classification_xgb" in report
        assert "survival" in report
        assert "data_split" in report
        assert "timestamp" in report

        # Verify file was written
        assert output_file.exists()
        with open(output_file) as f:
            loaded = json.load(f)
        assert loaded == report

    def test_handles_partial_data(self, tmp_path):
        """Report generation works with only regression data (no classification)."""
        output_file = tmp_path / "report.json"

        report = generate_training_report(
            regression_lgb_results={
                "rmse": 0.85,
                "mae": 0.62,
                "r2": 0.78,
                "feature_importances": {"a": 100},
                "best_iteration": 120,
            },
            regression_lgb_params={"learning_rate": 0.05},
            project_root=tmp_path,
            output_path=output_file,
        )

        assert "regression_lgb" in report
        assert "regression_xgb" not in report
        assert "classification_lgb" not in report
        assert "timestamp" in report

    def test_creates_output_directory(self, tmp_path):
        """Intermediate directories are created automatically."""
        output_file = tmp_path / "nested" / "deep" / "report.json"

        generate_training_report(
            regression_lgb_results={
                "rmse": 0.5,
                "mae": 0.3,
                "r2": 0.9,
                "feature_importances": {},
                "best_iteration": 50,
            },
            regression_lgb_params={},
            project_root=tmp_path,
            output_path=output_file,
        )

        assert output_file.exists()

    def test_timestamp_is_iso_format(self, tmp_path):
        output_file = tmp_path / "report.json"

        report = generate_training_report(
            regression_lgb_results={
                "rmse": 0.5,
                "mae": 0.3,
                "r2": 0.9,
                "feature_importances": {},
                "best_iteration": 50,
            },
            regression_lgb_params={},
            project_root=tmp_path,
            output_path=output_file,
        )

        # Timestamp should be parseable
        from datetime import datetime

        ts = report["timestamp"]
        assert "T" in ts  # ISO format separator
        # Should parse without error
        datetime.fromisoformat(ts)
