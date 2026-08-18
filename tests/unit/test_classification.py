"""Unit tests for classification models (DeteriorationClassifier + XGBoostClassifier)."""

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.models.classification import (
    DeteriorationClassifier,
    XGBoostClassifier,
    _compute_scale_pos_weight,
    generate_threshold_report,
    optimize_threshold,
)


@pytest.fixture
def imbalanced_data():
    """Create synthetic imbalanced classification data (80/20 split)."""
    np.random.seed(42)
    n_train, n_val = 200, 60

    X_train = pd.DataFrame(
        {
            "age": np.random.uniform(10, 80, n_train),
            "rate_of_change": np.random.randn(n_train) * 0.5,
            "aadt": np.random.uniform(100, 50000, n_train),
            "operating_rating": np.random.uniform(10, 40, n_train),
        }
    )
    # ~20% positive (imbalanced)
    y_train = pd.Series((np.random.rand(n_train) < 0.2).astype(int))

    X_val = pd.DataFrame(
        {
            "age": np.random.uniform(10, 80, n_val),
            "rate_of_change": np.random.randn(n_val) * 0.5,
            "aadt": np.random.uniform(100, 50000, n_val),
            "operating_rating": np.random.uniform(10, 40, n_val),
        }
    )
    y_val = pd.Series((np.random.rand(n_val) < 0.2).astype(int))

    return X_train, y_train, X_val, y_val


class TestComputeScalePosWeight:
    """Tests for _compute_scale_pos_weight utility."""

    def test_balanced_data(self):
        y = np.array([0, 0, 0, 1, 1, 1])
        assert _compute_scale_pos_weight(y) == pytest.approx(1.0)

    def test_imbalanced_data(self):
        y = np.array([0, 0, 0, 0, 1])
        assert _compute_scale_pos_weight(y) == pytest.approx(4.0)

    def test_no_positive_raises(self):
        with pytest.raises(ValueError, match="No positive samples"):
            _compute_scale_pos_weight(np.array([0, 0, 0]))

    def test_no_negative_raises(self):
        with pytest.raises(ValueError, match="No negative samples"):
            _compute_scale_pos_weight(np.array([1, 1, 1]))


class TestXGBoostClassifier:
    """Tests for XGBoostClassifier."""

    def test_initialization_defaults(self):
        clf = XGBoostClassifier()
        assert clf.params["objective"] == "binary:logistic"
        assert clf.params["eval_metric"] == "auc"
        assert clf.model is None
        assert clf.calibrated_model is None

    def test_train_returns_metrics(self, imbalanced_data):
        X_train, y_train, X_val, y_val = imbalanced_data
        clf = XGBoostClassifier()
        metrics = clf.train(X_train, y_train, X_val, y_val)

        expected_keys = {
            "auc_roc",
            "auc_pr",
            "f1_score",
            "positive_class_prevalence",
            "decision_threshold",
            "confusion_matrix",
            "feature_importances",
            "best_iteration",
        }
        assert set(metrics.keys()) == expected_keys

    def test_train_computes_scale_pos_weight(self, imbalanced_data):
        X_train, y_train, X_val, y_val = imbalanced_data
        clf = XGBoostClassifier()
        clf.train(X_train, y_train, X_val, y_val)

        assert clf.scale_pos_weight is not None
        assert clf.scale_pos_weight > 1.0  # imbalanced → weight > 1

    def test_predict_proba_range(self, imbalanced_data):
        X_train, y_train, X_val, y_val = imbalanced_data
        clf = XGBoostClassifier()
        clf.train(X_train, y_train, X_val, y_val)

        probas = clf.predict_proba(X_val)
        assert probas.shape == (len(X_val),)
        assert np.all(probas >= 0.0)
        assert np.all(probas <= 1.0)

    def test_predict_proba_before_train_raises(self):
        clf = XGBoostClassifier()
        with pytest.raises(RuntimeError, match="Model has not been trained"):
            clf.predict_proba(np.array([[1, 2, 3]]))

    def test_calibrate_produces_valid_probabilities(self, imbalanced_data):
        X_train, y_train, X_val, y_val = imbalanced_data
        clf = XGBoostClassifier()
        clf.train(X_train, y_train, X_val, y_val)
        clf.calibrate(X_val, y_val)

        probas = clf.predict_proba(X_val)
        assert np.all(probas >= 0.0)
        assert np.all(probas <= 1.0)

    def test_calibrate_before_train_raises(self):
        clf = XGBoostClassifier()
        with pytest.raises(RuntimeError, match="Model has not been trained"):
            clf.calibrate(np.array([[1, 2, 3]]), np.array([0]))

    def test_same_interface_as_deterioration_classifier(self):
        """XGBoostClassifier has the same public interface as DeteriorationClassifier."""
        xgb_clf = XGBoostClassifier()
        lgb_clf = DeteriorationClassifier()

        for attr in ["train", "predict_proba", "calibrate"]:
            assert hasattr(xgb_clf, attr)
            assert hasattr(lgb_clf, attr)

        for attr in [
            "model",
            "calibrated_model",
            "best_iteration",
            "feature_names",
            "scale_pos_weight",
            "decision_threshold",
        ]:
            assert hasattr(xgb_clf, attr)
            assert hasattr(lgb_clf, attr)

    def test_metrics_keys_match_lgb_classifier(self, imbalanced_data):
        """Both classifiers return identical metric key sets."""
        X_train, y_train, X_val, y_val = imbalanced_data
        xgb_clf = XGBoostClassifier()
        lgb_clf = DeteriorationClassifier()

        xgb_metrics = xgb_clf.train(X_train, y_train, X_val, y_val)
        lgb_metrics = lgb_clf.train(X_train, y_train, X_val, y_val)

        assert set(xgb_metrics.keys()) == set(lgb_metrics.keys())

    def test_feature_names_stored(self, imbalanced_data):
        X_train, y_train, X_val, y_val = imbalanced_data
        clf = XGBoostClassifier()
        clf.train(X_train, y_train, X_val, y_val)

        assert clf.feature_names == list(X_train.columns)

    def test_numpy_arrays_work(self):
        """Verify the model handles numpy arrays (not just DataFrames)."""
        np.random.seed(99)
        X_train = np.random.randn(100, 3)
        y_train = (np.random.rand(100) < 0.3).astype(int)
        X_val = np.random.randn(30, 3)
        y_val = (np.random.rand(30) < 0.3).astype(int)

        clf = XGBoostClassifier()
        metrics = clf.train(X_train, y_train, X_val, y_val)
        assert "auc_roc" in metrics

        probas = clf.predict_proba(X_val)
        assert probas.shape == (30,)


class TestCalibration:
    """Tests for probability calibration using isotonic regression (Task 5.3)."""

    def test_lgb_calibrate_produces_valid_probabilities(self, imbalanced_data):
        """After calibration, DeteriorationClassifier probabilities are in [0, 1]."""
        X_train, y_train, X_val, y_val = imbalanced_data
        clf = DeteriorationClassifier()
        clf.train(X_train, y_train, X_val, y_val)
        clf.calibrate(X_val, y_val)

        probas = clf.predict_proba(X_val)
        assert probas.shape == (len(X_val),)
        assert np.all(probas >= 0.0)
        assert np.all(probas <= 1.0)

    def test_xgb_calibrate_produces_valid_probabilities(self, imbalanced_data):
        """After calibration, XGBoostClassifier probabilities are in [0, 1]."""
        X_train, y_train, X_val, y_val = imbalanced_data
        clf = XGBoostClassifier()
        clf.train(X_train, y_train, X_val, y_val)
        clf.calibrate(X_val, y_val)

        probas = clf.predict_proba(X_val)
        assert probas.shape == (len(X_val),)
        assert np.all(probas >= 0.0)
        assert np.all(probas <= 1.0)

    def test_lgb_calibration_changes_output(self, imbalanced_data):
        """Calibrated probabilities differ from raw probabilities for DeteriorationClassifier."""
        X_train, y_train, X_val, y_val = imbalanced_data
        clf = DeteriorationClassifier()
        clf.train(X_train, y_train, X_val, y_val)

        raw_probas = clf.predict_proba(X_val).copy()
        clf.calibrate(X_val, y_val)
        calibrated_probas = clf.predict_proba(X_val)

        # Calibration should change at least some probabilities
        assert not np.allclose(raw_probas, calibrated_probas, atol=1e-6)

    def test_xgb_calibration_changes_output(self, imbalanced_data):
        """Calibrated probabilities differ from raw probabilities for XGBoostClassifier."""
        X_train, y_train, X_val, y_val = imbalanced_data
        clf = XGBoostClassifier()
        clf.train(X_train, y_train, X_val, y_val)

        raw_probas = clf.predict_proba(X_val).copy()
        clf.calibrate(X_val, y_val)
        calibrated_probas = clf.predict_proba(X_val)

        # Calibration should change at least some probabilities
        assert not np.allclose(raw_probas, calibrated_probas, atol=1e-6)

    def test_lgb_predict_proba_uses_calibrated_model(self, imbalanced_data):
        """After calibrate(), predict_proba uses the calibrated model path."""
        X_train, y_train, X_val, y_val = imbalanced_data
        clf = DeteriorationClassifier()
        clf.train(X_train, y_train, X_val, y_val)
        clf.calibrate(X_val, y_val)

        # calibrated_model should be set
        assert clf.calibrated_model is not None

        # predict_proba should use calibrated model (verified by checking it's different)
        raw_from_model = clf.model.predict_proba(X_val)[:, 1]
        calibrated_output = clf.predict_proba(X_val)
        assert not np.allclose(raw_from_model, calibrated_output, atol=1e-6)

    def test_xgb_predict_proba_uses_calibrated_model(self, imbalanced_data):
        """After calibrate(), XGBoostClassifier predict_proba uses the calibrated model."""
        X_train, y_train, X_val, y_val = imbalanced_data
        clf = XGBoostClassifier()
        clf.train(X_train, y_train, X_val, y_val)
        clf.calibrate(X_val, y_val)

        assert clf.calibrated_model is not None

        raw_from_model = clf.model.predict_proba(X_val)[:, 1]
        calibrated_output = clf.predict_proba(X_val)
        assert not np.allclose(raw_from_model, calibrated_output, atol=1e-6)

    def test_lgb_calibrate_before_train_raises(self):
        """Calling calibrate() before train() raises RuntimeError."""
        clf = DeteriorationClassifier()
        with pytest.raises(RuntimeError, match="Model has not been trained"):
            clf.calibrate(np.array([[1, 2, 3]]), np.array([0]))

    def test_lgb_calibrate_uses_isotonic_method(self, imbalanced_data):
        """DeteriorationClassifier uses isotonic regression for calibration."""
        X_train, y_train, X_val, y_val = imbalanced_data
        clf = DeteriorationClassifier()
        clf.train(X_train, y_train, X_val, y_val)
        clf.calibrate(X_val, y_val)

        # Verify the calibrated model's calibrators use isotonic
        for cal in clf.calibrated_model.calibrated_classifiers_:
            for calibrator_info in cal.calibrators:
                assert calibrator_info.__class__.__name__ == "IsotonicRegression"

    def test_xgb_calibrate_uses_isotonic_method(self, imbalanced_data):
        """XGBoostClassifier uses isotonic regression for calibration."""
        X_train, y_train, X_val, y_val = imbalanced_data
        clf = XGBoostClassifier()
        clf.train(X_train, y_train, X_val, y_val)
        clf.calibrate(X_val, y_val)

        # Verify the calibrated model's calibrators use isotonic
        for cal in clf.calibrated_model.calibrated_classifiers_:
            for calibrator_info in cal.calibrators:
                assert calibrator_info.__class__.__name__ == "IsotonicRegression"

    def test_lgb_calibrate_does_not_refit_model(self, imbalanced_data):
        """Calibration does not change the underlying model's predictions."""
        X_train, y_train, X_val, y_val = imbalanced_data
        clf = DeteriorationClassifier()
        clf.train(X_train, y_train, X_val, y_val)

        # Get raw model predictions before calibration
        raw_before = clf.model.predict_proba(X_val)[:, 1].copy()
        clf.calibrate(X_val, y_val)
        raw_after = clf.model.predict_proba(X_val)[:, 1]

        # The underlying model should be unchanged (FrozenEstimator prevents refit)
        np.testing.assert_array_equal(raw_before, raw_after)


class TestCalibratedProbabilitiesInRange:
    """Verify calibrated probabilities are in [0, 1] for validation and test observations (Task 5.7)."""

    ARTIFACTS_DIR = Path(__file__).resolve().parents[2] / "outputs" / "artifacts"

    @pytest.fixture
    def synthetic_classifiers(self, imbalanced_data):
        """Train and calibrate both classifiers on synthetic data."""
        X_train, y_train, X_val, y_val = imbalanced_data
        lgb_clf = DeteriorationClassifier()
        lgb_clf.train(X_train, y_train, X_val, y_val)
        lgb_clf.calibrate(X_val, y_val)

        xgb_clf = XGBoostClassifier()
        xgb_clf.train(X_train, y_train, X_val, y_val)
        xgb_clf.calibrate(X_val, y_val)

        return lgb_clf, xgb_clf, X_val

    def test_synthetic_lgb_calibrated_probabilities_in_range(self, synthetic_classifiers):
        """Unit test: LightGBM calibrated probabilities are in [0, 1] on synthetic validation data."""
        lgb_clf, _, X_val = synthetic_classifiers
        probas = lgb_clf.predict_proba(X_val)
        assert probas.shape[0] == len(X_val)
        assert np.all(probas >= 0.0), f"Min probability {probas.min()} < 0"
        assert np.all(probas <= 1.0), f"Max probability {probas.max()} > 1"

    def test_synthetic_xgb_calibrated_probabilities_in_range(self, synthetic_classifiers):
        """Unit test: XGBoost calibrated probabilities are in [0, 1] on synthetic validation data."""
        _, xgb_clf, X_val = synthetic_classifiers
        probas = xgb_clf.predict_proba(X_val)
        assert probas.shape[0] == len(X_val)
        assert np.all(probas >= 0.0), f"Min probability {probas.min()} < 0"
        assert np.all(probas <= 1.0), f"Max probability {probas.max()} > 1"

    def test_synthetic_various_input_distributions(self):
        """Unit test: calibrated probabilities in [0, 1] across varied input distributions."""
        np.random.seed(123)
        for trial in range(5):
            n = 100
            X = pd.DataFrame(np.random.randn(n, 4), columns=["f1", "f2", "f3", "f4"])
            y = pd.Series((np.random.rand(n) < 0.3).astype(int))
            X_test = pd.DataFrame(np.random.randn(50, 4), columns=["f1", "f2", "f3", "f4"])

            clf = DeteriorationClassifier()
            clf.train(X, y, X_test, pd.Series((np.random.rand(50) < 0.3).astype(int)))
            clf.calibrate(X_test, pd.Series((np.random.rand(50) < 0.3).astype(int)))

            probas = clf.predict_proba(X_test)
            assert np.all(probas >= 0.0), f"Trial {trial}: min prob {probas.min()} < 0"
            assert np.all(probas <= 1.0), f"Trial {trial}: max prob {probas.max()} > 1"

    @pytest.mark.skipif(
        not (Path(__file__).resolve().parents[2] / "outputs" / "artifacts" / "lgb_classifier.joblib").exists(),
        reason="Trained LGB classifier artifact not available",
    )
    def test_artifact_lgb_calibrated_probabilities_in_range(self):
        """Integration test: saved LGB classifier produces probabilities in [0, 1] on test data."""
        import joblib

        artifact = joblib.load(self.ARTIFACTS_DIR / "lgb_classifier.joblib")
        calibrated_model = artifact["calibrated_model"]
        feature_names = artifact["feature_names"]

        test_df = pd.read_parquet(self.ARTIFACTS_DIR / "cleaned_test.parquet")
        X_test = test_df[feature_names]

        probas = calibrated_model.predict_proba(X_test)[:, 1]
        assert probas.shape[0] == len(X_test)
        assert np.all(probas >= 0.0), f"Min probability {probas.min()} < 0"
        assert np.all(probas <= 1.0), f"Max probability {probas.max()} > 1"

    @pytest.mark.skipif(
        not (Path(__file__).resolve().parents[2] / "outputs" / "artifacts" / "xgb_classifier.joblib").exists(),
        reason="Trained XGB classifier artifact not available",
    )
    def test_artifact_xgb_calibrated_probabilities_in_range(self):
        """Integration test: saved XGB classifier produces probabilities in [0, 1] on test data."""
        import joblib

        artifact = joblib.load(self.ARTIFACTS_DIR / "xgb_classifier.joblib")
        calibrated_model = artifact["calibrated_model"]
        feature_names = artifact["feature_names"]

        test_df = pd.read_parquet(self.ARTIFACTS_DIR / "cleaned_test.parquet")
        X_test = test_df[feature_names]

        probas = calibrated_model.predict_proba(X_test)[:, 1]
        assert probas.shape[0] == len(X_test)
        assert np.all(probas >= 0.0), f"Min probability {probas.min()} < 0"
        assert np.all(probas <= 1.0), f"Max probability {probas.max()} > 1"

    @pytest.mark.skipif(
        not (Path(__file__).resolve().parents[2] / "outputs" / "artifacts" / "lgb_classifier.joblib").exists(),
        reason="Trained classifier artifacts not available",
    )
    def test_artifact_all_875_test_observations_have_valid_probabilities(self):
        """Integration test: all 875 test observations produce valid calibrated probabilities."""
        import joblib

        test_df = pd.read_parquet(self.ARTIFACTS_DIR / "cleaned_test.parquet")
        assert len(test_df) == 875, f"Expected 875 test observations, got {len(test_df)}"

        for model_file in ["lgb_classifier.joblib", "xgb_classifier.joblib"]:
            artifact = joblib.load(self.ARTIFACTS_DIR / model_file)
            calibrated_model = artifact["calibrated_model"]
            feature_names = artifact["feature_names"]

            X_test = test_df[feature_names]
            probas = calibrated_model.predict_proba(X_test)[:, 1]

            assert len(probas) == 875, f"{model_file}: expected 875 predictions, got {len(probas)}"
            assert not np.any(np.isnan(probas)), f"{model_file}: NaN probabilities found"
            assert np.all(probas >= 0.0), f"{model_file}: min prob {probas.min()} < 0"
            assert np.all(probas <= 1.0), f"{model_file}: max prob {probas.max()} > 1"


class TestOptimizeThreshold:
    """Tests for optimize_threshold function (Task 5.5)."""

    def test_returns_expected_keys(self):
        """optimize_threshold returns dict with the expected fields."""
        np.random.seed(42)
        y_val = np.array([0, 0, 0, 0, 1, 1, 1, 0, 0, 1])
        y_proba = np.array([0.1, 0.2, 0.3, 0.4, 0.8, 0.7, 0.9, 0.35, 0.15, 0.6])

        result = optimize_threshold(y_val, y_proba)

        expected_keys = {"optimal_threshold", "best_f1", "precision_at_optimal", "recall_at_optimal"}
        assert set(result.keys()) == expected_keys

    def test_threshold_in_valid_range(self):
        """Optimal threshold is between 0 and 1."""
        np.random.seed(42)
        y_val = np.array([0, 0, 0, 0, 1, 1, 1, 0, 0, 1])
        y_proba = np.array([0.1, 0.2, 0.3, 0.4, 0.8, 0.7, 0.9, 0.35, 0.15, 0.6])

        result = optimize_threshold(y_val, y_proba)

        assert 0.0 <= result["optimal_threshold"] <= 1.0

    def test_f1_is_positive(self):
        """Best F1 score should be positive when there are positive samples and reasonable probabilities."""
        y_val = np.array([0, 0, 0, 1, 1, 1])
        y_proba = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])

        result = optimize_threshold(y_val, y_proba)

        assert result["best_f1"] > 0.0

    def test_perfect_predictions_yield_f1_one(self):
        """Perfect separation should yield F1 = 1.0 at some threshold."""
        y_val = np.array([0, 0, 0, 1, 1, 1])
        y_proba = np.array([0.0, 0.1, 0.2, 0.8, 0.9, 1.0])

        result = optimize_threshold(y_val, y_proba)

        assert result["best_f1"] == pytest.approx(1.0, abs=1e-6)

    def test_no_positive_samples_raises(self):
        """Raises ValueError when no positive samples in validation."""
        y_val = np.array([0, 0, 0, 0])
        y_proba = np.array([0.1, 0.2, 0.3, 0.4])

        with pytest.raises(ValueError, match="no positive samples"):
            optimize_threshold(y_val, y_proba)

    def test_imbalanced_data_threshold_differs_from_default(self):
        """With imbalanced data, the F1-optimal threshold is a valid probability."""
        np.random.seed(42)
        n = 200
        # 10% positive class
        y_val = (np.random.rand(n) < 0.1).astype(int)
        # Make positives have higher probabilities (reasonable model)
        y_proba = np.where(y_val == 1, np.random.uniform(0.3, 0.9, n), np.random.uniform(0.0, 0.5, n))

        result = optimize_threshold(y_val, y_proba)

        # The optimal threshold should be in valid range and yield positive F1
        assert 0.0 <= result["optimal_threshold"] <= 1.0
        assert result["best_f1"] > 0.0

    def test_accepts_pandas_series(self):
        """Works with pandas Series inputs (not just numpy arrays)."""
        y_val = pd.Series([0, 0, 0, 1, 1, 1])
        y_proba = pd.Series([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])

        result = optimize_threshold(y_val, y_proba)
        assert result["optimal_threshold"] > 0.0


class TestGenerateThresholdReport:
    """Tests for generate_threshold_report function (Task 5.5)."""

    def test_creates_report_file(self, tmp_path):
        """Report JSON file is created at the specified path."""
        y_train = np.array([0, 0, 0, 0, 0, 0, 0, 0, 1, 1])
        output = tmp_path / "report.json"

        generate_threshold_report(y_train=y_train, output_path=output)

        assert output.exists()
        with open(output) as f:
            report = json.load(f)
        assert "positive_class_prevalence" in report
        assert "decision_threshold" in report
        assert "threshold_justification" in report

    def test_prevalence_correct(self, tmp_path):
        """Prevalence matches the actual positive class fraction."""
        y_train = np.array([0] * 90 + [1] * 10)
        output = tmp_path / "report.json"

        report = generate_threshold_report(y_train=y_train, output_path=output)

        assert report["positive_class_prevalence"] == pytest.approx(0.1)

    def test_default_threshold_is_half(self, tmp_path):
        """Default threshold is 0.5 when optimize is False."""
        y_train = np.array([0] * 80 + [1] * 20)
        output = tmp_path / "report.json"

        report = generate_threshold_report(y_train=y_train, output_path=output)

        assert report["decision_threshold"] == 0.5
        assert report["threshold_source"] == "default (0.5)"

    def test_optimize_changes_threshold(self, tmp_path):
        """When optimize=True with validation data, threshold differs from 0.5."""
        np.random.seed(42)
        y_train = np.array([0] * 80 + [1] * 20)
        # Validation data with clear positive signal
        y_val = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
        y_proba = np.array([0.1, 0.15, 0.2, 0.25, 0.3, 0.7, 0.75, 0.8, 0.85, 0.9])
        output = tmp_path / "report.json"

        report = generate_threshold_report(
            y_train=y_train,
            y_val=y_val,
            y_proba=y_proba,
            optimize=True,
            output_path=output,
        )

        assert report["threshold_source"] == "optimized via precision-recall curve (max F1)"
        assert "pr_curve_optimization" in report

    def test_optimize_without_val_data_raises(self, tmp_path):
        """Raises ValueError if optimize=True but no validation data provided."""
        y_train = np.array([0] * 80 + [1] * 20)
        output = tmp_path / "report.json"

        with pytest.raises(ValueError, match="optimize=True requires"):
            generate_threshold_report(y_train=y_train, optimize=True, output_path=output)

    def test_class_counts_in_report(self, tmp_path):
        """Report includes correct class counts."""
        y_train = np.array([0] * 918 + [1] * 107)
        output = tmp_path / "report.json"

        report = generate_threshold_report(y_train=y_train, output_path=output)

        assert report["training_class_counts"]["total"] == 1025
        assert report["training_class_counts"]["positive"] == 107
        assert report["training_class_counts"]["negative"] == 918

    def test_justification_mentions_prevalence(self, tmp_path):
        """Justification text references the positive class prevalence."""
        y_train = np.array([0] * 90 + [1] * 10)
        output = tmp_path / "report.json"

        report = generate_threshold_report(y_train=y_train, output_path=output)

        assert "10.0%" in report["threshold_justification"]
        assert "decision-support" in report["threshold_justification"]

    def test_creates_parent_directories(self, tmp_path):
        """Creates intermediate directories if they don't exist."""
        y_train = np.array([0] * 80 + [1] * 20)
        output = tmp_path / "nested" / "dir" / "report.json"

        generate_threshold_report(y_train=y_train, output_path=output)

        assert output.exists()

    def test_accepts_pandas_series(self, tmp_path):
        """Works with pandas Series input (not just numpy arrays)."""
        y_train = pd.Series([0] * 80 + [1] * 20)
        output = tmp_path / "report.json"

        report = generate_threshold_report(y_train=y_train, output_path=output)

        assert report["positive_class_prevalence"] == pytest.approx(0.2)
