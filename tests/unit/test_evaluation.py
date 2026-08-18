"""Unit tests for src/models/evaluation module.

Verifies:
- Overall RMSE, MAE, R² computation
- Per-condition-class breakdown (Good >= 7, Fair 5-6, Poor <= 4)
- evaluate_regression_model convenience function with a mock model
- Edge cases: single-class data, perfect predictions, single sample
"""

import numpy as np
import pandas as pd
import pytest

from src.models.evaluation import (
    CONDITION_CLASSES,
    ConditionClassMetrics,
    EvaluationReport,
    RegressionEvaluator,
    _assign_condition_class,
    evaluate_regression_model,
)


# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def evaluator() -> RegressionEvaluator:
    """Create a RegressionEvaluator instance."""
    return RegressionEvaluator()


@pytest.fixture
def mixed_class_data() -> tuple[np.ndarray, np.ndarray]:
    """True values spanning all three condition classes with known predictions."""
    # Good: 7, 8, 9
    # Fair: 5, 6
    # Poor: 3, 4
    y_true = np.array([7.0, 8.0, 9.0, 5.0, 6.0, 3.0, 4.0])
    y_pred = np.array([6.5, 7.8, 8.5, 5.2, 5.8, 3.5, 4.2])
    return y_true, y_pred


@pytest.fixture
def perfect_predictions() -> tuple[np.ndarray, np.ndarray]:
    """Perfect predictions — all metrics should be optimal."""
    y_true = np.array([7.0, 8.0, 5.0, 6.0, 3.0, 4.0])
    y_pred = y_true.copy()
    return y_true, y_pred


class FakeModel:
    """A simple model stub that returns stored predictions."""

    def __init__(self, predictions: np.ndarray) -> None:
        self._predictions = predictions

    def predict(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        return self._predictions


# =============================================================================
# Tests: _assign_condition_class
# =============================================================================


class TestAssignConditionClass:
    """Tests for the condition class assignment helper."""

    def test_good_class(self) -> None:
        """Ratings >= 7 should be 'Good'."""
        ratings = np.array([7.0, 8.0, 9.0])
        classes = _assign_condition_class(ratings)
        assert all(c == "Good" for c in classes)

    def test_fair_class(self) -> None:
        """Ratings 5-6 should be 'Fair'."""
        ratings = np.array([5.0, 6.0, 5.5, 6.9])
        classes = _assign_condition_class(ratings)
        assert all(c == "Fair" for c in classes)

    def test_poor_class(self) -> None:
        """Ratings <= 4 should be 'Poor'."""
        ratings = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 4.9])
        classes = _assign_condition_class(ratings)
        assert all(c == "Poor" for c in classes)

    def test_boundary_7_is_good(self) -> None:
        """Rating exactly 7 should be classified as Good."""
        classes = _assign_condition_class(np.array([7.0]))
        assert classes[0] == "Good"

    def test_boundary_5_is_fair(self) -> None:
        """Rating exactly 5 should be classified as Fair."""
        classes = _assign_condition_class(np.array([5.0]))
        assert classes[0] == "Fair"

    def test_boundary_4_is_poor(self) -> None:
        """Rating exactly 4 (< 5) should be classified as Poor."""
        classes = _assign_condition_class(np.array([4.0]))
        assert classes[0] == "Poor"

    def test_mixed_classes(self) -> None:
        """Mixed ratings should be classified correctly."""
        ratings = np.array([9.0, 6.0, 2.0, 7.0, 5.0, 4.0])
        classes = _assign_condition_class(ratings)
        expected = np.array(["Good", "Fair", "Poor", "Good", "Fair", "Poor"])
        np.testing.assert_array_equal(classes, expected)


# =============================================================================
# Tests: RegressionEvaluator.compute_overall_metrics
# =============================================================================


class TestComputeOverallMetrics:
    """Tests for overall metric computation."""

    def test_perfect_predictions(self, evaluator: RegressionEvaluator) -> None:
        """Perfect predictions should yield RMSE=0, MAE=0, R²=1."""
        y_true = np.array([5.0, 6.0, 7.0, 8.0])
        y_pred = y_true.copy()
        metrics = evaluator.compute_overall_metrics(y_true, y_pred)

        assert metrics["rmse"] == pytest.approx(0.0, abs=1e-10)
        assert metrics["mae"] == pytest.approx(0.0, abs=1e-10)
        assert metrics["r2"] == pytest.approx(1.0, abs=1e-10)

    def test_known_values(self, evaluator: RegressionEvaluator) -> None:
        """Check metrics against manually computed values."""
        y_true = np.array([3.0, 5.0, 7.0])
        y_pred = np.array([2.5, 5.5, 6.5])
        metrics = evaluator.compute_overall_metrics(y_true, y_pred)

        # MAE = mean(|0.5|, |0.5|, |0.5|) = 0.5
        assert metrics["mae"] == pytest.approx(0.5, abs=1e-10)
        # RMSE = sqrt(mean(0.25, 0.25, 0.25)) = sqrt(0.25) = 0.5
        assert metrics["rmse"] == pytest.approx(0.5, abs=1e-10)
        # R² = 1 - SS_res / SS_tot
        # SS_res = 0.25 + 0.25 + 0.25 = 0.75
        # SS_tot = (3-5)^2 + (5-5)^2 + (7-5)^2 = 4+0+4 = 8
        # R² = 1 - 0.75/8 = 0.90625
        assert metrics["r2"] == pytest.approx(0.90625, abs=1e-10)

    def test_returns_dict_keys(self, evaluator: RegressionEvaluator) -> None:
        """Should return dict with rmse, mae, r2 keys."""
        y = np.array([1.0, 2.0, 3.0])
        metrics = evaluator.compute_overall_metrics(y, y + 0.1)
        assert set(metrics.keys()) == {"rmse", "mae", "r2"}

    def test_accepts_pandas_series(self, evaluator: RegressionEvaluator) -> None:
        """Should accept pd.Series inputs."""
        y_true = pd.Series([5.0, 6.0, 7.0])
        y_pred = pd.Series([5.1, 6.1, 6.9])
        metrics = evaluator.compute_overall_metrics(y_true, y_pred)
        assert metrics["rmse"] > 0
        assert metrics["mae"] > 0


# =============================================================================
# Tests: RegressionEvaluator.compute_per_class_metrics
# =============================================================================


class TestComputePerClassMetrics:
    """Tests for per-condition-class metric computation."""

    def test_returns_metrics_for_all_present_classes(
        self, evaluator: RegressionEvaluator, mixed_class_data: tuple
    ) -> None:
        """Should return metrics for each class that has >= 2 samples."""
        y_true, y_pred = mixed_class_data
        results = evaluator.compute_per_class_metrics(y_true, y_pred)

        class_names = [r.condition_class for r in results]
        assert "Good" in class_names
        assert "Fair" in class_names
        assert "Poor" in class_names

    def test_sample_counts_correct(
        self, evaluator: RegressionEvaluator, mixed_class_data: tuple
    ) -> None:
        """Sample counts should match the number of true values in each class."""
        y_true, y_pred = mixed_class_data
        results = evaluator.compute_per_class_metrics(y_true, y_pred)

        by_class = {r.condition_class: r for r in results}
        assert by_class["Good"].n_samples == 3  # 7, 8, 9
        assert by_class["Fair"].n_samples == 2  # 5, 6
        assert by_class["Poor"].n_samples == 2  # 3, 4

    def test_perfect_predictions_per_class(
        self, evaluator: RegressionEvaluator, perfect_predictions: tuple
    ) -> None:
        """Perfect predictions should yield RMSE=0, MAE=0 per class."""
        y_true, y_pred = perfect_predictions
        results = evaluator.compute_per_class_metrics(y_true, y_pred)

        for cm in results:
            assert cm.rmse == pytest.approx(0.0, abs=1e-10)
            assert cm.mae == pytest.approx(0.0, abs=1e-10)

    def test_skips_empty_class(self, evaluator: RegressionEvaluator) -> None:
        """Classes with no samples should not appear in results."""
        # Only Good values
        y_true = np.array([7.0, 8.0, 9.0])
        y_pred = np.array([7.1, 7.9, 8.8])
        results = evaluator.compute_per_class_metrics(y_true, y_pred)

        class_names = [r.condition_class for r in results]
        assert "Good" in class_names
        assert "Fair" not in class_names
        assert "Poor" not in class_names

    def test_single_sample_class_has_nan_r2(
        self, evaluator: RegressionEvaluator
    ) -> None:
        """A class with exactly 1 sample should have NaN R² (undefined)."""
        # 1 Good, 2 Fair, 0 Poor
        y_true = np.array([7.0, 5.0, 6.0])
        y_pred = np.array([6.8, 5.2, 5.9])
        results = evaluator.compute_per_class_metrics(y_true, y_pred)

        by_class = {r.condition_class: r for r in results}
        assert by_class["Good"].n_samples == 1
        assert np.isnan(by_class["Good"].r2)
        assert by_class["Good"].rmse >= 0  # Still has valid RMSE/MAE


# =============================================================================
# Tests: RegressionEvaluator.evaluate (full)
# =============================================================================


class TestEvaluate:
    """Tests for the full evaluate method."""

    def test_returns_evaluation_report(
        self, evaluator: RegressionEvaluator, mixed_class_data: tuple
    ) -> None:
        """Should return an EvaluationReport dataclass."""
        y_true, y_pred = mixed_class_data
        report = evaluator.evaluate(y_true, y_pred)
        assert isinstance(report, EvaluationReport)

    def test_report_has_overall_and_per_class(
        self, evaluator: RegressionEvaluator, mixed_class_data: tuple
    ) -> None:
        """Report should have both overall metrics and per-class list."""
        y_true, y_pred = mixed_class_data
        report = evaluator.evaluate(y_true, y_pred)

        assert report.overall_rmse > 0
        assert report.overall_mae > 0
        assert len(report.per_class) > 0

    def test_to_dict_structure(
        self, evaluator: RegressionEvaluator, mixed_class_data: tuple
    ) -> None:
        """to_dict() should produce proper nested structure."""
        y_true, y_pred = mixed_class_data
        report = evaluator.evaluate(y_true, y_pred)
        d = report.to_dict()

        assert "overall_rmse" in d
        assert "overall_mae" in d
        assert "overall_r2" in d
        assert "per_class" in d
        assert isinstance(d["per_class"], dict)
        assert "Good" in d["per_class"]


# =============================================================================
# Tests: evaluate_regression_model convenience function
# =============================================================================


class TestEvaluateRegressionModel:
    """Tests for the top-level evaluate_regression_model function."""

    def test_returns_expected_keys(self) -> None:
        """Result dict should have overall metrics, per_class, and predictions."""
        y_true = np.array([7.0, 8.0, 5.0, 6.0, 3.0, 4.0])
        y_pred = np.array([6.8, 7.5, 5.3, 5.9, 3.2, 4.1])
        model = FakeModel(y_pred)
        X_val = np.zeros((len(y_true), 3))  # Dummy features

        result = evaluate_regression_model(model, X_val, y_true)

        assert "overall_rmse" in result
        assert "overall_mae" in result
        assert "overall_r2" in result
        assert "per_class" in result
        assert "predictions" in result

    def test_predictions_array_returned(self) -> None:
        """Should include the raw predictions in the result."""
        y_true = np.array([5.0, 6.0, 7.0])
        y_pred = np.array([5.1, 6.2, 6.8])
        model = FakeModel(y_pred)
        X_val = np.zeros((len(y_true), 2))

        result = evaluate_regression_model(model, X_val, y_true)
        np.testing.assert_array_equal(result["predictions"], y_pred)

    def test_works_with_pandas_inputs(self) -> None:
        """Should accept pd.DataFrame and pd.Series inputs."""
        y_true = pd.Series([7.0, 8.0, 5.0, 6.0, 3.0, 4.0])
        y_pred = np.array([7.1, 7.9, 5.2, 6.1, 3.3, 3.8])
        model = FakeModel(y_pred)
        X_val = pd.DataFrame({"f1": [1, 2, 3, 4, 5, 6], "f2": [6, 5, 4, 3, 2, 1]})

        result = evaluate_regression_model(model, X_val, y_true)
        assert result["overall_rmse"] > 0

    def test_per_class_has_correct_structure(self) -> None:
        """per_class dict should map class names to metric dicts."""
        y_true = np.array([7.0, 8.0, 9.0, 5.0, 6.0, 3.0, 4.0])
        y_pred = np.array([6.5, 7.8, 8.5, 5.2, 5.8, 3.5, 4.2])
        model = FakeModel(y_pred)
        X_val = np.zeros((len(y_true), 2))

        result = evaluate_regression_model(model, X_val, y_true)

        for class_name in ["Good", "Fair", "Poor"]:
            assert class_name in result["per_class"]
            class_metrics = result["per_class"][class_name]
            assert "n_samples" in class_metrics
            assert "rmse" in class_metrics
            assert "mae" in class_metrics
            assert "r2" in class_metrics


# =============================================================================
# Classification Evaluation Tests (Task 5.4)
# =============================================================================

from src.models.evaluation import (
    ClassificationEvaluationReport,
    ClassificationEvaluator,
    evaluate_classification_model,
)


class FakeClassificationModel:
    """A simple model stub that returns stored probabilities."""

    def __init__(self, probabilities: np.ndarray) -> None:
        self._probabilities = probabilities

    def predict_proba(self, X: np.ndarray | pd.DataFrame) -> np.ndarray:
        return self._probabilities


# =============================================================================
# Tests: ClassificationEvaluator.compute_metrics
# =============================================================================


class TestClassificationEvaluator:
    """Tests for the ClassificationEvaluator class."""

    def test_perfect_separation(self) -> None:
        """Perfect probability predictions should yield AUC-ROC = 1.0."""
        evaluator = ClassificationEvaluator(decision_threshold=0.5)
        y_true = np.array([0, 0, 0, 1, 1, 1])
        y_proba = np.array([0.1, 0.2, 0.3, 0.8, 0.9, 1.0])

        report = evaluator.compute_metrics(y_true, y_proba)

        assert report.auc_roc == pytest.approx(1.0)
        assert report.f1 == pytest.approx(1.0)
        assert report.true_positives == 3
        assert report.true_negatives == 3
        assert report.false_positives == 0
        assert report.false_negatives == 0

    def test_random_predictions_auc_around_half(self) -> None:
        """Random predictions should have AUC-ROC approximately 0.5."""
        np.random.seed(42)
        n = 1000
        y_true = np.random.randint(0, 2, n)
        y_proba = np.random.rand(n)

        evaluator = ClassificationEvaluator()
        report = evaluator.compute_metrics(y_true, y_proba)

        # With random predictions, AUC should be close to 0.5
        assert 0.4 < report.auc_roc < 0.6

    def test_confusion_matrix_shape(self) -> None:
        """Confusion matrix should be 2x2."""
        evaluator = ClassificationEvaluator()
        y_true = np.array([0, 0, 1, 1, 0, 1])
        y_proba = np.array([0.2, 0.4, 0.7, 0.8, 0.6, 0.3])

        report = evaluator.compute_metrics(y_true, y_proba)

        assert len(report.confusion_matrix) == 2
        assert len(report.confusion_matrix[0]) == 2
        assert len(report.confusion_matrix[1]) == 2

    def test_confusion_matrix_sums_to_total(self) -> None:
        """All elements of confusion matrix should sum to total samples."""
        evaluator = ClassificationEvaluator()
        y_true = np.array([0, 0, 0, 1, 1, 1, 0, 1])
        y_proba = np.array([0.1, 0.3, 0.7, 0.8, 0.6, 0.9, 0.2, 0.4])

        report = evaluator.compute_metrics(y_true, y_proba)

        total = (
            report.true_negatives
            + report.false_positives
            + report.false_negatives
            + report.true_positives
        )
        assert total == len(y_true)

    def test_threshold_affects_predictions(self) -> None:
        """Changing threshold should change binary predictions and F1."""
        y_true = np.array([0, 0, 0, 1, 1, 1])
        y_proba = np.array([0.3, 0.4, 0.55, 0.6, 0.7, 0.8])

        evaluator_low = ClassificationEvaluator(decision_threshold=0.35)
        evaluator_high = ClassificationEvaluator(decision_threshold=0.75)

        report_low = evaluator_low.compute_metrics(y_true, y_proba)
        report_high = evaluator_high.compute_metrics(y_true, y_proba)

        # Lower threshold → more positive predictions → more FP
        assert report_low.false_positives >= report_high.false_positives
        # AUC-ROC should be the same (threshold-independent)
        assert report_low.auc_roc == pytest.approx(report_high.auc_roc)

    def test_raises_on_single_class(self) -> None:
        """Should raise ValueError if y_true has only one class."""
        evaluator = ClassificationEvaluator()
        y_true = np.array([0, 0, 0, 0])
        y_proba = np.array([0.1, 0.2, 0.3, 0.4])

        with pytest.raises(ValueError, match="must contain both"):
            evaluator.compute_metrics(y_true, y_proba)

    def test_accepts_pandas_inputs(self) -> None:
        """Should accept pd.Series for both y_true and y_proba."""
        evaluator = ClassificationEvaluator()
        y_true = pd.Series([0, 0, 1, 1, 0, 1])
        y_proba = pd.Series([0.2, 0.3, 0.8, 0.7, 0.4, 0.9])

        report = evaluator.compute_metrics(y_true, y_proba)
        assert 0.0 <= report.auc_roc <= 1.0
        assert 0.0 <= report.f1 <= 1.0

    def test_report_to_dict_keys(self) -> None:
        """to_dict() should include all expected keys."""
        evaluator = ClassificationEvaluator()
        y_true = np.array([0, 0, 1, 1])
        y_proba = np.array([0.2, 0.3, 0.7, 0.8])

        report = evaluator.compute_metrics(y_true, y_proba)
        d = report.to_dict()

        expected_keys = {
            "auc_roc",
            "auc_pr",
            "f1_score",
            "decision_threshold",
            "confusion_matrix",
            "true_negatives",
            "false_positives",
            "false_negatives",
            "true_positives",
        }
        assert set(d.keys()) == expected_keys

    def test_format_confusion_matrix_readable(self) -> None:
        """format_confusion_matrix() should produce a multi-line string."""
        evaluator = ClassificationEvaluator()
        y_true = np.array([0, 0, 1, 1])
        y_proba = np.array([0.2, 0.3, 0.7, 0.8])

        report = evaluator.compute_metrics(y_true, y_proba)
        formatted = report.format_confusion_matrix()

        assert "Confusion Matrix:" in formatted
        assert "Predicted Neg" in formatted
        assert "Predicted Pos" in formatted
        assert "Actual Neg" in formatted
        assert "Actual Pos" in formatted


# =============================================================================
# Tests: evaluate_classification_model convenience function
# =============================================================================


class TestEvaluateClassificationModel:
    """Tests for the top-level evaluate_classification_model function."""

    def test_returns_expected_keys(self) -> None:
        """Result dict should have all metric keys plus probabilities."""
        y_true = np.array([0, 0, 0, 1, 1, 1])
        y_proba = np.array([0.1, 0.2, 0.3, 0.8, 0.9, 1.0])
        model = FakeClassificationModel(y_proba)
        X_val = np.zeros((len(y_true), 3))

        result = evaluate_classification_model(model, X_val, y_true)

        expected_keys = {
            "auc_roc",
            "auc_pr",
            "f1_score",
            "decision_threshold",
            "confusion_matrix",
            "true_negatives",
            "false_positives",
            "false_negatives",
            "true_positives",
            "confusion_matrix_report",
            "probabilities",
        }
        assert set(result.keys()) == expected_keys

    def test_probabilities_returned(self) -> None:
        """Should include the raw probabilities in the result."""
        y_true = np.array([0, 1, 0, 1])
        y_proba = np.array([0.1, 0.9, 0.2, 0.8])
        model = FakeClassificationModel(y_proba)
        X_val = np.zeros((len(y_true), 2))

        result = evaluate_classification_model(model, X_val, y_true)
        np.testing.assert_array_equal(result["probabilities"], y_proba)

    def test_custom_threshold(self) -> None:
        """Custom decision threshold should be used."""
        y_true = np.array([0, 0, 1, 1])
        y_proba = np.array([0.3, 0.6, 0.7, 0.9])
        model = FakeClassificationModel(y_proba)
        X_val = np.zeros((len(y_true), 2))

        result = evaluate_classification_model(model, X_val, y_true, decision_threshold=0.65)

        assert result["decision_threshold"] == 0.65

    def test_works_with_trained_classifier(self) -> None:
        """Should work end-to-end with a real trained classifier."""
        from src.models.classification import DeteriorationClassifier

        np.random.seed(42)
        n_train, n_val = 100, 30
        X_train = pd.DataFrame({
            "f1": np.random.randn(n_train),
            "f2": np.random.randn(n_train),
            "f3": np.random.randn(n_train),
        })
        y_train = pd.Series((np.random.rand(n_train) < 0.3).astype(int))
        X_val = pd.DataFrame({
            "f1": np.random.randn(n_val),
            "f2": np.random.randn(n_val),
            "f3": np.random.randn(n_val),
        })
        y_val = pd.Series((np.random.rand(n_val) < 0.3).astype(int))

        clf = DeteriorationClassifier()
        clf.train(X_train, y_train, X_val, y_val)

        result = evaluate_classification_model(clf, X_val, y_val)

        assert 0.0 <= result["auc_roc"] <= 1.0
        assert 0.0 <= result["auc_pr"] <= 1.0
        assert 0.0 <= result["f1_score"] <= 1.0
        assert len(result["confusion_matrix"]) == 2
        assert isinstance(result["confusion_matrix_report"], str)
