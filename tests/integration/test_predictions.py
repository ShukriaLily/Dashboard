"""Integration tests validating the bridge predictions output file.

Validates:
- Exactly 875 rows (one per test observation)
- All predicted_next_rating values in [0, 9]
- All deterioration_probability values in [0, 1]
- All inspection_observation_id values present (no nulls)
- No NaN values in any prediction column
- If prediction interval columns exist, they are in [0, 9] and lower <= upper
- All 875 test observation IDs from cleaned_test.parquet are present
"""

import pandas as pd
import pytest

PREDICTIONS_PATH = "outputs/predictions/bridge_predictions.csv"
CLEANED_TEST_PATH = "outputs/artifacts/cleaned_test.parquet"
EXPECTED_ROW_COUNT = 875


@pytest.fixture
def predictions() -> pd.DataFrame:
    """Load the predictions CSV."""
    return pd.read_csv(PREDICTIONS_PATH)


@pytest.fixture
def cleaned_test() -> pd.DataFrame:
    """Load the cleaned test parquet for observation ID comparison."""
    return pd.read_parquet(CLEANED_TEST_PATH)


class TestPredictionsRowCount:
    """Validate the predictions file has exactly 875 rows."""

    def test_exact_row_count(self, predictions: pd.DataFrame):
        assert len(predictions) == EXPECTED_ROW_COUNT, (
            f"Expected {EXPECTED_ROW_COUNT} rows, got {len(predictions)}"
        )


class TestPredictedRatings:
    """Validate predicted_next_rating values are in [0, 9]."""

    def test_column_exists(self, predictions: pd.DataFrame):
        assert "predicted_next_rating" in predictions.columns

    def test_no_nan(self, predictions: pd.DataFrame):
        nan_count = predictions["predicted_next_rating"].isna().sum()
        assert nan_count == 0, f"Found {nan_count} NaN values in predicted_next_rating"

    def test_min_rating_at_least_zero(self, predictions: pd.DataFrame):
        min_val = predictions["predicted_next_rating"].min()
        assert min_val >= 0, f"Min predicted_next_rating is {min_val}, expected >= 0"

    def test_max_rating_at_most_nine(self, predictions: pd.DataFrame):
        max_val = predictions["predicted_next_rating"].max()
        assert max_val <= 9, f"Max predicted_next_rating is {max_val}, expected <= 9"


class TestDeteriorationProbability:
    """Validate deterioration_probability values are in [0, 1]."""

    def test_column_exists(self, predictions: pd.DataFrame):
        assert "deterioration_probability" in predictions.columns

    def test_no_nan(self, predictions: pd.DataFrame):
        nan_count = predictions["deterioration_probability"].isna().sum()
        assert nan_count == 0, f"Found {nan_count} NaN values in deterioration_probability"

    def test_min_probability_at_least_zero(self, predictions: pd.DataFrame):
        min_val = predictions["deterioration_probability"].min()
        assert min_val >= 0, f"Min deterioration_probability is {min_val}, expected >= 0"

    def test_max_probability_at_most_one(self, predictions: pd.DataFrame):
        max_val = predictions["deterioration_probability"].max()
        assert max_val <= 1, f"Max deterioration_probability is {max_val}, expected <= 1"


class TestObservationIDs:
    """Validate all observation IDs are present and non-null."""

    def test_column_exists(self, predictions: pd.DataFrame):
        assert "inspection_observation_id" in predictions.columns

    def test_no_null_ids(self, predictions: pd.DataFrame):
        null_count = predictions["inspection_observation_id"].isna().sum()
        assert null_count == 0, f"Found {null_count} null inspection_observation_id values"

    def test_unique_ids(self, predictions: pd.DataFrame):
        unique_count = predictions["inspection_observation_id"].nunique()
        assert unique_count == EXPECTED_ROW_COUNT, (
            f"Expected {EXPECTED_ROW_COUNT} unique IDs, got {unique_count}"
        )

    def test_all_test_ids_present(
        self, predictions: pd.DataFrame, cleaned_test: pd.DataFrame
    ):
        """All 875 observation IDs from the test parquet must be in predictions."""
        expected_ids = set(cleaned_test["inspection_observation_id"])
        actual_ids = set(predictions["inspection_observation_id"])
        missing = expected_ids - actual_ids
        assert len(missing) == 0, (
            f"{len(missing)} test observation IDs missing from predictions: "
            f"{sorted(list(missing))[:10]}..."
        )


class TestNoNaNPredictions:
    """Validate no NaN values in any prediction column."""

    def test_no_nan_in_any_column(self, predictions: pd.DataFrame):
        nan_counts = predictions.isna().sum()
        total_nans = nan_counts.sum()
        assert total_nans == 0, (
            f"Found NaN values in columns: "
            f"{nan_counts[nan_counts > 0].to_dict()}"
        )


class TestPredictionIntervals:
    """If prediction interval columns exist, validate bounds and ordering."""

    def test_interval_lower_in_range(self, predictions: pd.DataFrame):
        if "prediction_interval_lower" not in predictions.columns:
            pytest.skip("prediction_interval_lower column not present")
        col = predictions["prediction_interval_lower"]
        assert col.min() >= 0, f"Lower interval min is {col.min()}, expected >= 0"
        assert col.max() <= 9, f"Lower interval max is {col.max()}, expected <= 9"

    def test_interval_upper_in_range(self, predictions: pd.DataFrame):
        if "prediction_interval_upper" not in predictions.columns:
            pytest.skip("prediction_interval_upper column not present")
        col = predictions["prediction_interval_upper"]
        assert col.min() >= 0, f"Upper interval min is {col.min()}, expected >= 0"
        assert col.max() <= 9, f"Upper interval max is {col.max()}, expected <= 9"

    def test_lower_leq_upper(self, predictions: pd.DataFrame):
        if (
            "prediction_interval_lower" not in predictions.columns
            or "prediction_interval_upper" not in predictions.columns
        ):
            pytest.skip("Prediction interval columns not present")
        violations = predictions[
            predictions["prediction_interval_lower"]
            > predictions["prediction_interval_upper"]
        ]
        assert len(violations) == 0, (
            f"{len(violations)} rows have lower > upper prediction interval"
        )

    def test_no_nan_in_intervals(self, predictions: pd.DataFrame):
        if "prediction_interval_lower" not in predictions.columns:
            pytest.skip("prediction_interval_lower column not present")
        lower_nan = predictions["prediction_interval_lower"].isna().sum()
        upper_nan = predictions["prediction_interval_upper"].isna().sum()
        assert lower_nan == 0, f"Found {lower_nan} NaN in prediction_interval_lower"
        assert upper_nan == 0, f"Found {upper_nan} NaN in prediction_interval_upper"
