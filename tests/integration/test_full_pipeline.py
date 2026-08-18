"""Integration tests verifying the full pipeline output artifacts.

These tests do NOT run the pipeline (too slow). They verify that the outputs
from a previous pipeline run are valid and complete.
"""

from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PREDICTIONS_PATH = PROJECT_ROOT / "outputs" / "predictions" / "bridge_predictions.csv"
ARTIFACTS_DIR = PROJECT_ROOT / "outputs" / "artifacts"

# ---------------------------------------------------------------------------
# Test: prediction CSV exists and is valid
# ---------------------------------------------------------------------------

predictions_exist = pytest.mark.skipif(
    not PREDICTIONS_PATH.exists(),
    reason="bridge_predictions.csv not found — pipeline has not been run",
)


@predictions_exist
class TestPredictionCSV:
    """Verify the prediction output CSV is valid and complete."""

    @pytest.fixture(scope="class")
    @classmethod
    def predictions(cls) -> pd.DataFrame:
        return pd.read_csv(PREDICTIONS_PATH)

    def test_has_875_rows(self, predictions: pd.DataFrame) -> None:
        """Pipeline must produce exactly 875 test predictions."""
        assert len(predictions) == 875, (
            f"Expected 875 rows, got {len(predictions)}"
        )

    def test_required_columns_present(self, predictions: pd.DataFrame) -> None:
        """Required columns: inspection_observation_id, predicted_next_rating, deterioration_probability."""
        required = {
            "inspection_observation_id",
            "predicted_next_rating",
            "deterioration_probability",
        }
        missing = required - set(predictions.columns)
        assert not missing, f"Missing required columns: {missing}"

    def test_ratings_in_valid_range(self, predictions: pd.DataFrame) -> None:
        """All predicted ratings must be in [0, 9]."""
        ratings = predictions["predicted_next_rating"]
        assert ratings.min() >= 0, f"Min rating {ratings.min()} < 0"
        assert ratings.max() <= 9, f"Max rating {ratings.max()} > 9"

    def test_probabilities_in_valid_range(self, predictions: pd.DataFrame) -> None:
        """All deterioration probabilities must be in [0, 1]."""
        probs = predictions["deterioration_probability"]
        assert probs.min() >= 0, f"Min probability {probs.min()} < 0"
        assert probs.max() <= 1, f"Max probability {probs.max()} > 1"

    def test_no_nan_values(self, predictions: pd.DataFrame) -> None:
        """No NaN values in prediction columns."""
        assert not predictions["predicted_next_rating"].isna().any(), (
            "predicted_next_rating contains NaN"
        )
        assert not predictions["deterioration_probability"].isna().any(), (
            "deterioration_probability contains NaN"
        )
        assert not predictions["inspection_observation_id"].isna().any(), (
            "inspection_observation_id contains NaN"
        )


# ---------------------------------------------------------------------------
# Test: intermediate artifacts exist
# ---------------------------------------------------------------------------

artifacts_exist = pytest.mark.skipif(
    not ARTIFACTS_DIR.exists(),
    reason="outputs/artifacts/ directory not found — pipeline has not been run",
)


@artifacts_exist
class TestIntermediateArtifacts:
    """Verify intermediate pipeline artifacts exist after a run."""

    def test_cleaned_train_parquet_exists(self) -> None:
        """Cleaned training data artifact must exist."""
        path = ARTIFACTS_DIR / "cleaned_train.parquet"
        assert path.exists(), f"{path} not found"

    def test_cleaned_test_parquet_exists(self) -> None:
        """Cleaned test data artifact must exist."""
        path = ARTIFACTS_DIR / "cleaned_test.parquet"
        assert path.exists(), f"{path} not found"

    def test_model_artifact_exists(self) -> None:
        """At least one trained model artifact (LGB regressor or classifier) must exist."""
        lgb_regressor = ARTIFACTS_DIR / "lgb_regressor.joblib"
        lgb_classifier = ARTIFACTS_DIR / "lgb_classifier.joblib"
        assert lgb_regressor.exists() or lgb_classifier.exists(), (
            "Neither lgb_regressor.joblib nor lgb_classifier.joblib found in outputs/artifacts/"
        )
