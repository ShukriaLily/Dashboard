"""Unit tests for model I/O utilities (save/load with joblib).

Verifies:
- A model can be saved and loaded successfully.
- The loaded model produces the same predictions as before saving.
- Error handling for None model and missing files.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pytest
from sklearn.ensemble import GradientBoostingRegressor

from src.models.model_io import list_saved_models, load_model, save_model


@pytest.fixture
def trained_model():
    """Create a simple trained sklearn model for testing."""
    rng = np.random.default_rng(42)
    X_train = rng.random((50, 5))
    y_train = rng.random(50) * 9  # Simulate 0-9 rating scale
    model = GradientBoostingRegressor(n_estimators=10, random_state=42)
    model.fit(X_train, y_train)
    return model


@pytest.fixture
def sample_features():
    """Generate sample features for prediction comparison."""
    rng = np.random.default_rng(123)
    return rng.random((10, 5))


class TestSaveModel:
    """Tests for save_model function."""

    def test_save_creates_file(self, trained_model: GradientBoostingRegressor):
        """Saving a model creates a .joblib file at the expected path."""
        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = save_model(trained_model, "test_model", output_dir=tmpdir)
            assert filepath.exists()
            assert filepath.name == "test_model.joblib"

    def test_save_appends_extension(self, trained_model: GradientBoostingRegressor):
        """The .joblib extension is appended if not provided."""
        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = save_model(trained_model, "my_model", output_dir=tmpdir)
            assert filepath.name == "my_model.joblib"

    def test_save_preserves_extension(self, trained_model: GradientBoostingRegressor):
        """If .joblib is already in the name, it is not doubled."""
        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = save_model(trained_model, "my_model.joblib", output_dir=tmpdir)
            assert filepath.name == "my_model.joblib"

    def test_save_creates_output_directory(self, trained_model: GradientBoostingRegressor):
        """Save creates the output directory if it does not exist."""
        with tempfile.TemporaryDirectory() as tmpdir:
            nested_dir = str(Path(tmpdir) / "nested" / "dir")
            filepath = save_model(trained_model, "test_model", output_dir=nested_dir)
            assert filepath.exists()

    def test_save_none_model_raises(self):
        """Saving None raises ValueError."""
        with tempfile.TemporaryDirectory() as tmpdir:
            with pytest.raises(ValueError, match="Cannot save a None model"):
                save_model(None, "bad_model", output_dir=tmpdir)


class TestLoadModel:
    """Tests for load_model function."""

    def test_load_returns_model(self, trained_model: GradientBoostingRegressor):
        """Loading a saved model returns a usable model object."""
        with tempfile.TemporaryDirectory() as tmpdir:
            save_model(trained_model, "test_model", output_dir=tmpdir)
            loaded = load_model("test_model", output_dir=tmpdir)
            assert loaded is not None
            assert isinstance(loaded, GradientBoostingRegressor)

    def test_load_missing_file_raises(self):
        """Loading a non-existent model raises FileNotFoundError."""
        with tempfile.TemporaryDirectory() as tmpdir:
            with pytest.raises(FileNotFoundError, match="Model file not found"):
                load_model("nonexistent_model", output_dir=tmpdir)

    def test_load_appends_extension(self, trained_model: GradientBoostingRegressor):
        """Load appends .joblib extension if not provided."""
        with tempfile.TemporaryDirectory() as tmpdir:
            save_model(trained_model, "test_model", output_dir=tmpdir)
            # Should work without .joblib in name
            loaded = load_model("test_model", output_dir=tmpdir)
            assert loaded is not None


class TestRoundTrip:
    """Tests for save → load round-trip correctness."""

    def test_predictions_match_after_save_load(
        self,
        trained_model: GradientBoostingRegressor,
        sample_features: np.ndarray,
    ):
        """A loaded model produces identical predictions to the original."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Get predictions before saving
            predictions_before = trained_model.predict(sample_features)

            # Save and reload
            save_model(trained_model, "test_regressor", output_dir=tmpdir)
            loaded_model = load_model("test_regressor", output_dir=tmpdir)

            # Get predictions after loading
            predictions_after = loaded_model.predict(sample_features)

            # Must be exactly equal (joblib preserves full state)
            np.testing.assert_array_equal(predictions_before, predictions_after)

    def test_multiple_models_save_load(self, sample_features: np.ndarray):
        """Multiple models can be saved/loaded independently."""
        rng = np.random.default_rng(42)
        X = rng.random((50, 5))
        y = rng.random(50) * 9

        model_a = GradientBoostingRegressor(n_estimators=5, random_state=1)
        model_a.fit(X, y)

        model_b = GradientBoostingRegressor(n_estimators=10, random_state=2)
        model_b.fit(X, y)

        with tempfile.TemporaryDirectory() as tmpdir:
            save_model(model_a, "model_a", output_dir=tmpdir)
            save_model(model_b, "model_b", output_dir=tmpdir)

            loaded_a = load_model("model_a", output_dir=tmpdir)
            loaded_b = load_model("model_b", output_dir=tmpdir)

            preds_a = loaded_a.predict(sample_features)
            preds_b = loaded_b.predict(sample_features)

            # Models should produce different predictions (different seeds/n_estimators)
            assert not np.array_equal(preds_a, preds_b)

            # But each matches its original
            np.testing.assert_array_equal(model_a.predict(sample_features), preds_a)
            np.testing.assert_array_equal(model_b.predict(sample_features), preds_b)


class TestListSavedModels:
    """Tests for list_saved_models function."""

    def test_empty_directory(self):
        """Returns empty list for empty or non-existent directory."""
        with tempfile.TemporaryDirectory() as tmpdir:
            result = list_saved_models(output_dir=tmpdir)
            assert result == []

    def test_lists_joblib_files(self, trained_model: GradientBoostingRegressor):
        """Returns sorted list of .joblib filenames."""
        with tempfile.TemporaryDirectory() as tmpdir:
            save_model(trained_model, "xgb_regressor", output_dir=tmpdir)
            save_model(trained_model, "lgb_regressor", output_dir=tmpdir)

            result = list_saved_models(output_dir=tmpdir)
            assert result == ["lgb_regressor.joblib", "xgb_regressor.joblib"]

    def test_nonexistent_directory(self):
        """Returns empty list for non-existent directory."""
        result = list_saved_models(output_dir="/nonexistent/path/xyz")
        assert result == []
