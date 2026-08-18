"""Model persistence utilities using joblib.

Provides save/load functions for trained model artifacts (LightGBM, XGBoost,
survival models) to the outputs/artifacts/ directory as .joblib files.

Standard model names:
    - lgb_regressor.joblib
    - xgb_regressor.joblib
    - lgb_classifier.joblib
    - xgb_classifier.joblib
    - survival_model.joblib
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import joblib

logger = logging.getLogger(__name__)

# Default output directory for model artifacts (relative to project root).
_DEFAULT_OUTPUT_DIR = "outputs/artifacts/"

# Standard model names used across the pipeline.
MODEL_NAMES = {
    "lgb_regressor": "lgb_regressor.joblib",
    "xgb_regressor": "xgb_regressor.joblib",
    "lgb_classifier": "lgb_classifier.joblib",
    "xgb_classifier": "xgb_classifier.joblib",
    "survival_model": "survival_model.joblib",
}


def save_model(model: Any, name: str, output_dir: str = _DEFAULT_OUTPUT_DIR) -> Path:
    """Save a trained model to disk as a .joblib file.

    Args:
        model: The trained model object to persist (any picklable object).
        name: Model identifier (e.g., 'lgb_regressor'). The '.joblib' extension
            is appended automatically if not present.
        output_dir: Directory to save the artifact. Created if it does not exist.
            Defaults to 'outputs/artifacts/'.

    Returns:
        Path to the saved .joblib file.

    Raises:
        ValueError: If model is None.
    """
    if model is None:
        raise ValueError("Cannot save a None model. Ensure the model is trained first.")

    # Ensure .joblib extension
    if not name.endswith(".joblib"):
        name = f"{name}.joblib"

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    filepath = output_path / name
    joblib.dump(model, filepath)

    logger.info("Saved model to %s", filepath)
    return filepath


def load_model(name: str, output_dir: str = _DEFAULT_OUTPUT_DIR) -> Any:
    """Load a trained model from a .joblib file.

    Args:
        name: Model identifier (e.g., 'lgb_regressor'). The '.joblib' extension
            is appended automatically if not present.
        output_dir: Directory containing the artifact. Defaults to 'outputs/artifacts/'.

    Returns:
        The deserialized model object.

    Raises:
        FileNotFoundError: If the model file does not exist.
    """
    # Ensure .joblib extension
    if not name.endswith(".joblib"):
        name = f"{name}.joblib"

    filepath = Path(output_dir) / name

    if not filepath.exists():
        raise FileNotFoundError(
            f"Model file not found: {filepath}. "
            f"Run training pipeline first to generate model artifacts."
        )

    model = joblib.load(filepath)
    logger.info("Loaded model from %s", filepath)
    return model


def list_saved_models(output_dir: str = _DEFAULT_OUTPUT_DIR) -> list[str]:
    """List all .joblib model files in the output directory.

    Args:
        output_dir: Directory to scan. Defaults to 'outputs/artifacts/'.

    Returns:
        Sorted list of .joblib filenames found in the directory.
    """
    output_path = Path(output_dir)
    if not output_path.exists():
        return []

    return sorted(f.name for f in output_path.glob("*.joblib"))
