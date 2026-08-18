"""Rating Regression Models using LightGBM and XGBoost for bridge deterioration prediction.

Implements LightGBM and XGBoost regressors for predicting `next_lowest_applicable_rating`
(discrete ordinal scale 0–9). Both models train with early stopping on validation RMSE,
treating the ordinal target as continuous regression (ordinal-aware objective).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

try:
    import lightgbm as lgb
except ImportError as e:
    raise ImportError("LightGBM is required: pip install lightgbm") from e

try:
    import xgboost as xgb
except ImportError as e:
    raise ImportError("XGBoost is required: pip install xgboost") from e

logger = logging.getLogger(__name__)

# Path to the regression config file (relative to project root).
_CONFIG_PATH = Path("configs/model_regression.yaml")


# ---------------------------------------------------------------------------
# Post-processing utilities
# ---------------------------------------------------------------------------


def clip_predictions(
    predictions: np.ndarray,
    min_val: float = 0.0,
    max_val: float = 9.0,
) -> tuple[np.ndarray, dict]:
    """Clip predicted ratings to valid [0, 9] range and log clipped count.

    NBI condition ratings are discrete integers on a 0–9 scale. Regression
    models may produce values outside this range; this function enforces valid
    bounds via clipping and reports how many predictions were affected.

    Args:
        predictions: Raw model predictions (1-D array of floats).
        min_val: Minimum valid value (default 0).
        max_val: Maximum valid value (default 9).

    Returns:
        Tuple of (clipped_predictions, clip_report) where clip_report contains:
            - n_clipped_below: count of predictions clipped up to min_val
            - n_clipped_above: count of predictions clipped down to max_val
            - n_total: total number of predictions
            - pct_clipped: percentage of all predictions that were clipped
    """
    predictions = np.asarray(predictions, dtype=np.float64)

    n_total = len(predictions)
    n_clipped_below = int(np.sum(predictions < min_val))
    n_clipped_above = int(np.sum(predictions > max_val))
    n_clipped = n_clipped_below + n_clipped_above
    pct_clipped = (n_clipped / n_total * 100.0) if n_total > 0 else 0.0

    clipped = np.clip(predictions, min_val, max_val)

    clip_report = {
        "n_clipped_below": n_clipped_below,
        "n_clipped_above": n_clipped_above,
        "n_total": n_total,
        "pct_clipped": pct_clipped,
    }

    if n_clipped > 0:
        logger.info(
            "Clipped %d/%d predictions (%.1f%%): %d below %.1f, %d above %.1f",
            n_clipped,
            n_total,
            pct_clipped,
            n_clipped_below,
            min_val,
            n_clipped_above,
            max_val,
        )
    else:
        logger.debug("No predictions needed clipping (all within [%.1f, %.1f])", min_val, max_val)

    return clipped, clip_report


def _load_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load model hyperparameters from YAML config.

    Falls back to sensible defaults if the config file is unavailable.

    Args:
        config_path: Path to the YAML config. If None, uses default location.

    Returns:
        Dict with LightGBM hyperparameters.
    """
    path = config_path or _CONFIG_PATH
    try:
        with open(path) as f:
            config = yaml.safe_load(f)
        logger.info("Loaded regression config from %s", path)
        return config
    except FileNotFoundError:
        logger.warning("Config file %s not found; using default hyperparameters", path)
        return {}


class RatingRegressionModel:
    """LightGBM regressor for next_lowest_applicable_rating prediction.

    Uses L2 regression (treating ordinal 0–9 ratings as continuous) with
    early stopping on validation RMSE to prevent overfitting on the small
    training dataset (~718 rows).

    Attributes:
        model: The trained LightGBM Booster (None before training).
        params: LightGBM hyperparameters dict.
        best_iteration: Best boosting round from early stopping.
        feature_names: List of feature names used during training.
    """

    def __init__(self, params: dict | None = None, config_path: Path | None = None):
        """Initialize with hyperparameters.

        Args:
            params: Optional dict of LightGBM parameters. Overrides config file
                values for any keys provided.
            config_path: Optional path to YAML config. Defaults to
                configs/model_regression.yaml.
        """
        # Load defaults from config file
        config = _load_config(config_path)
        lgb_config = config.get("lightgbm", {})

        # Default parameters — ordinal-aware regression on 0–9 scale
        self._default_params: dict[str, Any] = {
            "objective": "regression",
            "metric": "rmse",
            "n_estimators": 500,
            "learning_rate": 0.05,
            "max_depth": 6,
            "num_leaves": 31,
            "min_child_samples": 10,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
            "verbose": -1,
            "random_state": config.get("random_seed", 42),
        }

        # Merge: defaults < config file < user params
        self.params = {**self._default_params}
        if lgb_config:
            self.params.update(lgb_config)
        if params:
            self.params.update(params)

        # Early stopping configuration
        self.early_stopping_rounds: int = config.get("early_stopping_rounds", 50)

        # Quantile regression config
        quantile_config = config.get("quantile", {})
        self._quantile_n_estimators: int = quantile_config.get("n_estimators", 800)
        self._quantile_max_depth: int = quantile_config.get("max_depth", 5)
        self._quantile_num_leaves: int = quantile_config.get("num_leaves", 31)
        self._quantile_learning_rate: float = quantile_config.get(
            "learning_rate", self.params.get("learning_rate", 0.05)
        )

        # State attributes
        self.model: lgb.LGBMRegressor | None = None
        self.best_iteration: int | None = None
        self.feature_names: list[str] | None = None

        # Quantile models: trained lazily on first predict_quantiles() call
        self.quantile_models: dict[float, lgb.LGBMRegressor] = {}
        self._train_X: pd.DataFrame | np.ndarray | None = None
        self._train_y: pd.Series | np.ndarray | None = None
        self._val_X: pd.DataFrame | np.ndarray | None = None
        self._val_y: pd.Series | np.ndarray | None = None

    def train(
        self,
        X_train: pd.DataFrame | np.ndarray,
        y_train: pd.Series | np.ndarray,
        X_val: pd.DataFrame | np.ndarray,
        y_val: pd.Series | np.ndarray,
    ) -> dict[str, Any]:
        """Train with early stopping on validation RMSE.

        Fits the LightGBM model using the training data and monitors
        validation RMSE to halt training when performance stops improving.

        Args:
            X_train: Training features.
            y_train: Training target (next_lowest_applicable_rating, 0–9).
            X_val: Validation features.
            y_val: Validation target.

        Returns:
            Dict containing:
                - rmse: Validation RMSE
                - mae: Validation MAE
                - r2: Validation R²
                - feature_importances: Dict mapping feature name to importance
                - best_iteration: Boosting round at which early stopping occurred
        """
        # Store feature names for later use
        if isinstance(X_train, pd.DataFrame):
            self.feature_names = list(X_train.columns)
        else:
            self.feature_names = [f"feature_{i}" for i in range(X_train.shape[1])]

        # Store training data references for lazy quantile model training
        self._train_X = X_train
        self._train_y = y_train
        self._val_X = X_val
        self._val_y = y_val

        # Extract parameters for LGBMRegressor constructor
        # Separate fit-time params from model params
        model_params = {k: v for k, v in self.params.items()}

        # Create and fit the model
        self.model = lgb.LGBMRegressor(**model_params)

        # Fit with early stopping using eval_X/eval_y (LightGBM 4.x+ API)
        self.model.fit(
            X_train,
            y_train,
            eval_X=X_val,
            eval_y=y_val,
            eval_metric="rmse",
            callbacks=[
                lgb.early_stopping(stopping_rounds=self.early_stopping_rounds, verbose=False),
                lgb.log_evaluation(period=0),  # Suppress per-iteration output
            ],
        )

        # Record best iteration
        self.best_iteration = self.model.best_iteration_

        # Compute validation metrics
        y_pred = self.model.predict(X_val)
        rmse = float(np.sqrt(mean_squared_error(y_val, y_pred)))
        mae = float(mean_absolute_error(y_val, y_pred))
        r2 = float(r2_score(y_val, y_pred))

        # Feature importances (gain-based)
        importances = self.model.feature_importances_
        feature_importances = dict(zip(self.feature_names, importances.tolist()))

        logger.info(
            "Training complete — best iteration: %d, val RMSE: %.4f, MAE: %.4f, R²: %.4f",
            self.best_iteration,
            rmse,
            mae,
            r2,
        )

        return {
            "rmse": rmse,
            "mae": mae,
            "r2": r2,
            "feature_importances": feature_importances,
            "best_iteration": self.best_iteration,
        }

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Return raw predictions (not clipped to [0, 9]).

        Clipping is handled separately in the ensemble/post-processing step
        (Task 4.6) to keep this model's output unmodified for ensemble weighting.

        Args:
            X: Features for prediction.

        Returns:
            1-D numpy array of predicted ratings.

        Raises:
            RuntimeError: If model has not been trained yet.
        """
        if self.model is None:
            raise RuntimeError("Model has not been trained. Call train() first.")

        predictions = self.model.predict(X)
        return np.asarray(predictions)

    def _train_quantile_model(self, alpha: float) -> lgb.LGBMRegressor:
        """Train a single LightGBM quantile regression model.

        Args:
            alpha: Quantile level (e.g., 0.1 for 10th percentile).

        Returns:
            Trained LGBMRegressor with quantile objective.

        Raises:
            RuntimeError: If main model has not been trained (no stored training data).
        """
        if self._train_X is None or self._train_y is None:
            raise RuntimeError(
                "No training data available. Call train() before predict_quantiles()."
            )

        # Build quantile model params from the main model params,
        # overriding objective and using quantile-specific hyperparameters.
        quantile_params = {k: v for k, v in self.params.items()}
        quantile_params["objective"] = "quantile"
        quantile_params["alpha"] = alpha
        quantile_params["metric"] = "quantile"
        quantile_params["n_estimators"] = self._quantile_n_estimators
        quantile_params["max_depth"] = self._quantile_max_depth
        quantile_params["num_leaves"] = self._quantile_num_leaves
        quantile_params["learning_rate"] = self._quantile_learning_rate

        model = lgb.LGBMRegressor(**quantile_params)

        # Fit with early stopping on validation set
        model.fit(
            self._train_X,
            self._train_y,
            eval_X=self._val_X,
            eval_y=self._val_y,
            eval_metric="quantile",
            callbacks=[
                lgb.early_stopping(stopping_rounds=self.early_stopping_rounds, verbose=False),
                lgb.log_evaluation(period=0),
            ],
        )

        logger.info(
            "Quantile model (alpha=%.2f) trained — best iteration: %d",
            alpha,
            model.best_iteration_,
        )
        return model

    def predict_quantiles(
        self,
        X: pd.DataFrame | np.ndarray,
        quantiles: tuple[float, ...] = (0.1, 0.9),
    ) -> dict[float, np.ndarray]:
        """Return prediction intervals via quantile regression models.

        Trains separate LightGBM models with quantile objective for each
        requested quantile level on first call (lazy training). Subsequent
        calls reuse the trained quantile models.

        Args:
            X: Features for prediction.
            quantiles: Tuple of quantile levels (e.g., (0.1, 0.9) for 80% interval).

        Returns:
            Dict mapping quantile level to prediction array.

        Raises:
            RuntimeError: If main model has not been trained yet.
        """
        if self.model is None:
            raise RuntimeError("Model has not been trained. Call train() first.")

        results: dict[float, np.ndarray] = {}
        for q in quantiles:
            # Train lazily if not already trained for this quantile
            if q not in self.quantile_models:
                self.quantile_models[q] = self._train_quantile_model(q)

            predictions = self.quantile_models[q].predict(X)
            results[q] = np.asarray(predictions)

        return results


class XGBoostRegressionModel:
    """XGBoost regressor for next_lowest_applicable_rating prediction.

    Uses squared-error regression (treating ordinal 0–9 ratings as continuous)
    with early stopping on validation RMSE to prevent overfitting on the small
    training dataset (~718 rows).

    Provides the same interface as RatingRegressionModel for seamless use
    in the ensemble combiner.

    Attributes:
        model: The trained XGBRegressor (None before training).
        params: XGBoost hyperparameters dict.
        best_iteration: Best boosting round from early stopping.
        feature_names: List of feature names used during training.
    """

    def __init__(self, params: dict | None = None, config_path: Path | None = None):
        """Initialize with hyperparameters.

        Args:
            params: Optional dict of XGBoost parameters. Overrides config file
                values for any keys provided.
            config_path: Optional path to YAML config. Defaults to
                configs/model_regression.yaml.
        """
        # Load defaults from config file
        config = _load_config(config_path)
        xgb_config = config.get("xgboost", {})

        # Default parameters — regression on 0–9 scale
        self._default_params: dict[str, Any] = {
            "objective": "reg:squarederror",
            "eval_metric": "rmse",
            "n_estimators": 1000,
            "learning_rate": 0.05,
            "max_depth": 6,
            "min_child_weight": 20,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
            "verbosity": 0,
            "random_state": config.get("random_seed", 42),
        }

        # Merge: defaults < config file < user params
        self.params = {**self._default_params}
        if xgb_config:
            self.params.update(xgb_config)
        if params:
            self.params.update(params)

        # Early stopping configuration
        self.early_stopping_rounds: int = config.get("early_stopping_rounds", 50)

        # Quantile regression config (reuse from quantile section)
        quantile_config = config.get("quantile", {})
        self._quantile_n_estimators: int = quantile_config.get("n_estimators", 800)
        self._quantile_max_depth: int = quantile_config.get("max_depth", 5)
        self._quantile_learning_rate: float = quantile_config.get(
            "learning_rate", self.params.get("learning_rate", 0.05)
        )

        # State attributes
        self.model: xgb.XGBRegressor | None = None
        self.best_iteration: int | None = None
        self.feature_names: list[str] | None = None

        # Quantile models: trained lazily on first predict_quantiles() call
        self.quantile_models: dict[float, xgb.XGBRegressor] = {}
        self._train_X: pd.DataFrame | np.ndarray | None = None
        self._train_y: pd.Series | np.ndarray | None = None
        self._val_X: pd.DataFrame | np.ndarray | None = None
        self._val_y: pd.Series | np.ndarray | None = None

    def train(
        self,
        X_train: pd.DataFrame | np.ndarray,
        y_train: pd.Series | np.ndarray,
        X_val: pd.DataFrame | np.ndarray,
        y_val: pd.Series | np.ndarray,
    ) -> dict[str, Any]:
        """Train with early stopping on validation RMSE.

        Fits the XGBoost model using the training data and monitors
        validation RMSE to halt training when performance stops improving.

        Args:
            X_train: Training features.
            y_train: Training target (next_lowest_applicable_rating, 0–9).
            X_val: Validation features.
            y_val: Validation target.

        Returns:
            Dict containing:
                - rmse: Validation RMSE
                - mae: Validation MAE
                - r2: Validation R²
                - feature_importances: Dict mapping feature name to importance
                - best_iteration: Boosting round at which early stopping occurred
        """
        # Store feature names for later use
        if isinstance(X_train, pd.DataFrame):
            self.feature_names = list(X_train.columns)
        else:
            self.feature_names = [f"feature_{i}" for i in range(X_train.shape[1])]

        # Store training data references for lazy quantile model training
        self._train_X = X_train
        self._train_y = y_train
        self._val_X = X_val
        self._val_y = y_val

        # Extract parameters for XGBRegressor constructor
        model_params = {k: v for k, v in self.params.items()}

        # Add early stopping rounds to the constructor params (XGBoost 2.0+ API)
        model_params["early_stopping_rounds"] = self.early_stopping_rounds

        # Create and fit the model with early stopping
        self.model = xgb.XGBRegressor(**model_params)

        self.model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )

        # Record best iteration
        self.best_iteration = self.model.best_iteration

        # Compute validation metrics
        y_pred = self.model.predict(X_val)
        rmse = float(np.sqrt(mean_squared_error(y_val, y_pred)))
        mae = float(mean_absolute_error(y_val, y_pred))
        r2 = float(r2_score(y_val, y_pred))

        # Feature importances (gain-based)
        importances = self.model.feature_importances_
        feature_importances = dict(zip(self.feature_names, importances.tolist()))

        logger.info(
            "XGBoost training complete — best iteration: %d, val RMSE: %.4f, MAE: %.4f, R²: %.4f",
            self.best_iteration,
            rmse,
            mae,
            r2,
        )

        return {
            "rmse": rmse,
            "mae": mae,
            "r2": r2,
            "feature_importances": feature_importances,
            "best_iteration": self.best_iteration,
        }

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Return raw predictions (not clipped to [0, 9]).

        Clipping is handled separately in the ensemble/post-processing step
        (Task 4.6) to keep this model's output unmodified for ensemble weighting.

        Args:
            X: Features for prediction.

        Returns:
            1-D numpy array of predicted ratings.

        Raises:
            RuntimeError: If model has not been trained yet.
        """
        if self.model is None:
            raise RuntimeError("Model has not been trained. Call train() first.")

        predictions = self.model.predict(X)
        return np.asarray(predictions)

    def _train_quantile_model(self, alpha: float) -> xgb.XGBRegressor:
        """Train a single XGBoost quantile regression model.

        Args:
            alpha: Quantile level (e.g., 0.1 for 10th percentile).

        Returns:
            Trained XGBRegressor with quantile error objective.

        Raises:
            RuntimeError: If main model has not been trained (no stored training data).
        """
        if self._train_X is None or self._train_y is None:
            raise RuntimeError(
                "No training data available. Call train() before predict_quantiles()."
            )

        # Build quantile model params from the main model params,
        # overriding objective and using quantile-specific hyperparameters.
        quantile_params = {k: v for k, v in self.params.items()}
        quantile_params["objective"] = "reg:quantileerror"
        quantile_params["quantile_alpha"] = alpha
        quantile_params["n_estimators"] = self._quantile_n_estimators
        quantile_params["max_depth"] = self._quantile_max_depth
        quantile_params["learning_rate"] = self._quantile_learning_rate
        quantile_params["early_stopping_rounds"] = self.early_stopping_rounds

        # Remove eval_metric that may conflict with quantile objective
        quantile_params.pop("eval_metric", None)

        model = xgb.XGBRegressor(**quantile_params)

        model.fit(
            self._train_X,
            self._train_y,
            eval_set=[(self._val_X, self._val_y)],
            verbose=False,
        )

        logger.info(
            "XGBoost quantile model (alpha=%.2f) trained — best iteration: %d",
            alpha,
            model.best_iteration,
        )
        return model

    def predict_quantiles(
        self,
        X: pd.DataFrame | np.ndarray,
        quantiles: tuple[float, ...] = (0.1, 0.9),
    ) -> dict[float, np.ndarray]:
        """Return prediction intervals via quantile regression models.

        Trains separate XGBoost models with reg:quantileerror objective for each
        requested quantile level on first call (lazy training). Subsequent
        calls reuse the trained quantile models.

        Args:
            X: Features for prediction.
            quantiles: Tuple of quantile levels (e.g., (0.1, 0.9) for 80% interval).

        Returns:
            Dict mapping quantile level to prediction array.

        Raises:
            RuntimeError: If main model has not been trained yet.
        """
        if self.model is None:
            raise RuntimeError("Model has not been trained. Call train() first.")

        results: dict[float, np.ndarray] = {}
        for q in quantiles:
            # Train lazily if not already trained for this quantile
            if q not in self.quantile_models:
                self.quantile_models[q] = self._train_quantile_model(q)

            predictions = self.quantile_models[q].predict(X)
            results[q] = np.asarray(predictions)

        return results
