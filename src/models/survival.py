"""Survival Analysis Model for bridge condition class transitions.

Implements:
1. Survival target computation — time (in months) until condition class worsens
   (Good→Fair or Fair→Poor), with censoring for bridges that haven't transitioned.
2. Random Survival Forest model using scikit-survival for time-to-condition-class-change
   prediction.
3. Training orchestration that loads data, filters bridges with sufficient history,
   applies the same 70/30 GroupShuffleSplit as regression models, and evaluates
   concordance index on validation.

Condition classes follow the NBI convention:
    Good: rating >= 7
    Fair: rating 5–6
    Poor: rating <= 4
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

try:
    from sksurv.ensemble import RandomSurvivalForest
except ImportError as e:
    raise ImportError(
        "scikit-survival is required: pip install scikit-survival"
    ) from e

logger = logging.getLogger(__name__)

# Path to the regression config file (reuses same config with survival section).
_CONFIG_PATH = Path("configs/model_regression.yaml")

# --- Condition class boundaries (NBI convention) ---
_GOOD_THRESHOLD = 7   # rating >= 7 → Good
_FAIR_LOWER = 5       # rating 5–6 → Fair
_POOR_UPPER = 4       # rating <= 4 → Poor


def _rating_to_condition_class(rating: float) -> str:
    """Map a numeric NBI rating to a condition class.

    Args:
        rating: NBI condition rating (0–9 scale).

    Returns:
        One of "Good", "Fair", or "Poor".
    """
    if rating >= _GOOD_THRESHOLD:
        return "Good"
    elif rating >= _FAIR_LOWER:
        return "Fair"
    else:
        return "Poor"


def compute_survival_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Compute survival analysis targets from bridge inspection history.

    For each bridge, tracks when the condition class worsens (Good→Fair or
    Fair→Poor). Bridges that improve or stay the same are censored.

    Logic:
    - Assigns each inspection a condition class based on lowest_applicable_rating.
    - For each bridge, identifies the first inspection in the current class period.
    - If the class worsens at a later inspection: event=1, time_to_event = months
      between the start of the current class period and the worsening.
    - If the class does NOT worsen by the last observation: event=0 (censored),
      time_to_event = months from start of current class period to last observation.
    - Only bridges with >= 2 inspections produce meaningful survival data.

    Args:
        df: Cleaned inspection history DataFrame. Must contain columns:
            - challenge_bridge_id
            - inspection_sequence
            - lowest_applicable_rating
            - months_since_first_inspection (or derivable from inspection_sequence)

    Returns:
        DataFrame with columns:
            - challenge_bridge_id: Bridge identifier
            - time_to_event: Months from period start until class worsens (or censoring)
            - event: 1 if condition class worsened, 0 if censored
            - initial_condition_class: The condition class at the start of the
              observation period ("Good" or "Fair"; "Poor" bridges cannot worsen further)
    """
    required_cols = {
        "challenge_bridge_id",
        "inspection_sequence",
        "lowest_applicable_rating",
    }
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    has_months = "months_since_first_inspection" in df.columns

    results: list[dict[str, Any]] = []

    for bridge_id, group in df.groupby("challenge_bridge_id"):
        group = group.sort_values("inspection_sequence").reset_index(drop=True)

        # Need at least 2 inspections for survival data
        if len(group) < 2:
            continue

        # Compute condition class for each inspection
        classes = group["lowest_applicable_rating"].apply(_rating_to_condition_class).values
        initial_class = classes[0]

        # Only Good and Fair bridges can worsen (Poor is the terminal state)
        if initial_class == "Poor":
            continue

        # Define what "worsening" means for this bridge's initial class
        if initial_class == "Good":
            # Worsening: Good → Fair or Good → Poor
            worsened_classes = {"Fair", "Poor"}
        else:
            # initial_class == "Fair"
            # Worsening: Fair → Poor
            worsened_classes = {"Poor"}

        # Find the time of class worsening (first transition to worse class)
        event_found = False
        # Track the start of the initial condition class period
        # The period starts at the first inspection in the current class
        period_start_idx = 0

        # Walk through inspections to find a worsening
        for i in range(1, len(group)):
            current_class = classes[i]

            if current_class in worsened_classes:
                # Event occurred: class worsened
                event_found = True

                # Compute time to event
                if has_months:
                    start_months = group.iloc[period_start_idx][
                        "months_since_first_inspection"
                    ]
                    event_months = group.iloc[i]["months_since_first_inspection"]
                    time_to_event = event_months - start_months
                else:
                    # Fallback: estimate ~24 months per inspection cycle
                    cycles = i - period_start_idx
                    time_to_event = cycles * 24.0

                # Ensure positive time (minimum 1 month)
                time_to_event = max(time_to_event, 1.0)

                results.append(
                    {
                        "challenge_bridge_id": bridge_id,
                        "time_to_event": float(time_to_event),
                        "event": 1,
                        "initial_condition_class": initial_class,
                    }
                )
                break

        if not event_found:
            # Censored: bridge stayed in the same or better class through
            # the last observation
            if has_months:
                start_months = group.iloc[period_start_idx][
                    "months_since_first_inspection"
                ]
                last_months = group.iloc[-1]["months_since_first_inspection"]
                time_to_event = last_months - start_months
            else:
                cycles = len(group) - 1 - period_start_idx
                time_to_event = cycles * 24.0

            # Ensure positive time (minimum 1 month)
            time_to_event = max(time_to_event, 1.0)

            results.append(
                {
                    "challenge_bridge_id": bridge_id,
                    "time_to_event": float(time_to_event),
                    "event": 0,
                    "initial_condition_class": initial_class,
                }
            )

    survival_df = pd.DataFrame(
        results,
        columns=["challenge_bridge_id", "time_to_event", "event", "initial_condition_class"],
    )

    if len(survival_df) > 0:
        logger.info(
            "Computed survival targets for %d bridges: %d events (%.1f%%), %d censored",
            len(survival_df),
            int(survival_df["event"].sum()),
            100 * survival_df["event"].mean(),
            int((survival_df["event"] == 0).sum()),
        )
    else:
        logger.info("No survival targets computed (no eligible bridges found)")

    return survival_df


def _load_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load model hyperparameters from YAML config.

    Falls back to sensible defaults if the config file is unavailable.

    Args:
        config_path: Path to the YAML config. If None, uses default location.

    Returns:
        Dict with survival model hyperparameters.
    """
    path = config_path or _CONFIG_PATH
    try:
        with open(path) as f:
            config = yaml.safe_load(f)
        logger.info("Loaded survival config from %s", path)
        return config
    except FileNotFoundError:
        logger.warning(
            "Config file %s not found; using default hyperparameters", path
        )
        return {}


class SurvivalModel:
    """Random Survival Forest: time-to-condition-class-change.

    Predicts the hazard of a bridge's condition class worsening (Good→Fair
    or Fair→Poor) using a Random Survival Forest from scikit-survival.

    This model provides an additional risk signal beyond point predictions,
    capturing time-dependent deterioration dynamics.

    Attributes:
        model: The trained RandomSurvivalForest (None before training).
        params: Model hyperparameters dict.
        feature_names: List of feature names used during training.
        concordance_index: C-index on validation data (None before evaluation).
    """

    def __init__(
        self, params: dict | None = None, config_path: Path | None = None
    ):
        """Initialize with hyperparameters.

        Args:
            params: Optional dict of RandomSurvivalForest parameters. Overrides
                config file values for any keys provided.
            config_path: Optional path to YAML config. Defaults to
                configs/model_regression.yaml.
        """
        # Load defaults from config file
        config = _load_config(config_path)
        survival_config = config.get("survival", {})

        # Default parameters for Random Survival Forest
        self._default_params: dict[str, Any] = {
            "n_estimators": 200,
            "max_depth": 5,
            "min_samples_split": 10,
            "min_samples_leaf": 5,
            "max_features": "sqrt",
            "n_jobs": -1,
            "random_state": config.get("random_seed", 42),
        }

        # Merge: defaults < config file < user params
        self.params = {**self._default_params}
        if survival_config:
            self.params.update(survival_config)
        if params:
            self.params.update(params)

        # State attributes
        self.model: RandomSurvivalForest | None = None
        self.feature_names: list[str] | None = None
        self.concordance_index: float | None = None

    def train(
        self,
        X_train: pd.DataFrame | np.ndarray,
        y_time: pd.Series | np.ndarray,
        y_event: pd.Series | np.ndarray,
    ) -> dict[str, Any]:
        """Train the Random Survival Forest on survival targets.

        scikit-survival requires a structured array for the target with
        fields (event, time).

        Args:
            X_train: Training features.
            y_time: Time-to-event (months until condition class worsens or
                censoring time).
            y_event: Event indicator (1=class worsened, 0=censored).

        Returns:
            Dict containing:
                - concordance_index: C-index on training data
                - n_samples: Number of training samples
                - n_events: Number of uncensored events
                - feature_importances: Dict mapping feature name to importance
        """
        # Store feature names
        if isinstance(X_train, pd.DataFrame):
            self.feature_names = list(X_train.columns)
        else:
            self.feature_names = [
                f"feature_{i}" for i in range(X_train.shape[1])
            ]

        # Create structured array for scikit-survival
        # Format: array of (event_bool, time_float) tuples
        y_event_bool = np.asarray(y_event, dtype=bool)
        y_time_float = np.asarray(y_time, dtype=float)
        y_structured = np.array(
            list(zip(y_event_bool, y_time_float)),
            dtype=[("event", bool), ("time", float)],
        )

        # Create and fit the model
        self.model = RandomSurvivalForest(**self.params)
        self.model.fit(X_train, y_structured)

        # Compute concordance index on training data
        self.concordance_index = self.model.score(X_train, y_structured)

        # Feature importances — RandomSurvivalForest doesn't expose
        # feature_importances_ directly in all versions. Fall back gracefully.
        feature_importances: dict[str, float] = {}
        try:
            importances = self.model.feature_importances_
            feature_importances = dict(
                zip(self.feature_names, importances.tolist())
            )
        except (NotImplementedError, AttributeError):
            logger.debug(
                "feature_importances_ not available; skipping importance extraction"
            )

        n_events = int(y_event_bool.sum())

        logger.info(
            "Survival model training complete — C-index: %.4f, "
            "samples: %d, events: %d (%.1f%%)",
            self.concordance_index,
            len(y_time),
            n_events,
            100 * n_events / len(y_time) if len(y_time) > 0 else 0,
        )

        return {
            "concordance_index": self.concordance_index,
            "n_samples": len(y_time),
            "n_events": n_events,
            "feature_importances": feature_importances,
        }

    def predict_hazard(self, X: pd.DataFrame | np.ndarray) -> pd.Series:
        """Predict cumulative hazard for each observation.

        Returns a scalar hazard score per observation (sum of cumulative
        hazard function values), which can be used as an additional risk
        feature in the ensemble scoring.

        Args:
            X: Features for prediction.

        Returns:
            Series of hazard scores (higher = higher risk of class worsening).

        Raises:
            RuntimeError: If model has not been trained yet.
        """
        if self.model is None:
            raise RuntimeError(
                "Model has not been trained. Call train() first."
            )

        # predict() returns the risk score (negative of survival function)
        # Higher values indicate higher risk
        hazard_scores = self.model.predict(X)
        return pd.Series(hazard_scores, name="survival_hazard_score")

    def predict_time_to_class_change(
        self, X: pd.DataFrame | np.ndarray
    ) -> pd.Series:
        """Predict median time (months) until condition class worsens.

        Uses the survival function to estimate when P(survival) drops below
        0.5 for each observation. If the survival function never drops below
        0.5 within the observed time range, returns the maximum observed time.

        Args:
            X: Features for prediction.

        Returns:
            Series of predicted months until condition class change.

        Raises:
            RuntimeError: If model has not been trained yet.
        """
        if self.model is None:
            raise RuntimeError(
                "Model has not been trained. Call train() first."
            )

        # Get survival functions for each observation
        survival_funcs = self.model.predict_survival_function(X)

        median_times = []
        for sf in survival_funcs:
            # sf.x = time points, sf.y = survival probabilities
            # Find first time where survival drops below 0.5
            below_50 = sf.y <= 0.5
            if below_50.any():
                idx = np.argmax(below_50)
                median_times.append(float(sf.x[idx]))
            else:
                # Never drops below 0.5 — use max observed time
                median_times.append(float(sf.x[-1]))

        return pd.Series(median_times, name="predicted_months_to_class_change")



def train_survival_model(
    project_root: Path | str | None = None,
    config_path: Path | str | None = None,
) -> dict[str, Any]:
    """Train the survival model end-to-end: load data, split, train, evaluate.

    Orchestrates the full survival model training pipeline:
    1. Loads cleaned training data from outputs/artifacts/cleaned_train.parquet
    2. Filters to bridges with >= 2 inspections (required for survival targets)
    3. Computes survival targets using compute_survival_targets()
    4. Loads engineered features (if available) or uses cleaned data features
    5. Applies the same 70/30 GroupShuffleSplit by challenge_bridge_id as the
       regression models (same random_state=42, same val_fraction=0.3)
    6. Trains the SurvivalModel on the training split
    7. Evaluates concordance index on the validation split

    Args:
        project_root: Root directory of the project. Defaults to current working
            directory.
        config_path: Path to model_regression.yaml for split/model config.
            Defaults to configs/model_regression.yaml relative to project_root.

    Returns:
        Dict containing:
            - concordance_index_train: C-index on training data
            - concordance_index_val: C-index on validation data
            - n_train: Number of training samples
            - n_val: Number of validation samples
            - n_events_train: Number of events in training set
            - n_events_val: Number of events in validation set
            - n_bridges_total: Total bridges with >= 2 inspections
            - n_bridges_eligible: Bridges with survival targets (Good/Fair initial class)
            - feature_names: List of feature names used
            - model: The trained SurvivalModel instance
    """
    from sklearn.model_selection import GroupShuffleSplit

    # Resolve project root
    root = Path(project_root) if project_root else Path.cwd()

    # Load config for split parameters
    cfg_path = Path(config_path) if config_path else root / "configs" / "model_regression.yaml"
    try:
        with open(cfg_path) as f:
            config = yaml.safe_load(f)
    except FileNotFoundError:
        logger.warning("Config file not found at %s; using defaults", cfg_path)
        config = {}

    val_fraction = config.get("validation_fraction", 0.3)
    random_state = config.get("random_seed", 42)
    group_col = config.get("group_column", "challenge_bridge_id")

    logger.info("=" * 60)
    logger.info("Starting survival model training pipeline")
    logger.info("=" * 60)

    # --- Step 1: Load cleaned training data ---
    train_path = root / "outputs" / "artifacts" / "cleaned_train.parquet"
    if not train_path.exists():
        raise FileNotFoundError(
            f"Cleaned training data not found at {train_path}. "
            "Run the data cleaning pipeline first (make data)."
        )

    train_df = pd.read_parquet(train_path)
    logger.info("Loaded cleaned training data: %d rows, %d columns", *train_df.shape)

    # --- Step 2: Filter to bridges with >= 2 inspections ---
    # Count inspections per bridge in the full inspection history.
    # The training data may have multiple rows per bridge (multiple inspection pairs).
    bridge_counts = train_df.groupby(group_col).size()
    bridges_with_history = set(bridge_counts[bridge_counts >= 2].index)

    # We also need the raw inspection history to compute survival targets
    # (it requires the full longitudinal history, not just labeled pairs).
    inspection_path = root / "bridge_track" / "bridge_inspection_history.csv"
    if inspection_path.exists():
        inspections_df = pd.read_csv(inspection_path)
        logger.info("Loaded inspection history: %d rows", len(inspections_df))

        # Filter to bridges with >= 2 inspections in the history
        hist_counts = inspections_df.groupby(group_col).size()
        bridges_sufficient_history = set(hist_counts[hist_counts >= 2].index)
        logger.info(
            "Bridges with >= 2 inspections in history: %d / %d total",
            len(bridges_sufficient_history),
            hist_counts.nunique() if hasattr(hist_counts, 'nunique') else len(hist_counts),
        )
    else:
        # Fallback: use the training data directly to compute survival targets
        logger.warning(
            "Inspection history file not found at %s; using training data for survival targets",
            inspection_path,
        )
        inspections_df = train_df.copy()
        hist_counts = inspections_df.groupby(group_col).size()
        bridges_sufficient_history = set(hist_counts[hist_counts >= 2].index)

    # --- Step 3: Compute survival targets ---
    # Filter inspection data to bridges with >= 2 inspections
    eligible_inspections = inspections_df[
        inspections_df[group_col].isin(bridges_sufficient_history)
    ].copy()
    logger.info(
        "Computing survival targets for %d bridges (%d inspection rows)",
        len(bridges_sufficient_history),
        len(eligible_inspections),
    )

    # Ensure required columns exist for survival target computation
    if "lowest_applicable_rating" not in eligible_inspections.columns:
        # Try to compute from component ratings
        component_cols = [
            c for c in ["deck_condition", "superstructure_condition",
                        "substructure_condition", "culvert_condition"]
            if c in eligible_inspections.columns
        ]
        if component_cols:
            eligible_inspections["lowest_applicable_rating"] = (
                eligible_inspections[component_cols].min(axis=1)
            )
            logger.info(
                "Computed lowest_applicable_rating from %d component columns",
                len(component_cols),
            )
        else:
            raise ValueError(
                "Cannot compute survival targets: 'lowest_applicable_rating' column "
                "not found and no component rating columns available."
            )

    survival_targets = compute_survival_targets(eligible_inspections)

    if survival_targets.empty:
        logger.warning("No survival targets computed — no eligible bridges found")
        return {
            "concordance_index_train": None,
            "concordance_index_val": None,
            "n_train": 0,
            "n_val": 0,
            "n_events_train": 0,
            "n_events_val": 0,
            "n_bridges_total": len(bridges_sufficient_history),
            "n_bridges_eligible": 0,
            "feature_names": [],
            "model": None,
        }

    logger.info(
        "Survival targets computed: %d bridges, %d events (%.1f%%), %d censored",
        len(survival_targets),
        int(survival_targets["event"].sum()),
        100 * survival_targets["event"].mean(),
        int((survival_targets["event"] == 0).sum()),
    )

    # --- Step 4: Join survival targets with features ---
    # Load engineered features if available, otherwise use cleaned training data
    features_path = root / "outputs" / "artifacts" / "features.parquet"
    if features_path.exists():
        features_df = pd.read_parquet(features_path)
        logger.info("Loaded engineered features: %d rows, %d columns", *features_df.shape)
    else:
        logger.info("Engineered features file not found; using cleaned training data as features")
        features_df = train_df.copy()

    # Get bridge-level features: use the latest observation per bridge as representative
    # (survival model predicts at bridge level, not observation level)
    if "inspection_sequence" in features_df.columns:
        bridge_features = (
            features_df.sort_values("inspection_sequence")
            .groupby(group_col)
            .last()
            .reset_index()
        )
    else:
        bridge_features = features_df.groupby(group_col).last().reset_index()

    logger.info(
        "Bridge-level features: %d bridges, %d columns",
        len(bridge_features),
        len(bridge_features.columns),
    )

    # Merge survival targets with bridge features
    survival_data = survival_targets.merge(bridge_features, on=group_col, how="inner")
    logger.info(
        "Merged survival data: %d rows (from %d targets and %d feature bridges)",
        len(survival_data),
        len(survival_targets),
        len(bridge_features),
    )

    if len(survival_data) < 5:
        logger.warning(
            "Too few samples for survival model training (%d). "
            "Need at least 5 bridges with survival targets and features.",
            len(survival_data),
        )
        return {
            "concordance_index_train": None,
            "concordance_index_val": None,
            "n_train": 0,
            "n_val": 0,
            "n_events_train": 0,
            "n_events_val": 0,
            "n_bridges_total": len(bridges_sufficient_history),
            "n_bridges_eligible": len(survival_targets),
            "feature_names": [],
            "model": None,
        }

    # --- Step 5: Select feature columns ---
    # Exclude ID, target, and metadata columns — reuse logic from split module
    from src.models.split import get_feature_columns

    # Also exclude survival-specific target columns
    survival_exclude = {"time_to_event", "event", "initial_condition_class"}
    feature_cols = [
        c for c in get_feature_columns(survival_data)
        if c not in survival_exclude
    ]

    if not feature_cols:
        raise ValueError(
            "No suitable feature columns found in the survival data. "
            "Ensure the data has numeric feature columns."
        )

    logger.info("Selected %d feature columns for survival model", len(feature_cols))

    X = survival_data[feature_cols]
    y_time = survival_data["time_to_event"]
    y_event = survival_data["event"]
    groups = survival_data[group_col]

    # --- Step 6: Apply 70/30 GroupShuffleSplit (same as regression models) ---
    gss = GroupShuffleSplit(
        n_splits=1,
        test_size=val_fraction,
        random_state=random_state,
    )
    train_idx, val_idx = next(gss.split(X, y_time, groups=groups))

    X_train = X.iloc[train_idx].reset_index(drop=True)
    X_val = X.iloc[val_idx].reset_index(drop=True)
    y_time_train = y_time.iloc[train_idx].reset_index(drop=True)
    y_time_val = y_time.iloc[val_idx].reset_index(drop=True)
    y_event_train = y_event.iloc[train_idx].reset_index(drop=True)
    y_event_val = y_event.iloc[val_idx].reset_index(drop=True)
    groups_train = groups.iloc[train_idx].reset_index(drop=True)
    groups_val = groups.iloc[val_idx].reset_index(drop=True)

    logger.info(
        "Split: %d train (%d bridges, %d events), %d val (%d bridges, %d events)",
        len(X_train),
        groups_train.nunique(),
        int(y_event_train.sum()),
        len(X_val),
        groups_val.nunique(),
        int(y_event_val.sum()),
    )

    # --- Step 7: Train the survival model ---
    model = SurvivalModel(config_path=cfg_path)
    train_results = model.train(X_train, y_time_train, y_event_train)

    logger.info(
        "Training concordance index: %.4f",
        train_results["concordance_index"],
    )

    # --- Step 8: Evaluate on validation set ---
    # Create structured array for validation scoring
    y_event_val_bool = np.asarray(y_event_val, dtype=bool)
    y_time_val_float = np.asarray(y_time_val, dtype=float)
    y_val_structured = np.array(
        list(zip(y_event_val_bool, y_time_val_float)),
        dtype=[("event", bool), ("time", float)],
    )

    concordance_val = model.model.score(X_val, y_val_structured)
    model.concordance_index = concordance_val

    logger.info("Validation concordance index: %.4f", concordance_val)
    logger.info(
        "Target: > 0.5 (better than random) — %s",
        "PASSED" if concordance_val > 0.5 else "BELOW TARGET",
    )

    # --- Save results report ---
    results = {
        "concordance_index_train": train_results["concordance_index"],
        "concordance_index_val": concordance_val,
        "n_train": len(X_train),
        "n_val": len(X_val),
        "n_events_train": int(y_event_train.sum()),
        "n_events_val": int(y_event_val.sum()),
        "n_bridges_total": len(bridges_sufficient_history),
        "n_bridges_eligible": len(survival_targets),
        "feature_names": feature_cols,
        "model": model,
    }

    # Save metrics to report file
    report_path = root / "outputs" / "reports" / "survival_training_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_data = {k: v for k, v in results.items() if k != "model"}
    with open(report_path, "w") as f:
        json.dump(report_data, f, indent=2, default=str)
    logger.info("Training report saved to %s", report_path)

    logger.info("=" * 60)
    logger.info("Survival model training complete")
    logger.info("=" * 60)

    return results


def predict_test_observations(
    project_root: Path | str | None = None,
) -> pd.DataFrame:
    """Generate survival predictions for all 875 test observations.

    Loads (or trains if not present) the survival model and generates:
    - survival_hazard_score: cumulative hazard score (higher = higher risk)
    - predicted_months_to_class_change: estimated months until condition class worsens

    Steps:
    1. Load trained survival model from outputs/artifacts/survival_model.joblib
       (if not found, trains the model first and saves it)
    2. Load test features from outputs/artifacts/cleaned_test.parquet
    3. Align test features to the same columns used during training
    4. Call predict_hazard() for survival hazard scores
    5. Call predict_time_to_class_change() for time estimates
    6. Save results to outputs/predictions/survival_predictions.csv

    Args:
        project_root: Root directory of the project. Defaults to CWD.

    Returns:
        DataFrame with columns: inspection_observation_id,
        survival_hazard_score, predicted_months_to_class_change
    """
    import joblib

    root = Path(project_root) if project_root else Path.cwd()

    model_path = root / "outputs" / "artifacts" / "survival_model.joblib"
    report_path = root / "outputs" / "reports" / "survival_training_report.json"
    test_data_path = root / "outputs" / "artifacts" / "cleaned_test.parquet"
    output_path = root / "outputs" / "predictions" / "survival_predictions.csv"

    logger.info("=" * 60)
    logger.info("Generating survival predictions for test observations")
    logger.info("=" * 60)

    # --- Step 1: Load or train the survival model ---
    if model_path.exists():
        logger.info("Loading trained survival model from %s", model_path)
        model: SurvivalModel = joblib.load(model_path)
    else:
        logger.info(
            "Survival model not found at %s; training from scratch...",
            model_path,
        )
        train_results = train_survival_model(project_root=root)
        model = train_results["model"]
        if model is None:
            raise RuntimeError(
                "Survival model training failed — no model returned. "
                "Check training data and logs."
            )
        # Save the trained model for future use
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, model_path)
        logger.info("Saved trained survival model to %s", model_path)

    # --- Step 2: Load test features ---
    if not test_data_path.exists():
        raise FileNotFoundError(
            f"Test data not found at {test_data_path}. "
            "Run the data cleaning pipeline first (make data)."
        )

    test_df = pd.read_parquet(test_data_path)
    logger.info("Loaded test data: %d rows, %d columns", *test_df.shape)

    # Store observation IDs for the output
    if "inspection_observation_id" not in test_df.columns:
        raise ValueError(
            "Test data missing 'inspection_observation_id' column."
        )
    observation_ids = test_df["inspection_observation_id"].copy()

    # --- Step 3: Align test features to training feature columns ---
    # Load feature names from the training report
    if report_path.exists():
        with open(report_path) as f:
            report = json.load(f)
        feature_names = report.get("feature_names", [])
    elif model.feature_names is not None:
        feature_names = model.feature_names
    else:
        raise RuntimeError(
            "Cannot determine feature columns: no training report found and "
            "model does not have feature_names attribute."
        )

    logger.info("Using %d features from training: %s", len(feature_names), feature_names[:5])

    # Check which features are available in the test data
    missing_features = [f for f in feature_names if f not in test_df.columns]
    if missing_features:
        logger.warning(
            "Missing %d features in test data (will fill with 0): %s",
            len(missing_features),
            missing_features,
        )

    # Build the feature matrix with aligned columns
    X_test = pd.DataFrame(index=test_df.index)
    for col in feature_names:
        if col in test_df.columns:
            X_test[col] = test_df[col].values
        else:
            X_test[col] = 0.0  # Fill missing features with 0

    # Handle any NaN values in features (fill with 0 for survival model)
    nan_counts = X_test.isna().sum()
    total_nans = nan_counts.sum()
    if total_nans > 0:
        logger.warning(
            "Filling %d NaN values in test features with 0",
            total_nans,
        )
        X_test = X_test.fillna(0.0)

    logger.info("Test feature matrix: %d rows, %d columns", *X_test.shape)

    # --- Step 4: Predict hazard scores ---
    logger.info("Computing survival hazard scores...")
    hazard_scores = model.predict_hazard(X_test)
    logger.info(
        "Hazard scores — min: %.4f, max: %.4f, mean: %.4f",
        hazard_scores.min(),
        hazard_scores.max(),
        hazard_scores.mean(),
    )

    # --- Step 5: Predict time to class change ---
    logger.info("Computing predicted months to condition class change...")
    time_to_change = model.predict_time_to_class_change(X_test)
    logger.info(
        "Time to class change (months) — min: %.1f, max: %.1f, mean: %.1f",
        time_to_change.min(),
        time_to_change.max(),
        time_to_change.mean(),
    )

    # --- Step 6: Assemble and save results ---
    results_df = pd.DataFrame(
        {
            "inspection_observation_id": observation_ids.values,
            "survival_hazard_score": hazard_scores.values,
            "predicted_months_to_class_change": time_to_change.values,
        }
    )

    # Save to CSV
    output_path.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(output_path, index=False)
    logger.info("Saved survival predictions to %s", output_path)
    logger.info(
        "Predictions generated for %d observations (expected 875)",
        len(results_df),
    )

    # Validation checks
    assert len(results_df) == len(test_df), (
        f"Prediction count mismatch: {len(results_df)} vs {len(test_df)} test rows"
    )
    assert results_df["survival_hazard_score"].notna().all(), "NaN hazard scores detected"
    assert results_df["predicted_months_to_class_change"].notna().all(), (
        "NaN time predictions detected"
    )

    logger.info("=" * 60)
    logger.info("Survival prediction complete — all %d observations processed", len(results_df))
    logger.info("=" * 60)

    return results_df


if __name__ == "__main__":
    """CLI entry point for survival model training."""
    import argparse
    import sys

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    parser = argparse.ArgumentParser(
        description="Train the survival analysis model for bridge condition class transitions."
    )
    parser.add_argument(
        "--project-root",
        type=str,
        default=None,
        help="Project root directory (defaults to current working directory)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to model_regression.yaml config file",
    )
    parser.add_argument(
        "--predict",
        action="store_true",
        help="Generate predictions for test observations (instead of training)",
    )
    args = parser.parse_args()

    try:
        if args.predict:
            # Generate predictions for test observations
            results_df = predict_test_observations(
                project_root=args.project_root,
            )
            print(f"\nPredictions generated for {len(results_df)} observations")
            print(f"Output saved to outputs/predictions/survival_predictions.csv")
            print(f"\nHazard score stats:")
            print(f"  Min:  {results_df['survival_hazard_score'].min():.4f}")
            print(f"  Max:  {results_df['survival_hazard_score'].max():.4f}")
            print(f"  Mean: {results_df['survival_hazard_score'].mean():.4f}")
            print(f"\nTime to class change (months):")
            print(f"  Min:  {results_df['predicted_months_to_class_change'].min():.1f}")
            print(f"  Max:  {results_df['predicted_months_to_class_change'].max():.1f}")
            print(f"  Mean: {results_df['predicted_months_to_class_change'].mean():.1f}")
        else:
            # Train the survival model
            results = train_survival_model(
                project_root=args.project_root,
                config_path=args.config,
            )
            c_val = results["concordance_index_val"]
            if c_val is not None:
                print(f"\nValidation Concordance Index: {c_val:.4f}")
                if c_val > 0.5:
                    print("Result: PASSED (better than random)")
                else:
                    print("Result: BELOW TARGET (not better than random)")
            else:
                print("\nNo survival model trained (insufficient data)")
                sys.exit(1)
    except Exception as e:
        logger.error("Survival model operation failed: %s", e)
        sys.exit(1)
