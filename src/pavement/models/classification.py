"""IRI Deterioration Classification for pavement assets.

Thin orchestrator around `src.models.classification.DeteriorationClassifier`
(reused unchanged per D6). Handles pavement-specific configuration, the
scale_pos_weight computation from the 3.37%-prevalence training partition,
and the IRIClassificationMetrics return contract.

Target: `iri_increase_ge_10` (binary: 1 = IRI increases by 10+ at next
measurement, 0 = no such increase). 264 positive / 7,572 negative in the
full labeled set.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

from src.models.classification import (
    DeteriorationClassifier,
    _compute_scale_pos_weight,
    optimize_threshold,
)
from src.models.model_io import save_model
from src.models.split import GROUP_COLUMN, get_feature_columns

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------

PRIMARY_LABEL: str = "iri_increase_ge_10"
"""Primary classification target: 264 positive / 7,572 negative (3.37%)."""

SECONDARY_LABEL: str = "iri_class_worsened"
"""Secondary classification target: 94 positive — low-confidence by R4.11."""

CV_FOLDS: int = 5
"""Stratified group k-fold count (~53 positives per fold under D3)."""

THRESHOLD_CRITERION: str = "max_f1"
"""Decision threshold selected by argmax F1 on the evaluation partition."""

LOW_CONFIDENCE_MIN_POSITIVES: int = 30
"""Any fold with fewer positives triggers the low-confidence flag (R4.11)."""

# Path to the pavement classification config file (relative to project root).
_CONFIG_PATH = Path("configs/model_pavement_classification.yaml")


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class IRIClassificationMetrics:
    """Metrics returned by IRIClassifier.train().

    Captures single-split performance on the validation partition and the
    class-imbalance treatment metadata required by R4.6.
    """

    auc_roc: float
    """Validation AUC-ROC."""

    auc_pr: float
    """Validation Precision-Recall AUC (primary threshold-free metric)."""

    f1_score: float
    """Validation F1 at the decision threshold."""

    decision_threshold: float
    """Probability threshold used for binary classification."""

    positive_class_prevalence: float
    """Fraction of positive samples in the training partition."""

    scale_pos_weight: float
    """Computed n_negative / n_positive on the training partition."""

    imbalance_treatment: str
    """Name of the imbalance treatment applied."""

    imbalance_treatment_parameter: float
    """Numeric value of the treatment parameter (scale_pos_weight)."""

    imbalance_treatment_computation: str
    """Human-readable description of how the parameter was computed."""

    confusion_matrix: list[list[int]]
    """2×2 confusion matrix [[TN, FP], [FN, TP]]."""

    feature_importances: dict[str, float]
    """Feature name → gain-based importance."""

    best_iteration: int
    """Best boosting round from early stopping."""


@dataclass
class CalibrationBin:
    """A single bin in the calibration summary.

    Captures predicted-versus-observed alignment within one probability decile.
    """

    decile: int
    """1-indexed decile number."""

    lower_edge: float
    """Lower bound of the bin (inclusive)."""

    upper_edge: float
    """Upper bound of the bin (exclusive, except last bin which is inclusive)."""

    n: int
    """Number of observations in this bin."""

    mean_predicted: float
    """Mean predicted probability in this bin."""

    observed_rate: float
    """Observed positive rate in this bin."""


@dataclass
class CVMetrics:
    """Cross-validation metrics returned by IRIClassifier.cross_validate().

    Reports mean and standard deviation of primary metrics across folds,
    along with the per-fold positive counts and a low-confidence flag.
    """

    folds: int
    """Number of cross-validation folds."""

    auc_roc_mean: float
    """Mean AUC-ROC across folds."""

    auc_roc_std: float
    """Standard deviation of AUC-ROC across folds."""

    pr_auc_mean: float
    """Mean PR-AUC across folds."""

    pr_auc_std: float
    """Standard deviation of PR-AUC across folds."""

    f1_mean: float
    """Mean F1 across folds."""

    f1_std: float
    """Standard deviation of F1 across folds."""

    per_fold_positive_counts: list[int]
    """Number of positive samples in the test set of each fold."""

    low_confidence: bool
    """True if any fold has fewer than LOW_CONFIDENCE_MIN_POSITIVES positives."""


# ---------------------------------------------------------------------------
# Configuration loader
# ---------------------------------------------------------------------------


def _load_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load pavement classification hyperparameters from YAML config.

    Falls back to sensible defaults if the config file is unavailable.
    """
    path = config_path or _CONFIG_PATH
    try:
        with open(path) as f:
            config = yaml.safe_load(f)
        logger.info("Loaded pavement classification config from %s", path)
        return config or {}
    except FileNotFoundError:
        logger.warning(
            "Config file %s not found; using default hyperparameters", path
        )
        return {}


# ---------------------------------------------------------------------------
# IRIClassifier
# ---------------------------------------------------------------------------


class IRIClassifier:
    """Pavement deterioration classifier for iri_increase_ge_10.

    A thin orchestrator that delegates model fitting to the existing
    `DeteriorationClassifier` (LightGBM binary classifier) imported from
    `src.models.classification`. Adds pavement-specific scale_pos_weight
    computation and the IRIClassificationMetrics contract.

    Attributes:
        estimator: The underlying DeteriorationClassifier instance.
        scale_pos_weight: Computed class weight (n_neg / n_pos).
        config: Loaded YAML configuration dict.
        decision_threshold: Probability threshold for classification.
    """

    def __init__(
        self,
        params: dict[str, Any] | None = None,
        config_path: Path | None = None,
    ) -> None:
        """Initialize with pavement-specific configuration.

        Reads `configs/model_pavement_classification.yaml` for LightGBM
        hyperparameters. The `scale_pos_weight` is computed at train time
        from the actual training partition label distribution via
        `src.models.classification._compute_scale_pos_weight`.

        Args:
            params: Optional dict of LightGBM parameters to override config.
            config_path: Optional path to YAML config. Defaults to
                configs/model_pavement_classification.yaml.
        """
        self.config = _load_config(config_path)
        lgb_config = self.config.get("lightgbm", {})

        # Early stopping rounds
        self.early_stopping_rounds: int = self.config.get(
            "early_stopping_rounds", 50
        )

        # Decision threshold (initial default; may be updated by optimize)
        self.decision_threshold: float = self.config.get("threshold", 0.5)

        # Build the params dict for DeteriorationClassifier
        # Start with config file LightGBM params, overlay user params
        self._lgb_params: dict[str, Any] = {}
        if lgb_config:
            self._lgb_params.update(lgb_config)
        if params:
            self._lgb_params.update(params)

        # Ensure AUC metric for early stopping
        self._lgb_params["metric"] = "auc"

        # Random seed
        self._lgb_params.setdefault(
            "random_state", self.config.get("random_seed", 42)
        )

        # State
        self.estimator: DeteriorationClassifier | None = None
        self.scale_pos_weight: float | None = None
        self.feature_names: list[str] | None = None

    def train(
        self,
        X_train: pd.DataFrame | np.ndarray,
        y_train: pd.Series | np.ndarray,
        X_val: pd.DataFrame | np.ndarray,
        y_val: pd.Series | np.ndarray,
    ) -> IRIClassificationMetrics:
        """Train with early stopping on validation AUC.

        Computes `scale_pos_weight = n_negative / n_positive` from the
        training partition (expected ≈ 28.7 at 3.37% prevalence), then
        delegates fitting to `DeteriorationClassifier.train()`.

        Args:
            X_train: Training features.
            y_train: Training target (iri_increase_ge_10, 0 or 1).
            X_val: Validation features.
            y_val: Validation target.

        Returns:
            IRIClassificationMetrics with validation performance and
            the imbalance treatment record.
        """
        # Compute scale_pos_weight from training data using shared utility
        y_train_arr = np.asarray(y_train)
        self.scale_pos_weight = _compute_scale_pos_weight(y_train_arr)

        # Inject scale_pos_weight into params for the underlying estimator
        lgb_params = {**self._lgb_params}
        lgb_params["scale_pos_weight"] = self.scale_pos_weight

        # Create and train the DeteriorationClassifier (reused unchanged)
        self.estimator = DeteriorationClassifier(params=lgb_params)
        self.estimator.early_stopping_rounds = self.early_stopping_rounds
        self.estimator.decision_threshold = self.decision_threshold

        raw_metrics = self.estimator.train(X_train, y_train, X_val, y_val)

        # Store feature names
        self.feature_names = self.estimator.feature_names

        # Compute prevalence
        n_positive = int(np.sum(y_train_arr == 1))
        prevalence = n_positive / len(y_train_arr)

        logger.info(
            "IRIClassifier trained — scale_pos_weight=%.3f, "
            "AUC-ROC=%.4f, PR-AUC=%.4f, F1=%.4f",
            self.scale_pos_weight,
            raw_metrics["auc_roc"],
            raw_metrics["auc_pr"],
            raw_metrics["f1_score"],
        )

        return IRIClassificationMetrics(
            auc_roc=raw_metrics["auc_roc"],
            auc_pr=raw_metrics["auc_pr"],
            f1_score=raw_metrics["f1_score"],
            decision_threshold=raw_metrics["decision_threshold"],
            positive_class_prevalence=prevalence,
            scale_pos_weight=self.scale_pos_weight,
            imbalance_treatment="scaled_positive_class_objective_weight",
            imbalance_treatment_parameter=self.scale_pos_weight,
            imbalance_treatment_computation=(
                "n_negative / n_positive on the training partition"
            ),
            confusion_matrix=raw_metrics["confusion_matrix"],
            feature_importances=raw_metrics["feature_importances"],
            best_iteration=raw_metrics["best_iteration"],
        )

    def select_threshold(
        self,
        y_val: np.ndarray | pd.Series,
        y_proba: np.ndarray | pd.Series,
    ) -> dict[str, Any]:
        """Select the decision threshold using max_f1 criterion on the evaluation partition.

        Uses `src.models.classification.optimize_threshold` imported unchanged (D3/D6).
        Updates `self.decision_threshold` with the selected value and records the
        criterion used.

        Args:
            y_val: True binary labels from the evaluation partition.
            y_proba: Predicted probabilities from the evaluation partition.

        Returns:
            Dict with keys:
                - optimal_threshold: The selected threshold value.
                - best_f1: F1 achieved at that threshold.
                - precision_at_optimal: Precision at the threshold.
                - recall_at_optimal: Recall at the threshold.
                - criterion: Always "max_f1".
        """
        result = optimize_threshold(y_val, y_proba)
        self.decision_threshold = result["optimal_threshold"]

        # Also update the underlying estimator's threshold
        if self.estimator is not None:
            self.estimator.decision_threshold = self.decision_threshold

        logger.info(
            "IRIClassifier threshold selected via %s: %.4f (F1=%.4f)",
            THRESHOLD_CRITERION,
            self.decision_threshold,
            result["best_f1"],
        )

        return {**result, "criterion": THRESHOLD_CRITERION}

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Return probability of deterioration (positive class) in [0.0, 1.0].

        Delegates to the underlying DeteriorationClassifier.predict_proba which
        returns a 1-D array of positive-class probabilities. The result is
        clipped to [0.0, 1.0] for safety.

        Args:
            X: Features for prediction.

        Returns:
            1-D numpy array of probabilities in [0.0, 1.0].

        Raises:
            RuntimeError: If the model has not been trained yet.
        """
        if self.estimator is None:
            raise RuntimeError(
                "IRIClassifier has not been trained. Call train() first."
            )

        probas = self.estimator.predict_proba(X)
        return np.clip(probas, 0.0, 1.0)

    def predict_with_confidence(
        self, X: pd.DataFrame | np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return (probability, low_confidence_flag) for each row.

        Always returns a probability — never raises on missing features.
        The low_confidence flag is True for any row where at least one
        feature required by the model was NaN/null in the input X before
        imputation. Missing features are imputed with 0.0 before calling
        the underlying model.

        Args:
            X: Features for prediction. May contain NaN/null values.

        Returns:
            Tuple of:
                - probabilities: 1-D numpy array in [0.0, 1.0]
                - low_confidence: 1-D boolean numpy array, True where any
                  model-required feature was missing and imputed.

        Raises:
            RuntimeError: If the model has not been trained yet.
        """
        if self.estimator is None:
            raise RuntimeError(
                "IRIClassifier has not been trained. Call train() first."
            )

        # Convert to DataFrame if needed, to detect missing values per row
        if isinstance(X, np.ndarray):
            X_df = pd.DataFrame(X, columns=self.feature_names)
        else:
            X_df = X.copy()

        # Identify rows with any missing feature (before imputation)
        # Only check columns the model actually uses
        if self.feature_names is not None:
            model_cols = [c for c in self.feature_names if c in X_df.columns]
            missing_mask = X_df[model_cols].isna().any(axis=1).values
        else:
            missing_mask = X_df.isna().any(axis=1).values

        low_confidence = np.asarray(missing_mask, dtype=bool)

        # Impute missing values with 0.0 so prediction always succeeds
        X_imputed = X_df.fillna(0.0)

        # Predict probabilities on the imputed input
        probas = self.estimator.predict_proba(X_imputed)
        probas = np.clip(probas, 0.0, 1.0)

        return probas, low_confidence

    def cross_validate(
        self,
        X: pd.DataFrame | np.ndarray,
        y: pd.Series | np.ndarray,
        groups: pd.Series | np.ndarray,
        folds: int = CV_FOLDS,
    ) -> CVMetrics:
        """Cross-validate using StratifiedGroupKFold.

        Trains a fresh DeteriorationClassifier in each fold, ensuring R6.1
        holds (no group spans partitions). Reports mean and std of AUC-ROC,
        PR-AUC, and F1, plus per-fold positive counts and a low-confidence
        flag when any fold has fewer than LOW_CONFIDENCE_MIN_POSITIVES
        positives in its test set.

        Args:
            X: Feature matrix for all labeled rows.
            y: Binary target (iri_increase_ge_10).
            groups: Group identifiers (challenge_segment_id).
            folds: Number of folds (default CV_FOLDS=5).

        Returns:
            CVMetrics with per-fold and aggregate statistics.
        """
        y_arr = np.asarray(y)
        groups_arr = np.asarray(groups)

        sgkf = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=42)

        auc_rocs: list[float] = []
        pr_aucs: list[float] = []
        f1s: list[float] = []
        per_fold_positive_counts: list[int] = []

        for fold_idx, (train_idx, test_idx) in enumerate(
            sgkf.split(X, y_arr, groups=groups_arr)
        ):
            if isinstance(X, pd.DataFrame):
                X_fold_train = X.iloc[train_idx]
                X_fold_test = X.iloc[test_idx]
            else:
                X_fold_train = X[train_idx]
                X_fold_test = X[test_idx]

            y_fold_train = y_arr[train_idx]
            y_fold_test = y_arr[test_idx]

            n_pos_test = int(np.sum(y_fold_test == 1))
            per_fold_positive_counts.append(n_pos_test)

            # Train a fresh classifier for this fold
            fold_spw = _compute_scale_pos_weight(y_fold_train)
            fold_params = {**self._lgb_params, "scale_pos_weight": fold_spw}
            fold_clf = DeteriorationClassifier(params=fold_params)
            fold_clf.early_stopping_rounds = self.early_stopping_rounds
            fold_clf.train(X_fold_train, y_fold_train, X_fold_test, y_fold_test)

            # Predict on the test fold
            y_proba = fold_clf.predict_proba(X_fold_test)

            # Compute metrics
            if n_pos_test > 0:
                auc_roc_val = float(roc_auc_score(y_fold_test, y_proba))
                pr_auc_val = float(average_precision_score(y_fold_test, y_proba))
                # Use optimize_threshold for F1
                threshold_result = optimize_threshold(y_fold_test, y_proba)
                f1_val = threshold_result["best_f1"]
            else:
                auc_roc_val = 0.0
                pr_auc_val = 0.0
                f1_val = 0.0

            auc_rocs.append(auc_roc_val)
            pr_aucs.append(pr_auc_val)
            f1s.append(f1_val)

            logger.info(
                "CV fold %d: %d positives, AUC-ROC=%.4f, PR-AUC=%.4f, F1=%.4f",
                fold_idx + 1,
                n_pos_test,
                auc_roc_val,
                pr_auc_val,
                f1_val,
            )

        low_confidence = any(
            c < LOW_CONFIDENCE_MIN_POSITIVES for c in per_fold_positive_counts
        )

        cv_metrics = CVMetrics(
            folds=folds,
            auc_roc_mean=float(np.mean(auc_rocs)),
            auc_roc_std=float(np.std(auc_rocs)),
            pr_auc_mean=float(np.mean(pr_aucs)),
            pr_auc_std=float(np.std(pr_aucs)),
            f1_mean=float(np.mean(f1s)),
            f1_std=float(np.std(f1s)),
            per_fold_positive_counts=per_fold_positive_counts,
            low_confidence=low_confidence,
        )

        logger.info(
            "Cross-validation complete — PR-AUC: %.4f ± %.4f, "
            "AUC-ROC: %.4f ± %.4f, F1: %.4f ± %.4f, low_confidence=%s",
            cv_metrics.pr_auc_mean,
            cv_metrics.pr_auc_std,
            cv_metrics.auc_roc_mean,
            cv_metrics.auc_roc_std,
            cv_metrics.f1_mean,
            cv_metrics.f1_std,
            cv_metrics.low_confidence,
        )

        return cv_metrics

    def calibration_summary(
        self,
        y_true: np.ndarray | pd.Series,
        y_prob: np.ndarray | pd.Series,
        deciles: int = 10,
    ) -> list[CalibrationBin]:
        """Compute calibration bins comparing predicted probabilities to observed rates.

        Bins predictions into deciles and computes the observed positive rate
        within each bin.

        Args:
            y_true: True binary labels.
            y_prob: Predicted probabilities.
            deciles: Number of bins (default 10).

        Returns:
            List of CalibrationBin, one per decile.
        """
        y_true_arr = np.asarray(y_true)
        y_prob_arr = np.asarray(y_prob)

        # Create bin edges from 0.0 to 1.0
        bin_edges = np.linspace(0.0, 1.0, deciles + 1)
        bins: list[CalibrationBin] = []

        for i in range(deciles):
            lower = bin_edges[i]
            upper = bin_edges[i + 1]

            # Last bin is inclusive on both sides
            if i == deciles - 1:
                mask = (y_prob_arr >= lower) & (y_prob_arr <= upper)
            else:
                mask = (y_prob_arr >= lower) & (y_prob_arr < upper)

            n = int(mask.sum())
            if n > 0:
                mean_predicted = float(np.mean(y_prob_arr[mask]))
                observed_rate = float(np.mean(y_true_arr[mask]))
            else:
                mean_predicted = float((lower + upper) / 2)
                observed_rate = 0.0

            bins.append(
                CalibrationBin(
                    decile=i + 1,
                    lower_edge=round(lower, 4),
                    upper_edge=round(upper, 4),
                    n=n,
                    mean_predicted=round(mean_predicted, 6),
                    observed_rate=round(observed_rate, 6),
                )
            )

        return bins

    def save(self, output_dir: str = "outputs/artifacts/") -> Path:
        """Persist the trained model artifact using src.models.model_io.

        Args:
            output_dir: Directory for the model artifact.

        Returns:
            Path to the saved model file.

        Raises:
            RuntimeError: If the model has not been trained yet.
        """
        if self.estimator is None:
            raise RuntimeError(
                "IRIClassifier has not been trained. Call train() first."
            )

        payload = {
            "estimator": self.estimator,
            "scale_pos_weight": self.scale_pos_weight,
            "decision_threshold": self.decision_threshold,
            "feature_names": self.feature_names,
            "config": self.config,
            "lgb_params": self._lgb_params,
            "asset_class": "pavement",
            "primary_label": PRIMARY_LABEL,
        }

        return save_model(payload, "pavement_iri_classifier", output_dir)


# ---------------------------------------------------------------------------
# Metrics report writer
# ---------------------------------------------------------------------------


def _write_classification_metrics_report(
    single_split_metrics: IRIClassificationMetrics,
    cv_metrics: CVMetrics,
    calibration_bins: list[CalibrationBin],
    threshold_result: dict[str, Any],
    train_positive: int,
    train_negative: int,
    eval_positive: int,
    eval_negative: int,
    secondary_metrics: dict[str, Any] | None = None,
    output_path: str = "outputs/reports/pavement_classification_metrics.json",
) -> Path:
    """Write the pavement classification metrics report in the design's exact schema.

    Args:
        single_split_metrics: Metrics from the single train/val split.
        cv_metrics: Cross-validation metrics.
        calibration_bins: Calibration summary bins.
        threshold_result: Threshold selection result.
        train_positive: Positive count in training partition.
        train_negative: Negative count in training partition.
        eval_positive: Positive count in evaluation partition.
        eval_negative: Negative count in evaluation partition.
        secondary_metrics: Optional dict with secondary label metrics.
        output_path: Output file path.

    Returns:
        Path to the written metrics file.
    """
    total_positive = 264
    total_negative = 7572
    total = 7836

    train_total = train_positive + train_negative
    eval_total = eval_positive + eval_negative

    report = {
        "asset_class": "pavement",
        "primary_label": PRIMARY_LABEL,
        "random_seed": 42,
        "training_rows": train_total,
        "evaluation_rows": eval_total,
        "class_imbalance_treatment": {
            "treatment": "scaled_positive_class_objective_weight",
            "parameter": "scale_pos_weight",
            "value": round(single_split_metrics.scale_pos_weight, 2),
            "computation": "n_negative / n_positive on the training partition",
        },
        "prevalence": {
            "whole_label": {
                "rate": 0.0337,
                "positive": total_positive,
                "negative": total_negative,
                "total": total,
            },
            "train": {
                "rate": round(train_positive / train_total, 6) if train_total > 0 else None,
                "positive": train_positive,
                "negative": train_negative,
            },
            "evaluation": {
                "rate": round(eval_positive / eval_total, 6) if eval_total > 0 else None,
                "positive": eval_positive,
                "negative": eval_negative,
            },
        },
        "threshold": {
            "value": round(threshold_result["optimal_threshold"], 6),
            "criterion": "max_f1",
            "criterion_source": "evaluation partition sweep, R4.5",
        },
        "single_split_metrics": {
            "auc_roc": round(single_split_metrics.auc_roc, 6),
            "pr_auc": round(single_split_metrics.auc_pr, 6),
            "f1": round(single_split_metrics.f1_score, 6),
            "accuracy": round(
                (single_split_metrics.confusion_matrix[0][0]
                 + single_split_metrics.confusion_matrix[1][1])
                / eval_total, 6
            ) if eval_total > 0 else None,
            "accuracy_note": (
                "Accuracy is insufficient on its own for an imbalanced outcome; "
                "a negative-only predictor scores 96.6% here. R4.3"
            ),
            "primary_metric": "pr_auc",
        },
        "cross_validated_metrics": {
            "scheme": "StratifiedGroupKFold",
            "folds": cv_metrics.folds,
            "group_column": "challenge_segment_id",
            "auc_roc": {
                "mean": round(cv_metrics.auc_roc_mean, 6),
                "std": round(cv_metrics.auc_roc_std, 6),
            },
            "pr_auc": {
                "mean": round(cv_metrics.pr_auc_mean, 6),
                "std": round(cv_metrics.pr_auc_std, 6),
            },
            "f1": {
                "mean": round(cv_metrics.f1_mean, 6),
                "std": round(cv_metrics.f1_std, 6),
            },
            "per_fold_positive_counts": cv_metrics.per_fold_positive_counts,
            "low_confidence": cv_metrics.low_confidence,
            "note": (
                "Reported with spread because 264 positives leave a single "
                "split unstable. R4.12"
            ),
        },
        "calibration_summary": [asdict(b) for b in calibration_bins],
        "secondary_label": secondary_metrics,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    logger.info("Classification metrics report written to %s", out)
    return out


# ---------------------------------------------------------------------------
# main() — python -m src.pavement.models.classification
# ---------------------------------------------------------------------------


def main() -> None:
    """Train the pavement IRI deterioration classifier and write all artifacts.

    Pipeline: load features → split → train → cross-validate → calibrate
    → fit secondary → write metrics → save.
    """
    import sys

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
        stream=sys.stdout,
    )

    logger.info("=== Pavement IRI Classifier — starting ===")

    # 1. Load features
    features_path = Path("outputs/artifacts/pavement_features.parquet")
    if not features_path.exists():
        logger.error("Feature file not found: %s", features_path)
        raise SystemExit(1)

    df = pd.read_parquet(features_path)
    logger.info("Loaded features: %d rows, %d columns", len(df), len(df.columns))

    # 2. Filter to labeled rows
    labeled_mask = df["is_labeled"] == True  # noqa: E712
    if PRIMARY_LABEL in df.columns:
        labeled_mask = labeled_mask & df[PRIMARY_LABEL].notna()
    df_labeled = df[labeled_mask].copy().reset_index(drop=True)
    logger.info("Labeled rows: %d", len(df_labeled))

    # 3. Get feature columns
    feature_cols = get_feature_columns(df_labeled, asset_class="pavement")
    group_col = GROUP_COLUMN["pavement"]
    logger.info("Feature columns: %d, group column: %s", len(feature_cols), group_col)

    X = df_labeled[feature_cols]
    y = df_labeled[PRIMARY_LABEL].astype(int)
    groups = df_labeled[group_col]

    # 4. Train/validation split (70/30 GroupShuffleSplit)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=42)
    train_idx, val_idx = next(gss.split(X, y, groups=groups))

    X_train = X.iloc[train_idx].reset_index(drop=True)
    X_val = X.iloc[val_idx].reset_index(drop=True)
    y_train = y.iloc[train_idx].reset_index(drop=True)
    y_val = y.iloc[val_idx].reset_index(drop=True)

    train_positive = int((y_train == 1).sum())
    train_negative = int((y_train == 0).sum())
    eval_positive = int((y_val == 1).sum())
    eval_negative = int((y_val == 0).sum())

    logger.info(
        "Split: train=%d (pos=%d, neg=%d), val=%d (pos=%d, neg=%d)",
        len(X_train), train_positive, train_negative,
        len(X_val), eval_positive, eval_negative,
    )

    # 5. Train the primary classifier
    classifier = IRIClassifier()
    metrics = classifier.train(X_train, y_train, X_val, y_val)

    # 6. Threshold selection
    y_proba_val = classifier.predict_proba(X_val)
    threshold_result = classifier.select_threshold(y_val, y_proba_val)

    # 7. Cross-validation
    cv_metrics = classifier.cross_validate(X, y, groups)

    # 8. Calibration summary
    calibration_bins = classifier.calibration_summary(y_val, y_proba_val)

    # 9. Secondary label: iri_class_worsened
    secondary_metrics: dict[str, Any] | None = None
    if SECONDARY_LABEL in df_labeled.columns:
        y_secondary = df_labeled[SECONDARY_LABEL]
        secondary_mask = y_secondary.notna()
        if secondary_mask.sum() > 0:
            df_sec = df_labeled[secondary_mask].reset_index(drop=True)
            X_sec = df_sec[feature_cols]
            y_sec = df_sec[SECONDARY_LABEL].astype(int)
            groups_sec = df_sec[group_col]

            sec_positive_count = int((y_sec == 1).sum())
            logger.info(
                "Secondary label '%s': %d positives of %d",
                SECONDARY_LABEL, sec_positive_count, len(y_sec),
            )

            # Split secondary
            gss_sec = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=42)
            sec_train_idx, sec_val_idx = next(
                gss_sec.split(X_sec, y_sec, groups=groups_sec)
            )

            X_sec_train = X_sec.iloc[sec_train_idx].reset_index(drop=True)
            X_sec_val = X_sec.iloc[sec_val_idx].reset_index(drop=True)
            y_sec_train = y_sec.iloc[sec_train_idx].reset_index(drop=True)
            y_sec_val = y_sec.iloc[sec_val_idx].reset_index(drop=True)

            # Train secondary classifier
            sec_classifier = IRIClassifier()
            sec_metrics_raw = sec_classifier.train(
                X_sec_train, y_sec_train, X_sec_val, y_sec_val
            )

            secondary_metrics = {
                "label": SECONDARY_LABEL,
                "positive_count": sec_positive_count,
                "auc_roc": round(sec_metrics_raw.auc_roc, 6),
                "pr_auc": round(sec_metrics_raw.auc_pr, 6),
                "f1": round(sec_metrics_raw.f1_score, 6),
                "low_confidence": True,
                "low_confidence_reason": (
                    f"{sec_positive_count} positives yields "
                    f"~{sec_positive_count // CV_FOLDS} per fold, "
                    f"below the {LOW_CONFIDENCE_MIN_POSITIVES}-positive floor. R4.11"
                ),
            }
            logger.info(
                "Secondary label metrics: AUC-ROC=%.4f, PR-AUC=%.4f, F1=%.4f "
                "(low_confidence=True)",
                sec_metrics_raw.auc_roc,
                sec_metrics_raw.auc_pr,
                sec_metrics_raw.f1_score,
            )
    else:
        logger.warning("Secondary label '%s' not found in features", SECONDARY_LABEL)

    # 10. Write metrics report
    _write_classification_metrics_report(
        single_split_metrics=metrics,
        cv_metrics=cv_metrics,
        calibration_bins=calibration_bins,
        threshold_result=threshold_result,
        train_positive=train_positive,
        train_negative=train_negative,
        eval_positive=eval_positive,
        eval_negative=eval_negative,
        secondary_metrics=secondary_metrics,
    )

    # 11. Save model
    saved_path = classifier.save()
    logger.info("Model saved to %s", saved_path)

    logger.info("=== Pavement IRI Classifier — complete ===")


if __name__ == "__main__":
    main()
