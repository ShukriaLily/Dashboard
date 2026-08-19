"""Pavement prioritization — risk scoring, tiering, ranking, and export.

Computes a composite risk score on the 0–100 scale (D11), assigns priority
tiers using the same vocabulary as the bridge track, deterministically ranks
segments, and exports the actionable work list.

Formula:
    risk_score = 0.30 * normalize(predicted_next_iri) * 100
               + 0.35 * deterioration_probability * 100
               + 0.20 * condition_severity * 100
               + 0.15 * normalize(log1p(aadt)) * 100

**Validates**: Requirements 5.1, 5.2, 5.3, 5.4, 5.9
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.prioritization import _min_max_normalize

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Project root
# ---------------------------------------------------------------------------

_PROJECT_ROOT = Path(__file__).resolve().parents[2]

# ---------------------------------------------------------------------------
# Risk weight configuration
# ---------------------------------------------------------------------------


@dataclass
class PavementRiskWeights:
    """Weights for the four-component pavement risk formula.

    All weights must sum to 1.0. The final score is on a 0–100 scale.
    """

    predicted_iri: float = 0.30
    deterioration_prob: float = 0.35
    condition_severity: float = 0.20
    aadt: float = 0.15

    def __post_init__(self) -> None:
        total = self.predicted_iri + self.deterioration_prob + self.condition_severity + self.aadt
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"Risk weights must sum to 1.0, got {total:.6f}"
            )


# ---------------------------------------------------------------------------
# Tier thresholds and vocabulary (0–100 scale per D11)
# ---------------------------------------------------------------------------

PAVEMENT_TIER_THRESHOLDS: dict[str, float] = {
    "Critical": 80.0,
    "High": 60.0,
    "Medium": 35.0,
}

PAVEMENT_TIERS: tuple[str, ...] = ("Critical", "High", "Medium", "Low")

# Condition severity mapping
CONDITION_SEVERITY_SCORES: dict[str, float] = {
    "Poor": 1.0,
    "Fair": 0.5,
    "Good": 0.0,
}


# ---------------------------------------------------------------------------
# PavementRiskScorer
# ---------------------------------------------------------------------------


class PavementRiskScorer:
    """Compute pavement composite risk scores, assign tiers, rank, and export.

    The scorer uses a four-component formula on a 0–100 scale with tier
    boundaries at 80/60/35, producing the same tier vocabulary as the bridge
    track but on a different numeric scale (D11).
    """

    def __init__(self, weights: PavementRiskWeights | None = None) -> None:
        self.weights = weights or PavementRiskWeights()

    # ------------------------------------------------------------------
    # Risk scoring
    # ------------------------------------------------------------------

    def compute_risk_score(self, predictions: pd.DataFrame) -> pd.Series:
        """Compute composite risk scores on the 0.0–100.0 scale.

        Components:
            1. Normalized predicted_next_iri (min-max to [0,1]) * weight * 100
            2. prob_iri_increase_ge_10 (already [0,1]) * weight * 100
            3. Condition severity (Poor=1.0, Fair=0.5, Good=0.0) * weight * 100
            4. Normalized log1p(aadt) (min-max to [0,1]) * weight * 100

        Parameters
        ----------
        predictions : pd.DataFrame
            Must contain columns: ``predicted_next_iri``,
            ``prob_iri_increase_ge_10``, ``current_condition`` (or fallback
            derivation from ``current_iri``), and ``aadt``.

        Returns
        -------
        pd.Series
            Risk scores in [0.0, 100.0], same index as input.
        """
        w = self.weights

        # --- Component 1: Predicted IRI (higher = worse) ---
        predicted_iri = predictions["predicted_next_iri"].clip(lower=0.0)
        norm_iri = _min_max_normalize(predicted_iri)

        # --- Component 2: Deterioration probability (already [0,1]) ---
        deterioration_prob = predictions["prob_iri_increase_ge_10"].clip(0.0, 1.0)

        # --- Component 3: Condition severity ---
        condition_severity = self._resolve_condition_severity(predictions)

        # --- Component 4: Traffic volume (log-normalized) ---
        aadt_raw = predictions["aadt"].fillna(0.0).clip(lower=0.0)
        log_aadt = np.log1p(aadt_raw)
        norm_aadt = _min_max_normalize(log_aadt)

        # --- Weighted composite (0–100 scale) ---
        risk_score = (
            w.predicted_iri * norm_iri * 100.0
            + w.deterioration_prob * deterioration_prob * 100.0
            + w.condition_severity * condition_severity * 100.0
            + w.aadt * norm_aadt * 100.0
        )

        # Clip to [0, 100] for safety
        risk_score = risk_score.clip(0.0, 100.0)

        logger.info(
            "Computed pavement risk scores for %d observations "
            "(mean=%.2f, min=%.2f, max=%.2f)",
            len(risk_score),
            risk_score.mean(),
            risk_score.min(),
            risk_score.max(),
        )

        return risk_score

    # ------------------------------------------------------------------
    # Tier assignment
    # ------------------------------------------------------------------

    def assign_priority_tier(self, risk_scores: pd.Series) -> pd.Series:
        """Assign priority tiers from risk scores using the threshold table.

        Thresholds (evaluated top-down on the 0–100 scale):
            - Critical: > 80.0
            - High:     > 60.0
            - Medium:   > 35.0
            - Low:      <= 35.0

        Parameters
        ----------
        risk_scores : pd.Series
            Composite risk scores in [0, 100].

        Returns
        -------
        pd.Series
            Categorical tier labels from PAVEMENT_TIERS.
        """
        tiers = pd.Series("Low", index=risk_scores.index, dtype="object")
        tiers[risk_scores > PAVEMENT_TIER_THRESHOLDS["Medium"]] = "Medium"
        tiers[risk_scores > PAVEMENT_TIER_THRESHOLDS["High"]] = "High"
        tiers[risk_scores > PAVEMENT_TIER_THRESHOLDS["Critical"]] = "Critical"

        tier_counts = tiers.value_counts()
        logger.info("Pavement tier distribution: %s", tier_counts.to_dict())

        return tiers

    # ------------------------------------------------------------------
    # Deterministic ranking
    # ------------------------------------------------------------------

    def rank_segments(self, predictions: pd.DataFrame) -> pd.DataFrame:
        """Rank segments with a deterministic total order.

        Sort order:
            1. risk_score descending
            2. aadt descending (NaN filled to -1.0)
            3. pavement_observation_id ascending (as text)

        The third key guarantees a total order so that byte-identical reruns
        produce an identical identifier ordering.

        Parameters
        ----------
        predictions : pd.DataFrame
            Must contain ``risk_score``, ``aadt``, and
            ``pavement_observation_id`` columns.

        Returns
        -------
        pd.DataFrame
            Input DataFrame sorted and augmented with a 1-based ``rank`` column.
        """
        df = predictions.copy()

        # Prepare the sort key for aadt: fill NaN with -1.0 so missing
        # AADT sorts below any real value
        df["_aadt_sort"] = df["aadt"].fillna(-1.0)

        # Ensure observation_id is string for consistent text-order sort
        df["_obs_id_sort"] = df["pavement_observation_id"].astype(str)

        # Deterministic multi-key sort
        df = df.sort_values(
            by=["risk_score", "_aadt_sort", "_obs_id_sort"],
            ascending=[False, False, True],
        ).reset_index(drop=True)

        # Drop temporary sort columns
        df.drop(columns=["_aadt_sort", "_obs_id_sort"], inplace=True)

        # 1-based rank
        df["rank"] = range(1, len(df) + 1)

        logger.info(
            "Ranked %d pavement segments. Top risk_score=%.2f, Bottom=%.2f",
            len(df),
            df["risk_score"].iloc[0] if len(df) > 0 else 0.0,
            df["risk_score"].iloc[-1] if len(df) > 0 else 0.0,
        )

        return df

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------

    def export(
        self,
        ranked: pd.DataFrame,
        predictions_dir: str | None = None,
        reports_dir: str | None = None,
    ) -> tuple[Path, Path]:
        """Export the ranked pavement list and a JSON prioritization summary.

        Writes:
            - ``outputs/predictions/prioritized_pavement.csv`` (21 columns)
            - ``outputs/reports/pavement_prioritization_summary.json``

        Parameters
        ----------
        ranked : pd.DataFrame
            Output of ``rank_segments``, augmented with contributing-factor
            and context columns.
        predictions_dir : str or None
            Directory for the CSV. Defaults to outputs/predictions/.
        reports_dir : str or None
            Directory for the JSON summary. Defaults to outputs/reports/.

        Returns
        -------
        tuple[Path, Path]
            (csv_path, json_path)
        """
        pred_dir = Path(predictions_dir) if predictions_dir else _PROJECT_ROOT / "outputs" / "predictions"
        rep_dir = Path(reports_dir) if reports_dir else _PROJECT_ROOT / "outputs" / "reports"
        pred_dir.mkdir(parents=True, exist_ok=True)
        rep_dir.mkdir(parents=True, exist_ok=True)

        # --- CSV export (21 columns) ---
        output_columns = [
            "rank",
            "pavement_observation_id",
            "challenge_segment_id",
            "predicted_next_iri",
            "predicted_next_iri_lower",
            "predicted_next_iri_upper",
            "interval_nominal_coverage",
            "prob_iri_increase_ge_10",
            "prob_iri_class_worsened",
            "risk_score",
            "priority_tier",
            "top_contributing_factors",
            "attribution_method",
            "current_condition",
            "functional_system",
            "aadt",
            "iri_extreme_flag",
            "iri_date_is_fallback",
            "low_confidence",
            "prediction_run_timestamp_utc",
            "asset_class",
        ]

        # Ensure all expected columns exist, fill missing with defaults
        for col in output_columns:
            if col not in ranked.columns:
                if col == "prediction_run_timestamp_utc":
                    ranked[col] = datetime.now(timezone.utc).isoformat(timespec="seconds")
                elif col == "asset_class":
                    ranked[col] = "pavement"
                elif col == "interval_nominal_coverage":
                    ranked[col] = 0.90
                else:
                    ranked[col] = np.nan

        output_df = ranked[output_columns].copy()

        csv_path = pred_dir / "prioritized_pavement.csv"
        output_df.to_csv(csv_path, index=False)
        logger.info(
            "Exported prioritized pavement to %s (%d rows, %d columns)",
            csv_path,
            len(output_df),
            len(output_columns),
        )

        # --- JSON summary ---
        tier_counts = ranked["priority_tier"].value_counts().to_dict()
        # Ensure all tiers are present in the summary
        for tier in PAVEMENT_TIERS:
            if tier not in tier_counts:
                tier_counts[tier] = 0

        summary = {
            "asset_class": "pavement",
            "total_scored_observations": len(ranked),
            "tier_counts": tier_counts,
            "tier_thresholds": PAVEMENT_TIER_THRESHOLDS,
            "risk_weights": asdict(self.weights),
            "score_range": {
                "min": float(ranked["risk_score"].min()) if len(ranked) > 0 else 0.0,
                "max": float(ranked["risk_score"].max()) if len(ranked) > 0 else 0.0,
                "mean": float(ranked["risk_score"].mean()) if len(ranked) > 0 else 0.0,
            },
            "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }

        json_path = rep_dir / "pavement_prioritization_summary.json"
        with open(json_path, "w") as f:
            json.dump(summary, f, indent=2)
        logger.info("Wrote prioritization summary to %s", json_path)

        return csv_path, json_path

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _resolve_condition_severity(predictions: pd.DataFrame) -> pd.Series:
        """Resolve the condition severity component from available columns.

        Looks for ``current_condition`` first. If absent, derives from
        ``current_iri`` using the IRI thresholds (Good < 95, Fair 95–170, Poor > 170).

        Returns a Series of severity scores: Poor=1.0, Fair=0.5, Good=0.0.
        """
        if "current_condition" in predictions.columns:
            severity = predictions["current_condition"].map(CONDITION_SEVERITY_SCORES)
            # Unknown/missing conditions get mid-severity
            severity = severity.fillna(0.5)
            return severity

        # Fallback: derive from current_iri
        if "current_iri" in predictions.columns:
            iri = predictions["current_iri"]
        elif "iri" in predictions.columns:
            iri = predictions["iri"]
        else:
            logger.warning(
                "No current_condition or current_iri column found; "
                "defaulting condition severity to 0.5"
            )
            return pd.Series(0.5, index=predictions.index)

        # Derive condition class from IRI thresholds
        severity = pd.Series(0.5, index=predictions.index, dtype=float)
        severity[iri <= 95.0] = CONDITION_SEVERITY_SCORES["Good"]
        severity[(iri > 95.0) & (iri <= 170.0)] = CONDITION_SEVERITY_SCORES["Fair"]
        severity[iri > 170.0] = CONDITION_SEVERITY_SCORES["Poor"]
        return severity


# ---------------------------------------------------------------------------
# Top contributing factors formatting
# ---------------------------------------------------------------------------


def format_contributing_factors(
    factors: list,
) -> tuple[str, str]:
    """Format a list of ContributingFactor into the CSV text representation.

    Returns:
        Tuple of (formatted_string, attribution_method).
        The string uses the format: "label:+0.42; label:-0.31; ..."
    """
    if not factors:
        return "", "unknown"

    parts = []
    method = factors[0].method if hasattr(factors[0], "method") else "unknown"
    for factor in factors:
        sign = "+" if factor.contribution >= 0 else ""
        parts.append(f"{factor.name}:{sign}{factor.contribution:.2f}")

    return "; ".join(parts), method


# ---------------------------------------------------------------------------
# Main orchestration
# ---------------------------------------------------------------------------


def main() -> None:
    """Entry point for ``python -m src.pavement.prioritization``.

    Loads predictions, features, the trained regressor model, computes SHAP
    contributing factors, scores, tiers, ranks, and exports.
    """
    import argparse

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    parser = argparse.ArgumentParser(
        description="Run pavement prioritization pipeline."
    )
    parser.add_argument(
        "--predictions-path",
        default=None,
        help="Path to pavement_predictions.csv",
    )
    parser.add_argument(
        "--features-path",
        default=None,
        help="Path to pavement_features.parquet",
    )
    parser.add_argument(
        "--artifacts-dir",
        default=None,
        help="Path to model artifacts directory",
    )
    parser.add_argument(
        "--predictions-dir",
        default=None,
        help="Output directory for prioritized_pavement.csv",
    )
    parser.add_argument(
        "--reports-dir",
        default=None,
        help="Output directory for the JSON summary",
    )
    args = parser.parse_args()

    # Resolve paths
    root = _PROJECT_ROOT
    predictions_path = Path(args.predictions_path) if args.predictions_path else root / "outputs" / "predictions" / "pavement_predictions.csv"
    features_path = Path(args.features_path) if args.features_path else root / "outputs" / "artifacts" / "pavement_features.parquet"
    artifacts_dir = Path(args.artifacts_dir) if args.artifacts_dir else root / "outputs" / "artifacts"
    predictions_dir = args.predictions_dir or str(root / "outputs" / "predictions")
    reports_dir = args.reports_dir or str(root / "outputs" / "reports")

    # --- 1. Load predictions ---
    logger.info("Loading predictions from %s", predictions_path)
    predictions = pd.read_csv(predictions_path, dtype={"pavement_observation_id": str, "challenge_segment_id": str})
    logger.info("Loaded %d predictions", len(predictions))

    # --- 2. Load features for context columns ---
    logger.info("Loading features from %s", features_path)
    features_df = pd.read_parquet(features_path)

    # Join context columns from features into predictions
    context_cols = ["pavement_observation_id"]
    for col in ["current_condition", "current_iri", "iri", "aadt", "functional_system",
                "functional_system_cat", "iri_extreme_flag", "iri_date_is_fallback"]:
        if col in features_df.columns and col not in predictions.columns:
            context_cols.append(col)

    if len(context_cols) > 1:
        context_df = features_df[context_cols].drop_duplicates(subset=["pavement_observation_id"])
        predictions = predictions.merge(context_df, on="pavement_observation_id", how="left")
        logger.info("Joined %d context columns from features", len(context_cols) - 1)

    # Resolve functional_system column name
    if "functional_system" not in predictions.columns and "functional_system_cat" in predictions.columns:
        predictions["functional_system"] = predictions["functional_system_cat"]

    # --- 3. Compute risk scores ---
    scorer = PavementRiskScorer()
    predictions["risk_score"] = scorer.compute_risk_score(predictions)

    # --- 4. Assign priority tiers ---
    predictions["priority_tier"] = scorer.assign_priority_tier(predictions["risk_score"])

    # --- 5. Rank segments ---
    ranked = scorer.rank_segments(predictions)

    # --- 6. Compute contributing factors (SHAP) ---
    try:
        from src.pavement.explain import top_contributing_factors, load_feature_label_map
        from src.pavement.models.regression import IRIRegressor

        # Load regressor model
        logger.info("Loading regressor for SHAP explanations...")
        regressor = IRIRegressor.load(output_dir=str(artifacts_dir))
        feature_names = regressor.feature_names

        # Load feature label map
        label_map_path = str(root / "configs" / "feature_labels.yaml")
        label_map = load_feature_label_map(label_map_path)

        # Prepare feature matrix for SHAP
        X_explain = ranked.reindex(columns=feature_names, fill_value=np.nan).fillna(0.0)

        # Compute contributing factors
        logger.info("Computing contributing factors for %d observations...", len(X_explain))
        all_factors = top_contributing_factors(
            model=regressor.model,
            X=X_explain,
            k=5,
            label_map=label_map,
        )

        # Format for CSV
        factor_strings = []
        attribution_methods = []
        for factors in all_factors:
            formatted, method = format_contributing_factors(factors)
            factor_strings.append(formatted)
            attribution_methods.append(method)

        ranked["top_contributing_factors"] = factor_strings
        ranked["attribution_method"] = attribution_methods
        logger.info("Contributing factors computed successfully")

    except Exception as e:
        logger.warning(
            "Could not compute contributing factors: %s. "
            "Filling with empty values.",
            e,
        )
        ranked["top_contributing_factors"] = ""
        ranked["attribution_method"] = "unavailable"

    # --- 7. Set timestamp and asset class ---
    ranked["prediction_run_timestamp_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    ranked["asset_class"] = "pavement"

    # --- 8. Export ---
    csv_path, json_path = scorer.export(ranked, predictions_dir, reports_dir)

    # --- 9. Final verification ---
    tier_counts = ranked["priority_tier"].value_counts()
    total_in_tiers = tier_counts.sum()
    assert total_in_tiers == len(ranked), (
        f"Tier counts ({total_in_tiers}) != scored observations ({len(ranked)})"
    )
    assert (ranked["risk_score"] >= 0.0).all() and (ranked["risk_score"] <= 100.0).all(), (
        "Risk scores outside [0, 100] detected"
    )

    print(f"\nPavement prioritization complete:")
    print(f"  Scored observations: {len(ranked)}")
    print(f"  Tier distribution: {tier_counts.to_dict()}")
    print(f"  CSV: {csv_path}")
    print(f"  Summary: {json_path}")


if __name__ == "__main__":
    main()
