"""Prioritization module for bridge inspection scheduling.

Loads survival hazard predictions, normalizes scores, and provides
components for the composite risk score used to rank bridges for
inspection priority.

Risk Score Formula:
    risk_score = 0.25 * normalize(9 - predicted_rating)
               + 0.30 * deterioration_probability
               + 0.15 * condition_severity_score
               + 0.10 * normalize(log(aadt + 1))
               + 0.10 * survival_hazard_score
               + 0.10 * geographic_cluster_factor
"""

from __future__ import annotations

import logging
import math
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Default hazard score when survival predictions are unavailable
_DEFAULT_HAZARD_SCORE = 0.5


def load_survival_hazard(predictions_dir: str) -> pd.DataFrame:
    """Load and normalize survival hazard scores from predictions directory.

    Reads ``survival_predictions.csv`` produced by the survival model (task 6.5),
    normalizes the raw ``survival_hazard_score`` to [0, 1] using min-max scaling,
    and returns a DataFrame suitable for joining with other prediction data.

    Parameters
    ----------
    predictions_dir : str
        Path to the predictions directory containing ``survival_predictions.csv``.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns:
        - ``inspection_observation_id``: observation identifier for joining
        - ``survival_hazard_score``: normalized hazard score in [0, 1]
        - ``predicted_months_to_class_change``: raw months estimate (pass-through)

    Notes
    -----
    If the survival predictions file is missing or empty, returns a DataFrame
    with a single column ``survival_hazard_score`` set to the default (0.5)
    for all observations. Callers should handle this gracefully by using a
    left join and filling NaN with the default.
    """
    predictions_path = Path(predictions_dir) / "survival_predictions.csv"

    if not predictions_path.exists():
        logger.warning(
            "Survival predictions not found at %s. "
            "Using default hazard score of %.2f for all observations.",
            predictions_path,
            _DEFAULT_HAZARD_SCORE,
        )
        return pd.DataFrame(columns=["inspection_observation_id", "survival_hazard_score"])

    df = pd.read_csv(predictions_path)

    if df.empty:
        logger.warning(
            "Survival predictions file is empty. "
            "Using default hazard score of %.2f for all observations.",
            _DEFAULT_HAZARD_SCORE,
        )
        return pd.DataFrame(columns=["inspection_observation_id", "survival_hazard_score"])

    if "survival_hazard_score" not in df.columns:
        logger.error(
            "Expected column 'survival_hazard_score' not found in %s. "
            "Available columns: %s",
            predictions_path,
            list(df.columns),
        )
        return pd.DataFrame(columns=["inspection_observation_id", "survival_hazard_score"])

    # Normalize survival_hazard_score to [0, 1] using min-max normalization
    df["survival_hazard_score"] = _min_max_normalize(df["survival_hazard_score"])

    logger.info(
        "Loaded survival hazard scores for %d observations (range: [%.4f, %.4f]).",
        len(df),
        df["survival_hazard_score"].min(),
        df["survival_hazard_score"].max(),
    )

    return df


def _min_max_normalize(series: pd.Series) -> pd.Series:
    """Normalize a Series to [0, 1] using min-max scaling.

    Parameters
    ----------
    series : pd.Series
        Numeric series to normalize.

    Returns
    -------
    pd.Series
        Normalized series with values in [0, 1].
        If all values are identical (min == max), returns 0.5 for all entries.
        NaN values remain NaN.
    """
    min_val = series.min()
    max_val = series.max()

    if min_val == max_val:
        # All values are the same — assign neutral 0.5
        return pd.Series(
            np.where(series.isna(), np.nan, _DEFAULT_HAZARD_SCORE),
            index=series.index,
            name=series.name,
        )

    return (series - min_val) / (max_val - min_val)


def join_survival_hazard(
    predictions: pd.DataFrame,
    predictions_dir: str,
) -> pd.DataFrame:
    """Join survival hazard scores with other prediction data.

    Loads the normalized survival hazard scores and merges them into the
    predictions DataFrame on ``inspection_observation_id``. Observations
    without a matching survival score receive the default value.

    Parameters
    ----------
    predictions : pd.DataFrame
        Prediction data containing at least ``inspection_observation_id``.
    predictions_dir : str
        Path to the predictions directory containing ``survival_predictions.csv``.

    Returns
    -------
    pd.DataFrame
        Input DataFrame augmented with ``survival_hazard_score`` column.
    """
    hazard_df = load_survival_hazard(predictions_dir)

    if hazard_df.empty:
        # No survival data available — assign default
        predictions = predictions.copy()
        predictions["survival_hazard_score"] = _DEFAULT_HAZARD_SCORE
        logger.info(
            "No survival hazard data available. "
            "Assigned default score of %.2f to all %d observations.",
            _DEFAULT_HAZARD_SCORE,
            len(predictions),
        )
        return predictions

    # Merge on observation ID; keep only the normalized hazard score
    merge_cols = ["inspection_observation_id", "survival_hazard_score"]
    hazard_subset = hazard_df[
        [c for c in merge_cols if c in hazard_df.columns]
    ]

    merged = predictions.merge(
        hazard_subset,
        on="inspection_observation_id",
        how="left",
    )

    # Fill missing hazard scores with default (for observations not in survival output)
    n_missing = merged["survival_hazard_score"].isna().sum()
    if n_missing > 0:
        logger.warning(
            "%d observations have no survival hazard score. "
            "Filling with default %.2f.",
            n_missing,
            _DEFAULT_HAZARD_SCORE,
        )
        merged["survival_hazard_score"] = merged["survival_hazard_score"].fillna(
            _DEFAULT_HAZARD_SCORE
        )

    return merged


# =============================================================================
# Risk Scorer
# =============================================================================


class RiskScorer:
    """Compute composite risk scores and prioritize bridges for inspection.

    Uses a weighted formula combining predicted rating, deterioration probability,
    condition severity, traffic volume, survival hazard, and geographic cluster
    factors to produce a single [0, 1] risk score per bridge.
    """

    MAX_AADT: int = 200_000  # Maximum AADT for log-normalization

    # Condition severity mapping (current condition class → severity score)
    CONDITION_SEVERITY_MAP: dict[str, float] = {
        "Poor": 1.0,
        "Fair": 0.5,
        "Good": 0.0,
    }

    # Priority tier thresholds (evaluated top-down)
    TIER_CRITICAL: float = 0.80
    TIER_HIGH: float = 0.60
    TIER_MEDIUM: float = 0.35

    def compute_risk_score(self, predictions: pd.DataFrame) -> pd.Series:
        """Compute composite risk score from the design formula.

        Formula:
            risk_score = 0.25 * normalize(9 - predicted_rating)
                       + 0.30 * deterioration_probability
                       + 0.15 * condition_severity
                       + 0.10 * normalize(log(aadt + 1))
                       + 0.10 * survival_hazard_score
                       + 0.10 * cluster_factor

        Parameters
        ----------
        predictions : pd.DataFrame
            DataFrame with columns:
                - predicted_next_rating : float in [0, 9]
                - deterioration_probability : float in [0, 1]
                - condition_class : str ('Good', 'Fair', 'Poor') OR
                  current_rating : float (used to derive condition class)
                - aadt : int/float, annual average daily traffic
                - survival_hazard_score : float in [0, 1] (optional, default 0.5)
                - cluster_factor : float in [0, 1] (optional, default 0.5)

        Returns
        -------
        pd.Series
            Risk scores in [0, 1] with the same index as the input DataFrame.
        """
        # --- Component 1: Rating risk (lower rating = higher risk) ---
        predicted_rating = predictions["predicted_next_rating"].clip(0.0, 9.0)
        rating_risk = (9.0 - predicted_rating) / 9.0

        # --- Component 2: Deterioration probability (already in [0, 1]) ---
        deterioration_prob = predictions["deterioration_probability"].clip(0.0, 1.0)

        # --- Component 3: Condition severity ---
        if "condition_class" in predictions.columns:
            condition_severity = predictions["condition_class"].map(
                self.CONDITION_SEVERITY_MAP
            ).fillna(0.5)  # Unknown classes get mid-severity
        elif "current_rating" in predictions.columns:
            # Derive condition class from current rating
            condition_severity = predictions["current_rating"].apply(
                self._rating_to_severity
            )
        else:
            # Default to mid-severity if no condition info available
            condition_severity = pd.Series(0.5, index=predictions.index)

        # --- Component 4: Traffic volume (log-normalized) ---
        aadt = predictions["aadt"].clip(lower=0).fillna(0)
        log_aadt = np.log(aadt + 1)
        log_max_aadt = math.log(self.MAX_AADT + 1)
        aadt_normalized = (log_aadt / log_max_aadt).clip(0.0, 1.0)

        # --- Component 5: Survival hazard score ---
        if "survival_hazard_score" in predictions.columns:
            survival_hazard = predictions["survival_hazard_score"].clip(0.0, 1.0).fillna(
                _DEFAULT_HAZARD_SCORE
            )
        else:
            survival_hazard = pd.Series(_DEFAULT_HAZARD_SCORE, index=predictions.index)

        # --- Component 6: Geographic cluster factor ---
        if "cluster_factor" in predictions.columns:
            cluster_factor = predictions["cluster_factor"].clip(0.0, 1.0).fillna(0.5)
        else:
            cluster_factor = pd.Series(0.5, index=predictions.index)

        # --- Weighted composite ---
        risk_score = (
            0.25 * rating_risk
            + 0.30 * deterioration_prob
            + 0.15 * condition_severity
            + 0.10 * aadt_normalized
            + 0.10 * survival_hazard
            + 0.10 * cluster_factor
        )

        # Ensure bounds [0, 1] for safety
        risk_score = risk_score.clip(0.0, 1.0)

        logger.info(
            "Computed risk scores for %d bridges (mean=%.4f, min=%.4f, max=%.4f).",
            len(risk_score),
            risk_score.mean(),
            risk_score.min(),
            risk_score.max(),
        )

        return risk_score

    def assign_priority_tier(self, risk_scores: pd.Series) -> pd.Series:
        """Assign priority tiers based on risk score thresholds.

        Tier mapping:
            - Critical: risk_score > 0.80
            - High:     risk_score > 0.60
            - Medium:   risk_score > 0.35
            - Low:      risk_score <= 0.35

        Parameters
        ----------
        risk_scores : pd.Series
            Series of composite risk scores in [0, 1].

        Returns
        -------
        pd.Series
            Categorical series with values 'Critical', 'High', 'Medium', or 'Low'.
        """
        tiers = pd.Series("Low", index=risk_scores.index, dtype="object")
        tiers[risk_scores > self.TIER_MEDIUM] = "Medium"
        tiers[risk_scores > self.TIER_HIGH] = "High"
        tiers[risk_scores > self.TIER_CRITICAL] = "Critical"

        tier_counts = tiers.value_counts()
        logger.info(
            "Priority tier distribution: %s",
            tier_counts.to_dict(),
        )

        return tiers

    def rank_bridges(self, predictions: pd.DataFrame) -> pd.DataFrame:
        """Rank bridges by composite risk score descending, AADT as tiebreaker.

        Parameters
        ----------
        predictions : pd.DataFrame
            DataFrame containing at minimum 'aadt' column and all columns
            needed by compute_risk_score(). The risk_score and priority_tier
            columns will be added.

        Returns
        -------
        pd.DataFrame
            Input DataFrame augmented with 'risk_score', 'priority_tier', and
            'risk_rank' columns, sorted by risk_score descending with AADT as
            tiebreaker (higher AADT ranks first when scores are equal).
        """
        df = predictions.copy()

        # Compute risk scores
        df["risk_score"] = self.compute_risk_score(df)

        # Assign priority tiers
        df["priority_tier"] = self.assign_priority_tier(df["risk_score"])

        # Sort by risk_score descending, then AADT descending as tiebreaker
        aadt_col = df["aadt"].fillna(0)
        df["_aadt_sort"] = aadt_col
        df = df.sort_values(
            by=["risk_score", "_aadt_sort"],
            ascending=[False, False],
        ).reset_index(drop=True)
        df.drop(columns=["_aadt_sort"], inplace=True)

        # Assign rank (1-based)
        df["risk_rank"] = range(1, len(df) + 1)

        logger.info(
            "Ranked %d bridges. Top bridge risk_score=%.4f, Bottom=%.4f.",
            len(df),
            df["risk_score"].iloc[0] if len(df) > 0 else 0.0,
            df["risk_score"].iloc[-1] if len(df) > 0 else 0.0,
        )

        return df

    def identify_priority_clusters(self, ranked: pd.DataFrame) -> pd.DataFrame:
        """Group geographically-adjacent high-risk bridges by county.

        Identifies clusters of high-risk bridges (Critical or High tier) within
        the same county and provides area-level statistics for prioritizing
        entire geographic regions for coordinated inspection.

        Parameters
        ----------
        ranked : pd.DataFrame
            Ranked bridge DataFrame (output of rank_bridges()) that includes
            'priority_tier' and 'county' columns. If 'county' is not present,
            falls back to 'bridge_functional_class' or assigns a single cluster.

        Returns
        -------
        pd.DataFrame
            Cluster summary with columns:
                - county: geographic area identifier
                - n_high_risk_bridges: count of Critical/High tier bridges
                - n_total_bridges: total bridges in county
                - high_risk_proportion: proportion of high-risk bridges
                - mean_risk_score: average risk score in the cluster
                - max_risk_score: highest risk score in the cluster
                - priority_cluster: bool, True if n_high_risk >= cluster_alert_threshold
        """
        # Determine grouping column
        if "county" in ranked.columns:
            group_col = "county"
        elif "bridge_functional_class" in ranked.columns:
            group_col = "bridge_functional_class"
        else:
            # No geographic grouping available — treat all as single cluster
            logger.warning(
                "No 'county' or 'bridge_functional_class' column found. "
                "Returning single-cluster summary."
            )
            ranked = ranked.copy()
            ranked["_cluster_group"] = "all"
            group_col = "_cluster_group"

        # Identify high-risk bridges (Critical or High tier)
        high_risk_mask = ranked["priority_tier"].isin(["Critical", "High"])

        # Compute per-cluster statistics
        cluster_stats = ranked.groupby(group_col).agg(
            n_total_bridges=("risk_score", "count"),
            n_high_risk_bridges=("priority_tier", lambda x: x.isin(["Critical", "High"]).sum()),
            mean_risk_score=("risk_score", "mean"),
            max_risk_score=("risk_score", "max"),
        ).reset_index()

        cluster_stats.rename(columns={group_col: "county"}, inplace=True)

        # Compute high-risk proportion
        cluster_stats["high_risk_proportion"] = (
            cluster_stats["n_high_risk_bridges"] / cluster_stats["n_total_bridges"]
        )

        # Flag priority clusters (>= 3 high-risk bridges by default)
        cluster_alert_threshold = 3
        cluster_stats["priority_cluster"] = (
            cluster_stats["n_high_risk_bridges"] >= cluster_alert_threshold
        )

        # Sort by number of high-risk bridges descending
        cluster_stats = cluster_stats.sort_values(
            "n_high_risk_bridges", ascending=False
        ).reset_index(drop=True)

        n_priority = cluster_stats["priority_cluster"].sum()
        logger.info(
            "Identified %d priority clusters out of %d geographic areas. "
            "Total high-risk bridges: %d.",
            n_priority,
            len(cluster_stats),
            cluster_stats["n_high_risk_bridges"].sum(),
        )

        return cluster_stats

    @staticmethod
    def _rating_to_severity(rating: float) -> float:
        """Convert a numeric rating to condition severity score.

        Parameters
        ----------
        rating : float
            NBI condition rating in [0, 9].

        Returns
        -------
        float
            Severity score: 1.0 (Poor, rating<=4), 0.5 (Fair, 5-6), 0.0 (Good, >=7).
        """
        if pd.isna(rating):
            return 0.5
        if rating <= 4:
            return 1.0
        elif rating <= 6:
            return 0.5
        else:
            return 0.0


# =============================================================================
# Export Prioritized Bridges
# =============================================================================


def _identify_top_contributing_factors(row: pd.Series, k: int = 3) -> str:
    """Identify the top K contributing factors to a bridge's risk score.

    Performs component analysis by computing each risk formula component's
    contribution and returning the top K in descending order.

    Parameters
    ----------
    row : pd.Series
        A row from the merged prediction DataFrame with columns needed for
        the risk score formula.
    k : int
        Number of top factors to return.

    Returns
    -------
    str
        Semicolon-separated string of top contributing factor names.
    """
    # Compute each component's weighted contribution
    predicted_rating = float(row.get("predicted_next_rating", 5.0))
    predicted_rating = max(0.0, min(9.0, predicted_rating))
    rating_risk = (9.0 - predicted_rating) / 9.0

    deterioration_prob = float(row.get("deterioration_probability", 0.0))
    deterioration_prob = max(0.0, min(1.0, deterioration_prob))

    condition_class = row.get("condition_class", "Fair")
    severity_map = {"Poor": 1.0, "Fair": 0.5, "Good": 0.0}
    condition_severity = severity_map.get(condition_class, 0.5)

    aadt_val = float(row.get("aadt", 0) or 0)
    log_aadt = math.log(max(aadt_val, 0) + 1)
    log_max_aadt = math.log(200_001)
    aadt_normalized = min(log_aadt / log_max_aadt, 1.0)

    survival_hazard = float(row.get("survival_hazard_score", 0.5))
    survival_hazard = max(0.0, min(1.0, survival_hazard))

    cluster_factor = float(row.get("cluster_factor", 0.5))
    cluster_factor = max(0.0, min(1.0, cluster_factor))

    # Weighted contributions
    contributions = {
        "predicted_rating_decline": 0.25 * rating_risk,
        "deterioration_probability": 0.30 * deterioration_prob,
        "condition_severity": 0.15 * condition_severity,
        "traffic_volume": 0.10 * aadt_normalized,
        "survival_hazard": 0.10 * survival_hazard,
        "geographic_cluster": 0.10 * cluster_factor,
    }

    # Sort by contribution descending and take top k
    sorted_factors = sorted(contributions.items(), key=lambda x: x[1], reverse=True)
    top_factors = [name for name, _ in sorted_factors[:k]]

    return "; ".join(top_factors)


def _assign_cluster_ids(
    merged: pd.DataFrame,
) -> pd.Series:
    """Assign county-based cluster IDs to each bridge.

    Uses the county column if available; falls back to maintenance_responsibility_label
    or assigns a default cluster.

    Parameters
    ----------
    merged : pd.DataFrame
        DataFrame with bridge data. Expected to have 'county' or
        'maintenance_responsibility_label' column.

    Returns
    -------
    pd.Series
        Cluster ID strings (e.g., 'county_3', 'maint_State Highway Agency').
    """
    if "county" in merged.columns and merged["county"].notna().any():
        # Use county where available, fill missing with maintenance_responsibility
        cluster_ids = merged["county"].copy()
        if "maintenance_responsibility_label" in merged.columns:
            mask = cluster_ids.isna()
            cluster_ids[mask] = merged.loc[mask, "maintenance_responsibility_label"]
        cluster_ids = cluster_ids.fillna("unknown")
        cluster_ids = "cluster_" + cluster_ids.astype(str)
    elif "maintenance_responsibility_label" in merged.columns:
        cluster_ids = "cluster_" + merged["maintenance_responsibility_label"].fillna("unknown").astype(str)
    else:
        cluster_ids = pd.Series("cluster_0", index=merged.index)

    return cluster_ids


def export_prioritized_bridges(
    predictions_path: str = "outputs/predictions/bridge_predictions.csv",
    test_data_path: str = "outputs/artifacts/cleaned_test.parquet",
    survival_path: str = "outputs/predictions/survival_predictions.csv",
    output_path: str = "outputs/predictions/prioritized_bridges.csv",
) -> pd.DataFrame:
    """Run the full prioritization pipeline and export the ranked bridge list.

    Loads predictions, test data, and survival hazard scores; joins them together;
    computes risk scores using RiskScorer; ranks bridges; identifies top
    contributing factors; assigns cluster IDs; and exports to CSV.

    Parameters
    ----------
    predictions_path : str
        Path to bridge_predictions.csv with columns: inspection_observation_id,
        predicted_next_rating, deterioration_probability.
    test_data_path : str
        Path to cleaned_test.parquet with columns: inspection_observation_id,
        challenge_bridge_id, aadt, county, condition_class, etc.
    survival_path : str
        Path to survival_predictions.csv with columns: inspection_observation_id,
        survival_hazard_score.
    output_path : str
        Path where the output CSV will be written.

    Returns
    -------
    pd.DataFrame
        The prioritized DataFrame that was exported.
    """
    logger.info("Starting prioritization export pipeline...")

    # 1. Load predictions
    predictions = pd.read_csv(predictions_path)
    logger.info("Loaded %d predictions from %s", len(predictions), predictions_path)

    # 2. Load test data for contextual columns
    test_data = pd.read_parquet(test_data_path)
    test_cols = [
        "inspection_observation_id",
        "challenge_bridge_id",
        "aadt",
        "county",
        "condition_class",
        "maintenance_responsibility_label",
    ]
    # Only select columns that exist
    available_cols = [c for c in test_cols if c in test_data.columns]
    test_subset = test_data[available_cols]
    logger.info("Loaded test data with columns: %s", available_cols)

    # 3. Join predictions with test data
    merged = predictions.merge(test_subset, on="inspection_observation_id", how="left")
    logger.info("Merged predictions with test data: %d rows", len(merged))

    # 4. Load and join survival hazard scores
    predictions_dir = str(Path(survival_path).parent)
    merged = join_survival_hazard(merged, predictions_dir)

    # 5. Assign cluster IDs
    merged["cluster_id"] = _assign_cluster_ids(merged)

    # 6. Compute cluster_factor based on cluster deterioration rate
    # Higher proportion of poor/fair bridges in the cluster → higher cluster_factor
    cluster_severity = merged.groupby("cluster_id")["condition_class"].apply(
        lambda x: (x.isin(["Poor", "Fair"])).mean()
    ).rename("cluster_factor")
    merged = merged.merge(
        cluster_severity.reset_index(),
        on="cluster_id",
        how="left",
    )
    merged["cluster_factor"] = merged["cluster_factor"].fillna(0.5)

    # 7. Compute risk scores and rank bridges
    scorer = RiskScorer()
    ranked = scorer.rank_bridges(merged)

    # 8. Identify top 3 contributing factors for each bridge
    ranked["top_contributing_factors"] = ranked.apply(
        lambda row: _identify_top_contributing_factors(row, k=3), axis=1
    )

    # 9. Select and rename output columns
    output_columns = [
        "challenge_bridge_id",
        "predicted_next_rating",
        "deterioration_probability",
        "risk_score",
        "priority_tier",
        "top_contributing_factors",
        "cluster_id",
    ]

    output_df = ranked[output_columns].copy()

    # Sort by risk_score descending (already sorted from rank_bridges, but ensure)
    output_df = output_df.sort_values("risk_score", ascending=False).reset_index(drop=True)

    # 10. Export to CSV
    output_dir = Path(output_path).parent
    output_dir.mkdir(parents=True, exist_ok=True)
    output_df.to_csv(output_path, index=False)

    logger.info(
        "Exported prioritized bridge list to %s (%d rows, %d columns).",
        output_path,
        len(output_df),
        len(output_df.columns),
    )
    logger.info(
        "Tier distribution: %s",
        output_df["priority_tier"].value_counts().to_dict(),
    )

    return output_df


# =============================================================================
# CLI Entry Point
# =============================================================================

if __name__ == "__main__":
    import argparse
    import sys

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )

    parser = argparse.ArgumentParser(
        description="Run bridge prioritization pipeline and export ranked list."
    )
    parser.add_argument(
        "--predictions",
        default="outputs/predictions/bridge_predictions.csv",
        help="Path to bridge_predictions.csv",
    )
    parser.add_argument(
        "--test-data",
        default="outputs/artifacts/cleaned_test.parquet",
        help="Path to cleaned_test.parquet",
    )
    parser.add_argument(
        "--survival",
        default="outputs/predictions/survival_predictions.csv",
        help="Path to survival_predictions.csv",
    )
    parser.add_argument(
        "--output",
        default="outputs/predictions/prioritized_bridges.csv",
        help="Output path for prioritized_bridges.csv",
    )

    args = parser.parse_args()

    result = export_prioritized_bridges(
        predictions_path=args.predictions,
        test_data_path=args.test_data,
        survival_path=args.survival,
        output_path=args.output,
    )

    print(f"\nExported {len(result)} prioritized bridges.")
    print(f"Columns: {list(result.columns)}")
    print(f"\nTier distribution:")
    print(result["priority_tier"].value_counts().to_string())
    print(f"\nTop 5 highest-risk bridges:")
    print(result.head(5).to_string())
