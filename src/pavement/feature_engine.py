"""Pavement feature engineering module.

Derives condition classification, longitudinal trend features, and
supporting indicators from the loaded pavement observation table.

Requirements: 2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 2.10, 2.11
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.pavement.direction import ASSET_CLASS

logger = logging.getLogger(__name__)


# =============================================================================
# Configuration
# =============================================================================


@dataclass
class PavementFeatureConfig:
    """Configuration for the pavement feature engine.

    IRI condition thresholds follow ``pavement_dashboard_schema.json``:
    Good < 95, Fair 95-170 inclusive, Poor > 170.
    """

    iri_good_below: float = 95.0
    iri_poor_above: float = 170.0
    iri_extreme_low: float = 0.0
    iri_extreme_high: float = 400.0
    near_poor_window: float = 15.0

    feature_toggles: dict[str, bool] = field(default_factory=lambda: {
        "condition_class": True,
        "trend_features": True,
        "distress_features": True,
        "context_features": True,
        "interaction_features": True,
    })

    @classmethod
    def from_yaml(cls, path: str | Path) -> PavementFeatureConfig:
        """Load configuration from a YAML file."""
        with open(path) as f:
            raw = yaml.safe_load(f)
        if raw is None:
            return cls()
        return cls(**{k: v for k, v in raw.items() if k in cls.__dataclass_fields__})

    @classmethod
    def from_schema(cls, schema_path: str | Path) -> PavementFeatureConfig:
        """Load IRI thresholds from ``pavement_dashboard_schema.json``.

        Parses the ``iri_thresholds`` block which has format:
        ``{"good": "<95", "fair": "95-170", "poor": ">170"}``.
        """
        with open(schema_path) as f:
            schema = json.load(f)

        thresholds = schema.get("iri_thresholds", {})

        # Parse good threshold: "<95" -> 95.0
        good_str = thresholds.get("good", "<95")
        iri_good_below = float(good_str.lstrip("<"))

        # Parse poor threshold: ">170" -> 170.0
        poor_str = thresholds.get("poor", ">170")
        iri_poor_above = float(poor_str.lstrip(">"))

        return cls(
            iri_good_below=iri_good_below,
            iri_poor_above=iri_poor_above,
        )


# =============================================================================
# Feature Manifest
# =============================================================================


@dataclass
class FeatureManifest:
    """Metadata about the engineered pavement feature table.

    Written to ``outputs/reports/pavement_feature_manifest.json``.
    Makes the D2 trend sparsity visible to a reviewer without running anything.
    """

    asset_class: str
    features: list[dict[str, str]]
    feature_count: int
    row_count: int
    non_null_fraction: dict[str, float]
    iri_thresholds: dict[str, float]
    generated_at_utc: str


# =============================================================================
# Pavement Feature Engine
# =============================================================================


class PavementFeatureEngine:
    """Derives condition and trend features for pavement observations.

    Mirrors the group-then-sort-then-diff mechanic of
    ``src/feature_engine.py::FeatureEngine.compute_rate_of_change``.
    """

    def __init__(self, config: PavementFeatureConfig) -> None:
        self.config = config

    # ------------------------------------------------------------------
    # Condition features (R2.1, R2.2, R2.3, R2.4)
    # ------------------------------------------------------------------

    def compute_condition_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Derive IRI condition classification and proximity features.

        Creates:
        - ``current_iri``: copied from the ``iri`` column.
        - ``current_condition``: Good / Fair / Poor.
        - ``current_condition_ord``: 0 / 1 / 2.
        - ``distance_to_poor``: 170 - current_iri.
        - ``near_poor``: True when 0 < distance_to_poor <= 15.
        - ``iri_extreme_flag``: True when current_iri is outside [0, 400].

        Parameters
        ----------
        df : pd.DataFrame
            DataFrame containing at least the ``iri`` column.

        Returns
        -------
        pd.DataFrame
            Input DataFrame with condition features added.
        """
        result = df.copy()

        # R2.1: current_iri from iri
        result["current_iri"] = result["iri"].astype(float)

        # R2.2: condition classification
        conditions = [
            result["current_iri"] < self.config.iri_good_below,
            result["current_iri"] <= self.config.iri_poor_above,
            result["current_iri"] > self.config.iri_poor_above,
        ]
        choices = ["Good", "Fair", "Poor"]
        result["current_condition"] = np.select(conditions, choices, default="Fair")

        # Ordinal encoding: Good=0, Fair=1, Poor=2
        ord_map = {"Good": 0, "Fair": 1, "Poor": 2}
        result["current_condition_ord"] = result["current_condition"].map(ord_map)

        # R2.3: distance_to_poor and near_poor
        result["distance_to_poor"] = self.config.iri_poor_above - result["current_iri"]
        result["near_poor"] = (result["distance_to_poor"] > 0) & (
            result["distance_to_poor"] <= self.config.near_poor_window
        )

        # R2.4: extreme flag — outside [iri_extreme_low, iri_extreme_high]
        result["iri_extreme_flag"] = (
            (result["current_iri"] < self.config.iri_extreme_low)
            | (result["current_iri"] > self.config.iri_extreme_high)
        )

        n_extreme = int(result["iri_extreme_flag"].sum())
        logger.info(
            "Condition features: %d observations, %d extreme IRI flagged",
            len(result),
            n_extreme,
        )
        return result

    # ------------------------------------------------------------------
    # Trend features (R2.5, R2.6)
    # ------------------------------------------------------------------

    def compute_trend_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Derive longitudinal trend features per pavement segment.

        Sorts by ``challenge_segment_id`` ascending then
        ``measurement_sequence`` ascending. Within each segment derives:

        - ``iri_change_prev``: difference in ``current_iri`` from the
          previous measurement in the segment.
        - ``iri_change_per_month``: ``iri_change_prev`` divided by
          ``months_since_previous_measurement``.
        - ``iri_change_per_month_mean``: expanding mean of
          ``iri_change_per_month`` over the segment's observed history.
        - ``n_prior_measurements``: count of prior measurements in the
          segment (0 for first observation).

        Per design decision D2, first-observation trend features are left
        as ``pd.NA`` — no imputation.

        Parameters
        ----------
        df : pd.DataFrame
            DataFrame with ``challenge_segment_id``, ``measurement_sequence``,
            ``current_iri``, and ``months_since_previous_measurement`` columns.

        Returns
        -------
        pd.DataFrame
            Input DataFrame sorted and with trend features added.
        """
        # Sort by segment then sequence (mirrors bridge rate_of_change mechanic)
        result = df.sort_values(
            by=["challenge_segment_id", "measurement_sequence"],
            ascending=[True, True],
        ).reset_index(drop=True)

        # Group by segment
        grouped = result.groupby("challenge_segment_id", sort=False)

        # iri_change_prev: diff within each segment
        result["iri_change_prev"] = grouped["current_iri"].diff()

        # n_prior_measurements: cumcount gives 0 for first, 1 for second, etc.
        result["n_prior_measurements"] = grouped.cumcount()

        # iri_change_per_month: iri_change_prev / months_since_previous_measurement
        # Use nullable Float64 to handle pd.NA in months column
        months = pd.to_numeric(
            result["months_since_previous_measurement"], errors="coerce"
        )
        result["iri_change_per_month"] = result["iri_change_prev"] / months

        # iri_change_per_month_mean: expanding mean within each segment
        # For the first observation this will be NaN (from the NaN iri_change_per_month)
        result["iri_change_per_month_mean"] = grouped[
            "iri_change_per_month"
        ].transform(lambda s: s.expanding().mean())

        # Per D2: first observation keeps NaN for all trend features,
        # n_prior_measurements = 0 (already set by cumcount).
        # Convert trend float columns to use pd.NA (nullable float) for clarity
        trend_cols = ["iri_change_prev", "iri_change_per_month", "iri_change_per_month_mean"]
        for col in trend_cols:
            result[col] = result[col].astype("Float64")

        # n_prior_measurements as Int64 (nullable integer)
        result["n_prior_measurements"] = result["n_prior_measurements"].astype("Int64")

        n_first = int((result["n_prior_measurements"] == 0).sum())
        logger.info(
            "Trend features: %d observations, %d first-in-segment (NaN trends)",
            len(result),
            n_first,
        )
        return result

    # ------------------------------------------------------------------
    # Distress features (R2.7)
    # ------------------------------------------------------------------

    def compute_distress_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Derive distress presence indicators and missing count.

        Creates:
        - ``cracking_percent``: copied from source column.
        - ``cracking_percent_present``: True if measurement is non-null.
        - ``rutting``: copied from source column.
        - ``rutting_present``: True if measurement is non-null.
        - ``faulting``: copied from source column.
        - ``faulting_present``: True if measurement is non-null.
        - ``distress_measures_missing``: count of null distress measures (0–3).

        A recorded 0.0 yields ``*_present = True``.
        Only NaN/null yields ``*_present = False``.

        Parameters
        ----------
        df : pd.DataFrame
            DataFrame containing distress columns.

        Returns
        -------
        pd.DataFrame
            Input DataFrame with distress features added.
        """
        result = df.copy()

        distress_cols = ["cracking_percent", "rutting", "faulting"]

        for col in distress_cols:
            # Copy raw value as float (preserves NaN)
            if col in result.columns:
                result[col] = pd.to_numeric(result[col], errors="coerce")
            else:
                result[col] = np.nan

            # Presence indicator: True iff non-null (including 0.0)
            result[f"{col}_present"] = result[col].notna()

        # distress_measures_missing: count of null distress columns (0–3)
        missing_count = result[distress_cols].isna().sum(axis=1)
        result["distress_measures_missing"] = missing_count.astype("int8")

        logger.info(
            "Distress features: %d observations, missing distribution: %s",
            len(result),
            result["distress_measures_missing"].value_counts().to_dict(),
        )
        return result

    # ------------------------------------------------------------------
    # Context features (R2.8)
    # ------------------------------------------------------------------

    def compute_context_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Derive contextual features from pavement metadata.

        Creates:
        - ``source_year``: copied from source column.
        - ``surface_type_cat``: pd.Categorical with ``__missing__`` level.
        - ``functional_system_cat``: pd.Categorical with ``__missing__`` level.
        - ``maintenance_operations_cat``: pd.Categorical with ``__missing__`` level.
        - ``aadt``: traffic volume (numeric).
        - ``aadt_log``: log1p(aadt).
        - ``aadt_single_unit``: single-unit truck AADT.
        - ``aadt_combination``: combination truck AADT.
        - ``truck_share``: (aadt_single_unit + aadt_combination) / aadt.
        - ``pavement_age``: source_year - year_last_construction.
        - ``pavement_age_present``: True if year_last_construction is non-null.
        - ``years_since_improvement``: source_year - year_last_improvement.
        - ``years_since_improvement_present``: True if year_last_improvement
          is non-null.

        Parameters
        ----------
        df : pd.DataFrame
            DataFrame with context source columns.

        Returns
        -------
        pd.DataFrame
            Input DataFrame with context features added.
        """
        result = df.copy()

        # source_year
        result["source_year"] = pd.to_numeric(
            result["source_year"], errors="coerce"
        ).astype("Int64")

        # Categorical columns with explicit "__missing__" level
        cat_mappings = {
            "surface_type_cat": "surface_type",
            "functional_system_cat": "functional_system",
            "maintenance_operations_cat": "maintenance_operations",
        }
        for dest_col, src_col in cat_mappings.items():
            if src_col in result.columns:
                raw = result[src_col].astype("object").copy()
            else:
                raw = pd.Series([None] * len(result), dtype="object")

            # Fill nulls with the explicit missing category
            raw = raw.fillna("__missing__")
            raw = raw.replace("", "__missing__")

            # Build categories: observed values + __missing__
            observed = sorted(
                [v for v in raw.unique() if v != "__missing__"],
                key=str,
            )
            categories = observed + ["__missing__"]
            result[dest_col] = pd.Categorical(
                raw.values, categories=categories, ordered=False
            )

        # AADT and truck features — derivation sources per D13
        result["aadt"] = pd.to_numeric(
            result.get("aadt", pd.Series(dtype="float64")), errors="coerce"
        ).astype("Float64")
        result["aadt_log"] = np.log1p(
            result["aadt"].astype("float64").fillna(0.0)
        )
        # Where aadt is null, aadt_log should also be null
        result.loc[result["aadt"].isna(), "aadt_log"] = np.nan
        result["aadt_log"] = result["aadt_log"].astype("Float64")

        result["aadt_single_unit"] = pd.to_numeric(
            result.get("aadt_single_unit", pd.Series(dtype="float64")),
            errors="coerce",
        ).astype("Float64")
        result["aadt_combination"] = pd.to_numeric(
            result.get("aadt_combination", pd.Series(dtype="float64")),
            errors="coerce",
        ).astype("Float64")

        # truck_share = (single_unit + combination) / aadt
        single = result["aadt_single_unit"].astype("float64")
        combo = result["aadt_combination"].astype("float64")
        aadt_float = result["aadt"].astype("float64")
        result["truck_share"] = (single + combo) / aadt_float
        result["truck_share"] = result["truck_share"].astype("Float64")

        # pavement_age = source_year - year_last_construction
        year_construction = pd.to_numeric(
            result.get("year_last_construction", pd.Series(dtype="float64")),
            errors="coerce",
        )
        result["pavement_age_present"] = year_construction.notna()
        source_year_float = result["source_year"].astype("float64")
        result["pavement_age"] = (
            source_year_float - year_construction
        ).astype("Float64")

        # years_since_improvement = source_year - year_last_improvement
        year_improvement = pd.to_numeric(
            result.get("year_last_improvement", pd.Series(dtype="float64")),
            errors="coerce",
        )
        result["years_since_improvement_present"] = year_improvement.notna()
        result["years_since_improvement"] = (
            source_year_float - year_improvement
        ).astype("Float64")

        logger.info(
            "Context features: %d observations, aadt non-null %.1f%%",
            len(result),
            result["aadt"].notna().mean() * 100,
        )
        return result

    # ------------------------------------------------------------------
    # Interaction features (R2.8)
    # ------------------------------------------------------------------

    def compute_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Derive interaction features between condition and context.

        Creates:
        - ``iri_x_aadt_log``: current_iri * aadt_log.
        - ``iri_x_prior_count``: current_iri * n_prior_measurements.

        Requires ``current_iri``, ``aadt_log``, and ``n_prior_measurements``
        to already be present in the DataFrame (computed by earlier stages).

        Parameters
        ----------
        df : pd.DataFrame
            DataFrame with condition, trend, and context features.

        Returns
        -------
        pd.DataFrame
            Input DataFrame with interaction features added.
        """
        result = df.copy()

        # iri_x_aadt_log: current_iri * aadt_log
        current_iri = result["current_iri"].astype("float64")
        aadt_log = result["aadt_log"].astype("float64")
        result["iri_x_aadt_log"] = (current_iri * aadt_log).astype("Float64")

        # iri_x_prior_count: current_iri * n_prior_measurements
        n_prior = result["n_prior_measurements"].astype("float64")
        result["iri_x_prior_count"] = (current_iri * n_prior).astype("Float64")

        logger.info(
            "Interaction features: %d observations, iri_x_aadt_log non-null %.1f%%",
            len(result),
            result["iri_x_aadt_log"].notna().mean() * 100,
        )
        return result

    # ------------------------------------------------------------------
    # Full pipeline (R2.10, R2.11)
    # ------------------------------------------------------------------

    def engineer(self, df: pd.DataFrame) -> tuple[pd.DataFrame, FeatureManifest]:
        """Run all five feature families in order and produce a manifest.

        Pipeline order:
        1. condition_class → compute_condition_features
        2. trend_features → compute_trend_features
        3. distress_features → compute_distress_features
        4. context_features → compute_context_features
        5. interaction_features → compute_interaction_features

        Each stage is gated by the corresponding ``feature_toggles`` entry.

        Sets ``asset_class = "pavement"`` on every row and writes:
        - ``outputs/artifacts/pavement_features.parquet``
        - ``outputs/reports/pavement_feature_manifest.json``

        Parameters
        ----------
        df : pd.DataFrame
            The joined pavement table (from ``pavement_clean.parquet``).

        Returns
        -------
        tuple[pd.DataFrame, FeatureManifest]
            The engineered feature table and the manifest.
        """
        result = df.copy()

        # Run each feature family in order, gated by toggle
        toggles = self.config.feature_toggles

        if toggles.get("condition_class", True):
            result = self.compute_condition_features(result)

        if toggles.get("trend_features", True):
            result = self.compute_trend_features(result)

        if toggles.get("distress_features", True):
            result = self.compute_distress_features(result)

        if toggles.get("context_features", True):
            result = self.compute_context_features(result)

        if toggles.get("interaction_features", True):
            result = self.compute_interaction_features(result)

        # Set asset_class on every row (R2.10)
        result["asset_class"] = ASSET_CLASS

        # Convert categorical columns to string for parquet compatibility
        for col in result.columns:
            if hasattr(result[col], "cat"):
                result[col] = result[col].astype(str)

        # Build the feature manifest
        manifest = self._build_manifest(result)

        # Write outputs
        features_path = Path("outputs/artifacts/pavement_features.parquet")
        features_path.parent.mkdir(parents=True, exist_ok=True)
        result.to_parquet(features_path, index=False)
        logger.info("Wrote feature parquet: %s (%d rows)", features_path, len(result))

        manifest_path = Path("outputs/reports/pavement_feature_manifest.json")
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_data = {
            "asset_class": manifest.asset_class,
            "features": manifest.features,
            "feature_count": manifest.feature_count,
            "row_count": manifest.row_count,
            "non_null_fraction": manifest.non_null_fraction,
            "iri_thresholds": manifest.iri_thresholds,
            "generated_at_utc": manifest.generated_at_utc,
        }
        with open(manifest_path, "w") as f:
            json.dump(manifest_data, f, indent=2)
        logger.info("Wrote feature manifest: %s", manifest_path)

        return result, manifest

    def _build_manifest(self, df: pd.DataFrame) -> FeatureManifest:
        """Build the feature manifest from the engineered DataFrame."""
        # Columns that are identifiers, targets, or metadata — not features
        id_columns = {"pavement_observation_id", "challenge_segment_id"}
        target_columns = {
            "next_iri", "next_iri_class", "iri_change",
            "iri_increase_ge_10", "iri_class_worsened",
            "months_to_next_measurement",
        }
        metadata_columns = {
            "is_labeled", "asset_class", "current_condition",
            "current_condition_ord", "iri_class", "iri_value_type",
        }

        # Feature family assignment by column name
        condition_features = {
            "current_iri", "distance_to_poor", "near_poor", "iri_extreme_flag",
        }
        trend_features = {
            "iri_change_prev", "iri_change_per_month",
            "iri_change_per_month_mean", "n_prior_measurements",
        }
        distress_features = {
            "cracking_percent", "cracking_percent_present",
            "rutting", "rutting_present",
            "faulting", "faulting_present",
            "distress_measures_missing",
        }
        context_features = {
            "source_year", "surface_type_cat", "functional_system_cat",
            "maintenance_operations_cat", "aadt", "aadt_log",
            "aadt_single_unit", "aadt_combination", "truck_share",
            "pavement_age", "pavement_age_present",
            "years_since_improvement", "years_since_improvement_present",
        }
        interaction_features = {
            "iri_x_aadt_log", "iri_x_prior_count",
        }

        features_list: list[dict[str, str]] = []
        for col in df.columns:
            if col in id_columns:
                role = "identifier"
            elif col in target_columns:
                role = "target"
            elif col in metadata_columns:
                role = "metadata"
            else:
                role = "feature"

            # Determine family
            if col in condition_features:
                family = "condition_class"
            elif col in trend_features:
                family = "trend_features"
            elif col in distress_features:
                family = "distress_features"
            elif col in context_features:
                family = "context_features"
            elif col in interaction_features:
                family = "interaction_features"
            elif col in id_columns:
                family = "identifier"
            elif col in target_columns:
                family = "target"
            elif col in metadata_columns:
                family = "metadata"
            else:
                family = "source"

            features_list.append({
                "name": col,
                "dtype": str(df[col].dtype),
                "family": family,
                "role": role,
            })

        # Count only feature-role columns
        feature_count = sum(1 for f in features_list if f["role"] == "feature")

        # Non-null fraction for every column
        non_null_fraction = {
            col: float(df[col].notna().mean()) for col in df.columns
        }

        manifest = FeatureManifest(
            asset_class=ASSET_CLASS,
            features=features_list,
            feature_count=feature_count,
            row_count=len(df),
            non_null_fraction=non_null_fraction,
            iri_thresholds={
                "good_below": self.config.iri_good_below,
                "poor_above": self.config.iri_poor_above,
                "extreme_low": self.config.iri_extreme_low,
                "extreme_high": self.config.iri_extreme_high,
            },
            generated_at_utc=datetime.now(timezone.utc).isoformat(),
        )
        return manifest


# =============================================================================
# CLI Entry Point
# =============================================================================


def main() -> None:
    """CLI entry point: ``python -m src.pavement.feature_engine``.

    Usage
    -----
    python -m src.pavement.feature_engine [--config configs/pavement.yaml]
    """
    parser = argparse.ArgumentParser(
        description="Engineer pavement features from the clean parquet."
    )
    parser.add_argument(
        "--config",
        default="configs/pavement.yaml",
        help="Path to pavement config YAML (default: configs/pavement.yaml)",
    )
    parser.add_argument(
        "--schema",
        default="pavement_dashboard_schema.json",
        help="Path to pavement dashboard schema JSON.",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )

    # Load the clean parquet produced by the data loader
    from src.pavement.data_loader import PavementLoadConfig

    load_config = PavementLoadConfig.from_yaml(args.config)
    parquet_path = Path(load_config.output_parquet)

    if not parquet_path.exists():
        logger.error(
            "Clean parquet not found at %s. Run the data loader first: "
            "python -m src.pavement.data_loader",
            parquet_path,
        )
        raise SystemExit(1)

    logger.info("Reading clean parquet from %s", parquet_path)
    df = pd.read_parquet(parquet_path)

    # Load feature config from the schema
    schema_path = Path(args.schema)
    if schema_path.exists():
        feature_config = PavementFeatureConfig.from_schema(schema_path)
    else:
        feature_config = PavementFeatureConfig()
        logger.warning(
            "Schema not found at %s, using default thresholds.", schema_path
        )

    engine = PavementFeatureEngine(feature_config)
    result, manifest = engine.engineer(df)

    logger.info(
        "Feature engineering complete: %d rows, %d features, "
        "iri_change_prev non-null fraction: %.4f",
        manifest.row_count,
        manifest.feature_count,
        manifest.non_null_fraction.get("iri_change_prev", 0.0),
    )


if __name__ == "__main__":
    main()
