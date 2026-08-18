"""Feature Engineering module for bridge deterioration prediction.

Computes longitudinal inspection-trend features, structural capacity indicators,
interaction terms, and geographic cluster statistics from cleaned bridge data.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

logger = logging.getLogger(__name__)


# =============================================================================
# Configuration
# =============================================================================


@dataclass
class InteractionFeatureDef:
    """Definition of an interaction feature (product of two columns)."""

    name: str
    col_a: str
    col_b: str


@dataclass
class GeographicClusterConfig:
    """Configuration for geographic clustering."""

    group_by: list[str] = field(default_factory=lambda: ["county", "bridge_functional_class"])
    deterioration_threshold: int = 3
    cluster_stats: list[str] = field(
        default_factory=lambda: ["mean_rating", "deterioration_rate", "poor_proportion"]
    )


@dataclass
class FeatureConfig:
    """Configuration for the feature engineering pipeline.

    Loaded from configs/features.yaml.
    """

    default_months_since_previous: float = 24.0
    feature_toggles: dict[str, bool] = field(
        default_factory=lambda: {
            "rate_of_change": True,
            "age_features": True,
            "structural_features": True,
            "inspection_features": True,
            "interaction_features": True,
            "multi_component_indicator": True,
            "scour_risk": True,
            "geographic_clusters": True,
        }
    )
    rate_of_change_columns: list[str] = field(
        default_factory=lambda: [
            "deck_condition",
            "superstructure_condition",
            "substructure_condition",
            "lowest_applicable_rating",
        ]
    )
    interaction_features: list[InteractionFeatureDef] = field(default_factory=list)
    geographic_clusters: GeographicClusterConfig = field(
        default_factory=GeographicClusterConfig
    )

    @classmethod
    def from_yaml(cls, path: str | Path) -> FeatureConfig:
        """Load configuration from a YAML file.

        Args:
            path: Path to the features.yaml configuration file.

        Returns:
            FeatureConfig instance populated from the YAML.
        """
        with open(path) as f:
            raw = yaml.safe_load(f)

        # Parse interaction feature definitions
        interaction_features: list[InteractionFeatureDef] = []
        for item in raw.get("interaction_features", []):
            interaction_features.append(
                InteractionFeatureDef(
                    name=item["name"],
                    col_a=item["col_a"],
                    col_b=item["col_b"],
                )
            )

        # Parse geographic cluster config
        geo_raw = raw.get("geographic_clusters", {})
        geo_config = GeographicClusterConfig(
            group_by=geo_raw.get("group_by", ["county", "bridge_functional_class"]),
            deterioration_threshold=geo_raw.get("deterioration_threshold", 3),
            cluster_stats=geo_raw.get("cluster_stats", ["mean_rating", "deterioration_rate", "poor_proportion"]),
        )

        default_roc_columns = [
            "deck_condition",
            "superstructure_condition",
            "substructure_condition",
            "lowest_applicable_rating",
        ]

        return cls(
            default_months_since_previous=raw.get("default_months_since_previous", 24.0),
            feature_toggles=raw.get("feature_toggles", {}),
            rate_of_change_columns=raw.get("rate_of_change_columns", default_roc_columns),
            interaction_features=interaction_features,
            geographic_clusters=geo_config,
        )


# =============================================================================
# Feature Engine
# =============================================================================


class FeatureEngine:
    """Computes engineered features from cleaned bridge inspection data.

    Features include rate-of-change in condition ratings, age-based features,
    structural capacity indicators, inspection timing features, interaction
    terms, multi-component deterioration indicators, and scour risk encoding.
    """

    def __init__(self, config: FeatureConfig):
        """Initialize with feature engineering configuration.

        Args:
            config: FeatureConfig instance specifying which features to compute
                    and their parameters.
        """
        self.config = config

    def compute_rate_of_change(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute rating deltas between consecutive inspections per bridge.

        For each bridge (grouped by challenge_bridge_id), sorted by
        inspection_sequence, computes the difference in condition ratings
        between consecutive inspections. The first observation for each bridge
        gets a default value of 0.0 (no prior inspection to compare against).

        If a source rating column contains NaN, the resulting delta will be NaN
        (cannot compute a meaningful change from/to a missing value).

        Creates new columns with suffix '_roc' (rate of change) for each
        configured rate_of_change_columns entry.

        Args:
            df: Cleaned DataFrame with columns including challenge_bridge_id,
                inspection_sequence, and the condition rating columns specified
                in config.rate_of_change_columns.

        Returns:
            DataFrame with rate-of-change columns added (e.g.,
            deck_condition_roc, superstructure_condition_roc, etc.).
        """
        result = df.copy()

        # Sort by bridge and inspection sequence to ensure correct temporal ordering
        result = result.sort_values(
            by=["challenge_bridge_id", "inspection_sequence"],
            ascending=[True, True],
        ).reset_index(drop=True)

        roc_columns = self.config.rate_of_change_columns
        logger.info(
            "Computing rate-of-change features for columns: %s",
            roc_columns,
        )

        for col in roc_columns:
            roc_col_name = f"{col}_roc"

            if col not in result.columns:
                logger.warning(
                    "Rate-of-change source column '%s' not found in DataFrame — "
                    "creating %s with all zeros",
                    col,
                    roc_col_name,
                )
                result[roc_col_name] = 0.0
                continue

            # Compute per-bridge difference using groupby + diff
            # diff() computes current - previous; first row per group is NaN
            result[roc_col_name] = result.groupby("challenge_bridge_id")[col].diff()

            # Fill the first observation per bridge with 0.0 (default)
            # Only fill NaN values that correspond to the first observation per bridge
            # (where diff naturally produces NaN), NOT NaN values caused by
            # missing source ratings
            first_obs_mask = result.groupby("challenge_bridge_id").cumcount() == 0
            result.loc[first_obs_mask, roc_col_name] = result.loc[
                first_obs_mask, roc_col_name
            ].fillna(0.0)

            # Count computed deltas vs defaults
            n_total = len(result)
            n_first_obs = int(first_obs_mask.sum())
            n_nan_from_source = int(
                result[roc_col_name].isna().sum()
            )
            n_valid_deltas = n_total - n_first_obs - n_nan_from_source

            logger.info(
                "Column '%s': %d valid deltas, %d first-observation defaults (0.0), "
                "%d NaN (from missing source values)",
                roc_col_name,
                n_valid_deltas,
                n_first_obs,
                n_nan_from_source,
            )

        return result

    def compute_age_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute bridge age and time-since-first-inspection features.

        Calculates bridge_age as snapshot_year - year_built. The year_built
        source column is detected automatically: prefers 'year_built' (from
        inspection history), falls back to 'bridge_year_built' (from inventory
        join).

        months_since_first_inspection is expected to already be present in the
        data; this method verifies its presence and logs a warning if missing.

        If snapshot_year or the year_built source is missing (NaN) for a row,
        bridge_age will be NaN for that row.

        Args:
            df: DataFrame with snapshot_year, year_built (or bridge_year_built),
                and months_since_first_inspection columns.

        Returns:
            DataFrame with bridge_age column added.
        """
        result = df.copy()

        # Determine the year_built source column
        if "year_built" in result.columns:
            year_built_col = "year_built"
        elif "bridge_year_built" in result.columns:
            year_built_col = "bridge_year_built"
        else:
            logger.warning(
                "Neither 'year_built' nor 'bridge_year_built' found in DataFrame — "
                "setting bridge_age to NaN for all rows"
            )
            result["bridge_age"] = pd.NA
            return result

        # Compute bridge_age = snapshot_year - year_built
        if "snapshot_year" not in result.columns:
            logger.warning(
                "'snapshot_year' column not found in DataFrame — "
                "setting bridge_age to NaN for all rows"
            )
            result["bridge_age"] = pd.NA
            return result

        result["bridge_age"] = result["snapshot_year"] - result[year_built_col]

        # Log statistics
        n_total = len(result)
        n_valid = int(result["bridge_age"].notna().sum())
        n_nan = n_total - n_valid
        logger.info(
            "Computed bridge_age: %d valid ages, %d NaN (from missing snapshot_year or %s)",
            n_valid,
            n_nan,
            year_built_col,
        )

        # Verify months_since_first_inspection is present
        if "months_since_first_inspection" not in result.columns:
            logger.warning(
                "'months_since_first_inspection' column not found in DataFrame — "
                "this feature will not be available for downstream use"
            )
        else:
            n_msfi_valid = int(result["months_since_first_inspection"].notna().sum())
            n_msfi_nan = n_total - n_msfi_valid
            logger.info(
                "months_since_first_inspection: %d valid values, %d NaN",
                n_msfi_valid,
                n_msfi_nan,
            )

        return result

    def compute_structural_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute structural capacity features.

        Computes load_ratio (operating_rating / inventory_rating) with safe
        division-by-zero handling, and encodes structural_evaluation as a
        numeric feature.

        load_ratio: When inventory_rating is 0 or NaN, load_ratio is set to NaN
        to avoid division-by-zero errors and misleading ratios.

        structural_evaluation_numeric: Converts the string NBI evaluation code
        to a numeric value. Non-numeric codes (e.g., "N") are mapped to NaN.

        Args:
            df: DataFrame with operating_rating, inventory_rating, and
                structural_evaluation columns.

        Returns:
            DataFrame with load_ratio and structural_evaluation_numeric columns
            added. All original columns and row count are preserved.
        """
        result = df.copy()
        n_total = len(result)

        # --- load_ratio = operating_rating / inventory_rating ---
        if "operating_rating" not in result.columns:
            logger.warning(
                "'operating_rating' column not found — setting load_ratio to NaN"
            )
            result["load_ratio"] = np.nan
        elif "inventory_rating" not in result.columns:
            logger.warning(
                "'inventory_rating' column not found — setting load_ratio to NaN"
            )
            result["load_ratio"] = np.nan
        else:
            # Safe division: treat 0 and NaN in inventory_rating as invalid divisor
            operating = result["operating_rating"].astype(float)
            inventory = result["inventory_rating"].astype(float)

            # Create mask for valid division (inventory != 0 and not NaN)
            valid_divisor = inventory.notna() & (inventory != 0)

            # Use np.where for clean division without runtime warnings
            result["load_ratio"] = np.where(
                valid_divisor,
                operating / inventory.where(valid_divisor, other=np.nan),
                np.nan,
            )

            # Log statistics
            n_valid = int(valid_divisor.sum())
            n_zero = int((inventory == 0).sum())
            n_nan_inv = int(inventory.isna().sum())
            n_nan_ratio = int(result["load_ratio"].isna().sum())
            logger.info(
                "load_ratio: %d valid ratios computed, %d NaN "
                "(from %d zero inventory_rating + %d NaN inventory_rating + "
                "NaN operating_rating)",
                n_valid,
                n_nan_ratio,
                n_zero,
                n_nan_inv,
            )

        # --- structural_evaluation_numeric ---
        if "structural_evaluation" not in result.columns:
            logger.warning(
                "'structural_evaluation' column not found — "
                "setting structural_evaluation_numeric to NaN"
            )
            result["structural_evaluation_numeric"] = np.nan
        else:
            # Convert to numeric; non-numeric values (e.g., "N") become NaN
            result["structural_evaluation_numeric"] = pd.to_numeric(
                result["structural_evaluation"], errors="coerce"
            )

            n_valid_se = int(result["structural_evaluation_numeric"].notna().sum())
            n_nan_se = n_total - n_valid_se
            logger.info(
                "structural_evaluation_numeric: %d valid numeric values, "
                "%d NaN (from missing or non-numeric codes like 'N')",
                n_valid_se,
                n_nan_se,
            )

        return result

    def compute_inspection_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute inspection timing and sequence features.

        Ensures inspection_sequence, months_since_previous_inspection, and
        inspection_frequency_months are available as properly typed numeric
        features. For the first observation of each bridge (where
        months_since_previous_inspection is NaN), fills with the configured
        default value (default_months_since_previous, typically 24.0 months
        reflecting the standard biennial inspection cycle).

        Property 5 guarantee: For any observation with inspection_sequence=1,
        months_since_previous_inspection SHALL equal the documented default.

        Args:
            df: DataFrame with inspection_sequence, and optionally
                months_since_previous_inspection and
                inspection_frequency_months columns.

        Returns:
            DataFrame with inspection features ensured as float64 numeric
            columns and first-observation defaults applied.
        """
        result = df.copy()
        n_total = len(result)
        default_months = self.config.default_months_since_previous

        logger.info(
            "Computing inspection features (default_months_since_previous=%.1f)",
            default_months,
        )

        # --- inspection_sequence: ensure numeric ---
        if "inspection_sequence" not in result.columns:
            logger.warning(
                "'inspection_sequence' column not found — "
                "creating with sequential values per bridge"
            )
            result["inspection_sequence"] = (
                result.sort_values(["challenge_bridge_id"])
                .groupby("challenge_bridge_id")
                .cumcount()
                + 1
            )
        else:
            # Convert from nullable Int64 or object to float64 for consistency
            result["inspection_sequence"] = pd.to_numeric(
                result["inspection_sequence"], errors="coerce"
            ).astype("float64")

        n_seq_valid = int(result["inspection_sequence"].notna().sum())
        n_seq_nan = n_total - n_seq_valid
        logger.info(
            "inspection_sequence: %d valid values, %d NaN",
            n_seq_valid,
            n_seq_nan,
        )

        # --- months_since_previous_inspection: fill first-obs defaults ---
        if "months_since_previous_inspection" not in result.columns:
            logger.warning(
                "'months_since_previous_inspection' column not found — "
                "creating with default value %.1f for all rows",
                default_months,
            )
            result["months_since_previous_inspection"] = default_months
        else:
            # Convert to float64 for consistency
            result["months_since_previous_inspection"] = pd.to_numeric(
                result["months_since_previous_inspection"], errors="coerce"
            ).astype("float64")

            # Identify first observations: inspection_sequence == 1 OR
            # the first row per bridge when sorted by inspection_sequence
            # Use inspection_sequence == 1 as the primary indicator
            is_first_obs = result["inspection_sequence"] == 1.0

            # Count NaN values that will be filled with default
            nan_mask = result["months_since_previous_inspection"].isna()
            first_obs_nan_mask = nan_mask & is_first_obs
            n_filled = int(first_obs_nan_mask.sum())

            # Fill NaN for first observations with default
            result.loc[first_obs_nan_mask, "months_since_previous_inspection"] = (
                default_months
            )

            # Also fill any remaining NaN where the inspection is the first
            # per bridge (handles cases where inspection_sequence might not
            # start at 1)
            first_per_bridge = (
                result.sort_values(
                    ["challenge_bridge_id", "inspection_sequence"]
                )
                .groupby("challenge_bridge_id")
                .cumcount()
                == 0
            )
            additional_first_nan = (
                nan_mask
                & first_per_bridge
                & result["months_since_previous_inspection"].isna()
            )
            n_additional = int(additional_first_nan.sum())
            result.loc[
                additional_first_nan, "months_since_previous_inspection"
            ] = default_months

            total_filled = n_filled + n_additional
            n_remaining_nan = int(
                result["months_since_previous_inspection"].isna().sum()
            )

            logger.info(
                "months_since_previous_inspection: filled %d first-observation "
                "NaN values with default %.1f (%d remaining NaN from "
                "non-first observations)",
                total_filled,
                default_months,
                n_remaining_nan,
            )

        # --- inspection_frequency_months: ensure numeric ---
        if "inspection_frequency_months" not in result.columns:
            logger.warning(
                "'inspection_frequency_months' column not found — "
                "this feature will not be available for downstream use"
            )
        else:
            result["inspection_frequency_months"] = pd.to_numeric(
                result["inspection_frequency_months"], errors="coerce"
            ).astype("float64")

            n_freq_valid = int(result["inspection_frequency_months"].notna().sum())
            n_freq_nan = n_total - n_freq_valid
            logger.info(
                "inspection_frequency_months: %d valid values, %d NaN",
                n_freq_valid,
                n_freq_nan,
            )

        return result

    def compute_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute interaction terms between feature pairs.

        Creates product features (condition x age, condition x traffic,
        age x structure_type, scour x age) as defined in the config.
        Each interaction is the element-wise product of two source columns.

        If either source column is missing from the DataFrame, that interaction
        is skipped and a warning is logged. NaN in either source column produces
        NaN in the resulting product (standard pandas/numpy behaviour).

        If structure_type_main_encoded is required but missing, and
        structure_type_main is present, a label-encoded version is created
        automatically using pd.factorize.

        Args:
            df: DataFrame with source columns for interaction computation.

        Returns:
            DataFrame with interaction feature columns added. All original
            columns and row count are preserved.
        """
        result = df.copy()
        n_total = len(result)
        computed: list[str] = []
        skipped: list[str] = []

        logger.info(
            "Computing interaction features (%d definitions in config)",
            len(self.config.interaction_features),
        )

        # Pre-check: if structure_type_main_encoded is needed but missing,
        # create it from structure_type_main via label encoding
        needs_encoded = any(
            feat.col_a == "structure_type_main_encoded"
            or feat.col_b == "structure_type_main_encoded"
            for feat in self.config.interaction_features
        )
        if (
            needs_encoded
            and "structure_type_main_encoded" not in result.columns
            and "structure_type_main" in result.columns
        ):
            codes, _ = pd.factorize(result["structure_type_main"])
            result["structure_type_main_encoded"] = codes.astype("float64")
            # factorize assigns -1 for NaN inputs; convert to NaN
            result.loc[
                result["structure_type_main_encoded"] < 0,
                "structure_type_main_encoded",
            ] = np.nan
            logger.info(
                "Created 'structure_type_main_encoded' from 'structure_type_main' "
                "via label encoding (%d unique values)",
                int(result["structure_type_main_encoded"].nunique()),
            )

        # Compute each interaction feature
        for feat_def in self.config.interaction_features:
            col_a = feat_def.col_a
            col_b = feat_def.col_b
            name = feat_def.name

            # Check source column availability
            if col_a not in result.columns:
                logger.warning(
                    "Interaction '%s': source column '%s' not found — skipping",
                    name,
                    col_a,
                )
                skipped.append(name)
                continue

            if col_b not in result.columns:
                logger.warning(
                    "Interaction '%s': source column '%s' not found — skipping",
                    name,
                    col_b,
                )
                skipped.append(name)
                continue

            # Compute product interaction
            a_values = pd.to_numeric(result[col_a], errors="coerce")
            b_values = pd.to_numeric(result[col_b], errors="coerce")
            result[name] = a_values * b_values

            # Log statistics
            n_valid = int(result[name].notna().sum())
            n_nan = n_total - n_valid
            logger.info(
                "Interaction '%s' = '%s' * '%s': %d valid values, %d NaN",
                name,
                col_a,
                col_b,
                n_valid,
                n_nan,
            )
            computed.append(name)

        logger.info(
            "Interaction features complete: %d computed (%s), %d skipped (%s)",
            len(computed),
            ", ".join(computed) if computed else "none",
            len(skipped),
            ", ".join(skipped) if skipped else "none",
        )

        return result

    def compute_multi_component_indicator(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute combined deterioration trend across all applicable components.

        Averages the rate-of-change values for all applicable component ratings
        (deck, superstructure, substructure, or culvert) for each observation.
        For each row, only non-NaN rate-of-change values are included in the
        average (e.g., culverts may only have lowest_applicable_rating_roc).

        If ALL rate-of-change values are NaN for a given observation, the
        indicator is set to NaN.

        Creates a new column: multi_component_deterioration_indicator.

        Args:
            df: DataFrame with rate-of-change columns already computed
                (e.g., deck_condition_roc, superstructure_condition_roc,
                substructure_condition_roc, lowest_applicable_rating_roc).

        Returns:
            DataFrame with multi_component_deterioration_indicator column
            added. All original columns and row count are preserved.
        """
        result = df.copy()
        n_total = len(result)

        # Identify the expected rate-of-change columns
        roc_columns = [f"{col}_roc" for col in self.config.rate_of_change_columns]

        # Filter to only those that actually exist in the DataFrame
        available_roc_columns = [col for col in roc_columns if col in result.columns]

        if not available_roc_columns:
            logger.warning(
                "No rate-of-change columns found in DataFrame — "
                "setting multi_component_deterioration_indicator to NaN for all rows. "
                "Expected columns: %s",
                roc_columns,
            )
            result["multi_component_deterioration_indicator"] = np.nan
            return result

        logger.info(
            "Computing multi_component_deterioration_indicator from %d columns: %s",
            len(available_roc_columns),
            available_roc_columns,
        )

        # Compute row-wise mean, skipping NaN values.
        # If all values in a row are NaN, the result is NaN (default behavior
        # of pd.DataFrame.mean with skipna=True).
        result["multi_component_deterioration_indicator"] = result[
            available_roc_columns
        ].mean(axis=1, skipna=True)

        # Log statistics
        n_valid = int(result["multi_component_deterioration_indicator"].notna().sum())
        n_nan = n_total - n_valid
        mean_value = result["multi_component_deterioration_indicator"].mean()

        logger.info(
            "multi_component_deterioration_indicator: %d valid values, %d NaN "
            "(all component _roc values were NaN), mean=%.4f",
            n_valid,
            n_nan,
            mean_value if not np.isnan(mean_value) else 0.0,
        )

        return result

    def compute_scour_risk(self, df: pd.DataFrame) -> pd.DataFrame:
        """Encode scour_critical as a numeric risk factor.

        Maps scour_critical codes/labels to a numeric risk score where higher
        values indicate greater vulnerability to scour. Bridges not over
        waterways (code "N" or "9") receive a risk score of 0.

        The mapping handles both raw NBI codes (single character strings like
        "N", "9", "8", etc.) and decoded labels (e.g., "Bridge Not Over
        Waterway", "Stable (Foundations Above Scour)") produced by
        decode_categoricals().

        Risk score scale (0–10):
        - 0: Not over waterway / Foundations on dry land (no risk)
        - 1: Stable foundations above scour (minimal risk)
        - 2: Countermeasures installed / Scour analysis performed (low-moderate)
        - 3: Low risk, stable within limits (some vulnerability)
        - 4: Moderate risk, foundations stable (moderate vulnerability)
        - 5: Unknown foundation / Over tidal waterway not yet evaluated
        - 7: Serious, unstable, action required (high risk)
        - 8: Critical, unstable, immediate action (critical)
        - 9: Imminent failure (maximum risk)
        - 10: Bridge has failed

        If scour_critical column is missing, scour_risk_score is set to NaN
        for all rows with a warning logged.

        NaN values in scour_critical produce NaN risk scores.

        Args:
            df: DataFrame with scour_critical column (raw codes or decoded
                labels from decode_categoricals()).

        Returns:
            DataFrame with scour_risk_score column added (float64). All
            original columns and row count are preserved.
        """
        result = df.copy()
        n_total = len(result)

        if "scour_critical" not in result.columns:
            logger.warning(
                "'scour_critical' column not found in DataFrame — "
                "setting scour_risk_score to NaN for all rows"
            )
            result["scour_risk_score"] = np.nan
            return result

        # Mapping from raw NBI codes to numeric risk scores
        code_to_risk: dict[str, float] = {
            "N": 0.0,   # Bridge Not Over Waterway
            "9": 0.0,   # Foundations on Dry Land
            "8": 1.0,   # Stable (Foundations Above Scour)
            "7": 2.0,   # Countermeasures Installed
            "6": 2.0,   # Scour Analysis Performed (Low Risk)
            "5": 3.0,   # Low Risk (Stable, Within Limits)
            "4": 4.0,   # Moderate Risk (Foundations Stable)
            "3": 7.0,   # Serious (Unstable, Action Required)
            "2": 8.0,   # Critical (Unstable, Immediate Action)
            "1": 9.0,   # Imminent Failure
            "0": 10.0,  # Bridge Has Failed
            "U": 5.0,   # Unknown Foundation
            "T": 5.0,   # Over Tidal Waterway (Not Yet Evaluated)
        }

        # Mapping from decoded labels (from decode_categoricals) to risk scores
        label_to_risk: dict[str, float] = {
            "Bridge Not Over Waterway": 0.0,
            "Foundations on Dry Land": 0.0,
            "Stable (Foundations Above Scour)": 1.0,
            "Countermeasures Installed (Stable)": 2.0,
            "Low Risk (Scour Within Limits)": 2.0,
            "Low Risk (Stable, Within Limits)": 3.0,
            "Moderate (Countermeasures Installed)": 4.0,
            "Serious (Unstable, Action Required)": 7.0,
            "Critical (Unstable Countermeasures)": 8.0,
            "Imminent Failure (Scour Critical)": 9.0,
            "Bridge Has Failed": 10.0,
            "Unknown Foundation (Countermeasures Required)": 5.0,
            "Over Tidal Waterway (Not Yet Evaluated)": 5.0,
        }

        # Combine both mappings for robust handling
        combined_map: dict[str, float] = {**code_to_risk, **label_to_risk}

        # Apply mapping; unmapped values (including NaN) become NaN
        result["scour_risk_score"] = (
            result["scour_critical"]
            .map(combined_map)
            .astype("float64")
        )

        # Log distribution statistics
        n_valid = int(result["scour_risk_score"].notna().sum())
        n_nan = n_total - n_valid
        n_not_over_water = int((result["scour_risk_score"] == 0.0).sum())
        n_at_risk = int(
            (result["scour_risk_score"] > 0.0).sum()
        )

        logger.info(
            "scour_risk_score: %d valid scores, %d NaN "
            "(from missing/unmapped scour_critical values)",
            n_valid,
            n_nan,
        )
        logger.info(
            "scour_risk_score distribution: %d not over waterway (score=0), "
            "%d bridges with scour risk (score>0)",
            n_not_over_water,
            n_at_risk,
        )

        # Log detailed distribution of risk scores
        if n_valid > 0:
            score_distribution = (
                result["scour_risk_score"]
                .dropna()
                .value_counts()
                .sort_index()
            )
            for score, count in score_distribution.items():
                logger.info(
                    "  Risk score %.0f: %d bridges",
                    score,
                    count,
                )

        return result

    def engineer(
        self,
        df: pd.DataFrame,
        output_path: str | Path | None = "outputs/artifacts/features.parquet",
    ) -> pd.DataFrame:
        """Run the full feature engineering pipeline.

        Orchestrates all feature computation methods based on feature_toggles
        configuration and saves engineered features to Parquet.

        The execution order respects inter-feature dependencies:
        1. rate_of_change (needed by multi_component_indicator, geographic clusters)
        2. age_features (needed by interaction_features)
        3. structural_features
        4. inspection_features
        5. scour_risk (needed by interaction_features: scour_x_age)
        6. interaction_features (depends on age_features, scour_risk)
        7. multi_component_indicator (depends on rate_of_change)
        8. geographic_clusters (depends on rate_of_change)

        Args:
            df: Cleaned DataFrame from Data_Cleaner.
            output_path: Path to save the engineered features Parquet file.
                         Set to None to skip saving. Defaults to
                         'outputs/artifacts/features.parquet'.

        Returns:
            DataFrame with all engineered features.
        """
        toggles = self.config.feature_toggles
        n_initial_cols = len(df.columns)
        n_rows = len(df)

        logger.info(
            "Starting feature engineering pipeline: %d rows, %d initial columns",
            n_rows,
            n_initial_cols,
        )

        result = df.copy()

        # --- Step 1: Rate of change (needed by multi_component & geographic) ---
        if toggles.get("rate_of_change", True):
            logger.info("[1/8] Computing rate-of-change features...")
            result = self.compute_rate_of_change(result)
        else:
            logger.info("[1/8] rate_of_change DISABLED — skipping")

        # --- Step 2: Age features (needed by interaction_features) ---
        if toggles.get("age_features", True):
            logger.info("[2/8] Computing age features...")
            result = self.compute_age_features(result)
        else:
            logger.info("[2/8] age_features DISABLED — skipping")

        # --- Step 3: Structural features ---
        if toggles.get("structural_features", True):
            logger.info("[3/8] Computing structural features...")
            result = self.compute_structural_features(result)
        else:
            logger.info("[3/8] structural_features DISABLED — skipping")

        # --- Step 4: Inspection features ---
        if toggles.get("inspection_features", True):
            logger.info("[4/8] Computing inspection features...")
            result = self.compute_inspection_features(result)
        else:
            logger.info("[4/8] inspection_features DISABLED — skipping")

        # --- Step 5: Scour risk (needed by interaction_features: scour_x_age) ---
        if toggles.get("scour_risk", True):
            logger.info("[5/8] Computing scour risk encoding...")
            result = self.compute_scour_risk(result)
        else:
            logger.info("[5/8] scour_risk DISABLED — skipping")

        # --- Step 6: Interaction features (depends on age, scour) ---
        if toggles.get("interaction_features", True):
            logger.info("[6/8] Computing interaction features...")
            result = self.compute_interaction_features(result)
        else:
            logger.info("[6/8] interaction_features DISABLED — skipping")

        # --- Step 7: Multi-component indicator (depends on rate_of_change) ---
        if toggles.get("multi_component_indicator", True):
            logger.info("[7/8] Computing multi-component deterioration indicator...")
            result = self.compute_multi_component_indicator(result)
        else:
            logger.info("[7/8] multi_component_indicator DISABLED — skipping")

        # --- Step 8: Geographic clusters (depends on rate_of_change) ---
        if toggles.get("geographic_clusters", True):
            logger.info("[8/8] Computing geographic cluster features...")
            geo_engine = GeographicFeatureEngine(self.config.geographic_clusters)
            result = geo_engine.identify_clusters(result)
            result = geo_engine.compute_cluster_stats(result)
            result = geo_engine.flag_deterioration_clusters(result)
        else:
            logger.info("[8/8] geographic_clusters DISABLED — skipping")

        # --- Summary ---
        n_final_cols = len(result.columns)
        n_new_features = n_final_cols - n_initial_cols
        logger.info(
            "Feature engineering complete: %d rows × %d columns "
            "(%d new features added)",
            len(result),
            n_final_cols,
            n_new_features,
        )

        # --- Save to Parquet ---
        if output_path is not None:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            result.to_parquet(output_path, index=False, engine="pyarrow")
            logger.info(
                "Engineered features saved to %s (%.2f MB)",
                output_path,
                output_path.stat().st_size / (1024 * 1024),
            )

        return result


# =============================================================================
# Geographic Feature Engine
# =============================================================================


class GeographicFeatureEngine:
    """Computes geographic cluster features for bridge deterioration analysis.

    Groups bridges by county and functional class, computes cluster-level
    statistics, and flags geographic areas with concentrated deterioration.
    """

    def __init__(self, config: GeographicClusterConfig):
        """Initialize with geographic cluster configuration.

        Args:
            config: GeographicClusterConfig specifying grouping columns,
                    thresholds, and statistics to compute.
        """
        self.config = config

    def identify_clusters(self, df: pd.DataFrame) -> pd.DataFrame:
        """Cluster bridges by county and functional class into geographic groups.

        Groups bridges using the configured group_by columns (default: county
        and bridge_functional_class). Each unique combination of group_by values
        forms a geographic cluster. A cluster_id string is assigned to every
        observation based on its group membership.

        cluster_id format: "{county}_{functional_class}" (e.g., "NewCastle_02",
        "Kent_7"). Missing values in any group_by column are replaced with
        "Unknown" before forming the cluster_id.

        Multiple observations from the same bridge in the same county/class
        receive the same cluster_id. All original columns and row count are
        preserved.

        Args:
            df: DataFrame with columns specified in config.group_by
                (default: county and bridge_functional_class).

        Returns:
            DataFrame with cluster_id column added (string dtype).
        """
        result = df.copy()
        n_total = len(result)
        group_by_cols = self.config.group_by

        logger.info(
            "Identifying geographic clusters using group_by columns: %s",
            group_by_cols,
        )

        # Check that at least some group_by columns exist
        available_cols = [col for col in group_by_cols if col in result.columns]
        missing_cols = [col for col in group_by_cols if col not in result.columns]

        if missing_cols:
            logger.warning(
                "group_by columns not found in DataFrame: %s — "
                "using 'Unknown' for missing columns",
                missing_cols,
            )

        # Build cluster_id by concatenating group_by column values with "_"
        # Replace NaN/missing with "Unknown"
        cluster_parts: list[pd.Series] = []
        for col in group_by_cols:
            if col in result.columns:
                # Fill NaN with "Unknown", convert to string
                part = result[col].fillna("Unknown").astype(str)
            else:
                # Column entirely missing — all "Unknown"
                part = pd.Series(["Unknown"] * n_total, index=result.index)
            cluster_parts.append(part)

        # Concatenate parts with "_" separator
        if cluster_parts:
            result["cluster_id"] = cluster_parts[0]
            for part in cluster_parts[1:]:
                result["cluster_id"] = result["cluster_id"] + "_" + part
        else:
            # No group_by columns configured — single cluster for all
            result["cluster_id"] = "Unknown_Unknown"

        # Log cluster statistics
        n_clusters = result["cluster_id"].nunique()
        n_unknown = int(result["cluster_id"].str.contains("Unknown").sum())

        logger.info(
            "Geographic clustering complete: %d unique clusters identified "
            "from %d observations",
            n_clusters,
            n_total,
        )

        if n_unknown > 0:
            logger.info(
                "%d observations assigned to clusters containing 'Unknown' "
                "(from missing county or functional_class values)",
                n_unknown,
            )

        return result

    def compute_cluster_stats(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute cluster-level deterioration statistics.

        Calculates per-cluster statistics and merges them back as columns on
        every observation in that cluster:

        - cluster_mean_rating: mean of lowest_applicable_rating within cluster_id
        - cluster_deterioration_rate: proportion of observations in the cluster
          with lowest_applicable_rating_roc < 0 (negative rate-of-change)
        - cluster_poor_proportion: proportion of observations in the cluster
          where condition_class == "Poor" OR lowest_applicable_rating <= 4

        Requires cluster_id column already present (from identify_clusters()).
        Missing source columns are handled gracefully — the corresponding stat
        is set to NaN for all rows with a warning logged.

        Edge cases:
        - Cluster with only 1 observation: stats are computed normally (mean of
          one value, proportion of one value).
        - All NaN ratings in a cluster: cluster_mean_rating is NaN.
        - All NaN rate-of-change in a cluster: cluster_deterioration_rate is NaN.

        All original columns and row count are preserved.

        Args:
            df: DataFrame with cluster_id column (from identify_clusters()),
                and optionally lowest_applicable_rating,
                lowest_applicable_rating_roc, and condition_class columns.

        Returns:
            DataFrame with cluster_mean_rating, cluster_deterioration_rate,
            and cluster_poor_proportion columns added.
        """
        result = df.copy()
        n_total = len(result)

        # --- Verify cluster_id is present ---
        if "cluster_id" not in result.columns:
            logger.warning(
                "'cluster_id' column not found in DataFrame — "
                "setting all cluster statistics to NaN. "
                "Run identify_clusters() first."
            )
            result["cluster_mean_rating"] = np.nan
            result["cluster_deterioration_rate"] = np.nan
            result["cluster_poor_proportion"] = np.nan
            return result

        logger.info(
            "Computing cluster statistics for %d unique clusters across %d observations",
            result["cluster_id"].nunique(),
            n_total,
        )

        # --- cluster_mean_rating ---
        if "lowest_applicable_rating" not in result.columns:
            logger.warning(
                "'lowest_applicable_rating' column not found — "
                "setting cluster_mean_rating to NaN for all rows"
            )
            result["cluster_mean_rating"] = np.nan
        else:
            cluster_means = (
                result.groupby("cluster_id")["lowest_applicable_rating"]
                .mean()
                .rename("cluster_mean_rating")
            )
            result = result.merge(
                cluster_means, on="cluster_id", how="left"
            )

            n_valid = int(result["cluster_mean_rating"].notna().sum())
            n_nan = n_total - n_valid
            logger.info(
                "cluster_mean_rating: %d valid values, %d NaN "
                "(from clusters where all lowest_applicable_rating values are NaN)",
                n_valid,
                n_nan,
            )

        # --- cluster_deterioration_rate ---
        if "lowest_applicable_rating_roc" not in result.columns:
            logger.warning(
                "'lowest_applicable_rating_roc' column not found — "
                "setting cluster_deterioration_rate to NaN for all rows"
            )
            result["cluster_deterioration_rate"] = np.nan
        else:
            # For each cluster, compute the proportion of observations with
            # a negative rate-of-change. NaN roc values are excluded from
            # both numerator and denominator (skipna behaviour).
            def _deterioration_rate(group: pd.Series) -> float:
                valid = group.dropna()
                if len(valid) == 0:
                    return np.nan
                return float((valid < 0).sum()) / len(valid)

            cluster_det_rate = (
                result.groupby("cluster_id")["lowest_applicable_rating_roc"]
                .apply(_deterioration_rate)
                .rename("cluster_deterioration_rate")
            )
            result = result.merge(
                cluster_det_rate, on="cluster_id", how="left"
            )

            n_valid = int(result["cluster_deterioration_rate"].notna().sum())
            n_nan = n_total - n_valid
            logger.info(
                "cluster_deterioration_rate: %d valid values, %d NaN "
                "(from clusters where all roc values are NaN)",
                n_valid,
                n_nan,
            )

        # --- cluster_poor_proportion ---
        # Use condition_class == "Poor" if available, otherwise fall back
        # to lowest_applicable_rating <= 4
        has_condition_class = "condition_class" in result.columns
        has_rating = "lowest_applicable_rating" in result.columns

        if not has_condition_class and not has_rating:
            logger.warning(
                "Neither 'condition_class' nor 'lowest_applicable_rating' "
                "column found — setting cluster_poor_proportion to NaN for all rows"
            )
            result["cluster_poor_proportion"] = np.nan
        else:
            # Determine "Poor" status for each observation
            if has_condition_class:
                # Use condition_class primarily; fall back to rating threshold
                is_poor = result["condition_class"] == "Poor"
                # If condition_class is NaN but rating exists, use rating threshold
                if has_rating:
                    condition_class_nan = result["condition_class"].isna()
                    rating_poor = result["lowest_applicable_rating"] <= 4
                    is_poor = is_poor | (condition_class_nan & rating_poor)
            else:
                # Only rating available
                is_poor = result["lowest_applicable_rating"] <= 4

            # Convert to float for aggregation (True=1.0, False=0.0, NaN stays NaN)
            # If both condition_class and rating are NaN, mark as NaN (not countable)
            if has_condition_class and has_rating:
                both_missing = (
                    result["condition_class"].isna()
                    & result["lowest_applicable_rating"].isna()
                )
            elif has_condition_class:
                both_missing = result["condition_class"].isna()
            else:
                both_missing = result["lowest_applicable_rating"].isna()

            poor_indicator = is_poor.astype(float)
            poor_indicator[both_missing] = np.nan

            result["_poor_indicator"] = poor_indicator

            def _poor_proportion(group: pd.Series) -> float:
                valid = group.dropna()
                if len(valid) == 0:
                    return np.nan
                return float(valid.sum()) / len(valid)

            cluster_poor = (
                result.groupby("cluster_id")["_poor_indicator"]
                .apply(_poor_proportion)
                .rename("cluster_poor_proportion")
            )
            result = result.merge(
                cluster_poor, on="cluster_id", how="left"
            )

            # Remove temporary helper column
            result = result.drop(columns=["_poor_indicator"])

            n_valid = int(result["cluster_poor_proportion"].notna().sum())
            n_nan = n_total - n_valid
            logger.info(
                "cluster_poor_proportion: %d valid values, %d NaN "
                "(from clusters where all condition data is missing)",
                n_valid,
                n_nan,
            )

        # Log summary
        if "cluster_mean_rating" in result.columns and result["cluster_mean_rating"].notna().any():
            overall_mean = result["cluster_mean_rating"].mean()
            logger.info(
                "Cluster stats summary: overall mean cluster_mean_rating=%.2f",
                overall_mean,
            )

        return result

    def flag_deterioration_clusters(
        self, df: pd.DataFrame, threshold: int | None = None
    ) -> pd.DataFrame:
        """Flag geographic areas with concentrated deterioration.

        For each observation, counts how many UNIQUE bridges in the same
        cluster_id have deteriorated (lowest_applicable_rating_roc < 0).
        The count includes the current bridge if it deteriorated.

        A cluster is flagged when n_nearby_deteriorating >= the configured
        deterioration_threshold (default: 3).

        Edge cases:
        - Missing cluster_id column: n_nearby_deteriorating = 0,
          cluster_flagged = False for all rows.
        - Missing lowest_applicable_rating_roc column: count is 0 for all rows.
        - NaN values in lowest_applicable_rating_roc are excluded from
          the deteriorating count (bridge is not counted as deteriorating).

        All original columns and row count are preserved.

        Args:
            df: DataFrame with cluster_id column (from identify_clusters()),
                challenge_bridge_id, and optionally
                lowest_applicable_rating_roc.
            threshold: Override for minimum deteriorating bridges to flag
                       a cluster. Falls back to config.deterioration_threshold
                       if not provided.

        Returns:
            DataFrame with n_nearby_deteriorating (int) and cluster_flagged
            (bool) columns added.
        """
        result = df.copy()
        n_total = len(result)

        # Determine threshold
        effective_threshold = (
            threshold if threshold is not None else self.config.deterioration_threshold
        )

        logger.info(
            "Flagging deterioration clusters (threshold=%d unique bridges)",
            effective_threshold,
        )

        # --- Handle missing cluster_id ---
        if "cluster_id" not in result.columns:
            logger.warning(
                "'cluster_id' column not found in DataFrame — "
                "setting n_nearby_deteriorating=0 and cluster_flagged=False "
                "for all rows. Run identify_clusters() first."
            )
            result["n_nearby_deteriorating"] = 0
            result["cluster_flagged"] = False
            return result

        # --- Handle missing lowest_applicable_rating_roc ---
        if "lowest_applicable_rating_roc" not in result.columns:
            logger.warning(
                "'lowest_applicable_rating_roc' column not found in DataFrame — "
                "setting n_nearby_deteriorating=0 and cluster_flagged=False "
                "for all rows."
            )
            result["n_nearby_deteriorating"] = 0
            result["cluster_flagged"] = False
            return result

        # --- Handle empty DataFrame ---
        if len(result) == 0:
            result["n_nearby_deteriorating"] = pd.Series([], dtype=int)
            result["cluster_flagged"] = pd.Series([], dtype=bool)
            logger.info(
                "Deterioration cluster flagging complete: empty DataFrame, "
                "no clusters to flag"
            )
            return result

        # --- Identify unique bridges that have deteriorated per cluster ---
        # A bridge is considered deteriorated if ANY of its observations has
        # lowest_applicable_rating_roc < 0 (strictly negative, NaN excluded)
        has_deteriorated = result["lowest_applicable_rating_roc"] < 0

        # Get the set of unique deteriorating bridges per cluster
        deteriorated_obs = result.loc[has_deteriorated, ["cluster_id", "challenge_bridge_id"]].copy()

        # Count unique bridges per cluster that have deteriorated
        if len(deteriorated_obs) > 0:
            cluster_deteriorating_count = (
                deteriorated_obs.groupby("cluster_id")["challenge_bridge_id"]
                .nunique()
            )
            # Map back to every row via the cluster_id
            result["n_nearby_deteriorating"] = (
                result["cluster_id"]
                .map(cluster_deteriorating_count)
                .fillna(0)
                .astype(int)
            )
        else:
            # No deterioration found anywhere
            result["n_nearby_deteriorating"] = 0

        # --- Flag clusters exceeding threshold ---
        result["cluster_flagged"] = result["n_nearby_deteriorating"] >= effective_threshold

        # --- Log statistics ---
        n_flagged_obs = int(result["cluster_flagged"].sum())
        n_flagged_clusters = int(
            result.loc[result["cluster_flagged"], "cluster_id"].nunique()
        )
        n_total_clusters = result["cluster_id"].nunique()

        logger.info(
            "Deterioration cluster flagging complete: %d/%d clusters flagged "
            "(>= %d unique deteriorating bridges), affecting %d/%d observations",
            n_flagged_clusters,
            n_total_clusters,
            effective_threshold,
            n_flagged_obs,
            n_total,
        )

        # Log distribution of n_nearby_deteriorating
        max_count = int(result["n_nearby_deteriorating"].max())
        mean_count = result["n_nearby_deteriorating"].mean()
        logger.info(
            "n_nearby_deteriorating stats: max=%d, mean=%.2f",
            max_count,
            mean_count,
        )

        return result


# =============================================================================
# CLI Entry Point
# =============================================================================


def _build_arg_parser():
    """Build the argument parser for the feature engineering CLI."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Feature engineering pipeline for bridge deterioration prediction.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/features.yaml",
        help="Path to features configuration YAML (default: configs/features.yaml)",
    )
    parser.add_argument(
        "--train-input",
        type=str,
        default="outputs/artifacts/cleaned_train.parquet",
        help="Path to cleaned training Parquet (default: outputs/artifacts/cleaned_train.parquet)",
    )
    parser.add_argument(
        "--test-input",
        type=str,
        default="outputs/artifacts/cleaned_test.parquet",
        help="Path to cleaned test Parquet (default: outputs/artifacts/cleaned_test.parquet)",
    )
    parser.add_argument(
        "--train-output",
        type=str,
        default="outputs/artifacts/features_train.parquet",
        help="Path to save training features Parquet (default: outputs/artifacts/features_train.parquet)",
    )
    parser.add_argument(
        "--test-output",
        type=str,
        default="outputs/artifacts/features_test.parquet",
        help="Path to save test features Parquet (default: outputs/artifacts/features_test.parquet)",
    )
    return parser


def main() -> None:
    """CLI entry point for the feature engineering pipeline."""
    import sys

    # Set up logging — INFO level to stdout
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        stream=sys.stdout,
    )

    parser = _build_arg_parser()
    args = parser.parse_args()

    # Load feature configuration from YAML
    config_path = Path(args.config)
    if config_path.exists():
        logger.info("Loading feature config from %s", config_path)
        config = FeatureConfig.from_yaml(config_path)
    else:
        logger.warning(
            "Config file '%s' not found — using default FeatureConfig", config_path
        )
        config = FeatureConfig()

    # Instantiate feature engine
    engine = FeatureEngine(config)

    # --- Process training data ---
    train_input_path = Path(args.train_input)
    if train_input_path.exists():
        logger.info("Loading cleaned training data from %s", train_input_path)
        train_df = pd.read_parquet(train_input_path)
        logger.info(
            "Training data loaded: %d rows × %d columns",
            len(train_df),
            len(train_df.columns),
        )

        train_features = engine.engineer(train_df, output_path=args.train_output)

        print(f"\n  Training features: {len(train_features)} rows × {len(train_features.columns)} columns")
        print(f"  Saved to: {args.train_output}")
    else:
        logger.error(
            "Training input file not found: %s — skipping training feature engineering",
            train_input_path,
        )

    # --- Process test data ---
    test_input_path = Path(args.test_input)
    if test_input_path.exists():
        logger.info("Loading cleaned test data from %s", test_input_path)
        test_df = pd.read_parquet(test_input_path)
        logger.info(
            "Test data loaded: %d rows × %d columns",
            len(test_df),
            len(test_df.columns),
        )

        test_features = engine.engineer(test_df, output_path=args.test_output)

        print(f"\n  Test features: {len(test_features)} rows × {len(test_features.columns)} columns")
        print(f"  Saved to: {args.test_output}")
    else:
        logger.error(
            "Test input file not found: %s — skipping test feature engineering",
            test_input_path,
        )

    # --- Summary ---
    print("\n" + "=" * 60)
    print("FEATURE ENGINEERING COMPLETE")
    print("=" * 60)

    enabled = [k for k, v in config.feature_toggles.items() if v]
    disabled = [k for k, v in config.feature_toggles.items() if not v]

    print(f"  Feature groups enabled:  {len(enabled)}")
    for name in enabled:
        print(f"    ✓ {name}")
    if disabled:
        print(f"  Feature groups disabled: {len(disabled)}")
        for name in disabled:
            print(f"    ✗ {name}")

    print("=" * 60)


if __name__ == "__main__":
    main()
