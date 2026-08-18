"""Data Cleaner module for bridge inspection data.

Handles ingestion, cleaning, imputation, and validation of raw NBI-style
bridge inspection and inventory CSVs for the predictive maintenance pipeline.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pandas as pd
import yaml

logger = logging.getLogger(__name__)


# =============================================================================
# Configuration & Data Structures
# =============================================================================


@dataclass
class CleaningConfig:
    """Configuration for the data cleaning pipeline.

    Loaded from configs/cleaning.yaml.
    """

    imputation_strategy: str = "median"
    handle_culverts: str = "separate"
    invalid_rating_strategy: str = "flag"
    numeric_columns_to_impute: list[str] = field(
        default_factory=lambda: [
            "deck_condition",
            "superstructure_condition",
            "substructure_condition",
            "culvert_condition",
            "aadt",
            "operating_rating",
            "inventory_rating",
        ]
    )
    categorical_columns: list[str] = field(
        default_factory=lambda: [
            "structure_type_main",
            "maintenance_responsibility",
            "owner",
            "scour_critical",
        ]
    )
    culvert_indicator_column: str = "culvert_condition"
    culvert_nonapplicable_columns: list[str] = field(
        default_factory=lambda: [
            "deck_condition",
            "superstructure_condition",
            "substructure_condition",
        ]
    )
    join_key: str = "challenge_bridge_id"

    @classmethod
    def from_yaml(cls, path: str | Path) -> CleaningConfig:
        """Load configuration from a YAML file."""
        with open(path) as f:
            raw = yaml.safe_load(f)
        return cls(**{k: v for k, v in raw.items() if k in cls.__dataclass_fields__})


@dataclass
class RawDataBundle:
    """Container for the 4 raw DataFrames parsed from CSVs."""

    inspections: pd.DataFrame
    inventory: pd.DataFrame
    labels: pd.DataFrame
    test_observations: pd.DataFrame


@dataclass
class CleanedDataBundle:
    """Container for cleaned data ready for feature engineering."""

    train_df: pd.DataFrame
    test_df: pd.DataFrame
    quality_report: "DataQualityReport"


@dataclass
class DataQualityReport:
    """Summary of data quality metrics produced during cleaning."""

    missingness_rates: dict[str, float]
    invalid_value_counts: dict[str, int]
    join_match_rate: float
    culvert_proportion: float
    imputation_decisions: dict[str, str]
    total_observations: int
    total_bridges: int


@dataclass
class ImputationReport:
    """Report of imputation actions taken on a DataFrame."""

    imputed_counts: dict[str, int]
    strategy_used: str


# =============================================================================
# Dtype Specifications
# =============================================================================

# Inspection history: condition ratings as float (allow NaN), IDs as string
INSPECTION_DTYPES: dict[str, str] = {
    "inspection_observation_id": "str",
    "snapshot_year": "Int64",
    "deck_condition": "float64",
    "superstructure_condition": "float64",
    "substructure_condition": "float64",
    "culvert_condition": "float64",
    "lowest_applicable_rating": "float64",
    "condition_class": "str",
    "feature_intersected": "str",
    "year_built": "Int64",
    "aadt": "float64",
    "structure_type_main": "str",
    "maintenance_responsibility": "str",
    "owner": "str",
    "inspection_frequency_months": "float64",
    "scour_critical": "str",
    "operating_rating": "float64",
    "inventory_rating": "float64",
    "structural_evaluation": "str",
    "challenge_bridge_id": "str",
    "inspection_sequence": "Int64",
    "months_since_previous_inspection": "float64",
    "months_since_first_inspection": "float64",
}

# Inventory: mixed types; some numeric columns have commas (e.g. "2,004", "2,150")
INVENTORY_DTYPES: dict[str, str] = {
    "bridge_key": "str",
    "county": "str",
    "on_under": "str",
    "district": "str",
    "feature_intersected": "str",
    "bridge_location_desc": "str",
    "bridge_maint_resp": "str",
    "bridge_maint_resp_desc": "str",
    "bridge_owner_desc": "str",
    "bridge_functional_class": "str",
    "bridge_functional_class_desc": "str",
    "bridge_year_built": "str",  # read as string; has commas like "2,004"
    "no_lanes_on_bridge": "float64",
    "no_lanes_below": "float64",
    "bridge_historical_status": "str",
    "bridge_historical_status_desc": "str",
    "bridge_opererating_status": "str",  # note: typo in original data column name
    "bridge_operating_status_desc": "str",
    "bridge_material_type": "str",
    "bridge_material_type_desc": "str",
    "bridge_structure_type": "str",
    "bridge_structure_type_desc": "str",
    "no_of_spans": "float64",
    "span_length": "str",  # read as string; has commas like "2,150"
    "length_of_bridge": "str",  # read as string; has commas like "2,600"
    "l_sidewalk_length": "float64",
    "r_sidewalk_length": "float64",
    "curb_to_curb_width": "float64",
    "out_to_out_width": "float64",
    "underclr_feature": "str",
    "underclr_feature_desc": "str",
    "min_vert_ft_on_rdway": "float64",
    "wt_3axle_su": "float64",
    "wt_4axle_su": "float64",
    "wt_3axle_semi": "float64",
    "wt_4axle_semi": "float64",
    "wt_5axle_semi": "float64",
    "grid": "str",
    "quad": "str",
    "min_vert_ft_under_rdway": "float64",
    "update_date": "str",
    "challenge_bridge_id": "str",
    "inspection_sequence": "str",
    "approx_latitude": "float64",
    "approx_longitude": "float64",
}

# Inventory columns that are read as string due to comma-formatting and need conversion
INVENTORY_COMMA_NUMERIC_COLUMNS = ["bridge_year_built", "span_length", "length_of_bridge"]

# Training labels: numeric targets + ID
LABELS_DTYPES: dict[str, str] = {
    "inspection_observation_id": "str",
    "next_lowest_applicable_rating": "float64",
    "next_condition_class": "str",
    "rating_change": "float64",
    "deteriorated_next_inspection": "float64",
    "class_worsened_next_inspection": "float64",
    "months_to_next_inspection": "float64",
}

# Test observations: IDs + metadata
TEST_DTYPES: dict[str, str] = {
    "inspection_observation_id": "str",
    "challenge_bridge_id": "str",
    "inspection_sequence": "Int64",
    "months_since_previous_inspection": "float64",
    "required_prediction": "str",
}


# =============================================================================
# DataCleaner Class
# =============================================================================


class DataCleaner:
    """Cleans and prepares raw bridge inspection data for modeling.

    Handles CSV parsing, inventory joining, missing value imputation,
    culvert identification, categorical decoding, and rating validation.
    """

    def __init__(self, config: CleaningConfig):
        """Initialize with cleaning configuration parameters.

        Args:
            config: CleaningConfig instance specifying imputation strategy,
                    culvert handling, and other cleaning parameters.
        """
        self.config = config

    def load_raw_data(
        self,
        inspection_path: str,
        inventory_path: str,
        labels_path: str,
        test_path: str,
    ) -> RawDataBundle:
        """Parse all 4 CSVs into typed DataFrames.

        Reads bridge_inspection_history, bridge_inventory, bridge_training_labels,
        and bridge_test_observations with appropriate dtype specifications.
        Handles messy inventory data (commas in year_built, special missing indicators).

        Args:
            inspection_path: Path to bridge_inspection_history.csv.
            inventory_path: Path to bridge_inventory.csv.
            labels_path: Path to bridge_training_labels.csv.
            test_path: Path to bridge_test_observations.csv.

        Returns:
            RawDataBundle containing the 4 parsed DataFrames.

        Raises:
            FileNotFoundError: If any CSV file does not exist.
        """
        na_values = ["", "_", "N"]

        # --- Inspection History ---
        logger.info("Loading inspection history from %s", inspection_path)
        inspections = pd.read_csv(
            inspection_path,
            dtype=INSPECTION_DTYPES,
            na_values=na_values,
        )
        logger.info(
            "Loaded %d inspection records for %d bridges",
            len(inspections),
            inspections["challenge_bridge_id"].nunique(),
        )

        # --- Inventory ---
        logger.info("Loading bridge inventory from %s", inventory_path)
        inventory = pd.read_csv(
            inventory_path,
            dtype=INVENTORY_DTYPES,
            na_values=na_values,
        )
        # Fix comma-formatted numeric columns (e.g. "2,004" -> 2004, "2,150" -> 2150)
        for col in INVENTORY_COMMA_NUMERIC_COLUMNS:
            if col in inventory.columns:
                inventory[col] = (
                    inventory[col]
                    .str.replace(",", "", regex=False)
                    .pipe(pd.to_numeric, errors="coerce")
                )
                logger.debug("Cleaned comma-formatting in inventory column: %s", col)
        # Convert bridge_year_built to nullable integer (years shouldn't be float)
        if "bridge_year_built" in inventory.columns:
            inventory["bridge_year_built"] = inventory["bridge_year_built"].astype("Int64")
        logger.info(
            "Loaded %d inventory records for %d bridges",
            len(inventory),
            inventory["challenge_bridge_id"].nunique(),
        )

        # --- Training Labels ---
        logger.info("Loading training labels from %s", labels_path)
        labels = pd.read_csv(
            labels_path,
            dtype=LABELS_DTYPES,
            na_values=na_values,
        )
        logger.info("Loaded %d training labels", len(labels))

        # --- Test Observations ---
        logger.info("Loading test observations from %s", test_path)
        test_observations = pd.read_csv(
            test_path,
            dtype=TEST_DTYPES,
            na_values=na_values,
        )
        logger.info("Loaded %d test observations", len(test_observations))

        return RawDataBundle(
            inspections=inspections,
            inventory=inventory,
            labels=labels,
            test_observations=test_observations,
        )

    def join_inventory(
        self, inspections: pd.DataFrame, inventory: pd.DataFrame
    ) -> pd.DataFrame:
        """Join inspection history with inventory on challenge_bridge_id.

        Performs a left join to preserve all inspection records. Selects useful
        inventory columns (structural, geographic, and classification data).
        Logs unmatched records and stores join match rate for quality reporting.

        The inventory has one row per bridge (all inspection_sequence=1), so
        the join is on challenge_bridge_id alone. If the inventory were to
        contain multiple rows per bridge keyed by inspection_sequence, the join
        would use both keys.

        Args:
            inspections: Inspection history DataFrame.
            inventory: Bridge inventory DataFrame.

        Returns:
            Joined DataFrame with inspection and selected inventory columns.
        """
        join_key = self.config.join_key

        # Inventory columns to bring into the joined dataset
        inventory_columns = [
            "county",
            "bridge_functional_class",
            "bridge_material_type",
            "bridge_structure_type",
            "bridge_year_built",
            "no_of_spans",
            "span_length",
            "length_of_bridge",
            "approx_latitude",
            "approx_longitude",
            "no_lanes_on_bridge",
            "curb_to_curb_width",
        ]

        # Keep only columns that actually exist in the inventory DataFrame
        available_columns = [c for c in inventory_columns if c in inventory.columns]
        missing_columns = set(inventory_columns) - set(available_columns)
        if missing_columns:
            logger.warning(
                "Inventory missing expected columns: %s", sorted(missing_columns)
            )

        # Determine join strategy: use both keys if inventory has multiple rows
        # per bridge (keyed by inspection_sequence), otherwise just challenge_bridge_id
        inv_subset = inventory[[join_key] + available_columns].copy()

        if "inspection_sequence" in inventory.columns:
            rows_per_bridge = inventory.groupby(join_key).size()
            has_multi_row_inventory = (rows_per_bridge > 1).any()
        else:
            has_multi_row_inventory = False

        if has_multi_row_inventory and "inspection_sequence" in inventory.columns:
            # Join on both keys to match the correct inventory record per inspection
            inv_subset["inspection_sequence"] = inventory["inspection_sequence"]
            # Ensure type alignment for join
            inv_subset["inspection_sequence"] = pd.to_numeric(
                inv_subset["inspection_sequence"], errors="coerce"
            ).astype("Int64")
            join_keys = [join_key, "inspection_sequence"]
            logger.info(
                "Joining on both %s and inspection_sequence (multi-row inventory)",
                join_key,
            )
        else:
            # One row per bridge — drop duplicates just in case and join on bridge ID
            inv_subset = inv_subset.drop_duplicates(subset=[join_key])
            join_keys = [join_key]
            logger.info("Joining on %s only (single-row inventory per bridge)", join_key)

        # Perform left join — preserve all inspection records
        total_inspections = len(inspections)
        joined = inspections.merge(inv_subset, on=join_keys, how="left")

        # Identify unmatched records (inventory columns are all NaN)
        unmatched_mask = joined[available_columns].isna().all(axis=1)
        n_unmatched = int(unmatched_mask.sum())
        n_matched = total_inspections - n_unmatched
        match_rate = n_matched / total_inspections if total_inspections > 0 else 0.0

        # Store match rate for quality report
        self._join_match_rate = match_rate

        logger.info(
            "Join complete: %d/%d inspections matched (%.1f%% match rate)",
            n_matched,
            total_inspections,
            match_rate * 100,
        )
        if n_unmatched > 0:
            unmatched_bridges = joined.loc[unmatched_mask, join_key].unique()
            logger.warning(
                "%d inspection records (%d bridges) had no matching inventory record",
                n_unmatched,
                len(unmatched_bridges),
            )

        return joined

    def impute_missing(
        self, df: pd.DataFrame
    ) -> tuple[pd.DataFrame, ImputationReport]:
        """Apply imputation strategy to missing numeric values.

        Uses the configured strategy (median, forward_fill, or mode) on
        the specified numeric columns. Columns not present in the DataFrame
        are skipped with a debug-level log message.

        Args:
            df: DataFrame with potential missing values.

        Returns:
            Tuple of (cleaned DataFrame, ImputationReport with counts).
        """
        result = df.copy()
        strategy = self.config.imputation_strategy
        imputed_counts: dict[str, int] = {}

        logger.info("Imputing missing values using strategy: %s", strategy)

        for col in self.config.numeric_columns_to_impute:
            if col not in result.columns:
                logger.debug(
                    "Column '%s' not in DataFrame — skipping imputation", col
                )
                continue

            n_missing = int(result[col].isna().sum())
            if n_missing == 0:
                imputed_counts[col] = 0
                continue

            # Compute fill value based on configured strategy
            if strategy == "median":
                fill_value = result[col].median()
            elif strategy == "mode":
                mode_values = result[col].mode()
                fill_value = mode_values.iloc[0] if not mode_values.empty else None
            elif strategy == "forward_fill":
                result[col] = result[col].ffill()
                # forward_fill may still leave leading NaNs; count remaining
                remaining = int(result[col].isna().sum())
                actually_filled = n_missing - remaining
                imputed_counts[col] = actually_filled
                logger.info(
                    "Column '%s': forward-filled %d values (%d still missing)",
                    col,
                    actually_filled,
                    remaining,
                )
                continue
            else:
                logger.warning(
                    "Unknown imputation strategy '%s' — falling back to median",
                    strategy,
                )
                fill_value = result[col].median()

            # Apply fill value (skip if fill_value is None/NaN — e.g. all-NaN column)
            if fill_value is not None and not pd.isna(fill_value):
                result[col] = result[col].fillna(fill_value)
                imputed_counts[col] = n_missing
                logger.info(
                    "Column '%s': imputed %d missing values with %s=%.4f",
                    col,
                    n_missing,
                    strategy,
                    fill_value,
                )
            else:
                imputed_counts[col] = 0
                logger.warning(
                    "Column '%s': cannot compute %s (all values NaN) — no imputation performed",
                    col,
                    strategy,
                )

        total_imputed = sum(imputed_counts.values())
        logger.info(
            "Imputation complete: %d total values imputed across %d columns",
            total_imputed,
            sum(1 for v in imputed_counts.values() if v > 0),
        )

        report = ImputationReport(
            imputed_counts=imputed_counts,
            strategy_used=strategy,
        )
        return result, report

    def handle_culverts(self, df: pd.DataFrame) -> pd.DataFrame:
        """Identify culvert-type structures and handle non-applicable ratings.

        Culverts have culvert_condition populated but deck/superstructure/
        substructure ratings are not applicable. Adds an `is_culvert` column.

        When handle_culverts == "separate", culvert deck/super/sub remain NaN
        (they are not applicable and should not be used as features for culverts).

        When handle_culverts == "unified", culvert_condition is used as a proxy
        for deck/super/sub, filling those columns with the culvert_condition value.

        Args:
            df: DataFrame with condition rating columns.

        Returns:
            DataFrame with culvert handling applied and is_culvert flag.
        """
        result = df.copy()
        indicator_col = self.config.culvert_indicator_column
        nonapplicable_cols = self.config.culvert_nonapplicable_columns

        # Identify culvert-type structures:
        # culvert_condition is populated (not NaN) AND all deck/super/sub are NaN
        if indicator_col not in result.columns:
            logger.warning(
                "Culvert indicator column '%s' not found — skipping culvert handling",
                indicator_col,
            )
            result["is_culvert"] = False
            self._culvert_proportion = 0.0
            return result

        # Check which non-applicable columns exist in the DataFrame
        available_nonapplicable = [c for c in nonapplicable_cols if c in result.columns]

        # A structure is a culvert if culvert_condition is populated
        # and all deck/super/sub columns are NaN
        has_culvert_condition = result[indicator_col].notna()

        if available_nonapplicable:
            all_components_nan = result[available_nonapplicable].isna().all(axis=1)
            is_culvert = has_culvert_condition & all_components_nan
        else:
            # If no non-applicable columns exist, identify purely by culvert_condition
            is_culvert = has_culvert_condition

        result["is_culvert"] = is_culvert

        n_culverts = int(is_culvert.sum())
        total = len(result)
        culvert_proportion = n_culverts / total if total > 0 else 0.0

        # Store for quality reporting
        self._culvert_proportion = culvert_proportion

        logger.info(
            "Identified %d culvert-type structures out of %d observations (%.1f%%)",
            n_culverts,
            total,
            culvert_proportion * 100,
        )

        # Handle non-applicable component ratings based on configuration
        strategy = self.config.handle_culverts

        if strategy == "unified":
            # Use culvert_condition as a proxy for deck/super/sub
            for col in available_nonapplicable:
                result.loc[is_culvert, col] = result.loc[is_culvert, indicator_col]
            logger.info(
                "Unified strategy: filled %d culvert deck/super/sub values "
                "with culvert_condition",
                n_culverts * len(available_nonapplicable),
            )
        elif strategy == "separate":
            # Keep NaN values for non-applicable columns — they should not be
            # used as features for culvert structures
            logger.info(
                "Separate strategy: culvert deck/super/sub remain NaN "
                "(not applicable for culvert-type structures)"
            )
        else:
            logger.warning(
                "Unknown culvert handling strategy '%s' — defaulting to 'separate'",
                strategy,
            )

        return result

    def decode_categoricals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Map coded categorical values to human-readable labels.

        Decodes NBI-coded inspection columns (maintenance_responsibility, owner,
        scour_critical, structure_type_main) using standard NBI dictionaries.
        For inventory columns (bridge_functional_class, bridge_material_type,
        bridge_structure_type), uses the paired _desc columns from inventory
        data if available, otherwise applies code-to-label mappings.

        Creates new *_label columns alongside original coded columns.

        Args:
            df: DataFrame with coded categorical columns.

        Returns:
            DataFrame with decoded categorical label columns added.
        """
        result = df.copy()

        # -----------------------------------------------------------------
        # NBI Standard Code Mappings (for inspection-level columns)
        # -----------------------------------------------------------------

        # NBI Item 21 — Maintenance Responsibility / Owner codes
        # (same code set applies to both maintenance_responsibility and owner)
        responsibility_owner_map: dict[str, str] = {
            "1": "State Highway Agency",
            "2": "County Highway Agency",
            "3": "Town or Township Highway Agency",
            "4": "City or Municipal Highway Agency",
            "11": "State Park, Forest, or Reservation Agency",
            "12": "Local Park, Forest, or Reservation Agency",
            "21": "Other State Agencies",
            "25": "Other Local Agencies",
            "26": "Private (Other Than Railroad)",
            "27": "Railroad",
            "31": "State Toll Authority",
            "32": "Local Toll Authority",
            "60": "Other Federal Agencies",
            "62": "Bureau of Indian Affairs",
            "64": "U.S. Forest Service",
            "66": "National Park Service",
            "68": "Bureau of Land Management",
            "70": "Corps of Engineers (Civil)",
            "72": "Bureau of Reclamation",
            "74": "Military Reservation / Corps of Engineers (Military)",
            "80": "Unknown",
        }

        # NBI Item 113 — Scour Critical codes
        scour_critical_map: dict[str, str] = {
            "N": "Bridge Not Over Waterway",
            "U": "Unknown Foundation (Countermeasures Required)",
            "T": "Over Tidal Waterway (Not Yet Evaluated)",
            "0": "Bridge Has Failed",
            "1": "Imminent Failure (Scour Critical)",
            "2": "Critical (Unstable Countermeasures)",
            "3": "Serious (Unstable, Action Required)",
            "4": "Moderate (Countermeasures Installed)",
            "5": "Low Risk (Stable, Within Limits)",
            "6": "Low Risk (Scour Within Limits)",
            "7": "Countermeasures Installed (Stable)",
            "8": "Stable (Foundations Above Scour)",
            "9": "Foundations on Dry Land",
        }

        # NBI Item 43 — Structure Type Main
        # Two-digit code: first digit = material, second digit = design type
        # We map common combined codes seen in NBI data
        structure_type_main_map: dict[str, str] = {
            "101": "Concrete/Slab",
            "102": "Concrete/Stringer",
            "103": "Concrete/Girder & Floorbeam",
            "104": "Concrete/Tee Beam",
            "105": "Concrete/Box Beam (Multiple)",
            "106": "Concrete/Box Beam (Single)",
            "107": "Concrete/Frame",
            "109": "Concrete/Truss Deck",
            "110": "Concrete/Truss Thru",
            "201": "Concrete Continuous/Slab",
            "202": "Concrete Continuous/Stringer",
            "204": "Concrete Continuous/Tee Beam",
            "205": "Concrete Continuous/Box Beam (Multiple)",
            "206": "Concrete Continuous/Box Beam (Single)",
            "207": "Concrete Continuous/Frame",
            "301": "Steel/Slab",
            "302": "Steel/Stringer",
            "303": "Steel/Girder & Floorbeam",
            "304": "Steel/Tee Beam",
            "305": "Steel/Box Beam (Multiple)",
            "306": "Steel/Box Beam (Single)",
            "309": "Steel/Truss Deck",
            "310": "Steel/Truss Thru",
            "312": "Steel/Arch Thru",
            "313": "Steel/Suspension",
            "314": "Steel/Stayed Girder",
            "315": "Steel/Movable Lift",
            "316": "Steel/Movable Bascule",
            "317": "Steel/Movable Swing",
            "402": "Steel Continuous/Stringer",
            "403": "Steel Continuous/Girder & Floorbeam",
            "405": "Steel Continuous/Box Beam (Multiple)",
            "406": "Steel Continuous/Box Beam (Single)",
            "409": "Steel Continuous/Truss Deck",
            "410": "Steel Continuous/Truss Thru",
            "501": "Prestressed Concrete/Slab",
            "502": "Prestressed Concrete/Stringer",
            "504": "Prestressed Concrete/Tee Beam",
            "505": "Prestressed Concrete/Box Beam (Multiple)",
            "506": "Prestressed Concrete/Box Beam (Single)",
            "507": "Prestressed Concrete/Frame",
            "601": "Prestressed Concrete Continuous/Slab",
            "602": "Prestressed Concrete Continuous/Stringer",
            "605": "Prestressed Concrete Continuous/Box Beam (Multiple)",
            "606": "Prestressed Concrete Continuous/Box Beam (Single)",
            "701": "Timber/Slab",
            "702": "Timber/Stringer",
            "710": "Timber/Truss Thru",
            "802": "Masonry/Stringer",
            "811": "Masonry/Arch Deck",
            "901": "Aluminum/Slab",
            "902": "Aluminum/Stringer",
            "019": "Other/Culvert",
            "119": "Concrete/Culvert",
            "219": "Concrete Continuous/Culvert",
            "319": "Steel/Culvert",
            "519": "Prestressed Concrete/Culvert",
        }

        # NBI Item 43A — Material type (first digit of structure_type_main)
        # Used for bridge_material_type from inventory
        material_type_map: dict[str, str] = {
            "0": "Other",
            "1": "Concrete",
            "2": "Concrete Continuous",
            "3": "Steel",
            "4": "Steel Continuous",
            "5": "Prestressed Concrete",
            "6": "Prestressed Concrete Continuous",
            "7": "Timber",
            "8": "Masonry",
            "9": "Aluminum, Wrought Iron, or Cast Iron",
            "_": "Other",
        }

        # NBI Item 43B — Design type (second digit of structure_type_main)
        # Used for bridge_structure_type from inventory
        structure_design_map: dict[str, str] = {
            "0": "Other",
            "1": "Slab",
            "2": "Stringer/Multi-beam or Girder",
            "3": "Girder and Floorbeam System",
            "4": "Tee Beam",
            "5": "Box Beam or Girders (Multiple)",
            "6": "Box Beam or Girders (Single or Spread)",
            "7": "Frame (Except Frame Culverts)",
            "8": "Orthotropic",
            "9": "Truss - Deck",
            "10": "Truss - Thru",
            "11": "Arch - Deck",
            "12": "Arch - Thru",
            "13": "Suspension",
            "14": "Stayed Girder",
            "15": "Movable - Lift",
            "16": "Movable - Bascule",
            "17": "Movable - Swing",
            "18": "Tunnel",
            "19": "Culvert (Includes Frame Culverts)",
            "-1": "Not Applicable",
            "-2": "Not Applicable",
        }

        # NBI functional classification codes
        functional_class_map: dict[str, str] = {
            "1": "Principal Arterial - Interstate (Urban)",
            "2": "Principal Arterial - Other (Urban)",
            "6": "Minor Arterial (Urban)",
            "7": "Major Collector (Urban)",
            "8": "Minor Collector (Urban)",
            "9": "Local (Urban)",
            "11": "Principal Arterial - Interstate (Rural)",
            "12": "Principal Arterial - Other Freeways or Express (Rural)",
            "14": "Other Principal Arterial (Rural)",
            "16": "Minor Arterial (Rural)",
            "17": "Collector (Rural)",
            "19": "Local (Rural)",
            "0": "Not Classified",
            "-1": "Not Applicable",
            "-2": "Not Applicable",
        }

        # -----------------------------------------------------------------
        # Apply Mappings
        # -----------------------------------------------------------------

        # Helper function to apply a mapping and create a _label column
        def _apply_mapping(
            dataframe: pd.DataFrame, col: str, mapping: dict[str, str]
        ) -> pd.DataFrame:
            if col not in dataframe.columns:
                logger.debug(
                    "Column '%s' not in DataFrame — skipping decode", col
                )
                return dataframe

            label_col = f"{col}_label"

            # Convert to string for mapping (handles numeric codes stored as int/float)
            raw_values = dataframe[col].astype(str).replace("nan", pd.NA)

            # Apply mapping; unknown codes get "Unknown (code)" label
            dataframe[label_col] = raw_values.map(mapping)

            # For values not found in the mapping, preserve as "Unknown (<original>)"
            unmapped_mask = dataframe[label_col].isna() & dataframe[col].notna()
            if unmapped_mask.any():
                dataframe.loc[unmapped_mask, label_col] = (
                    "Unknown (" + dataframe.loc[unmapped_mask, col].astype(str) + ")"
                )

            # Keep NaN where original was NaN
            dataframe.loc[dataframe[col].isna(), label_col] = pd.NA

            n_unique = dataframe[label_col].dropna().nunique()
            n_decoded = int(dataframe[label_col].notna().sum())
            logger.info(
                "Decoded '%s' -> '%s': %d values decoded, %d unique labels",
                col,
                label_col,
                n_decoded,
                n_unique,
            )
            return dataframe

        # --- Inspection-level columns (NBI coded) ---
        result = _apply_mapping(
            result, "maintenance_responsibility", responsibility_owner_map
        )
        result = _apply_mapping(result, "owner", responsibility_owner_map)
        result = _apply_mapping(result, "scour_critical", scour_critical_map)
        result = _apply_mapping(
            result, "structure_type_main", structure_type_main_map
        )

        # --- Inventory-level columns (may have _desc paired column from join) ---

        # bridge_functional_class
        if "bridge_functional_class_desc" in result.columns:
            # Use existing _desc column from inventory join as the label
            result["bridge_functional_class_label"] = result[
                "bridge_functional_class_desc"
            ]
            # Fill any NaN labels where code exists using our mapping
            needs_fill = (
                result["bridge_functional_class_label"].isna()
                & result.get("bridge_functional_class", pd.Series(dtype=str)).notna()
            )
            if "bridge_functional_class" in result.columns and needs_fill.any():
                fallback = (
                    result.loc[needs_fill, "bridge_functional_class"]
                    .astype(str)
                    .map(functional_class_map)
                )
                result.loc[needs_fill, "bridge_functional_class_label"] = fallback
            n_unique = result["bridge_functional_class_label"].dropna().nunique()
            logger.info(
                "Decoded 'bridge_functional_class' using _desc column: %d unique labels",
                n_unique,
            )
        else:
            result = _apply_mapping(
                result, "bridge_functional_class", functional_class_map
            )

        # bridge_material_type
        if "bridge_material_type_desc" in result.columns:
            result["bridge_material_type_label"] = result[
                "bridge_material_type_desc"
            ]
            needs_fill = (
                result["bridge_material_type_label"].isna()
                & result.get("bridge_material_type", pd.Series(dtype=str)).notna()
            )
            if "bridge_material_type" in result.columns and needs_fill.any():
                fallback = (
                    result.loc[needs_fill, "bridge_material_type"]
                    .astype(str)
                    .map(material_type_map)
                )
                result.loc[needs_fill, "bridge_material_type_label"] = fallback
            n_unique = result["bridge_material_type_label"].dropna().nunique()
            logger.info(
                "Decoded 'bridge_material_type' using _desc column: %d unique labels",
                n_unique,
            )
        else:
            result = _apply_mapping(result, "bridge_material_type", material_type_map)

        # bridge_structure_type
        if "bridge_structure_type_desc" in result.columns:
            result["bridge_structure_type_label"] = result[
                "bridge_structure_type_desc"
            ]
            needs_fill = (
                result["bridge_structure_type_label"].isna()
                & result.get("bridge_structure_type", pd.Series(dtype=str)).notna()
            )
            if "bridge_structure_type" in result.columns and needs_fill.any():
                fallback = (
                    result.loc[needs_fill, "bridge_structure_type"]
                    .astype(str)
                    .map(structure_design_map)
                )
                result.loc[needs_fill, "bridge_structure_type_label"] = fallback
            n_unique = result["bridge_structure_type_label"].dropna().nunique()
            logger.info(
                "Decoded 'bridge_structure_type' using _desc column: %d unique labels",
                n_unique,
            )
        else:
            result = _apply_mapping(
                result, "bridge_structure_type", structure_design_map
            )

        return result

    def validate_ratings(self, df: pd.DataFrame) -> pd.DataFrame:
        """Flag and handle condition ratings outside the valid 0-9 range.

        Applies the configured invalid_rating_strategy: flag, exclude, or impute.

        Condition rating columns checked:
        - deck_condition
        - superstructure_condition
        - substructure_condition
        - culvert_condition
        - lowest_applicable_rating

        A value is invalid if it is < 0 or > 9. NaN values are not considered
        invalid (they represent missing data handled by imputation).

        Args:
            df: DataFrame with condition rating columns.

        Returns:
            DataFrame with invalid ratings handled per config.
        """
        result = df.copy()
        strategy = self.config.invalid_rating_strategy

        rating_columns = [
            "deck_condition",
            "superstructure_condition",
            "substructure_condition",
            "culvert_condition",
            "lowest_applicable_rating",
        ]

        # Only check columns that exist in the DataFrame
        available_rating_cols = [c for c in rating_columns if c in result.columns]

        invalid_counts: dict[str, int] = {}

        # Build a per-column mask of invalid values (< 0 or > 9, excluding NaN)
        invalid_masks: dict[str, pd.Series] = {}
        for col in available_rating_cols:
            # NaN values are NOT invalid — only non-NaN values outside [0, 9]
            is_invalid = result[col].notna() & ((result[col] < 0) | (result[col] > 9))
            invalid_masks[col] = is_invalid
            n_invalid = int(is_invalid.sum())
            invalid_counts[col] = n_invalid

            if n_invalid > 0:
                logger.warning(
                    "Column '%s': %d values outside valid 0-9 range",
                    col,
                    n_invalid,
                )
            else:
                logger.debug("Column '%s': all values within valid 0-9 range", col)

        # Store invalid counts for quality reporting
        self._invalid_rating_counts = invalid_counts

        total_invalid = sum(invalid_counts.values())
        logger.info(
            "Rating validation: %d total invalid values across %d columns (strategy: %s)",
            total_invalid,
            sum(1 for v in invalid_counts.values() if v > 0),
            strategy,
        )

        if total_invalid == 0:
            # No invalid values — still add flag column if strategy is "flag"
            if strategy == "flag":
                result["has_invalid_rating"] = False
            return result

        # Apply the configured strategy
        if strategy == "flag":
            # Add boolean column marking rows with ANY invalid rating
            any_invalid = pd.Series(False, index=result.index)
            for col in available_rating_cols:
                any_invalid = any_invalid | invalid_masks[col]
            result["has_invalid_rating"] = any_invalid
            n_flagged = int(any_invalid.sum())
            logger.info(
                "Flag strategy: %d rows flagged with has_invalid_rating=True",
                n_flagged,
            )

        elif strategy == "exclude":
            # Remove rows that have ANY invalid rating
            any_invalid = pd.Series(False, index=result.index)
            for col in available_rating_cols:
                any_invalid = any_invalid | invalid_masks[col]
            n_excluded = int(any_invalid.sum())
            result = result[~any_invalid].reset_index(drop=True)
            logger.info(
                "Exclude strategy: removed %d rows with invalid ratings (%d rows remaining)",
                n_excluded,
                len(result),
            )

        elif strategy == "impute":
            # Replace invalid values with median of valid values in the same column
            for col in available_rating_cols:
                if invalid_counts[col] == 0:
                    continue
                # Compute median from valid (non-NaN, in-range) values only
                valid_mask = result[col].notna() & (result[col] >= 0) & (result[col] <= 9)
                valid_values = result.loc[valid_mask, col]
                if len(valid_values) > 0:
                    fill_value = valid_values.median()
                    result.loc[invalid_masks[col], col] = fill_value
                    logger.info(
                        "Impute strategy: replaced %d invalid values in '%s' with median=%.4f",
                        invalid_counts[col],
                        col,
                        fill_value,
                    )
                else:
                    logger.warning(
                        "Impute strategy: column '%s' has no valid values — cannot impute",
                        col,
                    )

        else:
            logger.warning(
                "Unknown invalid_rating_strategy '%s' — falling back to 'flag'",
                strategy,
            )
            any_invalid = pd.Series(False, index=result.index)
            for col in available_rating_cols:
                any_invalid = any_invalid | invalid_masks[col]
            result["has_invalid_rating"] = any_invalid

        return result

    def generate_quality_report(self, df: pd.DataFrame) -> DataQualityReport:
        """Produce a summary of data quality metrics.

        Reports missingness rates, invalid value counts, join match rate,
        culvert proportion, imputation decisions, observation and bridge counts.

        Uses cached values from join_inventory(), validate_ratings(), and
        handle_culverts() if they have been called. Falls back to sensible
        defaults (0.0 or empty dicts) when those methods have not yet run.

        Args:
            df: Cleaned DataFrame to report on.

        Returns:
            DataQualityReport with all quality metrics.
        """
        total_observations = len(df)

        # --- Missingness rates (proportion of NaN per column) ---
        missingness_rates: dict[str, float] = {}
        for col in df.columns:
            n_missing = int(df[col].isna().sum())
            missingness_rates[col] = n_missing / total_observations if total_observations > 0 else 0.0

        # --- Join match rate (set by join_inventory, default 0.0) ---
        join_match_rate: float = getattr(self, "_join_match_rate", 0.0)

        # --- Invalid rating counts (set by validate_ratings, default empty) ---
        invalid_value_counts: dict[str, int] = getattr(self, "_invalid_rating_counts", {})

        # --- Culvert proportion (set by handle_culverts, default 0.0) ---
        culvert_proportion: float = getattr(self, "_culvert_proportion", 0.0)

        # --- Imputation decisions: which strategy is configured per column ---
        imputation_decisions: dict[str, str] = {}
        strategy = self.config.imputation_strategy
        for col in self.config.numeric_columns_to_impute:
            imputation_decisions[col] = strategy

        # --- Total unique bridges ---
        join_key = self.config.join_key
        if join_key in df.columns:
            total_bridges = int(df[join_key].nunique())
        else:
            total_bridges = 0

        report = DataQualityReport(
            missingness_rates=missingness_rates,
            invalid_value_counts=invalid_value_counts,
            join_match_rate=join_match_rate,
            culvert_proportion=culvert_proportion,
            imputation_decisions=imputation_decisions,
            total_observations=total_observations,
            total_bridges=total_bridges,
        )

        # --- Log summary ---
        cols_with_missing = sum(1 for v in missingness_rates.values() if v > 0)
        total_invalid = sum(invalid_value_counts.values()) if invalid_value_counts else 0
        logger.info(
            "Data Quality Report: %d observations, %d unique bridges, "
            "%.1f%% join match rate, %.1f%% culverts, "
            "%d columns with missing data, %d total invalid ratings",
            total_observations,
            total_bridges,
            join_match_rate * 100,
            culvert_proportion * 100,
            cols_with_missing,
            total_invalid,
        )

        return report

    def clean(
        self,
        inspection_path: str,
        inventory_path: str,
        labels_path: str,
        test_path: str,
    ) -> CleanedDataBundle:
        """Execute the full cleaning pipeline.

        Orchestrates: load → join → handle culverts → impute → validate →
        decode categoricals → generate quality report.

        Splits cleaned data into train and test DataFrames by merging with
        labels and test observations respectively on inspection_observation_id.

        Saves outputs to outputs/artifacts/:
        - cleaned_train.parquet
        - cleaned_test.parquet
        - quality_report.json

        Args:
            inspection_path: Path to bridge_inspection_history.csv.
            inventory_path: Path to bridge_inventory.csv.
            labels_path: Path to bridge_training_labels.csv.
            test_path: Path to bridge_test_observations.csv.

        Returns:
            CleanedDataBundle with train/test DataFrames and quality report.
        """
        logger.info("=" * 60)
        logger.info("Starting full data cleaning pipeline")
        logger.info("=" * 60)

        # --- Step 1: Load raw data ---
        logger.info("Step 1/7: Loading raw data...")
        raw = self.load_raw_data(
            inspection_path=inspection_path,
            inventory_path=inventory_path,
            labels_path=labels_path,
            test_path=test_path,
        )
        logger.info(
            "Loaded: %d inspections, %d inventory, %d labels, %d test observations",
            len(raw.inspections),
            len(raw.inventory),
            len(raw.labels),
            len(raw.test_observations),
        )

        # --- Step 2: Join inventory ---
        logger.info("Step 2/7: Joining inspection history with inventory...")
        joined_df = self.join_inventory(raw.inspections, raw.inventory)
        logger.info("Joined DataFrame: %d rows, %d columns", *joined_df.shape)

        # --- Step 3: Handle culverts ---
        logger.info("Step 3/7: Handling culvert-type structures...")
        culvert_df = self.handle_culverts(joined_df)

        # --- Step 4: Impute missing values ---
        logger.info("Step 4/7: Imputing missing values...")
        imputed_df, imputation_report = self.impute_missing(culvert_df)
        logger.info(
            "Imputation report: strategy=%s, total imputed=%d",
            imputation_report.strategy_used,
            sum(imputation_report.imputed_counts.values()),
        )

        # --- Step 5: Validate ratings ---
        logger.info("Step 5/7: Validating condition ratings...")
        validated_df = self.validate_ratings(imputed_df)

        # --- Step 6: Decode categoricals ---
        logger.info("Step 6/7: Decoding categorical fields...")
        cleaned_df = self.decode_categoricals(validated_df)

        # --- Step 7: Generate quality report ---
        logger.info("Step 7/7: Generating data quality report...")
        quality_report = self.generate_quality_report(cleaned_df)

        # --- Split into train and test ---
        logger.info("Splitting cleaned data into train and test sets...")

        # Training: merge cleaned inspections with labels on inspection_observation_id
        train_df = cleaned_df.merge(
            raw.labels,
            on="inspection_observation_id",
            how="inner",
        )
        logger.info(
            "Training set: %d rows (%d matched from %d labels)",
            len(train_df),
            len(train_df),
            len(raw.labels),
        )

        # Test: merge cleaned inspections with test observations on inspection_observation_id
        # Keep only columns from cleaned_df plus any extra metadata from test_observations
        test_obs_cols = [
            c for c in raw.test_observations.columns if c != "inspection_observation_id"
        ]
        # Avoid duplicate columns by checking what's already in cleaned_df
        test_extra_cols = [
            c for c in test_obs_cols if c not in cleaned_df.columns
        ]
        test_merge_cols = ["inspection_observation_id"] + test_extra_cols

        test_df = cleaned_df.merge(
            raw.test_observations[test_merge_cols],
            on="inspection_observation_id",
            how="inner",
        )
        logger.info(
            "Test set: %d rows (%d matched from %d test observations)",
            len(test_df),
            len(test_df),
            len(raw.test_observations),
        )

        # --- Save outputs to artifacts ---
        artifacts_dir = Path("outputs/artifacts")
        artifacts_dir.mkdir(parents=True, exist_ok=True)

        train_path = artifacts_dir / "cleaned_train.parquet"
        test_parquet_path = artifacts_dir / "cleaned_test.parquet"
        report_path = artifacts_dir / "quality_report.json"

        logger.info("Saving cleaned training data to %s", train_path)
        train_df.to_parquet(train_path, index=False)

        logger.info("Saving cleaned test data to %s", test_parquet_path)
        test_df.to_parquet(test_parquet_path, index=False)

        logger.info("Saving quality report to %s", report_path)
        report_dict = asdict(quality_report)
        with open(report_path, "w") as f:
            json.dump(report_dict, f, indent=2, default=str)

        logger.info("=" * 60)
        logger.info(
            "Cleaning pipeline complete: %d train rows, %d test rows saved",
            len(train_df),
            len(test_df),
        )
        logger.info("=" * 60)

        return CleanedDataBundle(
            train_df=train_df,
            test_df=test_df,
            quality_report=quality_report,
        )


# =============================================================================
# CLI Entry Point
# =============================================================================


def _build_arg_parser() -> "argparse.ArgumentParser":
    """Build the argument parser for the data cleaning CLI."""
    import argparse

    parser = argparse.ArgumentParser(
        prog="python -m src.data_cleaner",
        description=(
            "Run the bridge inspection data cleaning pipeline. "
            "Loads raw CSVs, cleans and imputes values, validates ratings, "
            "decodes categoricals, and saves cleaned Parquet artifacts."
        ),
    )
    parser.add_argument(
        "--inspections",
        type=str,
        default="bridge_track/bridge_inspection_history.csv",
        help="Path to bridge inspection history CSV (default: bridge_track/bridge_inspection_history.csv)",
    )
    parser.add_argument(
        "--inventory",
        type=str,
        default="bridge_track/bridge_inventory.csv",
        help="Path to bridge inventory CSV (default: bridge_track/bridge_inventory.csv)",
    )
    parser.add_argument(
        "--labels",
        type=str,
        default="bridge_track/bridge_training_labels.csv",
        help="Path to bridge training labels CSV (default: bridge_track/bridge_training_labels.csv)",
    )
    parser.add_argument(
        "--test",
        type=str,
        default="bridge_track/bridge_test_observations.csv",
        help="Path to bridge test observations CSV (default: bridge_track/bridge_test_observations.csv)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/cleaning.yaml",
        help="Path to cleaning configuration YAML (default: configs/cleaning.yaml)",
    )
    return parser


def main() -> None:
    """CLI entry point for the data cleaning pipeline."""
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

    # Load cleaning configuration from YAML
    config_path = Path(args.config)
    if config_path.exists():
        logger.info("Loading cleaning config from %s", config_path)
        config = CleaningConfig.from_yaml(config_path)
    else:
        logger.warning(
            "Config file '%s' not found — using default CleaningConfig", config_path
        )
        config = CleaningConfig()

    # Instantiate cleaner and run pipeline
    cleaner = DataCleaner(config)
    result = cleaner.clean(
        inspection_path=args.inspections,
        inventory_path=args.inventory,
        labels_path=args.labels,
        test_path=args.test,
    )

    # Print summary of results
    report = result.quality_report
    print("\n" + "=" * 60)
    print("DATA CLEANING SUMMARY")
    print("=" * 60)
    print(f"  Total observations processed: {report.total_observations}")
    print(f"  Total unique bridges:         {report.total_bridges}")
    print(f"  Join match rate:              {report.join_match_rate:.1%}")
    print(f"  Culvert proportion:           {report.culvert_proportion:.1%}")
    print(f"  Training rows:                {len(result.train_df)}")
    print(f"  Test rows:                    {len(result.test_df)}")

    # Missingness summary (only columns with > 0% missing)
    cols_with_missing = {
        k: v for k, v in report.missingness_rates.items() if v > 0
    }
    if cols_with_missing:
        print(f"\n  Columns with remaining missing data ({len(cols_with_missing)}):")
        for col, rate in sorted(cols_with_missing.items(), key=lambda x: -x[1])[:10]:
            print(f"    {col:40s} {rate:.1%}")
        if len(cols_with_missing) > 10:
            print(f"    ... and {len(cols_with_missing) - 10} more columns")

    # Invalid rating summary
    total_invalid = sum(report.invalid_value_counts.values()) if report.invalid_value_counts else 0
    if total_invalid > 0:
        print(f"\n  Invalid ratings detected: {total_invalid}")
        for col, count in report.invalid_value_counts.items():
            if count > 0:
                print(f"    {col:40s} {count}")

    print("\n  Outputs saved to: outputs/artifacts/")
    print("    - cleaned_train.parquet")
    print("    - cleaned_test.parquet")
    print("    - quality_report.json")
    print("=" * 60)


if __name__ == "__main__":
    main()
