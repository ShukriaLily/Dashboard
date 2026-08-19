"""Pavement data loader module.

Handles ingestion of raw HPMS pavement history, training labels, test
observations, and column-level dashboard diagnostics for the pavement
predictive maintenance pipeline.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import yaml

logger = logging.getLogger(__name__)

# D13 derivation source columns — DROP columns that downstream modules may
# read as feature derivation sources, per design Decision D13.
_DERIVATION_SOURCE_COLUMNS: list[str] = [
    "iri",
    "aadt",
    "aadt_single_unit",
    "aadt_combination",
    "measurement_sequence",
    "months_since_previous_measurement",
    "year_last_construction",
    "year_last_improvement",
]


# =============================================================================
# Configuration & Data Structures
# =============================================================================


@dataclass
class PavementLoadConfig:
    """Configuration for the pavement data loading pipeline.

    Loaded from configs/pavement.yaml.
    """

    history_path: str = "pavement_track/hpms_pavement_history_2021_2024.csv"
    labels_path: str = "pavement_track/pavement_training_labels.csv"
    test_path: str = "pavement_track/pavement_test_observations.csv"
    diagnostics_path: str = "pavement_dashboard_diagnostics.csv"
    schema_path: str = "pavement_dashboard_schema.json"
    expected_history_rows: int = 135_234
    expected_history_columns: int = 27
    expected_labeled_rows: int = 7_836
    expected_test_rows: int = 45_126
    output_parquet: str = "outputs/artifacts/pavement_clean.parquet"
    column_manifest: str = "outputs/reports/pavement_column_manifest.json"

    @classmethod
    def from_yaml(cls, path: str | Path) -> PavementLoadConfig:
        """Load configuration from a YAML file."""
        with open(path) as f:
            raw = yaml.safe_load(f)
        return cls(**{k: v for k, v in raw.items() if k in cls.__dataclass_fields__})


@dataclass
class ColumnDecision:
    """Column-level dashboard diagnostic decision.

    Each entry records a column name, its dashboard display decision (KEEP or
    DROP), its functional role, and whether it is retained in the loaded table.
    """

    column: str
    dashboard_decision: str
    role: str
    retained: bool


@dataclass
class PavementLoadReport:
    """Verification and column-governance report.

    Written to ``outputs/reports/pavement_column_manifest.json``.
    Satisfies R1.4, R1.8.
    """

    history_rows: int
    history_columns: int
    labeled_rows: int
    test_rows: int
    unlabeled_rows: int
    duplicate_observation_ids: int
    retained_columns: list[ColumnDecision] = field(default_factory=list)
    dropped_columns: list[ColumnDecision] = field(default_factory=list)
    derivation_source_columns: list[str] = field(default_factory=list)
    verification_passed: bool = True
    verification_failures: list[str] = field(default_factory=list)


# =============================================================================
# Dtype Specifications
# =============================================================================

# Columns that must be read as string dtype to preserve identifier fidelity
# through to the submission file and to handle mixed types in source.
_STRING_DTYPE_COLUMNS: dict[str, str] = {
    "pavement_observation_id": "string",
    "challenge_segment_id": "string",
    "iri_value_type": "string",
}


# =============================================================================
# PavementLoader
# =============================================================================


class PavementLoader:
    """Loads and reads pavement data files.

    Follows the dataclass-config pattern from ``src/data_cleaner.py``:
    instantiate with a :class:`PavementLoadConfig`, then call reader methods
    to retrieve DataFrames.
    """

    def __init__(self, config: PavementLoadConfig) -> None:
        self.config = config

    # ------------------------------------------------------------------
    # Reader methods
    # ------------------------------------------------------------------

    def read_history(self) -> pd.DataFrame:
        """Read the full pavement history CSV.

        Returns all 135,234 rows and all 27 columns before any column
        selection. ``iri_value_type``, ``pavement_observation_id``, and
        ``challenge_segment_id`` are read as ``string`` dtype.

        Returns
        -------
        pd.DataFrame
            Shape ``(135234, 27)`` when the source file is unmodified.
        """
        logger.info("Reading pavement history from %s", self.config.history_path)
        df = pd.read_csv(
            self.config.history_path,
            dtype=_STRING_DTYPE_COLUMNS,
        )
        logger.info(
            "Pavement history loaded: %d rows, %d columns",
            len(df),
            len(df.columns),
        )
        return df

    def read_labels(self) -> pd.DataFrame:
        """Read the pavement training labels CSV.

        Returns
        -------
        pd.DataFrame
            One row per labeled observation with columns:
            ``pavement_observation_id``, ``next_iri``, ``next_iri_class``,
            ``iri_change``, ``iri_increase_ge_10``, ``iri_class_worsened``,
            ``months_to_next_measurement``.
        """
        logger.info("Reading pavement labels from %s", self.config.labels_path)
        df = pd.read_csv(
            self.config.labels_path,
            dtype={"pavement_observation_id": "string"},
        )
        logger.info("Pavement labels loaded: %d rows", len(df))
        return df

    def read_test_observations(self) -> pd.DataFrame:
        """Read the pavement test observations CSV.

        Returns
        -------
        pd.DataFrame
            One row per test observation with columns:
            ``pavement_observation_id``, ``challenge_segment_id``,
            ``measurement_sequence``, ``months_since_previous_measurement``,
            ``required_prediction``.
        """
        logger.info(
            "Reading pavement test observations from %s", self.config.test_path
        )
        df = pd.read_csv(
            self.config.test_path,
            dtype={
                "pavement_observation_id": "string",
                "challenge_segment_id": "string",
            },
        )
        logger.info("Pavement test observations loaded: %d rows", len(df))
        return df

    def read_column_decisions(self) -> list[ColumnDecision]:
        """Parse the pavement dashboard diagnostics CSV.

        Reads retention decisions from the diagnostics file rather than
        recomputing them. A column is considered retained when its
        ``dashboard_decision`` is ``"KEEP"``.

        Returns
        -------
        list[ColumnDecision]
            One :class:`ColumnDecision` per row in the diagnostics file.
        """
        logger.info(
            "Reading column decisions from %s", self.config.diagnostics_path
        )
        decisions: list[ColumnDecision] = []
        with open(self.config.diagnostics_path, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                decisions.append(
                    ColumnDecision(
                        column=row["column"],
                        dashboard_decision=row["dashboard_decision"],
                        role=row["role"],
                        retained=row["dashboard_decision"] == "KEEP",
                    )
                )
        logger.info("Column decisions loaded: %d entries", len(decisions))
        return decisions

    # ------------------------------------------------------------------
    # Join, verify, and load
    # ------------------------------------------------------------------

    def join_labels(
        self, history: pd.DataFrame, labels: pd.DataFrame
    ) -> pd.DataFrame:
        """Left join history to labels on ``pavement_observation_id``.

        Retains every history row. Adds ``is_labeled: bool`` marking rows
        that have a matching label.

        Parameters
        ----------
        history : pd.DataFrame
            The full pavement history (135,234 rows).
        labels : pd.DataFrame
            The training labels (7,836 rows).

        Returns
        -------
        pd.DataFrame
            Joined table with all history columns plus label columns plus
            ``is_labeled``.
        """
        # Identify label columns that are NOT the join key
        label_cols = [c for c in labels.columns if c != "pavement_observation_id"]

        df = history.merge(labels, on="pavement_observation_id", how="left")
        df["is_labeled"] = df["next_iri"].notna()
        logger.info(
            "Label join complete: %d rows, %d labeled",
            len(df),
            df["is_labeled"].sum(),
        )
        return df

    def verify(self, df: pd.DataFrame) -> PavementLoadReport:
        """Verify loaded table against expected counts.

        Asserts:
        - Exactly 135,234 rows (expected_history_rows).
        - Every ``pavement_observation_id`` occurs exactly once.
        - Exactly 7,836 rows carry a ``next_iri`` label.

        Each failure states the measured and expected value.

        Parameters
        ----------
        df : pd.DataFrame
            The joined pavement table.

        Returns
        -------
        PavementLoadReport
            Populated report including verification outcome.
        """
        failures: list[str] = []

        # Check row count
        measured_rows = len(df)
        expected_rows = self.config.expected_history_rows
        if measured_rows != expected_rows:
            failures.append(
                f"history_rows: measured {measured_rows}, expected {expected_rows}"
            )

        # Check identifier uniqueness
        dup_count = int(df["pavement_observation_id"].duplicated().sum())
        if dup_count > 0:
            failures.append(
                f"duplicate_observation_ids: measured {dup_count}, expected 0"
            )

        # Check labeled row count
        labeled_rows = int(df["next_iri"].notna().sum())
        expected_labeled = self.config.expected_labeled_rows
        if labeled_rows != expected_labeled:
            failures.append(
                f"labeled_rows: measured {labeled_rows}, expected {expected_labeled}"
            )

        # Read column decisions for the report
        decisions = self.read_column_decisions()
        retained = [d for d in decisions if d.retained]
        dropped = [d for d in decisions if not d.retained]

        # Read test observations row count
        test_df = self.read_test_observations()
        test_rows = len(test_df)

        report = PavementLoadReport(
            history_rows=measured_rows,
            history_columns=self.config.expected_history_columns,
            labeled_rows=labeled_rows,
            test_rows=test_rows,
            unlabeled_rows=measured_rows - labeled_rows,
            duplicate_observation_ids=dup_count,
            retained_columns=retained,
            dropped_columns=dropped,
            derivation_source_columns=list(_DERIVATION_SOURCE_COLUMNS),
            verification_passed=len(failures) == 0,
            verification_failures=failures,
        )
        return report

    def load(self) -> tuple[pd.DataFrame, PavementLoadReport]:
        """Execute the full loading pipeline.

        1. Reads history, labels, and test observations.
        2. Joins labels to history.
        3. Verifies the joined table.
        4. Writes ``pavement_clean.parquet`` and column manifest JSON.
        5. Raises ``SystemExit(1)`` on verification failure.

        Returns
        -------
        tuple[pd.DataFrame, PavementLoadReport]
            The joined table and the verification report.
        """
        history = self.read_history()
        labels = self.read_labels()
        df = self.join_labels(history, labels)

        report = self.verify(df)

        # Ensure output directories exist
        output_parquet = Path(self.config.output_parquet)
        output_parquet.parent.mkdir(parents=True, exist_ok=True)

        manifest_path = Path(self.config.column_manifest)
        manifest_path.parent.mkdir(parents=True, exist_ok=True)

        # Write the full joined table to parquet
        df.to_parquet(output_parquet, index=False)
        logger.info("Wrote parquet: %s (%d rows)", output_parquet, len(df))

        # Write the column manifest JSON
        manifest_data = {
            "history_rows": report.history_rows,
            "history_columns": report.history_columns,
            "labeled_rows": report.labeled_rows,
            "test_rows": report.test_rows,
            "unlabeled_rows": report.unlabeled_rows,
            "duplicate_observation_ids": report.duplicate_observation_ids,
            "retained_columns": [
                {
                    "column": d.column,
                    "dashboard_decision": d.dashboard_decision,
                    "role": d.role,
                    "retained": d.retained,
                }
                for d in report.retained_columns
            ],
            "dropped_columns": [
                {
                    "column": d.column,
                    "dashboard_decision": d.dashboard_decision,
                    "role": d.role,
                    "retained": d.retained,
                }
                for d in report.dropped_columns
            ],
            "derivation_source_columns": report.derivation_source_columns,
            "verification_passed": report.verification_passed,
            "verification_failures": report.verification_failures,
        }
        with open(manifest_path, "w") as f:
            json.dump(manifest_data, f, indent=2)
        logger.info("Wrote manifest: %s", manifest_path)

        # Exit non-zero on verification failure
        if not report.verification_passed:
            failure_text = "; ".join(report.verification_failures)
            logger.error("Verification FAILED: %s", failure_text)
            raise SystemExit(1)

        logger.info("Pavement load complete — verification passed.")
        return df, report


# =============================================================================
# CLI Entry Point
# =============================================================================


def main() -> None:
    """CLI entry point: ``python -m src.pavement.data_loader``.

    Usage
    -----
    python -m src.pavement.data_loader [--config configs/pavement.yaml]
    """
    parser = argparse.ArgumentParser(
        description="Load, join, and verify pavement data."
    )
    parser.add_argument(
        "--config",
        default="configs/pavement.yaml",
        help="Path to pavement config YAML (default: configs/pavement.yaml)",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )

    config = PavementLoadConfig.from_yaml(args.config)
    loader = PavementLoader(config)
    loader.load()


if __name__ == "__main__":
    main()
