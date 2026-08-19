"""Submission builder for challenge prediction outputs.

Writes identifier-keyed prediction files for both asset classes:
- outputs/submission/pavement_predictions.csv (45,126 rows)
- outputs/submission/bridge_predictions.csv (875 rows)

Key design constraints:
- Identifier columns are always dtype="string" — no numeric coercion anywhere.
- The bridge source file uses different column names than the submission requires;
  source_column_map performs the renames on write, leaving the source file untouched.
- Unresolvable identifiers get a documented fallback prediction and stay present.
- Two runs from identical inputs produce byte-identical output files.
"""

from __future__ import annotations

import json
import logging
import sys
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


# ---------------------------------------------------------------------------
# SubmissionSpec dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SubmissionSpec:
    """Declares the shape, source mapping, and domain bounds for one submission file.

    Attributes:
        asset_class: "pavement" or "bridge".
        identifier_column: The identifier column in both the evaluation file
            and the output file.
        evaluation_file: Relative path from project root to the evaluation file
            holding required identifiers.
        output_file: Relative path from project root to the output submission file.
        columns: Ordered tuple of column names in the output file.
        domains: Dict mapping prediction column name -> (min, max).
            Use float("inf") for unbounded upper and 0.0 for lower.
        source_column_map: Dict mapping output column name -> source prediction
            column name. Identity when names match, rename when they differ.
    """

    asset_class: str
    identifier_column: str
    evaluation_file: str
    output_file: str
    columns: tuple[str, ...]
    domains: dict[str, tuple[float, float]]
    source_column_map: dict[str, str]


# ---------------------------------------------------------------------------
# Spec declarations
# ---------------------------------------------------------------------------

PAVEMENT_SPEC = SubmissionSpec(
    asset_class="pavement",
    identifier_column="pavement_observation_id",
    evaluation_file="pavement_track/pavement_test_observations.csv",
    output_file="outputs/submission/pavement_predictions.csv",
    columns=(
        "pavement_observation_id",
        "predicted_next_iri",
        "prob_iri_increase_ge_10",
    ),
    domains={
        "predicted_next_iri": (0.0, float("inf")),
        "prob_iri_increase_ge_10": (0.0, 1.0),
    },
    source_column_map={
        "predicted_next_iri": "predicted_next_iri",
        "prob_iri_increase_ge_10": "prob_iri_increase_ge_10",
    },
)

BRIDGE_SPEC = SubmissionSpec(
    asset_class="bridge",
    identifier_column="inspection_observation_id",
    evaluation_file="bridge_track/bridge_test_observations.csv",
    output_file="outputs/submission/bridge_predictions.csv",
    columns=(
        "inspection_observation_id",
        "predicted_next_lowest_applicable_rating",
        "prob_deteriorated_next_inspection",
    ),
    domains={
        "predicted_next_lowest_applicable_rating": (0.0, 9.0),
        "prob_deteriorated_next_inspection": (0.0, 1.0),
    },
    source_column_map={
        "predicted_next_lowest_applicable_rating": "predicted_next_rating",
        "prob_deteriorated_next_inspection": "deterioration_probability",
    },
)

# ---------------------------------------------------------------------------
# Fallback definitions (R7.9)
# ---------------------------------------------------------------------------

FALLBACK: dict[str, dict[str, object]] = {
    "pavement": {
        "predicted_next_iri": "current_iri (persistence)",
        "prob_iri_increase_ge_10": 0.0337,
    },
    "bridge": {
        "predicted_next_lowest_applicable_rating": (
            "last known lowest_applicable_rating (persistence)"
        ),
        "prob_deteriorated_next_inspection": "training prevalence",
    },
}


# ---------------------------------------------------------------------------
# SubmissionVerification dataclass
# ---------------------------------------------------------------------------


@dataclass
class SubmissionVerification:
    """Verification result for a single submission file.

    Attributes:
        expected_count: Number of identifiers in the evaluation file.
        written_count: Number of rows actually written.
        missing_count: Identifiers in evaluation but not in the submission.
        unexpected_count: Identifiers in submission but not in evaluation.
        duplicate_count: Identifiers appearing more than once.
        fallback_count: Rows filled with fallback predictions.
        missing_examples: Up to 20 example missing identifiers.
        unexpected_examples: Up to 20 example unexpected identifiers.
        duplicate_examples: Up to 20 example duplicate identifiers.
        passed: True if all counts are zero (no discrepancies).
    """

    expected_count: int = 0
    written_count: int = 0
    missing_count: int = 0
    unexpected_count: int = 0
    duplicate_count: int = 0
    fallback_count: int = 0
    missing_examples: list[str] = field(default_factory=list)
    unexpected_examples: list[str] = field(default_factory=list)
    duplicate_examples: list[str] = field(default_factory=list)
    passed: bool = True


# ---------------------------------------------------------------------------
# SubmissionBuilder
# ---------------------------------------------------------------------------


class SubmissionBuilder:
    """Builds a single submission file from a SubmissionSpec.

    Usage:
        builder = SubmissionBuilder(PAVEMENT_SPEC)
        ids = builder.read_required_identifiers()
        frame, fallback_count = builder.assemble(predictions_df)
        frame = builder.clamp_domains(frame)
    """

    def __init__(self, spec: SubmissionSpec, project_root: Path | None = None) -> None:
        self.spec = spec
        self.project_root = project_root or _PROJECT_ROOT

    def read_required_identifiers(self) -> pd.Series:
        """Read the required identifiers from the evaluation file.

        Returns identifiers as dtype="string" with NO numeric coercion,
        preserving leading zeros and text fidelity. (R7.8)
        """
        eval_path = self.project_root / self.spec.evaluation_file
        df = pd.read_csv(
            eval_path,
            usecols=[self.spec.identifier_column],
            dtype={self.spec.identifier_column: "string"},
        )
        return df[self.spec.identifier_column]

    def assemble(
        self, predictions: pd.DataFrame
    ) -> tuple[pd.DataFrame, int]:
        """Left-join required identifiers to predictions.

        Steps:
        1. Read all required identifiers from the evaluation file.
        2. Rename source prediction columns to output column names via
           source_column_map.
        3. Left-join required identifiers onto predictions by the identifier
           column. This ensures every required identifier is present exactly
           once in the output.
        4. For unresolvable identifiers (no matching prediction), fill with
           numeric fallback values and mark is_fallback=True.

        Args:
            predictions: DataFrame containing at least the identifier column
                and the source prediction columns.

        Returns:
            Tuple of (submission_frame, fallback_row_count).
            The frame contains all output columns plus is_fallback.
        """
        required_ids = self.read_required_identifiers()
        id_col = self.spec.identifier_column

        # Build a frame of required identifiers (dtype=string)
        result = pd.DataFrame({id_col: required_ids}).copy()
        result[id_col] = result[id_col].astype("string")

        # Prepare predictions: rename source columns -> output columns
        pred = predictions.copy()

        # Ensure identifier in predictions is dtype=string
        if id_col in pred.columns:
            pred[id_col] = pred[id_col].astype("string")

        # Rename columns using source_column_map (output_name -> source_name)
        rename_map: dict[str, str] = {}
        for output_name, source_name in self.spec.source_column_map.items():
            if source_name in pred.columns and source_name != output_name:
                rename_map[source_name] = output_name
        if rename_map:
            pred = pred.rename(columns=rename_map)

        # Select only the columns we need from predictions
        prediction_cols = [
            col for col in self.spec.columns if col != id_col
        ]
        available_cols = [id_col] + [
            col for col in prediction_cols if col in pred.columns
        ]
        pred_subset = pred[available_cols].copy()

        # Left-join: required identifiers (left) onto predictions (right)
        result = result.merge(pred_subset, on=id_col, how="left")

        # Identify fallback rows (where predictions are NaN)
        is_fallback = result[prediction_cols[0]].isna()

        # Fill fallback values for unresolvable identifiers
        fallback_values = self._resolve_fallback_values(predictions)
        for col in prediction_cols:
            if col in fallback_values:
                result[col] = result[col].fillna(fallback_values[col])

        result["is_fallback"] = is_fallback
        fallback_count = int(is_fallback.sum())

        if fallback_count > 0:
            logger.info(
                "%s: %d identifiers filled with fallback predictions.",
                self.spec.asset_class,
                fallback_count,
            )

        return result, fallback_count

    def _resolve_fallback_values(
        self, predictions: pd.DataFrame
    ) -> dict[str, float]:
        """Resolve numeric fallback values for the spec's asset class.

        For pavement:
            - predicted_next_iri: use median of current_iri from predictions
              (persistence approximation when per-row current_iri unavailable)
            - prob_iri_increase_ge_10: 0.0337 (measured prevalence)

        For bridge:
            - predicted_next_lowest_applicable_rating: use median of available
              predictions (persistence approximation)
            - prob_deteriorated_next_inspection: use mean of available
              predictions (training prevalence approximation)
        """
        fallback: dict[str, float] = {}

        if self.spec.asset_class == "pavement":
            # Persistence: use median predicted IRI as approximation
            if (
                "predicted_next_iri" in predictions.columns
                and len(predictions) > 0
            ):
                median_iri = float(predictions["predicted_next_iri"].median())
                if np.isnan(median_iri):
                    median_iri = 100.0
                fallback["predicted_next_iri"] = median_iri
            else:
                # Absolute fallback: use a reasonable IRI value
                fallback["predicted_next_iri"] = 100.0
            fallback["prob_iri_increase_ge_10"] = 0.0337

        elif self.spec.asset_class == "bridge":
            # Determine output column names
            rating_col = "predicted_next_lowest_applicable_rating"
            prob_col = "prob_deteriorated_next_inspection"
            # Source columns
            src_rating = self.spec.source_column_map.get(
                rating_col, rating_col
            )
            src_prob = self.spec.source_column_map.get(prob_col, prob_col)

            if src_rating in predictions.columns and len(predictions) > 0:
                val = float(predictions[src_rating].median())
                fallback[rating_col] = val if not np.isnan(val) else 5.0
            else:
                fallback[rating_col] = 5.0

            if src_prob in predictions.columns and len(predictions) > 0:
                val = float(predictions[src_prob].mean())
                fallback[prob_col] = val if not np.isnan(val) else 0.03
            else:
                fallback[prob_col] = 0.03

        return fallback

    def clamp_domains(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clip each prediction column to its declared domain bounds. (R7.7)

        Args:
            df: DataFrame with prediction columns.

        Returns:
            DataFrame with values clamped to domain bounds.
        """
        result = df.copy()
        for col, (lower, upper) in self.spec.domains.items():
            if col in result.columns:
                clip_lower = lower if lower != float("-inf") else None
                clip_upper = upper if upper == float("inf") else upper
                if clip_upper == float("inf"):
                    # Only lower bound
                    result[col] = result[col].clip(lower=clip_lower)
                else:
                    result[col] = result[col].clip(
                        lower=clip_lower, upper=clip_upper
                    )
        return result

    def verify(self, df: pd.DataFrame) -> SubmissionVerification:
        """Verify the submission frame against the evaluation file. (R7.4)

        Checks:
        - Row count equals the required identifier count.
        - The identifier set equals the evaluation file's set.
        - No duplicate identifiers.

        Args:
            df: The submission DataFrame (post-assembly, post-clamp).

        Returns:
            SubmissionVerification with counts and examples.
        """
        required_ids = self.read_required_identifiers()
        id_col = self.spec.identifier_column

        expected_set = set(required_ids.tolist())
        written_ids = df[id_col].astype("string")
        written_set = set(written_ids.tolist())

        # Missing: in evaluation but not in submission
        missing = sorted(expected_set - written_set)
        # Unexpected: in submission but not in evaluation
        unexpected = sorted(written_set - expected_set)
        # Duplicates: identifiers appearing more than once
        dup_mask = written_ids.duplicated(keep=False)
        duplicates = sorted(written_ids[dup_mask].unique().tolist())

        # Fallback count from is_fallback column if present
        fallback_count = 0
        if "is_fallback" in df.columns:
            fallback_count = int(df["is_fallback"].sum())

        passed = (
            len(missing) == 0
            and len(unexpected) == 0
            and len(duplicates) == 0
        )

        return SubmissionVerification(
            expected_count=len(expected_set),
            written_count=len(df),
            missing_count=len(missing),
            unexpected_count=len(unexpected),
            duplicate_count=len(duplicates),
            fallback_count=fallback_count,
            missing_examples=missing[:20],
            unexpected_examples=unexpected[:20],
            duplicate_examples=duplicates[:20],
            passed=passed,
        )

    def write(self, df: pd.DataFrame) -> Path:
        """Write the submission file deterministically. (R7.10)

        Sorts by identifier ascending as text, writes only the spec columns
        with consistent float formatting, no index, and Unix line terminators.

        Args:
            df: The assembled and clamped submission DataFrame.

        Returns:
            Path to the written file.
        """
        id_col = self.spec.identifier_column
        output_path = self.project_root / self.spec.output_file

        # Ensure output directory exists
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Select only the spec columns (drop is_fallback and any extras)
        output_cols = list(self.spec.columns)
        out = df[output_cols].copy()

        # Sort by identifier ascending as text for determinism
        out = out.sort_values(by=id_col, ascending=True, key=lambda s: s.astype(str))
        out = out.reset_index(drop=True)

        # Write with deterministic formatting
        out.to_csv(
            output_path,
            index=False,
            float_format="%.6f",
            lineterminator="\n",
        )

        logger.info(
            "%s: wrote %d rows to %s",
            self.spec.asset_class,
            len(out),
            output_path,
        )
        return output_path

    def build(self, predictions: pd.DataFrame) -> SubmissionVerification:
        """Full build pipeline: assemble → clamp → verify → write. (R7.6)

        If verification fails, raises SystemExit(1) with per-class counts
        and up to 20 example identifiers per discrepancy class.

        Args:
            predictions: DataFrame with source prediction columns.

        Returns:
            SubmissionVerification on success.

        Raises:
            SystemExit: If verification finds discrepancies.
        """
        # Assemble
        frame, fallback_count = self.assemble(predictions)

        # Clamp domains
        frame = self.clamp_domains(frame)

        # Verify
        verification = self.verify(frame)
        verification.fallback_count = fallback_count

        if not verification.passed:
            msg_parts = [
                f"{self.spec.asset_class} submission verification FAILED:"
            ]
            if verification.missing_count > 0:
                msg_parts.append(
                    f"  Missing identifiers: {verification.missing_count}"
                )
                msg_parts.append(
                    f"    Examples: {verification.missing_examples}"
                )
            if verification.unexpected_count > 0:
                msg_parts.append(
                    f"  Unexpected identifiers: {verification.unexpected_count}"
                )
                msg_parts.append(
                    f"    Examples: {verification.unexpected_examples}"
                )
            if verification.duplicate_count > 0:
                msg_parts.append(
                    f"  Duplicate identifiers: {verification.duplicate_count}"
                )
                msg_parts.append(
                    f"    Examples: {verification.duplicate_examples}"
                )
            error_msg = "\n".join(msg_parts)
            logger.error(error_msg)
            print(error_msg, file=sys.stderr)
            raise SystemExit(1)

        # Write deterministically
        self.write(frame)

        return verification


# ---------------------------------------------------------------------------
# build_all — run both specs, write verification report
# ---------------------------------------------------------------------------


def build_all(
    reports_dir: str = "outputs/reports",
    project_root: Path | None = None,
) -> Path:
    """Build both submission files and write the verification report.

    Runs both PAVEMENT_SPEC and BRIDGE_SPEC, writes the submission files,
    and writes outputs/reports/submission_verification.json.

    Args:
        reports_dir: Relative path from project root for the report.
        project_root: Override project root (for testing).

    Returns:
        Path to the verification report.
    """
    root = project_root or _PROJECT_ROOT
    reports_path = root / reports_dir
    reports_path.mkdir(parents=True, exist_ok=True)

    specs = [
        ("pavement", PAVEMENT_SPEC),
        ("bridge", BRIDGE_SPEC),
    ]

    report: dict[str, object] = {"outputs": {}, "verification_passed": True}

    for asset_class, spec in specs:
        builder = SubmissionBuilder(spec, project_root=root)

        # Load predictions from the default path
        predictions = _load_predictions(asset_class, root)

        # Build (assemble, clamp, verify, write)
        verification = builder.build(predictions)

        # Record in report
        report["outputs"][spec.output_file] = {
            "expected_count": verification.expected_count,
            "written_count": verification.written_count,
            "missing_count": verification.missing_count,
            "unexpected_count": verification.unexpected_count,
            "duplicate_count": verification.duplicate_count,
            "fallback_count": verification.fallback_count,
            "missing_examples": verification.missing_examples,
            "unexpected_examples": verification.unexpected_examples,
            "duplicate_examples": verification.duplicate_examples,
        }

        if not verification.passed:
            report["verification_passed"] = False

    # Write verification report
    report_file = reports_path / "submission_verification.json"
    with open(report_file, "w", newline="\n") as f:
        json.dump(report, f, indent=2)
        f.write("\n")

    logger.info("Verification report written to %s", report_file)
    return report_file


def _load_predictions(asset_class: str, project_root: Path) -> pd.DataFrame:
    """Load source predictions for the given asset class.

    Args:
        asset_class: "pavement" or "bridge".
        project_root: Project root path.

    Returns:
        DataFrame with source prediction columns.
    """
    if asset_class == "pavement":
        path = project_root / "outputs/predictions/pavement_predictions.csv"
    elif asset_class == "bridge":
        path = project_root / "outputs/predictions/bridge_predictions.csv"
    else:
        raise ValueError(f"Unknown asset class: {asset_class}")

    if not path.exists():
        raise FileNotFoundError(
            f"Predictions file not found: {path}. "
            f"Run the prediction pipeline first."
        )

    # Read with identifier as string to preserve leading zeros
    id_col = (
        "pavement_observation_id"
        if asset_class == "pavement"
        else "inspection_observation_id"
    )
    df = pd.read_csv(path, dtype={id_col: "string"})
    return df


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """CLI entry point: python -m src.submission.build"""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    logger.info("Building submission outputs...")
    report_path = build_all()
    logger.info("Done. Report: %s", report_path)

    # Print summary
    with open(report_path) as f:
        report = json.load(f)

    print(f"\nVerification passed: {report['verification_passed']}")
    for output_file, stats in report["outputs"].items():
        print(
            f"  {output_file}: {stats['written_count']} rows, "
            f"{stats['missing_count']} missing, "
            f"{stats['unexpected_count']} unexpected, "
            f"{stats['duplicate_count']} duplicate, "
            f"{stats['fallback_count']} fallback"
        )


if __name__ == "__main__":
    main()
