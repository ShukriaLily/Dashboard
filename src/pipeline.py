"""Pipeline orchestrator — runs all stages sequentially and records results.

Wraps existing Makefile targets via subprocess. Does not replace ``make all``.

Usage::

    python -m src.pipeline
    python -m src.pipeline --config configs/pipeline.yaml

Requirements: 9.1, 9.2, 9.3, 9.4, 26.18
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class Stage:
    """A single pipeline stage definition."""

    name: str
    command: list[str]
    outputs: list[str]
    asset_class: str | None


@dataclass
class StageResult:
    """Outcome of executing one pipeline stage."""

    name: str
    asset_class: str | None
    command: list[str]
    start_utc: str
    end_utc: str
    exit_status: int
    files_written: list[str]
    seed: int | None


# ---------------------------------------------------------------------------
# Stage definitions — exact order from the design
# ---------------------------------------------------------------------------

STAGES: list[Stage] = [
    Stage(
        name="bridge_clean",
        command=[
            "-m", "src.data_cleaner",
            "--inspections", "bridge_track/bridge_inspection_history.csv",
            "--inventory", "bridge_track/bridge_inventory.csv",
            "--labels", "bridge_track/bridge_training_labels.csv",
            "--test", "bridge_track/bridge_test_observations.csv",
        ],
        outputs=[
            "outputs/artifacts/cleaned_train.parquet",
            "outputs/artifacts/cleaned_test.parquet",
            "outputs/artifacts/quality_report.json",
        ],
        asset_class="bridge",
    ),
    Stage(
        name="bridge_features",
        command=["-m", "src.feature_engine"],
        outputs=["outputs/artifacts/cleaned_train.parquet"],
        asset_class="bridge",
    ),
    Stage(
        name="bridge_train",
        command=["-m", "src.models.regression"],
        outputs=[
            "outputs/artifacts/lgb_regressor.joblib",
            "outputs/artifacts/xgb_regressor.joblib",
        ],
        asset_class="bridge",
    ),
    Stage(
        name="bridge_classify",
        command=["-m", "src.models.classification"],
        outputs=[
            "outputs/artifacts/lgb_classifier.joblib",
            "outputs/artifacts/xgb_classifier.joblib",
        ],
        asset_class="bridge",
    ),
    Stage(
        name="bridge_predict",
        command=["-m", "src.predict"],
        outputs=["outputs/predictions/bridge_predictions.csv"],
        asset_class="bridge",
    ),
    Stage(
        name="bridge_prioritize",
        command=["-m", "src.prioritization"],
        outputs=["outputs/predictions/prioritized_bridges.csv"],
        asset_class="bridge",
    ),
    Stage(
        name="pavement_load",
        command=["-m", "src.pavement.data_loader"],
        outputs=[
            "outputs/artifacts/pavement_clean.parquet",
            "outputs/reports/pavement_column_manifest.json",
        ],
        asset_class="pavement",
    ),
    Stage(
        name="pavement_features",
        command=["-m", "src.pavement.feature_engine"],
        outputs=[
            "outputs/artifacts/pavement_features.parquet",
            "outputs/reports/pavement_feature_manifest.json",
        ],
        asset_class="pavement",
    ),
    Stage(
        name="pavement_train",
        command=["-m", "src.pavement.models.regression"],
        outputs=[
            "outputs/artifacts/pavement_iri_regressor.joblib",
            "outputs/reports/pavement_regression_metrics.json",
        ],
        asset_class="pavement",
    ),
    Stage(
        name="pavement_classify",
        command=["-m", "src.pavement.models.classification"],
        outputs=[
            "outputs/artifacts/pavement_iri_classifier.joblib",
            "outputs/reports/pavement_classification_metrics.json",
        ],
        asset_class="pavement",
    ),
    Stage(
        name="pavement_predict",
        command=["-m", "src.pavement.predict"],
        outputs=["outputs/predictions/pavement_predictions.csv"],
        asset_class="pavement",
    ),
    Stage(
        name="pavement_prioritize",
        command=["-m", "src.pavement.prioritization"],
        outputs=[
            "outputs/predictions/prioritized_pavement.csv",
            "outputs/reports/pavement_prioritization_summary.json",
        ],
        asset_class="pavement",
    ),
    Stage(
        name="validate_bridge",
        command=["-m", "src.models.validation_metrics", "--asset", "bridge"],
        outputs=["outputs/reports/model_validation_bridge.json"],
        asset_class="bridge",
    ),
    Stage(
        name="validate_pavement",
        command=["-m", "src.models.validation_metrics", "--asset", "pavement"],
        outputs=["outputs/reports/model_validation_pavement.json"],
        asset_class="pavement",
    ),
    Stage(
        name="submission",
        command=["-m", "src.submission.build"],
        outputs=[
            "outputs/submission/bridge_predictions.csv",
            "outputs/submission/pavement_predictions.csv",
            "outputs/reports/submission_verification.json",
        ],
        asset_class=None,
    ),
]


# ---------------------------------------------------------------------------
# Pipeline execution
# ---------------------------------------------------------------------------


def _load_seeds(seeds_config: str) -> dict[str, int]:
    """Load per-stage random seeds from the pipeline YAML config."""
    config_path = Path(seeds_config)
    if not config_path.exists():
        logger.warning(
            "Seeds config %s not found — using default seed 42 for all stages",
            seeds_config,
        )
        return {}
    with open(config_path, "r") as f:
        data = yaml.safe_load(f) or {}
    return data.get("seeds", {})


def _run_stage(stage: Stage, seed: int | None) -> StageResult:
    """Execute a single pipeline stage as a subprocess."""
    env = os.environ.copy()
    if seed is not None:
        env["PIPELINE_SEED"] = str(seed)

    cmd = [sys.executable] + stage.command
    start = datetime.now(timezone.utc)
    logger.info("▶ Stage '%s' starting: %s", stage.name, " ".join(cmd))

    try:
        result = subprocess.run(
            cmd,
            env=env,
            capture_output=False,
            text=True,
        )
        exit_status = result.returncode
    except Exception as exc:
        logger.error("Stage '%s' raised an exception: %s", stage.name, exc)
        exit_status = 1

    end = datetime.now(timezone.utc)

    # Check which declared output files actually exist
    files_written = [f for f in stage.outputs if Path(f).exists()]

    if exit_status != 0:
        logger.error(
            "✗ Stage '%s' FAILED with exit status %d", stage.name, exit_status
        )
    else:
        logger.info(
            "✓ Stage '%s' completed in %.1fs",
            stage.name,
            (end - start).total_seconds(),
        )

    return StageResult(
        name=stage.name,
        asset_class=stage.asset_class,
        command=cmd,
        start_utc=start.isoformat(),
        end_utc=end.isoformat(),
        exit_status=exit_status,
        files_written=files_written,
        seed=seed,
    )


def write_pipeline_run(stage_results: list[StageResult], seeds: dict[str, int]) -> Path:
    """Write pipeline_run.json with stage results, seeds, and Metrics_Report paths.

    Requirements: 9.4, 26.18
    """
    reports_dir = Path("outputs/reports")
    reports_dir.mkdir(parents=True, exist_ok=True)
    output_path = reports_dir / "pipeline_run.json"

    # Metrics_Report paths per R26.18
    metrics_reports = {
        "bridge": "outputs/reports/model_validation_bridge.json",
        "pavement": "outputs/reports/model_validation_pavement.json",
    }

    run_record: dict[str, Any] = {
        "pipeline_version": "1.0.0",
        "run_start_utc": stage_results[0].start_utc if stage_results else None,
        "run_end_utc": stage_results[-1].end_utc if stage_results else None,
        "total_stages": len(stage_results),
        "passed_stages": sum(1 for r in stage_results if r.exit_status == 0),
        "failed_stages": sum(1 for r in stage_results if r.exit_status != 0),
        "seeds": seeds,
        "metrics_reports": metrics_reports,
        "stages": [
            {
                "name": r.name,
                "asset_class": r.asset_class,
                "start_utc": r.start_utc,
                "end_utc": r.end_utc,
                "exit_status": r.exit_status,
                "files_written": r.files_written,
                "seed": r.seed,
            }
            for r in stage_results
        ],
    }

    with open(output_path, "w") as f:
        json.dump(run_record, f, indent=2)

    logger.info("Pipeline run report written to %s", output_path)
    return output_path


def run_pipeline(
    stages: list[Stage] = STAGES,
    seeds_config: str = "configs/pipeline.yaml",
) -> int:
    """Run all pipeline stages sequentially.

    On a non-zero stage status: names the failing stage, writes pipeline_run.json,
    and returns non-zero. Requirements: 9.1, 9.2.

    Seeds are read from configuration and recorded. Requirement: 9.3.
    """
    seeds = _load_seeds(seeds_config)
    results: list[StageResult] = []

    for stage in stages:
        seed = seeds.get(stage.name)
        result = _run_stage(stage, seed)
        results.append(result)

        if result.exit_status != 0:
            logger.error(
                "Pipeline FAILED at stage '%s' (exit status %d). "
                "Subsequent stages skipped.",
                stage.name,
                result.exit_status,
            )
            write_pipeline_run(results, seeds)
            return result.exit_status

    # All stages passed
    write_pipeline_run(results, seeds)
    logger.info(
        "Pipeline completed successfully: %d/%d stages passed.",
        len(results),
        len(stages),
    )
    return 0


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def main() -> None:
    """Entry point for ``python -m src.pipeline``."""
    import argparse

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
    )

    parser = argparse.ArgumentParser(
        description="Run the full predictive asset maintenance pipeline."
    )
    parser.add_argument(
        "--config",
        default="configs/pipeline.yaml",
        help="Path to the pipeline seeds config YAML (default: configs/pipeline.yaml)",
    )
    parser.add_argument(
        "--stages",
        nargs="*",
        default=None,
        help="Run only the named stages (default: all 15).",
    )
    args = parser.parse_args()

    # Filter stages if specific ones requested
    stages_to_run = STAGES
    if args.stages:
        stage_map = {s.name: s for s in STAGES}
        stages_to_run = []
        for name in args.stages:
            if name not in stage_map:
                logger.error("Unknown stage '%s'. Valid: %s", name, list(stage_map))
                sys.exit(1)
            stages_to_run.append(stage_map[name])

    exit_code = run_pipeline(stages=stages_to_run, seeds_config=args.config)
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
