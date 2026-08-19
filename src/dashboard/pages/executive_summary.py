"""Executive Summary landing view.

Displays a plain-language overview of the predictive asset maintenance system:
- Per-tier counts for bridges and pavement plus combined totals
- The single most actionable finding as one sentence
- Run timestamp, model identifiers, and per-class scored counts
- Prioritization-not-safety statement
- Source file named for every displayed number
- Graceful handling of absent input files

Compares tier counts, never raw scores — the two scales are 100× apart (D11).

Validates: Requirements 10.1–10.7
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.dashboard.artifact_io import (
    missing_artifact_message,
    read_csv_artifact,
    read_json_artifact,
)

# Tier ordering (Critical > High > Medium > Low)
_TIER_ORDER = ["Critical", "High", "Medium", "Low"]


def _load_bridge_tiers() -> pd.DataFrame:
    """Load bridge priority tiers from prioritized_bridges.csv."""
    return read_csv_artifact("predictions", "prioritized_bridges.csv")


def _load_pavement_tiers() -> pd.DataFrame:
    """Load pavement priority tiers from prioritized_pavement.csv."""
    return read_csv_artifact("predictions", "prioritized_pavement.csv")


def _load_pipeline_run() -> dict:
    """Load pipeline run metadata from pipeline_run.json."""
    return read_json_artifact("reports", "pipeline_run.json")


def _compute_tier_counts(df: pd.DataFrame) -> dict[str, int]:
    """Compute per-tier counts from a dataframe with a 'priority_tier' column."""
    if df.empty or "priority_tier" not in df.columns:
        return {}
    counts = df["priority_tier"].value_counts().to_dict()
    # Ensure all tiers are present
    return {tier: counts.get(tier, 0) for tier in _TIER_ORDER}


def _find_most_actionable(
    bridge_tiers: dict[str, int],
    pavement_tiers: dict[str, int],
) -> str:
    """Determine the single most actionable finding as one sentence.

    Looks at the highest-priority tier with nonzero count across both
    asset classes and frames it as an inspection-review recommendation.
    """
    for tier in _TIER_ORDER:
        bridge_count = bridge_tiers.get(tier, 0)
        pavement_count = pavement_tiers.get(tier, 0)
        total = bridge_count + pavement_count
        if total > 0:
            # Name the asset class with the larger share
            if bridge_count >= pavement_count and bridge_count > 0:
                return (
                    f"{bridge_count} {tier} bridge asset(s) require "
                    f"prioritized human inspection review."
                )
            else:
                return (
                    f"{pavement_count} {tier} pavement segment(s) require "
                    f"prioritized human inspection review."
                )
    return "No assets currently flagged for immediate review."


def render() -> None:
    """Render the Executive Summary page."""
    st.title("Executive Summary")

    # ------------------------------------------------------------------
    # R10.1: Plain-language system description (≤150 words, no jargon)
    # ------------------------------------------------------------------
    st.markdown(
        """
This system predicts future condition for Delaware bridges and pavement
segments using historical inspection and measurement data. It identifies
which assets are deteriorating fastest and ranks them by priority tier so
that inspection teams can focus limited resources where they matter most.

The output is a prioritized work list — not a safety determination. Every
number shown below comes from model predictions scored against the full
inventory; the source file is named beside each figure.
"""
    )

    # ------------------------------------------------------------------
    # Load data
    # ------------------------------------------------------------------
    bridge_df = _load_bridge_tiers()
    pavement_df = _load_pavement_tiers()
    pipeline_run = _load_pipeline_run()

    missing_files: list[str] = []
    if bridge_df.empty:
        missing_files.append("predictions/prioritized_bridges.csv")
    if pavement_df.empty:
        missing_files.append("predictions/prioritized_pavement.csv")
    if not pipeline_run:
        missing_files.append("reports/pipeline_run.json")

    # R10.7: Name absent files and the command that produces them
    if missing_files:
        for mf in missing_files:
            prefix, name = mf.split("/", 1)
            st.warning(missing_artifact_message(prefix, name))

    # ------------------------------------------------------------------
    # R10.2: Per-tier counts for both asset classes + combined
    # ------------------------------------------------------------------
    st.markdown("---")
    st.subheader("Priority Tier Summary")

    bridge_tiers = _compute_tier_counts(bridge_df)
    pavement_tiers = _compute_tier_counts(pavement_df)

    if bridge_tiers or pavement_tiers:
        # Build the tier table
        rows = []
        for tier in _TIER_ORDER:
            b_count = bridge_tiers.get(tier, 0)
            p_count = pavement_tiers.get(tier, 0)
            total = b_count + p_count
            if total > 0 or tier in ("Critical", "High", "Medium", "Low"):
                rows.append(
                    {
                        "Tier": tier,
                        "Bridge Count": b_count,
                        "Pavement Count": p_count,
                        "Total": total,
                    }
                )

        tier_table = pd.DataFrame(rows)
        st.dataframe(tier_table, use_container_width=True, hide_index=True)

        # R10.6: Name source files
        st.caption(
            "Source: `outputs/predictions/prioritized_bridges.csv` (bridge), "
            "`outputs/predictions/prioritized_pavement.csv` (pavement)."
        )

        # ------------------------------------------------------------------
        # R10.3: Single most actionable finding
        # ------------------------------------------------------------------
        st.markdown("---")
        st.subheader("Key Finding")
        actionable = _find_most_actionable(bridge_tiers, pavement_tiers)
        st.info(actionable)
    else:
        st.info(
            "No priority tier data available. Run the pipeline to produce "
            "prioritized predictions."
        )

    # ------------------------------------------------------------------
    # R10.4: Run timestamp, model identifiers, scored counts
    # ------------------------------------------------------------------
    st.markdown("---")
    st.subheader("Run Metadata")

    if pipeline_run:
        run_ts = pipeline_run.get("run_end_utc", "Unknown")
        st.markdown(f"**Prediction run timestamp (UTC):** {run_ts}")
        st.caption("Source: `outputs/reports/pipeline_run.json`")
    else:
        st.markdown("**Prediction run timestamp:** unavailable")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Bridge**")
        bridge_scored = len(bridge_df) if not bridge_df.empty else 0
        st.markdown(f"- Scored assets: {bridge_scored}")
        st.markdown("- Model: LightGBM + XGBoost ensemble (regression), LightGBM (classification)")
        if not bridge_df.empty:
            st.caption("Source: `outputs/predictions/prioritized_bridges.csv`")

    with col2:
        st.markdown("**Pavement**")
        pavement_scored = len(pavement_df) if not pavement_df.empty else 0
        st.markdown(f"- Scored segments: {pavement_scored}")
        st.markdown("- Model: LightGBM Huber regressor, LightGBM classifier")
        if not pavement_df.empty:
            st.caption("Source: `outputs/predictions/prioritized_pavement.csv`")

    # ------------------------------------------------------------------
    # R10.5: Prioritization-not-safety statement
    # ------------------------------------------------------------------
    st.markdown("---")
    st.info(
        "These outputs support prioritization of human inspection review "
        "and are **not** engineering safety determinations, structural-failure "
        "certifications, or automated maintenance decisions."
    )


