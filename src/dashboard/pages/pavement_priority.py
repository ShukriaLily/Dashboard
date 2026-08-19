"""Pavement Priority page — ranked segment list with filters.

Displays the prioritized pavement segments from
outputs/predictions/prioritized_pavement.csv with filters for priority tier,
IRI_Class (current_condition), and functional_system. Color-coded priority tiers
include text labels for accessibility (Req 8.5).

Validates: Requirements 8.4, 8.5, 8.9
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.dashboard.artifact_io import missing_artifact_message
from src.dashboard.components.charts import TIER_COLORS, TIER_ORDER, get_tier_color
from src.dashboard.components.disclaimer import show_disclaimer
from src.dashboard.pavement_loader import load_prioritized_pavement

# Display columns in the priority table
_DISPLAY_COLUMNS: list[str] = [
    "rank",
    "pavement_observation_id",
    "challenge_segment_id",
    "risk_score",
    "priority_tier",
    "predicted_next_iri",
    "prob_iri_increase_ge_10",
    "current_condition",
    "functional_system",
    "aadt",
]

# Human-readable labels for display columns
_COLUMN_LABELS: dict[str, str] = {
    "rank": "Rank",
    "pavement_observation_id": "Observation ID",
    "challenge_segment_id": "Segment ID",
    "risk_score": "Risk Score",
    "priority_tier": "Priority Tier",
    "predicted_next_iri": "Predicted Next IRI",
    "prob_iri_increase_ge_10": "P(IRI Increase >= 10)",
    "current_condition": "IRI Class",
    "functional_system": "Functional System",
    "aadt": "AADT",
}


def render() -> None:
    """Render the Pavement Priority page."""
    st.title("Pavement Priority")
    show_disclaimer()

    data = load_prioritized_pavement()

    if data.empty:
        msg = missing_artifact_message("predictions", "prioritized_pavement.csv")
        st.info(msg)
        return

    _render_filters_and_table(data)


def _render_filters_and_table(data: pd.DataFrame) -> None:
    """Render filter controls and the priority table.

    Parameters
    ----------
    data : pd.DataFrame
        The full prioritized pavement DataFrame.
    """
    st.subheader("Ranked Segment List")
    st.caption(
        "Filter by priority tier, IRI class (current condition), "
        "or functional system. Rank order is preserved under filtering."
    )

    # --- Filter controls ---
    filter_cols = st.columns(3)

    with filter_cols[0]:
        tier_options = sorted(
            data["priority_tier"].dropna().unique().tolist(),
            key=lambda t: TIER_ORDER.index(t) if t in TIER_ORDER else len(TIER_ORDER),
        )
        selected_tiers = st.multiselect(
            "Priority Tier",
            options=tier_options,
            default=[],
            key="pavement_priority_tier_filter",
        )

    with filter_cols[1]:
        condition_options: list[str] = []
        if "current_condition" in data.columns:
            condition_options = sorted(
                data["current_condition"].dropna().unique().tolist()
            )
        selected_conditions = st.multiselect(
            "IRI Class",
            options=condition_options,
            default=[],
            key="pavement_priority_condition_filter",
        )

    with filter_cols[2]:
        fs_options: list[str] = []
        if "functional_system" in data.columns:
            fs_values = data["functional_system"].dropna().unique().tolist()
            fs_options = sorted([str(v) for v in fs_values])
        selected_fs = st.multiselect(
            "Functional System",
            options=fs_options,
            default=[],
            key="pavement_priority_fs_filter",
        )

    # --- Apply filters ---
    filtered = data.copy()

    if selected_tiers:
        filtered = filtered[filtered["priority_tier"].isin(selected_tiers)]

    if selected_conditions:
        filtered = filtered[filtered["current_condition"].isin(selected_conditions)]

    if selected_fs:
        # functional_system may be numeric or string; cast to string for comparison
        filtered = filtered[
            filtered["functional_system"].astype(str).isin(selected_fs)
        ]

    # --- Handle empty filter result (Req 8.9 graceful empty state) ---
    if filtered.empty:
        st.warning("No segments match the current filter criteria.")
        return

    # --- Prepare display table preserving rank order ---
    available_cols = [c for c in _DISPLAY_COLUMNS if c in filtered.columns]
    table_df = filtered[available_cols].copy()
    table_df = table_df.rename(columns=_COLUMN_LABELS)

    # --- Color-code rows by Priority Tier with text label (Req 8.5) ---
    def _style_rows(row: pd.Series) -> list[str]:
        """Apply background color based on Priority Tier value."""
        tier = row.get("Priority Tier", "")
        color = TIER_COLORS.get(tier, "#ffffff")
        # Use lighter background for readability (20% opacity)
        return [f"background-color: {color}22" for _ in row]

    # Build format spec for numeric columns
    format_dict: dict[str, str] = {}
    if "Risk Score" in table_df.columns:
        format_dict["Risk Score"] = "{:.2f}"
    if "Predicted Next IRI" in table_df.columns:
        format_dict["Predicted Next IRI"] = "{:.2f}"
    if "P(IRI Increase >= 10)" in table_df.columns:
        format_dict["P(IRI Increase >= 10)"] = "{:.4f}"
    if "AADT" in table_df.columns:
        format_dict["AADT"] = "{:.0f}"

    styled = table_df.style.apply(_style_rows, axis=1).format(
        format_dict, na_rep="N/A"
    )

    st.dataframe(
        styled,
        use_container_width=True,
        hide_index=True,
        height=600,
    )

    # --- Tier legend with text labels for accessibility (Req 8.5) ---
    st.markdown("---")
    st.caption("Priority Tier Legend:")
    legend_cols = st.columns(len(TIER_ORDER))
    for i, tier in enumerate(TIER_ORDER):
        color = get_tier_color(tier)
        with legend_cols[i]:
            st.markdown(
                f"<span style='color: {color}; font-weight: bold;'>"
                f"&#9632;</span> {tier}",
                unsafe_allow_html=True,
            )
