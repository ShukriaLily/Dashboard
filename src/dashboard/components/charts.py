"""Shared chart configuration and utilities for consistent styling.

Validates: Requirements 13.1, 6.4, 12.4, 12.5, 12.6, 12.7, 12.8
"""

from __future__ import annotations

import streamlit as st

# Priority tier color map used across all pages
TIER_COLORS: dict[str, str] = {
    "Critical": "#d32f2f",
    "High": "#f57c00",
    "Medium": "#fbc02d",
    "Low": "#388e3c",
}

TIER_ORDER: list[str] = ["Critical", "High", "Medium", "Low"]

# Okabe-Ito colorblind-safe categorical palette (R12.6)
CB_SAFE_PALETTE: list[str] = [
    "#E69F00",  # orange
    "#56B4E9",  # sky blue
    "#009E73",  # bluish green
    "#F0E442",  # yellow
    "#0072B2",  # blue
    "#D55E00",  # vermillion
    "#CC79A7",  # reddish purple
    "#000000",  # black
]


def get_tier_color(tier: str) -> str:
    """Return hex color for a priority tier.

    Parameters
    ----------
    tier : str
        Priority tier name (Critical, High, Medium, or Low).

    Returns
    -------
    str
        Hex color code. Returns gray (#757575) for unknown tiers.
    """
    return TIER_COLORS.get(tier, "#757575")


def format_feature_name(raw_name: str) -> str:
    """Convert snake_case feature name to Title Case with spaces.

    Parameters
    ----------
    raw_name : str
        Raw feature name like 'lowest_applicable_rating'.

    Returns
    -------
    str
        Human-readable name like 'Lowest Applicable Rating'.
    """
    return raw_name.replace("_", " ").title()


def render_chart(
    fig,
    *,
    x_title: str,
    y_title: str,
    caption: str,
    record_count: int,
) -> None:
    """Render a Plotly figure with mandatory axis titles, caption, and record count.

    Enforces R12.4 (axis titles with units), R12.7 (record count annotation),
    and adds a caption stating the chart takeaway. Ensures no chart in the
    dashboard can omit these accessibility elements.

    Parameters
    ----------
    fig : plotly.graph_objects.Figure
        The Plotly figure to render.
    x_title : str
        Axis title for the x-axis (should include units where applicable).
    y_title : str
        Axis title for the y-axis (should include units where applicable).
    caption : str
        One-sentence caption stating what the reader should take away.
    record_count : int
        Number of records the chart represents.
    """
    fig.update_layout(
        xaxis_title=x_title,
        yaxis_title=y_title,
    )
    # Add record-count annotation (R12.7)
    fig.add_annotation(
        text=f"n = {record_count:,}",
        xref="paper",
        yref="paper",
        x=1.0,
        y=-0.15,
        showarrow=False,
        font=dict(size=10, color="#666666"),
        xanchor="right",
    )
    st.plotly_chart(fig, use_container_width=True)
    # Caption below chart (R12.4)
    st.caption(caption)
