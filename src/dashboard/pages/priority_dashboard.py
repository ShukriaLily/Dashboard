"""Maintenance Priority page — the dashboard landing page.

Displays a KPI banner with network health summary, priority table,
and secondary visualizations for bridge maintenance planning.

Validates: Requirements 2.1, 2.2, 2.3, 2.4, 3.1, 3.2, 3.3, 3.4, 3.5, 3.6, 13.1, 13.3, 13.4
"""

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src.dashboard.components.charts import TIER_COLORS, TIER_ORDER, get_tier_color
from src.dashboard.components.disclaimer import show_disclaimer
from src.dashboard.data_loader import load_merged_data


def render():
    """Render the Maintenance Priority page."""
    st.title("Maintenance Priority")
    show_disclaimer()

    # --- NBI Rating Scale Reference ---
    with st.expander("📖 What do the rating numbers mean?"):
        st.markdown(
            """
The **National Bridge Inventory (NBI)** rates bridge condition on a 0–9 scale:

| Rating | Condition | Meaning |
|--------|-----------|---------|
| 9 | Excellent | New condition |
| 8 | Very Good | No problems noted |
| 7 | Good | Minor deterioration only |
| 6 | Satisfactory | Minor deterioration, no structural concern |
| 5 | Fair | Minor section loss or cracking |
| 4 | Poor | Advanced deterioration, structural concern |
| 3 | Serious | Loss of section, seriously affected capacity |
| 2 | Critical | May need to be closed, monitor closely |
| 1 | Imminent Failure | Bridge is closed or should be |
| 0 | Failed | Bridge is out of service |

**Summary**: 7–9 = Good, 5–6 = Fair, 0–4 = Poor. Lower numbers mean worse condition.
"""
        )

    data = load_merged_data()

    if data.empty:
        st.info(
            "Prediction data is currently unavailable. "
            "Please run the prediction pipeline first to generate bridge predictions."
        )
        return

    _render_kpi_banner(data)

    _render_priority_table(data)

    # Placeholder sections for visualizations (task 3.3)
    # _render_rating_histogram(data)
    # _render_county_summary(data)


def _compute_tier_counts(data: pd.DataFrame) -> dict[str, int]:
    """Compute bridge counts per priority tier.

    Parameters
    ----------
    data : pd.DataFrame
        Merged data with a 'priority_tier' column.

    Returns
    -------
    dict[str, int]
        Dictionary with keys: total, Critical, High, Medium, Low.
        Invariant: Critical + High + Medium + Low == total.
    """
    total = len(data)

    # Count each tier, defaulting to 0 for missing tiers
    tier_counts = data["priority_tier"].value_counts()
    counts = {tier: int(tier_counts.get(tier, 0)) for tier in TIER_ORDER}

    # Ensure the sum of tiers equals total.
    # Any bridges not in a recognized tier are distributed to maintain the invariant.
    recognized_sum = sum(counts.values())
    unrecognized = total - recognized_sum

    # If there are unrecognized tiers, add them to the lowest tier (Low)
    # to maintain the invariant that sum == total
    if unrecognized > 0:
        counts["Low"] = counts["Low"] + unrecognized

    counts["total"] = total
    return counts


def _render_kpi_banner(data: pd.DataFrame):
    """Display the KPI banner with tier counts and average rating.

    Shows total bridges, color-coded tier counts, and average predicted rating.
    If priority tier data is unavailable, shows informational message.

    Parameters
    ----------
    data : pd.DataFrame
        Merged data with 'priority_tier' and 'predicted_next_rating' columns.
    """
    # Check if required columns exist for KPI computation
    if "priority_tier" not in data.columns:
        st.info(
            "KPI data is currently unavailable. "
            "Priority tier information has not been generated yet."
        )
        return

    counts = _compute_tier_counts(data)

    # Compute average predicted rating (1 decimal place)
    if "predicted_next_rating" in data.columns:
        avg_rating = round(data["predicted_next_rating"].mean(), 1)
    else:
        avg_rating = "N/A"

    # Layout: total | Critical | High | Medium | Low | Avg Rating
    cols = st.columns(6)

    with cols[0]:
        st.metric(label="Total Bridges", value=counts["total"])

    # Render color-coded tier counts
    for i, tier in enumerate(TIER_ORDER):
        color = get_tier_color(tier)
        count = counts[tier]
        with cols[i + 1]:
            st.markdown(
                f"<p style='margin-bottom: 0; font-size: 0.85em; color: #555;'>{tier}</p>"
                f"<p style='color: {color}; font-size: 2em; font-weight: bold; "
                f"margin-top: 0;'>{count}</p>",
                unsafe_allow_html=True,
            )

    with cols[5]:
        st.metric(label="Avg Predicted Rating", value=avg_rating)


def _compute_table_data(data: pd.DataFrame) -> pd.DataFrame:
    """Transform merged data into priority table format.

    Computes derived columns and assigns rank by risk score descending.

    Parameters
    ----------
    data : pd.DataFrame
        Merged data with prediction, prioritization, and context columns.

    Returns
    -------
    pd.DataFrame
        Table-ready DataFrame with columns: Rank, Bridge ID, Current Rating,
        Predicted Rating, Change, Deterioration Probability, Confidence,
        Risk Score, Priority Tier, County, Top Factor.
    """
    df = data.copy()

    # Compute Change = predicted - current
    if "lowest_applicable_rating" in df.columns:
        df["Change"] = df["predicted_next_rating"] - df["lowest_applicable_rating"]
    else:
        df["Change"] = np.nan

    # Compute Confidence (interval width) = upper - lower
    if (
        "prediction_interval_upper" in df.columns
        and "prediction_interval_lower" in df.columns
    ):
        df["Confidence"] = (
            df["prediction_interval_upper"] - df["prediction_interval_lower"]
        )
    else:
        df["Confidence"] = np.nan

    # Compute Top Factor from the first semicolon-separated item
    if "top_contributing_factors" in df.columns:
        df["Top Factor"] = (
            df["top_contributing_factors"]
            .fillna("")
            .astype(str)
            .str.split("; ")
            .str[0]
            .str.replace("_", " ")
            .str.title()
        )
    else:
        df["Top Factor"] = ""

    # Sort by risk_score descending, then assign rank
    df = df.sort_values("risk_score", ascending=False, na_position="last").reset_index(
        drop=True
    )
    df["Rank"] = range(1, len(df) + 1)

    # Select and rename columns for display
    column_map = {
        "Rank": "Rank",
        "challenge_bridge_id": "Bridge ID",
        "lowest_applicable_rating": "Current Rating",
        "predicted_next_rating": "Predicted Rating",
        "Change": "Change",
        "deterioration_probability": "Deterioration Probability",
        "Confidence": "Confidence",
        "risk_score": "Risk Score",
        "priority_tier": "Priority Tier",
        "county": "County",
        "Top Factor": "Top Factor",
    }

    # Only include columns that exist
    available_cols = [k for k in column_map if k in df.columns]
    result = df[available_cols].rename(columns=column_map)

    return result


def _render_priority_table(data: pd.DataFrame):
    """Render the sortable, color-coded priority table with filter controls.

    Displays quick filter controls for county, priority tier, and condition class.
    The table is color-coded by Priority Tier row background with text labels
    for accessibility (Req 13.3). Clicking a Bridge ID navigates to Bridge Explorer.

    Parameters
    ----------
    data : pd.DataFrame
        Merged data with prediction, prioritization, and context columns.
    """
    st.subheader("Priority Table")

    if "priority_tier" not in data.columns or "risk_score" not in data.columns:
        st.info(
            "Priority table data is currently unavailable. "
            "Please run the prioritization pipeline first."
        )
        return

    st.caption(
        "County codes: 1 = Kent County, 3 = New Castle County, 5 = Sussex County. "
        "Filter by county, priority tier, or current condition class."
    )

    # --- Quick filter controls ---
    filter_cols = st.columns(3)

    with filter_cols[0]:
        county_options = ["All"]
        if "county" in data.columns:
            counties = sorted(data["county"].dropna().unique().tolist())
            county_options += counties
        selected_county = st.selectbox("County", county_options, index=0)

    with filter_cols[1]:
        tier_options = ["All"] + TIER_ORDER
        selected_tier = st.selectbox("Priority Tier", tier_options, index=0)

    with filter_cols[2]:
        condition_options = ["All"]
        if "condition_class" in data.columns:
            conditions = sorted(data["condition_class"].dropna().unique().tolist())
            condition_options += conditions
        selected_condition = st.selectbox("Condition Class", condition_options, index=0)

    # --- Apply filters ---
    filtered = data.copy()

    if selected_county != "All" and "county" in filtered.columns:
        filtered = filtered[filtered["county"] == selected_county]

    if selected_tier != "All":
        filtered = filtered[filtered["priority_tier"] == selected_tier]

    if selected_condition != "All" and "condition_class" in filtered.columns:
        filtered = filtered[filtered["condition_class"] == selected_condition]

    # --- Handle empty filter result (Req 3.6) ---
    if filtered.empty:
        st.warning("No bridges match the current filter criteria.")
        return

    # --- Compute table data ---
    table_df = _compute_table_data(filtered)

    # --- Color-code rows by Priority Tier (Req 3.3, 13.1, 13.3) ---
    def _style_rows(row):
        """Apply background color based on Priority Tier value."""
        tier = row.get("Priority Tier", "")
        color = TIER_COLORS.get(tier, "#ffffff")
        # Use lighter background for readability (20% opacity)
        return [f"background-color: {color}22" for _ in row]

    styled = table_df.style.apply(_style_rows, axis=1).format(
        {
            "Current Rating": "{:.1f}",
            "Predicted Rating": "{:.2f}",
            "Change": "{:.2f}",
            "Deterioration Probability": "{:.3f}",
            "Confidence": "{:.2f}",
            "Risk Score": "{:.4f}",
        },
        na_rep="N/A",
    )

    st.dataframe(
        styled,
        use_container_width=True,
        hide_index=True,
        height=500,
    )

    # --- Bridge click navigation (Req 3.5) ---
    st.markdown("---")
    st.caption("Select a bridge to explore in detail:")

    # Show bridge selection as a row of buttons (limited to top bridges for performance)
    bridge_ids = table_df["Bridge ID"].tolist() if "Bridge ID" in table_df.columns else []

    if bridge_ids:
        selected_bridge = st.selectbox(
            "Navigate to Bridge Explorer",
            options=bridge_ids,
            index=None,
            placeholder="Choose a bridge ID...",
            key="priority_table_bridge_select",
        )
        if selected_bridge:
            _handle_bridge_click(selected_bridge)


def _handle_bridge_click(bridge_id: str):
    """Set session state to navigate to Bridge Explorer with pre-selected bridge.

    Parameters
    ----------
    bridge_id : str
        The challenge_bridge_id to pre-select in Bridge Explorer.
    """
    st.session_state["navigate_to"] = "Bridge Explorer"
    st.session_state["selected_bridge"] = bridge_id
    st.rerun()


def _render_rating_histogram(data: pd.DataFrame):
    """Render predicted rating distribution histogram.

    Bins: one per integer rating 0-9.
    Each bin counts bridges whose predicted_next_rating rounds to that integer.
    If predicted_next_rating column is missing, shows an informational message.

    Validates: Requirements 4.1, 4.3, 13.2
    """
    if "predicted_next_rating" not in data.columns:
        st.info(
            "Predicted rating data is not yet available. "
            "Please run the prediction pipeline first to generate bridge predictions."
        )
        return

    # Round ratings to nearest integer for binning
    rounded_ratings = data["predicted_next_rating"].round().astype(int)

    # Count occurrences of each integer rating 0-9
    bin_counts = pd.DataFrame({"rating": range(10)})
    value_counts = rounded_ratings.value_counts()
    bin_counts["count"] = bin_counts["rating"].map(
        lambda r: int(value_counts.get(r, 0))
    )

    fig = px.bar(
        bin_counts,
        x="rating",
        y="count",
        color_discrete_sequence=["#1976d2"],
        labels={"rating": "Predicted Rating", "count": "Number of Bridges"},
    )

    fig.update_layout(
        xaxis_title="Predicted Rating",
        yaxis_title="Number of Bridges",
        xaxis=dict(
            tickmode="linear",
            tick0=0,
            dtick=1,
            showticklabels=True,
        ),
        yaxis=dict(showticklabels=True),
        bargap=0.1,
    )

    st.plotly_chart(fig, use_container_width=True)


def _render_county_summary(data: pd.DataFrame):
    """Render county summary table.

    Shows bridge count, average predicted rating (1 dp), and average risk score
    (2 dp) per county, sorted by average risk score descending.
    If required columns are missing, shows an informational message.

    Validates: Requirements 4.2, 4.3
    """
    if "county" not in data.columns or "risk_score" not in data.columns:
        st.info(
            "County summary data is not yet available. "
            "Please run the prediction pipeline first to generate bridge predictions."
        )
        return

    # Group by county and compute summary statistics
    summary = data.groupby("county").agg(
        bridge_count=("county", "count"),
        avg_predicted_rating=("predicted_next_rating", "mean"),
        avg_risk_score=("risk_score", "mean"),
    )

    # Round to specified decimal places
    summary["avg_predicted_rating"] = summary["avg_predicted_rating"].round(1)
    summary["avg_risk_score"] = summary["avg_risk_score"].round(2)

    # Sort by average risk score descending
    summary = summary.sort_values("avg_risk_score", ascending=False)

    # Reset index to make county a column
    summary = summary.reset_index()

    # Rename columns for display
    summary.columns = ["County", "Bridge Count", "Avg Predicted Rating", "Avg Risk Score"]

    st.dataframe(summary, use_container_width=True, hide_index=True)
