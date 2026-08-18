"""Network Overview page.

Validates: Requirement 7.1
Displays tier distribution bar chart, bridge counts per tier,
and average predicted rating per tier.
"""

import streamlit as st
import plotly.express as px
import pandas as pd

from src.dashboard.components.disclaimer import show_disclaimer
from src.dashboard.components.filters import apply_sidebar_filters
from src.dashboard.data_loader import load_merged_data


def render():
    """Render the Network Overview page."""
    st.title("Network Overview")
    show_disclaimer()

    data = load_merged_data()
    if data.empty:
        st.info("No data available. Please run the pipeline first (`make all`).")
        return

    # Apply filters
    filtered = apply_sidebar_filters(data)

    if filtered.empty:
        st.warning("No bridges match the selected filters.")
        return

    # --- Key Metrics ---
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Bridges", len(filtered))
    col2.metric("Avg Predicted Rating", f"{filtered['predicted_next_rating'].mean():.2f}")

    if "risk_score" in filtered.columns:
        col3.metric("Avg Risk Score", f"{filtered['risk_score'].mean():.3f}")

    high_uncertainty = filtered[
        (filtered["prediction_interval_upper"] - filtered["prediction_interval_lower"]) > 2
    ]
    col4.metric("High Uncertainty", f"{len(high_uncertainty)}")

    st.markdown("---")

    # --- Priority Tier Distribution ---
    if "priority_tier" in filtered.columns:
        st.subheader("Priority Tier Distribution")

        tier_order = ["Critical", "High", "Medium", "Low"]
        tier_counts = filtered["priority_tier"].value_counts().reindex(tier_order).fillna(0)
        tier_df = pd.DataFrame({
            "Tier": tier_counts.index,
            "Count": tier_counts.values.astype(int),
        })

        # Color map for tiers
        color_map = {
            "Critical": "#d32f2f",
            "High": "#f57c00",
            "Medium": "#fbc02d",
            "Low": "#388e3c",
        }

        fig = px.bar(
            tier_df,
            x="Tier",
            y="Count",
            color="Tier",
            color_discrete_map=color_map,
            title="Bridge Count by Priority Tier",
        )
        fig.update_layout(showlegend=False, xaxis_title="Priority Tier", yaxis_title="Number of Bridges")
        st.plotly_chart(fig, use_container_width=True)

        # --- Average rating per tier ---
        st.subheader("Average Predicted Rating by Tier")
        tier_stats = (
            filtered.groupby("priority_tier")["predicted_next_rating"]
            .agg(["mean", "count", "std"])
            .reindex(tier_order)
            .dropna()
            .reset_index()
        )
        tier_stats.columns = ["Priority Tier", "Avg Rating", "Bridge Count", "Std Dev"]
        tier_stats["Avg Rating"] = tier_stats["Avg Rating"].round(2)
        tier_stats["Std Dev"] = tier_stats["Std Dev"].round(2)
        st.dataframe(tier_stats, use_container_width=True, hide_index=True)

    # --- County Summary ---
    if "county" in filtered.columns:
        st.subheader("County Summary")
        county_stats = (
            filtered.groupby("county")
            .agg(
                bridge_count=("challenge_bridge_id", "count"),
                avg_predicted_rating=("predicted_next_rating", "mean"),
                avg_risk_score=("risk_score", "mean") if "risk_score" in filtered.columns else ("predicted_next_rating", "count"),
            )
            .reset_index()
        )
        county_stats["avg_predicted_rating"] = county_stats["avg_predicted_rating"].round(2)
        if "avg_risk_score" in county_stats.columns:
            county_stats["avg_risk_score"] = county_stats["avg_risk_score"].round(3)
        st.dataframe(county_stats, use_container_width=True, hide_index=True)

    # --- Predicted Rating Distribution ---
    st.subheader("Predicted Rating Distribution")
    fig2 = px.histogram(
        filtered,
        x="predicted_next_rating",
        nbins=20,
        title="Distribution of Predicted Next Ratings",
        labels={"predicted_next_rating": "Predicted Next Rating"},
    )
    fig2.update_layout(yaxis_title="Count")
    st.plotly_chart(fig2, use_container_width=True)
