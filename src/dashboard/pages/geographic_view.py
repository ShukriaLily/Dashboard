"""Geographic View page.

Validates: Requirement 9.3
Clustered deterioration groups by county, priority clusters,
and cluster-level statistics.
"""

import streamlit as st
import plotly.express as px
import pandas as pd

from src.dashboard.components.disclaimer import show_disclaimer
from src.dashboard.components.filters import apply_sidebar_filters
from src.dashboard.data_loader import load_merged_data


def render():
    """Render the Geographic View page."""
    st.title("Geographic View")
    st.markdown("*Clustered deterioration analysis by county and functional class*")
    show_disclaimer()

    data = load_merged_data()
    if data.empty:
        st.info("No data available. Please run the pipeline first (`make all`).")
        return

    filtered = apply_sidebar_filters(data)

    if filtered.empty:
        st.warning("No bridges match the selected filters.")
        return

    # --- County-Level Deterioration Summary ---
    st.subheader("Deterioration by County")

    if "county" in filtered.columns:
        county_stats = (
            filtered.groupby("county")
            .agg(
                bridge_count=("challenge_bridge_id", "count"),
                avg_predicted_rating=("predicted_next_rating", "mean"),
                avg_deterioration_prob=("deterioration_probability", "mean"),
                avg_risk_score=("risk_score", "mean") if "risk_score" in filtered.columns else ("predicted_next_rating", "count"),
            )
            .reset_index()
            .sort_values("avg_predicted_rating")
        )
        county_stats["avg_predicted_rating"] = county_stats["avg_predicted_rating"].round(2)
        county_stats["avg_deterioration_prob"] = county_stats["avg_deterioration_prob"].round(3)
        if "avg_risk_score" in county_stats.columns:
            county_stats["avg_risk_score"] = county_stats["avg_risk_score"].round(3)

        st.dataframe(county_stats, use_container_width=True, hide_index=True)

        # Bar chart by county
        fig = px.bar(
            county_stats,
            x="county",
            y="bridge_count",
            color="avg_predicted_rating",
            color_continuous_scale="RdYlGn",
            title="Bridge Count by County (color = avg predicted rating)",
            labels={"county": "County", "bridge_count": "Number of Bridges",
                    "avg_predicted_rating": "Avg Rating"},
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("County information not available.")

    st.markdown("---")

    # --- Cluster Analysis ---
    st.subheader("Priority Clusters")

    if "cluster_id" in filtered.columns:
        cluster_stats = (
            filtered.groupby("cluster_id")
            .agg(
                bridge_count=("challenge_bridge_id", "count"),
                avg_predicted_rating=("predicted_next_rating", "mean"),
                avg_risk_score=("risk_score", "mean") if "risk_score" in filtered.columns else ("predicted_next_rating", "count"),
            )
            .reset_index()
            .sort_values("avg_predicted_rating")
        )
        cluster_stats["avg_predicted_rating"] = cluster_stats["avg_predicted_rating"].round(2)
        if "avg_risk_score" in cluster_stats.columns:
            cluster_stats["avg_risk_score"] = cluster_stats["avg_risk_score"].round(3)

        st.dataframe(cluster_stats, use_container_width=True, hide_index=True)

        # Cluster visualization
        fig2 = px.bar(
            cluster_stats.head(15),
            x="cluster_id",
            y="bridge_count",
            color="avg_predicted_rating",
            color_continuous_scale="RdYlGn",
            title="Top Clusters by Size (color = avg predicted rating)",
        )
        fig2.update_layout(xaxis_tickangle=-45)
        st.plotly_chart(fig2, use_container_width=True)
    else:
        st.info("Cluster information not available.")

    # --- Priority Tier by County ---
    if "county" in filtered.columns and "priority_tier" in filtered.columns:
        st.subheader("Priority Tier Distribution by County")
        tier_county = pd.crosstab(
            filtered["county"], filtered["priority_tier"]
        ).reindex(columns=["Critical", "High", "Medium", "Low"], fill_value=0)
        tier_county = tier_county.reset_index()

        fig3 = px.bar(
            tier_county.melt(id_vars="county", var_name="Priority Tier", value_name="Count"),
            x="county",
            y="Count",
            color="Priority Tier",
            color_discrete_map={
                "Critical": "#d32f2f",
                "High": "#f57c00",
                "Medium": "#fbc02d",
                "Low": "#388e3c",
            },
            barmode="stack",
            title="Priority Tier Breakdown by County",
        )
        st.plotly_chart(fig3, use_container_width=True)

    # --- Geographic scatter (if lat/lon available) ---
    if "approx_latitude" in filtered.columns and "approx_longitude" in filtered.columns:
        geo_data = filtered.dropna(subset=["approx_latitude", "approx_longitude"])
        if not geo_data.empty:
            st.subheader("Bridge Locations")
            fig4 = px.scatter_mapbox(
                geo_data,
                lat="approx_latitude",
                lon="approx_longitude",
                color="priority_tier" if "priority_tier" in geo_data.columns else "predicted_next_rating",
                color_discrete_map={
                    "Critical": "#d32f2f",
                    "High": "#f57c00",
                    "Medium": "#fbc02d",
                    "Low": "#388e3c",
                } if "priority_tier" in geo_data.columns else None,
                hover_name="challenge_bridge_id",
                zoom=8,
                title="Bridge Locations (Delaware)",
                mapbox_style="open-street-map",
            )
            fig4.update_layout(height=500)
            st.plotly_chart(fig4, use_container_width=True)
