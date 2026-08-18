"""Bridge Explorer page.

Validates: Requirement 7.2
Select a bridge by ID, show predicted next rating, deterioration probability,
confidence interval, SHAP top features, and condition class transition risk.
"""

import streamlit as st
import plotly.graph_objects as go
import pandas as pd

from src.dashboard.components.disclaimer import show_disclaimer
from src.dashboard.components.uncertainty import show_uncertainty_flag
from src.dashboard.data_loader import load_merged_data


def render():
    """Render the Bridge Explorer page."""
    st.title("Bridge Explorer")
    show_disclaimer()

    data = load_merged_data()
    if data.empty:
        st.info("No data available. Please run the pipeline first (`make all`).")
        return

    # Bridge selection
    bridge_ids = sorted(data["challenge_bridge_id"].dropna().unique().tolist())
    selected_bridge = st.selectbox(
        "Select Bridge ID",
        options=bridge_ids,
        index=0,
    )

    bridge_data = data[data["challenge_bridge_id"] == selected_bridge]
    if bridge_data.empty:
        st.warning(f"No predictions found for bridge {selected_bridge}.")
        return

    row = bridge_data.iloc[0]

    st.markdown(f"### Bridge: `{selected_bridge}`")

    # --- Key Prediction Metrics ---
    col1, col2, col3 = st.columns(3)
    col1.metric("Predicted Next Rating", f"{row['predicted_next_rating']:.2f}")
    col2.metric("Deterioration Probability", f"{row['deterioration_probability']:.1%}")

    if "risk_score" in row.index and pd.notna(row.get("risk_score")):
        col3.metric("Risk Score", f"{row['risk_score']:.3f}")

    # --- Confidence Interval ---
    st.subheader("Prediction Confidence Interval")
    lower = row["prediction_interval_lower"]
    upper = row["prediction_interval_upper"]
    point = row["predicted_next_rating"]

    st.markdown(
        f"**Interval**: [{lower:.2f}, {upper:.2f}] | "
        f"**Width**: {upper - lower:.2f} rating points"
    )

    # High uncertainty flag
    show_uncertainty_flag(row)

    # Visualize confidence interval
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=[lower, point, upper],
        y=["Prediction"] * 3,
        mode="markers+lines",
        marker=dict(size=[10, 14, 10], color=["#1976d2", "#d32f2f", "#1976d2"]),
        line=dict(color="#1976d2", width=3),
        name="Prediction Interval",
    ))
    fig.update_layout(
        title="Prediction with Confidence Interval",
        xaxis_title="Rating (0-9)",
        xaxis=dict(range=[0, 9]),
        yaxis=dict(showticklabels=False),
        height=150,
        margin=dict(t=40, b=20, l=20, r=20),
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True)

    # --- Bridge Details ---
    st.subheader("Bridge Details")
    details_col1, details_col2 = st.columns(2)

    with details_col1:
        if "priority_tier" in row.index and pd.notna(row.get("priority_tier")):
            tier = row["priority_tier"]
            tier_colors = {"Critical": "red", "High": "orange", "Medium": "yellow", "Low": "green"}
            color = tier_colors.get(tier, "blue")
            st.markdown(f"**Priority Tier**: :{color}[{tier}]")

        if "condition_class" in row.index and pd.notna(row.get("condition_class")):
            st.markdown(f"**Current Condition Class**: {row['condition_class']}")

        if "aadt" in row.index and pd.notna(row.get("aadt")):
            st.markdown(f"**AADT (Traffic)**: {int(row['aadt']):,}")

    with details_col2:
        if "year_built" in row.index and pd.notna(row.get("year_built")):
            st.markdown(f"**Year Built**: {int(row['year_built'])}")

        if "county" in row.index and pd.notna(row.get("county")):
            st.markdown(f"**County**: {row['county']}")

        if "snapshot_year" in row.index and pd.notna(row.get("snapshot_year")):
            st.markdown(f"**Last Inspection Year**: {int(row['snapshot_year'])}")

    # --- Top Contributing Factors (SHAP proxy) ---
    st.subheader("Top Contributing Factors")
    if "top_contributing_factors" in row.index and pd.notna(row.get("top_contributing_factors")):
        factors = str(row["top_contributing_factors"]).split("; ")
        for i, factor in enumerate(factors, 1):
            st.markdown(f"{i}. {factor.replace('_', ' ').title()}")
    else:
        st.info("SHAP explanations not available for this bridge.")

    # --- Condition Class Transition Risk ---
    st.subheader("Condition Class Transition Risk")
    current_rating = row.get("lowest_applicable_rating")
    predicted_rating = row["predicted_next_rating"]

    if pd.notna(current_rating):
        current_class = _rating_to_class(current_rating)
        predicted_class = _rating_to_class(predicted_rating)

        if current_class != predicted_class:
            st.error(
                f"**Transition detected**: {current_class} → {predicted_class} "
                f"(Rating {current_rating:.0f} → {predicted_rating:.2f})"
            )
        else:
            st.success(
                f"**No transition expected**: Remains {current_class} "
                f"(Rating {current_rating:.0f} → {predicted_rating:.2f})"
            )
    else:
        st.info("Current rating not available for transition analysis.")


def _rating_to_class(rating: float) -> str:
    """Convert a numeric rating to condition class."""
    if rating >= 7:
        return "Good"
    elif rating >= 5:
        return "Fair"
    else:
        return "Poor"
