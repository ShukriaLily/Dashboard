"""Historical Trends page.

Validates: Requirement 7.5
Line chart of rating history per component + predicted next value + uncertainty band.
"""

import streamlit as st
import plotly.graph_objects as go
import pandas as pd

from src.dashboard.components.disclaimer import show_disclaimer
from src.dashboard.components.uncertainty import show_uncertainty_flag
from src.dashboard.data_loader import (
    load_inspection_history,
    load_merged_data,
)


def render():
    """Render the Historical Trends page."""
    st.title("Historical Trends")
    show_disclaimer()

    data = load_merged_data()
    history = load_inspection_history()

    if data.empty or history.empty:
        st.info("No data available. Please run the pipeline first (`make all`).")
        return

    # Bridge selection
    bridge_ids = sorted(data["challenge_bridge_id"].dropna().unique().tolist())
    selected_bridge = st.selectbox("Select Bridge ID", options=bridge_ids, index=0)

    # Get history for selected bridge
    bridge_history = history[history["challenge_bridge_id"] == selected_bridge].sort_values(
        "inspection_sequence"
    )
    bridge_pred = data[data["challenge_bridge_id"] == selected_bridge]

    if bridge_history.empty:
        st.warning(f"No inspection history found for bridge {selected_bridge}.")
        return

    pred_row = bridge_pred.iloc[0] if not bridge_pred.empty else None

    # --- Rating History Chart ---
    st.subheader("Rating History with Prediction")

    fig = go.Figure()

    # Plot historical lowest applicable rating
    fig.add_trace(go.Scatter(
        x=bridge_history["snapshot_year"],
        y=bridge_history["lowest_applicable_rating"],
        mode="lines+markers",
        name="Lowest Applicable Rating (Historical)",
        line=dict(color="#1976d2", width=2),
        marker=dict(size=8),
    ))

    # Plot component ratings if available
    components = [
        ("deck_condition", "Deck", "#43a047"),
        ("superstructure_condition", "Superstructure", "#f57c00"),
        ("substructure_condition", "Substructure", "#8e24aa"),
    ]
    for col, label, color in components:
        if col in bridge_history.columns:
            valid = bridge_history[bridge_history[col].notna()]
            if not valid.empty:
                fig.add_trace(go.Scatter(
                    x=valid["snapshot_year"],
                    y=valid[col],
                    mode="lines+markers",
                    name=f"{label} (Historical)",
                    line=dict(color=color, width=1, dash="dot"),
                    marker=dict(size=5),
                    opacity=0.7,
                ))

    # Add predicted next value
    if pred_row is not None:
        last_year = bridge_history["snapshot_year"].max()
        pred_year = last_year + 2  # ~biennial inspection cycle

        # Point prediction
        fig.add_trace(go.Scatter(
            x=[pred_year],
            y=[pred_row["predicted_next_rating"]],
            mode="markers",
            name="Predicted Next Rating",
            marker=dict(size=12, color="#d32f2f", symbol="star"),
        ))

        # Uncertainty band
        fig.add_trace(go.Scatter(
            x=[pred_year, pred_year],
            y=[pred_row["prediction_interval_lower"], pred_row["prediction_interval_upper"]],
            mode="lines",
            name="Prediction Interval",
            line=dict(color="#d32f2f", width=4),
            opacity=0.5,
        ))

        # Connect last historical to prediction
        fig.add_trace(go.Scatter(
            x=[last_year, pred_year],
            y=[bridge_history["lowest_applicable_rating"].iloc[-1],
               pred_row["predicted_next_rating"]],
            mode="lines",
            name="Projected",
            line=dict(color="#d32f2f", width=1, dash="dash"),
            showlegend=False,
        ))

    fig.update_layout(
        title=f"Rating Trend — Bridge {selected_bridge}",
        xaxis_title="Year",
        yaxis_title="Condition Rating",
        yaxis=dict(range=[0, 9.5]),
        hovermode="x unified",
        height=450,
    )
    st.plotly_chart(fig, use_container_width=True)

    # Show uncertainty flag
    if pred_row is not None:
        show_uncertainty_flag(pred_row)

    # --- Data Table ---
    st.subheader("Inspection History Data")
    display_cols = [
        "snapshot_year", "inspection_sequence", "lowest_applicable_rating",
        "condition_class", "deck_condition", "superstructure_condition",
        "substructure_condition",
    ]
    available_cols = [c for c in display_cols if c in bridge_history.columns]
    st.dataframe(
        bridge_history[available_cols].reset_index(drop=True),
        use_container_width=True,
        hide_index=True,
    )
