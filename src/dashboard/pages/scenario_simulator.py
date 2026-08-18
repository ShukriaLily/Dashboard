"""Scenario Simulator page.

Validates: Requirement 9.5
Interactive slider for cycles deferred (1-5), projected rating trajectory,
and network impact summary.
"""

import streamlit as st
import plotly.graph_objects as go
import pandas as pd

from src.dashboard.components.disclaimer import show_disclaimer
from src.dashboard.data_loader import load_merged_data

# Import the actual ScenarioSimulator
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.scenario_simulator import ScenarioSimulator


def render():
    """Render the Scenario Simulator page."""
    st.title("Scenario Simulator")
    st.markdown("*What if we defer bridge inspection?*")
    show_disclaimer()

    data = load_merged_data()
    if data.empty:
        st.info("No data available. Please run the pipeline first (`make all`).")
        return

    simulator = ScenarioSimulator()

    # --- Single Bridge Simulation ---
    st.subheader("Single Bridge — Deferred Inspection Projection")

    col1, col2 = st.columns([2, 1])
    with col1:
        bridge_ids = sorted(data["challenge_bridge_id"].dropna().unique().tolist())
        selected_bridge = st.selectbox("Select Bridge ID", options=bridge_ids, index=0)

    with col2:
        cycles_deferred = st.slider(
            "Cycles Deferred", min_value=1, max_value=5, value=3,
            help="Each cycle is approximately 24 months"
        )

    bridge_row = data[data["challenge_bridge_id"] == selected_bridge].iloc[0]
    current_rating = bridge_row["predicted_next_rating"]

    # Run simulation
    result = simulator.simulate_deferred_inspection(
        bridge_id=selected_bridge,
        current_rating=current_rating,
        cycles_deferred=cycles_deferred,
    )

    # --- Trajectory Chart ---
    trajectory = result["trajectory"]
    cycle_labels = list(range(len(trajectory)))
    years_from_now = [c * 2 for c in cycle_labels]  # each cycle ~ 2 years

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=years_from_now,
        y=trajectory,
        mode="lines+markers",
        name="Projected Rating",
        line=dict(color="#d32f2f", width=3),
        marker=dict(size=8),
    ))

    # Add horizontal lines for class boundaries
    fig.add_hline(y=7, line_dash="dash", line_color="green",
                  annotation_text="Good threshold")
    fig.add_hline(y=5, line_dash="dash", line_color="orange",
                  annotation_text="Fair threshold")
    fig.add_hline(y=4, line_dash="dash", line_color="red",
                  annotation_text="Poor threshold")

    fig.update_layout(
        title=f"Projected Rating Trajectory — {selected_bridge}",
        xaxis_title="Years from Now",
        yaxis_title="Predicted Rating",
        yaxis=dict(range=[0, 9.5]),
        height=400,
    )
    st.plotly_chart(fig, use_container_width=True)

    # --- Simulation Summary ---
    col1, col2, col3 = st.columns(3)
    col1.metric("Current Rating", f"{current_rating:.2f}")
    col2.metric("Final Projected Rating", f"{result['final_rating']:.2f}")

    decrease = current_rating - result["final_rating"]
    col3.metric("Total Decline", f"-{decrease:.2f}")

    if result["class_transition_cycle"] is not None:
        st.error(
            f"Bridge reaches **Poor** condition at cycle "
            f"{result['class_transition_cycle']} "
            f"(~{result['class_transition_cycle'] * 2} years from now)."
        )

    st.markdown("---")

    # --- Network Impact Analysis ---
    st.subheader("Network Impact — Group Deferral")
    st.markdown("Estimate the impact of deferring inspection for multiple bridges.")

    network_cycles = st.slider(
        "Network Cycles Deferred", min_value=1, max_value=5, value=2,
        key="network_cycles",
        help="Number of inspection cycles to defer for the analysis"
    )

    # Prepare bridge data for network analysis
    network_data = data[["challenge_bridge_id", "predicted_next_rating"]].copy()
    network_data = network_data.rename(columns={"predicted_next_rating": "current_rating"})

    with st.spinner("Computing network impact..."):
        network_result = simulator.compute_network_impact(
            bridge_data=network_data,
            cycles=network_cycles,
        )

    # Display results
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Bridges Affected", network_result["total_bridges_affected"])
    col2.metric("Reaching Poor", network_result["bridges_reaching_poor"])
    col3.metric("Avg Rating Decrease", f"{network_result['average_rating_decrease']:.3f}")
    col4.metric("Cost Multiplier", f"{network_result['estimated_cost_multiplier']:.2f}x")

    st.info(
        f"If all {len(network_data)} bridges defer inspection by "
        f"{network_cycles} cycles (~{network_cycles * 2} years), "
        f"an estimated {network_result['bridges_reaching_poor']} bridges "
        f"could reach Poor condition, with maintenance costs increasing by "
        f"{network_result['estimated_cost_multiplier']:.1f}x."
    )
