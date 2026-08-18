"""Bridge Deterioration Prediction Dashboard — Main Entry Point.

Validates: Requirement 7 (Decision-Support Dashboard)

Multi-page Streamlit application with navigation for:
- Network Overview
- Bridge Explorer
- Historical Trends
- Scenario Simulator
- Geographic View
- Narrative & Story

Usage:
    streamlit run src/dashboard/app.py
"""

import streamlit as st

st.set_page_config(
    page_title="Bridge Deterioration Prediction",
    page_icon="🌉",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Import page modules
from src.dashboard.pages import (
    network_overview,
    bridge_explorer,
    historical_trends,
    scenario_simulator,
    geographic_view,
    narrative,
)


def main():
    """Main dashboard application with multi-page navigation."""

    # Define pages for navigation
    pages = {
        "Network Overview": network_overview.render,
        "Bridge Explorer": bridge_explorer.render,
        "Historical Trends": historical_trends.render,
        "Scenario Simulator": scenario_simulator.render,
        "Geographic View": geographic_view.render,
        "Narrative & Story": narrative.render,
    }

    # Sidebar navigation
    st.sidebar.title("Bridge Deterioration\nPrediction Dashboard")
    st.sidebar.markdown("---")

    selection = st.sidebar.radio(
        "Navigate",
        options=list(pages.keys()),
        index=0,
    )

    # Render the selected page
    pages[selection]()


if __name__ == "__main__":
    main()
