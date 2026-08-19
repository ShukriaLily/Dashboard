"""Bridge Deterioration Prediction Dashboard — Main Entry Point.

Validates: Requirements 1.1, 1.2, 1.3, 1.4, 1.5, 8.8, 10.1–10.7, 11.1–11.7

Multi-page Streamlit application with 12-page navigation structure:
- Maintenance Priority (landing page)
- Bridge Explorer
- Historical Trends
- Geographic View
- Model Confidence
- Scenario Simulator
- About & Methodology
- Pavement Explorer
- Pavement Priority
- Model Validation
- Executive Summary
- Cross-Asset Network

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
    about_methodology,
    bridge_explorer,
    cross_asset,
    executive_summary,
    geographic_view,
    historical_trends,
    model_confidence,
    model_validation,
    pavement_explorer,
    pavement_priority,
    priority_dashboard,
    scenario_simulator,
)


def main():
    """Main dashboard application with restructured navigation."""

    # Define pages for navigation (Req 1.1: exact order)
    pages = {
        "Maintenance Priority": priority_dashboard.render,
        "Bridge Explorer": bridge_explorer.render,
        "Historical Trends": historical_trends.render,
        "Geographic View": geographic_view.render,
        "Model Confidence": model_confidence.render,
        "Scenario Simulator": scenario_simulator.render,
        "About & Methodology": about_methodology.render,
        "Pavement Explorer": pavement_explorer.render,
        "Pavement Priority": pavement_priority.render,
        "Model Validation": model_validation.render,
        "Executive Summary": executive_summary.render,
        "Cross-Asset Network": cross_asset.render,
    }

    # Sidebar navigation
    st.sidebar.title("Bridge Deterioration\nPrediction Dashboard")
    st.sidebar.markdown("---")

    # Support programmatic navigation from priority table (Req 1.5)
    default_page = st.session_state.get("navigate_to", "Maintenance Priority")
    default_index = list(pages.keys()).index(default_page) if default_page in pages else 0

    selection = st.sidebar.radio(
        "Navigate",
        options=list(pages.keys()),
        index=default_index,
    )

    # Clear navigation state after use
    if "navigate_to" in st.session_state:
        del st.session_state["navigate_to"]

    # Render the selected page
    pages[selection]()


if __name__ == "__main__":
    main()
