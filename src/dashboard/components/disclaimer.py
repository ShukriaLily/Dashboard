"""Disclaimer banner displayed on every dashboard page.

Validates: Requirement 7.4
"""

import streamlit as st

DISCLAIMER_TEXT = (
    "Predictions are decision-support outputs. "
    "They do not declare bridges safe or unsafe. "
    "Human review required."
)


def show_disclaimer():
    """Display the disclaimer banner at the top of the page."""
    st.warning(DISCLAIMER_TEXT, icon="\u26a0\ufe0f")
