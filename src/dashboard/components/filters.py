"""Filtering sidebar component.

Validates: Requirement 7.3
Filters: county, functional_class, condition_class, priority_tier, AADT range.
"""

import streamlit as st
import pandas as pd


def apply_sidebar_filters(df: pd.DataFrame) -> pd.DataFrame:
    """Render sidebar filters and return filtered DataFrame.

    Expects a merged DataFrame that includes columns from predictions
    and inventory (county, bridge_functional_class, condition_class,
    priority_tier, aadt).
    """
    st.sidebar.header("Filters")

    filtered = df.copy()

    # County filter
    if "county" in filtered.columns:
        counties = sorted(filtered["county"].dropna().unique().tolist())
        selected_counties = st.sidebar.multiselect(
            "County", options=counties, default=[]
        )
        if selected_counties:
            filtered = filtered[filtered["county"].isin(selected_counties)]

    # Functional class filter
    func_col = None
    for col in ["bridge_functional_class", "functional_class", "bridge_functional_class_desc"]:
        if col in filtered.columns:
            func_col = col
            break
    if func_col:
        classes = sorted(filtered[func_col].dropna().unique().tolist())
        selected_classes = st.sidebar.multiselect(
            "Functional Class", options=classes, default=[]
        )
        if selected_classes:
            filtered = filtered[filtered[func_col].isin(selected_classes)]

    # Condition class filter
    if "condition_class" in filtered.columns:
        conditions = sorted(filtered["condition_class"].dropna().unique().tolist())
        selected_conditions = st.sidebar.multiselect(
            "Condition Class", options=conditions, default=[]
        )
        if selected_conditions:
            filtered = filtered[filtered["condition_class"].isin(selected_conditions)]

    # Priority tier filter
    if "priority_tier" in filtered.columns:
        tiers = ["Critical", "High", "Medium", "Low"]
        available_tiers = [t for t in tiers if t in filtered["priority_tier"].values]
        selected_tiers = st.sidebar.multiselect(
            "Priority Tier", options=available_tiers, default=[]
        )
        if selected_tiers:
            filtered = filtered[filtered["priority_tier"].isin(selected_tiers)]

    # AADT range slider
    if "aadt" in filtered.columns:
        aadt_col = filtered["aadt"].dropna()
        if len(aadt_col) > 0:
            min_aadt = int(aadt_col.min())
            max_aadt = int(aadt_col.max())
            if min_aadt < max_aadt:
                aadt_range = st.sidebar.slider(
                    "AADT Range",
                    min_value=min_aadt,
                    max_value=max_aadt,
                    value=(min_aadt, max_aadt),
                )
                filtered = filtered[
                    (filtered["aadt"] >= aadt_range[0])
                    & (filtered["aadt"] <= aadt_range[1])
                ]

    # Model limitations section in sidebar (Task 10.11)
    show_model_limitations()

    return filtered


def show_model_limitations():
    """Display model limitations in the sidebar."""
    st.sidebar.markdown("---")
    with st.sidebar.expander("Model Limitations", expanded=False):
        st.markdown(
            """
**Known Limitations:**

- **Small dataset**: Trained on only 1,025 labeled observations.
  Predictions have higher uncertainty for underrepresented bridge types.

- **Single-inspection bridges**: 164 bridges in the test set have no
  prior training labels. Predictions rely on feature-based generalization.

- **Culvert vs. bridge differences**: Culvert-type structures use
  different rating components. Model accuracy may differ between types.

- **Temporal coverage**: Data spans 2020-2025. Long-term trends beyond
  this window are extrapolated.

- **Cannot predict sudden events**: Vehicle strikes, floods, seismic
  activity, or other sudden damage events are not modeled.

- **Discrete ratings**: NBI ratings are integers 0-9. Continuous
  predictions are rounded/clipped for interpretation.

- **Geographic scope**: Model trained exclusively on Delaware bridges.
  May not generalize to other states without retraining.
"""
        )
