"""Narrative & Story page.

Validates: Requirement 7.8
Walkthrough of problem context, approach, key findings, and actionable insights
for non-technical audience and live demos.
"""

import streamlit as st
import plotly.express as px
import pandas as pd

from src.dashboard.components.disclaimer import show_disclaimer
from src.dashboard.data_loader import load_merged_data, load_predictions


def render():
    """Render the Narrative & Story page."""
    st.title("The Story: Predicting Bridge Deterioration in Delaware")
    show_disclaimer()

    # --- Problem Context ---
    st.header("The Challenge")
    st.markdown(
        """
Delaware maintains approximately **890 bridges** across 3 counties. Each bridge
requires periodic inspection (typically every 2 years) to assess its structural
condition using the National Bridge Inventory (NBI) rating scale of 0-9.

**The problem**: With limited resources, how do we decide which bridges to
inspect and maintain first? Reactive maintenance — waiting until a bridge
deteriorates significantly — is far more expensive than proactive intervention.

**Our solution**: Use machine learning to predict which bridges are most likely
to deteriorate at their next inspection, enabling smarter resource allocation.
"""
    )

    st.markdown("---")

    # --- Approach ---
    st.header("Our Approach")
    st.markdown(
        """
We built an ensemble prediction system that combines multiple models:

1. **Gradient-Boosted Trees** (LightGBM + XGBoost) — Predict the next
   condition rating for each bridge component
2. **Survival Analysis** — Estimate how long until a bridge transitions
   to a worse condition class
3. **Classification Models** — Predict the probability that a bridge
   will deteriorate at its next inspection

Key features used by the models include:
- **Rate of change** in condition ratings across inspection cycles
- **Bridge age** and structural characteristics
- **Traffic volume** (AADT)
- **Geographic patterns** — clusters of deteriorating bridges
- **Scour vulnerability** for bridges over water
"""
    )

    st.markdown("---")

    # --- Key Findings ---
    st.header("Key Findings")

    data = load_merged_data()
    predictions = load_predictions()

    if not data.empty:
        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric("Bridges Analyzed", f"{len(data)}")

        with col2:
            avg_rating = data["predicted_next_rating"].mean()
            st.metric("Average Predicted Rating", f"{avg_rating:.1f}/9")

        with col3:
            if "priority_tier" in data.columns:
                high_risk = data[data["priority_tier"].isin(["Critical", "High"])]
                st.metric("High-Risk Bridges", f"{len(high_risk)}")

        st.markdown("")

        # Findings narrative
        st.markdown(
            f"""
**What we found:**

- The average predicted condition rating is **{avg_rating:.1f}** out of 9,
  indicating the network is generally in {"good" if avg_rating >= 7 else "fair"} condition.
- However, specific bridges show accelerating deterioration patterns that
  merit early attention.
"""
        )

        if "priority_tier" in data.columns:
            tier_counts = data["priority_tier"].value_counts()
            st.markdown(
                f"""
- **{tier_counts.get('Medium', 0)}** bridges are classified as Medium priority
- **{tier_counts.get('Low', 0)}** bridges are Low priority with stable conditions

The model identified geographic clusters where multiple nearby bridges
show simultaneous deterioration — these areas may benefit from coordinated
maintenance contracts.
"""
            )

        # Simple visualization for narrative
        if not predictions.empty:
            st.subheader("Predicted Rating Distribution")
            fig = px.histogram(
                predictions,
                x="predicted_next_rating",
                nbins=18,
                color_discrete_sequence=["#1976d2"],
                labels={"predicted_next_rating": "Predicted Next Rating"},
            )
            fig.update_layout(
                yaxis_title="Number of Bridges",
                showlegend=False,
                height=300,
            )
            st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # --- Actionable Insights ---
    st.header("Actionable Insights")
    st.markdown(
        """
**For Bridge Engineers:**
- Review individual bridge predictions in the Bridge Explorer
- Pay special attention to bridges flagged with high uncertainty
- Validate predictions against field observations

**For Maintenance Planners:**
- Use the Priority Tier ranking to schedule inspections
- Explore the Scenario Simulator to understand deferral impacts
- Consider geographic clusters for efficient contract bundling

**For Budget Analysts:**
- The network impact analysis estimates cost implications of deferred maintenance
- Proactive scheduling based on predictions could reduce emergency repair costs
- Prioritized lists support capital planning justification

**For Executive Leadership:**
- The Network Overview provides a high-level health snapshot
- Priority tier distribution shows the proportion requiring attention
- Trend analysis demonstrates whether the network is improving or deteriorating
"""
    )

    st.markdown("---")

    # --- What This Is NOT ---
    st.header("Important: What This System Does NOT Do")
    st.error(
        """
This system **does not**:
- Declare any bridge safe or unsafe
- Replace professional engineering judgment
- Account for sudden events (floods, vehicle strikes, earthquakes)
- Guarantee prediction accuracy for bridges with limited history

All predictions are **decision-support tools** that require human review
and professional engineering evaluation before any maintenance or safety
decisions are made.
"""
    )
