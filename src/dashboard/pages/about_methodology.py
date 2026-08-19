"""About & Methodology page.

Validates: Requirements 11.1, 11.2, 11.3, 11.4, 13.4
Retains existing narrative content (problem context, approach, key findings)
and adds methodology details, known limitations, and future vision.
"""

import streamlit as st
import pandas as pd
import plotly.express as px

from src.dashboard.components.disclaimer import show_disclaimer
from src.dashboard.data_loader import load_merged_data, load_predictions


def render():
    """Render the About & Methodology page."""
    st.title("About & Methodology")
    show_disclaimer()

    # --- Problem Context (retained from Narrative & Story) ---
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

    # --- Approach (retained from Narrative & Story) ---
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

    # --- Key Findings (retained from Narrative & Story, data-driven) ---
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

    # --- Actionable Insights (retained from Narrative & Story) ---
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

    # --- Numeric Precedence Rule (Req 29.2, 29.6, 29.7) ---
    _render_numeric_precedence()

    st.markdown("---")

    # --- Risk Score Formula (Req 11.2) ---
    _render_risk_score_formula()

    st.markdown("---")

    # --- Known Limitations (Req 11.3) ---
    _render_known_limitations()

    st.markdown("---")

    # --- How This Could Evolve (Req 11.4) ---
    _render_future_vision()


def _render_risk_score_formula():
    """Display risk score formula with component weights and descriptions."""
    st.header("Risk Score Formula")
    st.markdown(
        """
The composite risk score combines six weighted components to produce a single
prioritization value between 0 and 1. Higher scores indicate greater urgency.
"""
    )

    formula_data = pd.DataFrame(
        [
            {
                "Component": "Predicted Rating Severity",
                "Weight": "0.25",
                "Description": (
                    "Higher risk for lower predicted ratings "
                    "(normalized: (9 - predicted) / 9)"
                ),
            },
            {
                "Component": "Deterioration Probability",
                "Weight": "0.30",
                "Description": (
                    "Likelihood of condition decline at next inspection"
                ),
            },
            {
                "Component": "Condition Severity",
                "Weight": "0.15",
                "Description": (
                    "Current condition class mapped to severity "
                    "(Poor=1.0, Fair=0.5, Good=0.0)"
                ),
            },
            {
                "Component": "Traffic Volume",
                "Weight": "0.10",
                "Description": (
                    "Log-normalized AADT reflecting usage intensity"
                ),
            },
            {
                "Component": "Survival Hazard",
                "Weight": "0.10",
                "Description": (
                    "Time-to-failure estimate from survival model"
                ),
            },
            {
                "Component": "Geographic Cluster",
                "Weight": "0.10",
                "Description": (
                    "Area-level deterioration concentration factor"
                ),
            },
        ]
    )

    st.table(formula_data)

    st.markdown(
        """
**Total Risk Score** = Sum of (Weight × Component Value) for all six components.
"""
    )


def _render_numeric_precedence():
    """Display the Numeric Precedence rule for foundation model outputs."""
    st.header("Numeric Precedence Rule")
    st.markdown(
        """
**Where a generated narrative and a numeric model prediction disagree, the
numeric prediction produced by the trained model is authoritative.**

Numbers displayed in the dashboard always come from model outputs, never from
narrative text. The Bedrock foundation models (`anthropic.claude-haiku-4-5-20251001-v1:0`
as primary, `anthropic.claude-3-haiku-20240307-v1:0` as fallback) generate
explanatory narrative text only. They contribute nothing to any numeric
prediction. Every numeric prediction and every accuracy value reported derives
from the gradient-boosting models and the survival models trained on the
challenge data.

Substituting any permitted model for the primary or fallback changes narrative
wording, invocation cost, and invocation latency while leaving every value in
every submission output and every metrics report unchanged.
"""
    )


def _render_known_limitations():
    """Display known limitations of the prediction system."""
    st.header("Known Limitations")
    st.markdown(
        """
- **Limited historical data** for some bridges (fewer than 3 inspection records),
  which reduces prediction reliability for those assets
- **Pavement model is cross-sectional**: 93.7% of labeled pavement rows are
  first-measurement observations, so cross-sectional features (current IRI,
  distress, surface type, functional system, AADT) carry the model rather than
  longitudinal trends
- **Cannot predict sudden catastrophic events** (floods, vehicle strikes,
  earthquakes) that cause immediate structural damage
- **Model accuracy bounds**: predictions have associated uncertainty intervals;
  validation RMSE/MAE metrics indicate expected error ranges
- **Requires professional engineering review** before any maintenance or safety
  decisions are made — predictions are decision-support tools only
- **Geographic scope limited to Delaware only** — models were trained on
  Delaware data and may not generalize to other states
- **IRI direction inversion**: Higher IRI = worse pavement condition, while
  higher NBI rating = better bridge condition. Every component applies the
  asset-class-specific direction.
"""
    )


def _render_future_vision():
    """Display future evolution roadmap for the system."""
    st.header("How This Could Evolve")
    st.markdown(
        """
- **Data pipeline automation** for recurring inspections — automatically ingest
  new inspection data as it becomes available and refresh predictions
- **Integration with DelDOT asset management systems** — connect predictions
  directly to maintenance scheduling and work order systems
- **Expansion to pavement and other asset types** — apply the same predictive
  approach to roadway surfaces, culverts, and other infrastructure
- **Incorporation of real-time sensor data** — leverage IoT sensors for
  continuous structural health monitoring and dynamic risk updates
"""
    )
