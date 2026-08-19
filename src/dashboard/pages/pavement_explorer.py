"""Pavement Explorer page.

Validates: Requirements 8.1, 8.2, 8.3, 8.5, 8.6, 8.7, 8.9
Select a segment by ID, show IRI history across ascending measurement_sequence,
predicted next_iri with interval bounds, deterioration probability, top
contributing factors, fields grouped per Pavement_Schema, and data-quality
indicators.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.dashboard.components.charts import (
    TIER_COLORS,
    format_feature_name,
)
from src.dashboard.components.disclaimer import show_disclaimer
from src.dashboard.pavement_loader import (
    load_pavement_features,
    load_pavement_history,
    load_pavement_predictions,
    load_pavement_schema,
    load_prioritized_pavement,
)

# IRI condition thresholds (from pavement_dashboard_schema.json)
_IRI_GOOD_BELOW = 95.0
_IRI_FAIR_UPPER = 170.0

# Color palette for IRI classes
_IRI_CLASS_COLORS: dict[str, str] = {
    "Good": "#388e3c",
    "Fair": "#fbc02d",
    "Poor": "#d32f2f",
}


def render() -> None:
    """Render the Pavement Explorer page."""
    st.title("Pavement Explorer")
    show_disclaimer()

    # --- Load prediction data ---
    predictions = load_pavement_predictions()
    prioritized = load_prioritized_pavement()

    # R8.9: If prioritized_pavement.csv is absent, show named message but
    # continue rendering other views without an error state.
    prioritized_available = not prioritized.empty
    if not prioritized_available:
        st.info(
            "outputs/predictions/prioritized_pavement.csv not found. "
            "Produce it with: `make predict`"
        )

    # Determine segment source: prefer prioritized (has all enrichments),
    # fall back to predictions, then features.
    if prioritized_available:
        source_df = prioritized
    elif not predictions.empty:
        source_df = predictions
    else:
        # Try features as last resort
        features = load_pavement_features()
        if features.empty:
            st.info(
                "No pavement data available. "
                "Please run the pipeline first (`make all`)."
            )
            return
        source_df = features

    # --- Segment selection (R8.3) ---
    segment_ids = sorted(
        source_df["challenge_segment_id"].dropna().unique().tolist()
    )
    if not segment_ids:
        st.warning("No segment identifiers found in the loaded data.")
        return

    # Support pre-selection from priority table
    pre_selected = st.session_state.pop("selected_segment", None)
    default_idx = 0
    if pre_selected and pre_selected in segment_ids:
        default_idx = segment_ids.index(pre_selected)

    selected_segment = st.selectbox(
        "Select Segment ID",
        options=segment_ids,
        index=default_idx,
    )

    st.markdown(f"### Segment: `{selected_segment}`")

    # --- Resolve segment row from prioritized or predictions ---
    segment_row = _get_segment_row(selected_segment, prioritized, predictions)

    # --- IRI History (R8.3: across ascending measurement_sequence) ---
    st.subheader("IRI History")
    _render_iri_history(selected_segment)

    st.markdown("---")

    # --- Prediction Metrics (R8.3, R8.7) ---
    st.subheader("Prediction Summary")
    _render_prediction_metrics(segment_row)

    st.markdown("---")

    # --- Top Contributing Factors (R8.3) ---
    st.subheader("Top Contributing Factors")
    _render_contributing_factors(segment_row)

    st.markdown("---")

    # --- Field Groupings per Pavement_Schema (R8.2) ---
    st.subheader("Segment Details")
    _render_schema_grouped_fields(segment_row)

    st.markdown("---")

    # --- Data-Quality Panel (R8.6) ---
    st.subheader("Data Quality")
    _render_data_quality_panel(segment_row)


# ---------------------------------------------------------------------------
# Helper: resolve segment row
# ---------------------------------------------------------------------------


def _get_segment_row(
    segment_id: str,
    prioritized: pd.DataFrame,
    predictions: pd.DataFrame,
) -> pd.Series | None:
    """Find the best available data row for the selected segment.

    Prefers prioritized (richest columns), then predictions.
    Returns None if the segment cannot be found in either source.
    """
    for df in (prioritized, predictions):
        if df.empty:
            continue
        match = df[df["challenge_segment_id"] == segment_id]
        if not match.empty:
            return match.iloc[0]
    return None


# ---------------------------------------------------------------------------
# IRI History
# ---------------------------------------------------------------------------


def _render_iri_history(segment_id: str) -> None:
    """Display IRI measurements across ascending measurement_sequence."""
    history = load_pavement_history(segment_id)

    if history.empty:
        st.info("No IRI history available for this segment.")
        return

    if "iri" not in history.columns:
        st.info("IRI column not present in history data.")
        return

    # Build the chart
    fig = go.Figure()

    x_values = (
        history["measurement_sequence"]
        if "measurement_sequence" in history.columns
        else list(range(1, len(history) + 1))
    )

    fig.add_trace(
        go.Scatter(
            x=x_values,
            y=history["iri"],
            mode="lines+markers",
            line=dict(color="#1976d2", width=2),
            marker=dict(size=6),
            name="IRI",
        )
    )

    # Add IRI threshold bands as horizontal lines
    fig.add_hline(
        y=_IRI_GOOD_BELOW,
        line_dash="dash",
        line_color="#388e3c",
        annotation_text="Good/Fair (95)",
        annotation_position="top right",
    )
    fig.add_hline(
        y=_IRI_FAIR_UPPER,
        line_dash="dash",
        line_color="#d32f2f",
        annotation_text="Fair/Poor (170)",
        annotation_position="top right",
    )

    fig.update_layout(
        xaxis_title="Measurement Sequence",
        yaxis_title="IRI (in/mi)",
        height=300,
        margin=dict(t=20, b=40, l=40, r=20),
        showlegend=False,
    )

    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        f"IRI measurements for segment {segment_id} "
        f"({len(history)} observation{'s' if len(history) != 1 else ''})."
    )


# ---------------------------------------------------------------------------
# Prediction Metrics
# ---------------------------------------------------------------------------


def _iri_to_class(iri: float) -> str:
    """Map an IRI value to its condition class."""
    if iri < _IRI_GOOD_BELOW:
        return "Good"
    elif iri <= _IRI_FAIR_UPPER:
        return "Fair"
    else:
        return "Poor"


def _confidence_statement(lower: float, upper: float, coverage: float) -> str:
    """Produce a one-sentence plain-language confidence statement (R8.7)."""
    width = upper - lower
    coverage_pct = int(coverage * 100)
    if width < 20:
        qualifier = "high"
    elif width < 50:
        qualifier = "moderate"
    else:
        qualifier = "low"
    return (
        f"There is {coverage_pct}% confidence the true next IRI falls "
        f"between {lower:.1f} and {upper:.1f} (interval width {width:.1f}), "
        f"indicating {qualifier} prediction certainty."
    )


def _render_prediction_metrics(row: pd.Series | None) -> None:
    """Display predicted next_iri, interval, probability, and confidence."""
    if row is None:
        st.info("No predictions available for this segment.")
        return

    # --- Predicted next IRI ---
    predicted_iri = row.get("predicted_next_iri")
    if pd.isna(predicted_iri) if predicted_iri is not None else True:
        st.info("No IRI prediction available for this segment.")
        return

    predicted_iri = float(predicted_iri)
    predicted_class = _iri_to_class(predicted_iri)
    class_color = _IRI_CLASS_COLORS.get(predicted_class, "#757575")

    # Interval bounds
    lower = row.get("predicted_next_iri_lower")
    upper = row.get("predicted_next_iri_upper")
    coverage = row.get("interval_nominal_coverage", 0.90)

    lower = float(lower) if pd.notna(lower) else None
    upper = float(upper) if pd.notna(upper) else None
    coverage = float(coverage) if pd.notna(coverage) else 0.90

    # Deterioration probability
    prob = row.get("prob_iri_increase_ge_10")
    prob = float(prob) if pd.notna(prob) else None

    # --- Metrics row ---
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Predicted Next IRI", f"{predicted_iri:.1f}")
        # R8.5: text label adjacent to color for IRI_Class
        st.markdown(
            f"Condition: :{_streamlit_color(class_color)}[**{predicted_class}**]"
        )

    with col2:
        if prob is not None:
            st.metric("Deterioration Probability", f"{prob:.1%}")
            _render_probability_confidence(prob)
        else:
            st.metric("Deterioration Probability", "N/A")

    with col3:
        # Priority tier (R8.5: text label adjacent to color)
        tier = row.get("priority_tier")
        if pd.notna(tier) if tier is not None else False:
            tier_str = str(tier)
            tier_color = TIER_COLORS.get(tier_str, "#757575")
            st.metric("Priority Tier", tier_str)
            st.markdown(
                f":{_streamlit_color(tier_color)}[**{tier_str}**]"
            )
        else:
            risk_score = row.get("risk_score")
            if pd.notna(risk_score) if risk_score is not None else False:
                st.metric("Risk Score", f"{float(risk_score):.1f}")
            else:
                st.metric("Priority Tier", "N/A")

    # --- Confidence Interval Visualization ---
    if lower is not None and upper is not None:
        st.subheader("Prediction Confidence Interval")
        st.markdown(
            f"**Interval**: [{lower:.1f}, {upper:.1f}] | "
            f"**Width**: {upper - lower:.1f} IRI units | "
            f"**Coverage**: {int(coverage * 100)}%"
        )

        # R8.7: one-sentence plain-language confidence statement
        st.markdown(f"*{_confidence_statement(lower, upper, coverage)}*")

        # Chart
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=[lower, predicted_iri, upper],
                y=["Prediction"] * 3,
                mode="markers+lines",
                marker=dict(
                    size=[10, 14, 10],
                    color=["#1976d2", "#d32f2f", "#1976d2"],
                ),
                line=dict(color="#1976d2", width=3),
                name="Prediction Interval",
            )
        )
        fig.update_layout(
            xaxis_title="IRI (in/mi)",
            yaxis=dict(showticklabels=False),
            height=150,
            margin=dict(t=20, b=40, l=20, r=20),
            showlegend=False,
        )
        st.plotly_chart(fig, use_container_width=True)


def _render_probability_confidence(prob: float) -> None:
    """Display a one-sentence plain-language confidence statement for probability (R8.7)."""
    if prob >= 0.7:
        qualifier = "high likelihood"
    elif prob >= 0.3:
        qualifier = "moderate likelihood"
    else:
        qualifier = "low likelihood"
    st.markdown(
        f"*This segment has a {qualifier} ({prob:.0%}) of experiencing "
        f"an IRI increase of 10 or more units.*"
    )


# ---------------------------------------------------------------------------
# Contributing Factors
# ---------------------------------------------------------------------------


def _render_contributing_factors(row: pd.Series | None) -> None:
    """Display ranked top contributing factors."""
    if row is None:
        st.info("Contributing factors not available.")
        return

    factors_raw = row.get("top_contributing_factors")
    if pd.isna(factors_raw) if factors_raw is not None else True:
        st.info("Contributing factor explanations not available for this segment.")
        return

    factors = str(factors_raw).split("; ")
    for i, factor in enumerate(factors, 1):
        st.markdown(f"{i}. {format_feature_name(factor)}")

    attribution = row.get("attribution_method")
    if pd.notna(attribution) if attribution is not None else False:
        st.caption(f"Attribution method: {attribution}")


# ---------------------------------------------------------------------------
# Schema-Grouped Fields (R8.2)
# ---------------------------------------------------------------------------


def _render_schema_grouped_fields(row: pd.Series | None) -> None:
    """Display segment fields grouped per Pavement_Schema."""
    if row is None:
        st.info("No segment details available.")
        return

    schema = load_pavement_schema()
    if not schema:
        st.info("Pavement schema not available.")
        return

    # Group definitions from schema
    groups = [
        ("Identifiers", schema.get("identifiers", [])),
        ("Current Condition", schema.get("current_condition", [])),
        ("Asset Context", schema.get("asset_context", [])),
        ("Prediction Fields", schema.get("prediction_fields", [])),
        ("Data Quality", schema.get("data_quality", [])),
    ]

    for group_name, fields in groups:
        available_fields = [f for f in fields if f in row.index and pd.notna(row.get(f))]
        if not available_fields:
            continue

        st.markdown(f"**{group_name}**")
        cols = st.columns(min(len(available_fields), 3))
        for idx, field in enumerate(available_fields):
            col = cols[idx % len(cols)]
            value = row[field]
            display_name = format_feature_name(field)

            # R8.5: text label adjacent to color for condition/tier values
            if field == "current_condition":
                iri_class = str(value)
                color = _IRI_CLASS_COLORS.get(iri_class, "#757575")
                col.markdown(
                    f"{display_name}: :{_streamlit_color(color)}[**{iri_class}**]"
                )
            elif field == "priority_tier":
                tier_str = str(value)
                color = TIER_COLORS.get(tier_str, "#757575")
                col.markdown(
                    f"{display_name}: :{_streamlit_color(color)}[**{tier_str}**]"
                )
            elif isinstance(value, float):
                col.markdown(f"{display_name}: **{value:.2f}**")
            else:
                col.markdown(f"{display_name}: **{value}**")
        st.markdown("")


# ---------------------------------------------------------------------------
# Data-Quality Panel (R8.6)
# ---------------------------------------------------------------------------


def _render_data_quality_panel(row: pd.Series | None) -> None:
    """Display data-quality indicators for the selected segment.

    Shows iri_extreme_flag, iri_date_is_fallback, and which distress
    measures are missing.
    """
    if row is None:
        st.info("Data quality information not available.")
        return

    col1, col2 = st.columns(2)

    with col1:
        # IRI extreme flag
        extreme_flag = row.get("iri_extreme_flag")
        if pd.notna(extreme_flag) if extreme_flag is not None else False:
            if bool(extreme_flag):
                st.warning("IRI Extreme Flag: **Yes** — IRI outside typical range [0, 400]")
            else:
                st.success("IRI Extreme Flag: **No** — IRI within typical range")
        else:
            st.info("IRI extreme flag information not available.")

        # IRI date is fallback
        date_fallback = row.get("iri_date_is_fallback")
        if pd.notna(date_fallback) if date_fallback is not None else False:
            if bool(date_fallback):
                st.warning(
                    "IRI Date Is Fallback: **Yes** — measurement date uses a "
                    "fallback value; human review recommended."
                )
            else:
                st.success("IRI Date Is Fallback: **No**")
        else:
            st.info("IRI date fallback information not available.")

    with col2:
        # Distress measures missing
        distress_fields = ["cracking_percent", "rutting", "faulting"]
        missing_distress = []
        for field in distress_fields:
            value = row.get(field)
            if value is None or (pd.isna(value) if value is not None else True):
                missing_distress.append(format_feature_name(field))

        if missing_distress:
            st.warning(
                f"**Missing distress measures** ({len(missing_distress)} of 3): "
                + ", ".join(missing_distress)
            )
        else:
            st.success("All distress measures present (cracking, rutting, faulting).")

        # Low confidence flag
        low_conf = row.get("low_confidence")
        if pd.notna(low_conf) if low_conf is not None else False:
            if bool(low_conf):
                st.warning(
                    "Low Confidence: **Yes** — one or more model-required "
                    "features were missing for this observation."
                )
            else:
                st.success("Low Confidence: **No**")


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


def _streamlit_color(hex_color: str) -> str:
    """Map a hex color to the closest Streamlit markdown color name.

    Streamlit supports: red, orange, green, blue, violet, gray/grey.
    """
    color_map = {
        "#d32f2f": "red",
        "#f57c00": "orange",
        "#fbc02d": "orange",
        "#388e3c": "green",
        "#1976d2": "blue",
        "#7b1fa2": "violet",
        "#757575": "gray",
    }
    return color_map.get(hex_color, "blue")
