"""Bridge Explorer page.

Validates: Requirement 7.2
Select a bridge by ID, show predicted next rating, deterioration probability,
confidence interval, SHAP top features, and condition class transition risk.
"""

import streamlit as st
import plotly.graph_objects as go
import pandas as pd

from src.dashboard.components.charts import format_feature_name
from src.dashboard.components.disclaimer import show_disclaimer
from src.dashboard.components.uncertainty import show_uncertainty_flag
from src.dashboard.data_loader import load_merged_data, load_shap_values, load_feature_importance, load_inspection_history


def render():
    """Render the Bridge Explorer page."""
    st.title("Bridge Explorer")
    show_disclaimer()

    data = load_merged_data()
    if data.empty:
        st.info("No data available. Please run the pipeline first (`make all`).")
        return

    # Load additional data for new sections
    shap_df = load_shap_values()
    feature_imp = load_feature_importance()
    history = load_inspection_history()

    # Bridge selection
    bridge_ids = sorted(data["challenge_bridge_id"].dropna().unique().tolist())

    # Check for session state pre-selection from priority table
    pre_selected = st.session_state.pop("selected_bridge", None)
    default_idx = 0
    if pre_selected and pre_selected in bridge_ids:
        default_idx = bridge_ids.index(pre_selected)

    selected_bridge = st.selectbox(
        "Select Bridge ID",
        options=bridge_ids,
        index=default_idx,
    )

    bridge_data = data[data["challenge_bridge_id"] == selected_bridge]
    if bridge_data.empty:
        st.warning(f"No predictions found for bridge {selected_bridge}.")
        return

    row = bridge_data.iloc[0]

    st.markdown(f"### Bridge: `{selected_bridge}`")

    # --- Condition Comparison (Req 5) ---
    st.subheader("Condition Comparison")
    _render_condition_comparison(row)

    st.markdown("---")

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

    st.markdown("---")
    # --- SHAP Feature Importance (Req 6) ---
    _render_shap_chart(row, shap_df, feature_imp)

    st.markdown("---")
    # --- Risk Score Decomposition (Req 7) ---
    st.subheader("Risk Score Decomposition")
    _render_risk_decomposition(row)

    st.markdown("---")
    # --- Historical Trend Sparkline (Req 8) ---
    st.subheader("Historical Trend")
    _render_sparkline(row, history)


def _compute_direction_arrow(current: float, predicted: float) -> tuple:
    """Compute arrow direction, color, and label.

    Returns (arrow_symbol, color, label):
    - predicted - current > 0.1  → ('↑', 'green', 'Improving')
    - predicted - current < -0.1 → ('↓', 'red', 'Deteriorating')
    - |predicted - current| <= 0.1 → ('→', 'gray', 'Stable')
    """
    diff = predicted - current
    if diff > 0.1:
        return ("↑", "green", "Improving")
    elif diff < -0.1:
        return ("↓", "red", "Deteriorating")
    else:
        return ("→", "gray", "Stable")


def _render_condition_comparison(row: pd.Series):
    """Display side-by-side current vs predicted rating with directional arrow.

    Shows condition class labels (Good/Fair/Poor) for both ratings.
    Handles unavailable current rating gracefully.
    """
    current_rating = row.get("lowest_applicable_rating")
    predicted_rating = row["predicted_next_rating"]

    if pd.isna(current_rating):
        # Current rating unavailable — show only predicted
        predicted_class = _rating_to_class(predicted_rating)
        st.markdown(
            f"**Predicted Rating**: {predicted_rating:.2f} "
            f"({predicted_class})"
        )
        st.info("Current condition rating is unavailable for comparison.")
        return

    current_rating = float(current_rating)
    predicted_rating = float(predicted_rating)

    current_class = _rating_to_class(current_rating)
    predicted_class = _rating_to_class(predicted_rating)
    arrow, color, label = _compute_direction_arrow(current_rating, predicted_rating)

    col1, col2, col3 = st.columns([2, 1, 2])

    with col1:
        st.markdown("**Current Rating**")
        st.markdown(f"### {current_rating:.1f}")
        st.markdown(f"Condition: **{current_class}**")

    with col2:
        st.markdown("&nbsp;")
        st.markdown(
            f"<h2 style='text-align:center; color:{color};'>{arrow}</h2>"
            f"<p style='text-align:center; color:{color};'><strong>{label}</strong></p>",
            unsafe_allow_html=True,
        )

    with col3:
        st.markdown("**Predicted Rating**")
        st.markdown(f"### {predicted_rating:.1f}")
        st.markdown(f"Condition: **{predicted_class}**")


def _rating_to_class(rating: float) -> str:
    """Convert a numeric rating to condition class."""
    if rating >= 7:
        return "Good"
    elif rating >= 5:
        return "Fair"
    else:
        return "Poor"


def _compute_risk_components(row: pd.Series) -> list:
    """Compute the six risk score components for a single bridge.

    Returns a list of dicts, each with keys:
    - name: component display name
    - weight: fractional weight in composite score
    - raw_value: normalized 0-1 value for this component
    - contribution: weight * raw_value
    - is_default: True if the raw data was missing and a default was used
    """
    import math

    # 1. Predicted Rating Severity
    predicted_rating = float(row.get("predicted_next_rating", 5.0))
    predicted_rating = max(0.0, min(9.0, predicted_rating))
    rating_risk = (9.0 - predicted_rating) / 9.0

    # 2. Deterioration Probability
    deterioration_prob = float(row.get("deterioration_probability", 0.0))
    deterioration_prob = max(0.0, min(1.0, deterioration_prob))

    # 3. Condition Severity
    condition_class = row.get("condition_class", "Fair")
    severity_map = {"Poor": 1.0, "Fair": 0.5, "Good": 0.0}
    condition_severity = severity_map.get(condition_class, 0.5)

    # 4. Traffic Volume (log-normalized AADT)
    aadt_val = float(row.get("aadt", 0) or 0)
    log_aadt = math.log(max(aadt_val, 0) + 1)
    log_max_aadt = math.log(200_001)
    aadt_normalized = min(log_aadt / log_max_aadt, 1.0)

    # 5. Survival Hazard (default 0.5 if missing)
    survival_hazard_raw = row.get("survival_hazard_score")
    survival_hazard_is_default = pd.isna(survival_hazard_raw) if survival_hazard_raw is not None else True
    if survival_hazard_is_default:
        survival_hazard = 0.5
    else:
        survival_hazard = float(survival_hazard_raw)
    survival_hazard = max(0.0, min(1.0, survival_hazard))

    # 6. Geographic Cluster Factor (default 0.5 if missing)
    cluster_factor_raw = row.get("cluster_factor")
    cluster_factor_is_default = pd.isna(cluster_factor_raw) if cluster_factor_raw is not None else True
    if cluster_factor_is_default:
        cluster_factor = 0.5
    else:
        cluster_factor = float(cluster_factor_raw)
    cluster_factor = max(0.0, min(1.0, cluster_factor))

    return [
        {"name": "Predicted Rating Severity", "weight": 0.25, "raw_value": rating_risk,
         "contribution": 0.25 * rating_risk, "is_default": False},
        {"name": "Deterioration Probability", "weight": 0.30, "raw_value": deterioration_prob,
         "contribution": 0.30 * deterioration_prob, "is_default": False},
        {"name": "Condition Severity", "weight": 0.15, "raw_value": condition_severity,
         "contribution": 0.15 * condition_severity, "is_default": False},
        {"name": "Traffic Volume", "weight": 0.10, "raw_value": aadt_normalized,
         "contribution": 0.10 * aadt_normalized, "is_default": False},
        {"name": "Survival Hazard", "weight": 0.10, "raw_value": survival_hazard,
         "contribution": 0.10 * survival_hazard, "is_default": survival_hazard_is_default},
        {"name": "Geographic Cluster", "weight": 0.10, "raw_value": cluster_factor,
         "contribution": 0.10 * cluster_factor, "is_default": cluster_factor_is_default},
    ]


def _render_risk_decomposition(row: pd.Series):
    """Display horizontal stacked bar chart showing risk score decomposition.

    Shows 6 components as stacked segments with labels indicating
    component name and numeric contribution. Displays total composite
    risk score adjacent to the bar chart.
    """
    components = _compute_risk_components(row)

    # Compute total composite risk score
    total_risk = sum(c["contribution"] for c in components)

    # Display total risk score
    st.markdown(f"**Composite Risk Score: {total_risk:.3f}**")

    # Color palette for components
    colors = ["#d32f2f", "#f57c00", "#fbc02d", "#388e3c", "#1976d2", "#7b1fa2"]

    # Build horizontal stacked bar chart
    fig = go.Figure()

    for i, comp in enumerate(components):
        label = f"{comp['name']}: {comp['contribution']:.1f}"
        if comp["is_default"]:
            label += " (default)"

        fig.add_trace(go.Bar(
            x=[comp["contribution"]],
            y=["Risk Score"],
            orientation="h",
            name=comp["name"],
            marker_color=colors[i],
            text=[label],
            textposition="inside",
            insidetextanchor="middle",
            hovertemplate=(
                f"<b>{comp['name']}</b><br>"
                f"Weight: {comp['weight']:.0%}<br>"
                f"Raw Value: {comp['raw_value']:.2f}<br>"
                f"Contribution: {comp['contribution']:.3f}"
                "<extra></extra>"
            ),
        ))

    fig.update_layout(
        barmode="stack",
        title="Risk Score Decomposition",
        xaxis_title="Risk Score Contribution",
        yaxis=dict(showticklabels=False),
        height=200,
        margin=dict(t=40, b=40, l=20, r=20),
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=-0.6, xanchor="center", x=0.5),
    )

    st.plotly_chart(fig, use_container_width=True)


def _get_bridge_shap_top5(obs_id, shap_df: pd.DataFrame) -> pd.DataFrame | None:
    """Extract top 5 SHAP features for a specific observation.

    Validates: Requirements 6.1, 6.2

    Parameters
    ----------
    obs_id : str or numeric
        The inspection_observation_id for the selected bridge.
    shap_df : pd.DataFrame
        Full SHAP values dataframe with 'inspection_observation_id' column.

    Returns
    -------
    pd.DataFrame | None
        DataFrame with columns ['feature', 'shap_value'] sorted by |shap_value| desc,
        limited to top 5. Returns None if observation not found.
    """
    if shap_df.empty or "inspection_observation_id" not in shap_df.columns:
        return None

    row_match = shap_df[shap_df["inspection_observation_id"] == obs_id]
    if row_match.empty:
        return None

    row = row_match.iloc[0].drop("inspection_observation_id")
    # Ensure numeric values only (drop any non-numeric columns that may remain)
    row = pd.to_numeric(row, errors="coerce").dropna()
    if row.empty:
        return None

    abs_values = row.abs()
    top5_features = abs_values.nlargest(5).index.tolist()

    result = pd.DataFrame({
        "feature": top5_features,
        "shap_value": [row[f] for f in top5_features],
    })
    return result


def _get_global_top5(feature_imp: dict) -> pd.DataFrame:
    """Extract top 5 global feature importances from feature_importance.json.

    Validates: Requirements 6.3, 6.5

    Parameters
    ----------
    feature_imp : dict
        Feature importance dictionary with a 'regression' key mapping
        feature names to importance values.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns ['feature', 'importance'] sorted by importance desc,
        limited to top 5.
    """
    regression = feature_imp.get("regression", {})
    sorted_features = sorted(regression.items(), key=lambda x: x[1], reverse=True)
    top5 = sorted_features[:5]

    return pd.DataFrame(top5, columns=["feature", "importance"])


def _render_shap_chart(row: pd.Series, shap_df: pd.DataFrame, feature_imp: dict):
    """Display horizontal bar chart of top 5 features for selected bridge.

    Validates: Requirements 6.1, 6.2, 6.3, 6.4, 6.5

    Logic:
    1. Look up bridge's observation in shap_df by inspection_observation_id
    2. If found: use per-bridge SHAP values, color by direction
       (green for positive contribution, red for negative)
       Axis label: "SHAP Value (impact on predicted rating)"
    3. If not found: fall back to top 5 from feature_importance.json['regression']
       Show visible label: "Showing global feature importance (bridge-specific not available)"
       Axis label: "Feature Importance"
    4. Format feature names: replace underscores with spaces, title case

    Parameters
    ----------
    row : pd.Series
        Bridge data row with 'inspection_observation_id' column.
    shap_df : pd.DataFrame
        Full SHAP values dataframe.
    feature_imp : dict
        Feature importance dictionary from load_feature_importance().
    """
    st.subheader("Feature Importance")

    obs_id = row.get("inspection_observation_id")
    bridge_shap = None

    if obs_id is not None and not shap_df.empty:
        bridge_shap = _get_bridge_shap_top5(obs_id, shap_df)

    if bridge_shap is not None:
        # Per-bridge SHAP values available
        features = [format_feature_name(f) for f in bridge_shap["feature"]]
        values = bridge_shap["shap_value"].tolist()
        colors = ["#388e3c" if v >= 0 else "#d32f2f" for v in values]
        x_axis_label = "SHAP Value (impact on predicted rating)"

        fig = go.Figure(go.Bar(
            x=values,
            y=features,
            orientation="h",
            marker_color=colors,
        ))
        fig.update_layout(
            title="Top 5 Contributing Features (Per-Bridge SHAP)",
            xaxis_title=x_axis_label,
            yaxis_title="Feature",
            yaxis=dict(autorange="reversed"),
            height=300,
            margin=dict(t=40, b=40, l=20, r=20),
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        # Fall back to global feature importance
        st.info("Showing global feature importance (bridge-specific not available)")

        global_top5 = _get_global_top5(feature_imp)
        if global_top5.empty:
            st.warning("Feature importance data is not available.")
            return

        features = [format_feature_name(f) for f in global_top5["feature"]]
        values = global_top5["importance"].tolist()
        x_axis_label = "Feature Importance"

        fig = go.Figure(go.Bar(
            x=values,
            y=features,
            orientation="h",
            marker_color="#1976d2",
        ))
        fig.update_layout(
            title="Top 5 Global Feature Importance",
            xaxis_title=x_axis_label,
            yaxis_title="Feature",
            yaxis=dict(autorange="reversed"),
            height=300,
            margin=dict(t=40, b=40, l=20, r=20),
        )
        st.plotly_chart(fig, use_container_width=True)


def _render_sparkline(row: pd.Series, history: pd.DataFrame):
    """Render compact sparkline of historical ratings for the selected bridge.

    Parameters
    ----------
    row : pd.Series
        Current bridge data row (for bridge ID).
    history : pd.DataFrame
        Full inspection history dataframe.
    """
    bridge_id = row.get("challenge_bridge_id")

    if history.empty or bridge_id is None:
        st.info("Historical inspection data is not available.")
        return

    # Filter history to selected bridge
    bridge_history = history[history["challenge_bridge_id"] == bridge_id].copy()

    # Need at least 2 data points for a trend line
    if len(bridge_history) < 2:
        st.info("Insufficient history for trend visualization (fewer than 2 inspections).")
        return

    # Sort by year chronologically
    bridge_history = bridge_history.sort_values("snapshot_year")

    # Plot line chart
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=bridge_history["snapshot_year"],
        y=bridge_history["lowest_applicable_rating"],
        mode="lines+markers",
        line=dict(color="#1976d2", width=2),
        marker=dict(size=6),
        name="Rating",
    ))
    fig.update_layout(
        xaxis_title="Inspection Year",
        yaxis_title="Rating",
        yaxis=dict(range=[0, 9], showticklabels=True),
        xaxis=dict(showticklabels=True),
        height=200,
        margin=dict(t=20, b=40, l=40, r=20),
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True)
