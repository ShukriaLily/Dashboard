"""Model Confidence page — explains prediction confidence in plain English.

Validates: Requirements 9.1, 9.2, 9.3, 10.1, 10.2, 10.3, 10.4, 13.2, 13.4
"""

import streamlit as st
import pandas as pd
import plotly.express as px

from src.dashboard.components.disclaimer import show_disclaimer
from src.dashboard.data_loader import load_merged_data, load_training_report


def render():
    """Render the Model Confidence page."""
    show_disclaimer()

    st.title("Model Confidence")

    _render_plain_english_section()

    st.markdown("---")
    data = load_merged_data()

    if data.empty:
        st.info("Prediction data unavailable. Run the prediction pipeline first.")
        return

    st.subheader("Prediction Interval Distribution")
    _render_confidence_histogram(data)

    st.markdown("---")
    st.subheader("Validation Accuracy")
    _render_trust_indicators()

    st.markdown("---")
    st.subheader("Reasonableness Checks")
    _render_reasonableness_checks(data)


def _render_plain_english_section():
    """Display 'How confident are we?' explanation in plain English.

    Content rules (Req 9.3):
    - No statistical jargon (no 'standard deviation', 'p-value', 'confidence level')
    - Plain language describing prediction intervals as 'range of likely future ratings'
    - Narrower interval = higher confidence

    'When to trust / when to be skeptical' conditions (Req 9.2):
    - Bridges with fewer than 3 historical inspections
    - Bridges with extreme age (over 80 years)
    - Culvert-type structures
    - Bridges showing recent sudden rating changes (> 2 points)
    """
    st.subheader("How confident are we?")

    st.markdown(
        "For every bridge, the model provides a predicted condition rating along "
        "with a **range of likely future ratings**. Think of this range as "
        '"guardrails" — the actual future rating will most likely fall somewhere '
        "within this range."
    )

    st.markdown(
        "A **narrower range** means the model is more confident in its prediction. "
        "A **wider range** means more uncertainty — the model is less sure where "
        "the future rating will land."
    )

    st.markdown("---")

    st.subheader("When to trust / when to be skeptical")

    st.markdown(
        "Not all predictions are created equal. The model tends to be **less "
        "reliable** in the following situations:"
    )

    st.markdown(
        """
- **Bridges with fewer than 3 historical inspections** — less data means less \
reliable predictions. The model needs a track record to spot patterns.
- **Bridges older than 80 years** — extreme age introduces additional \
unpredictability. Very old structures can behave in ways the model hasn't seen enough of.
- **Culvert-type structures** — these behave differently from standard bridges \
and the model has fewer examples to learn from.
- **Bridges with recent sudden rating changes (more than 2 points)** — sudden \
shifts are hard to predict. If a bridge's rating jumped or dropped sharply in the \
recent past, the model may struggle to anticipate what comes next.
"""
    )

    st.info(
        "When any of these conditions apply, treat the prediction as a starting "
        "point for discussion rather than a definitive answer. Always pair model "
        "outputs with on-the-ground engineering judgment."
    )


def _compute_interval_widths(data: pd.DataFrame) -> tuple[pd.Series, int]:
    """Compute interval widths and count of bridges with missing data.

    Parameters
    ----------
    data : pd.DataFrame
        Merged data with 'prediction_interval_upper' and 'prediction_interval_lower' columns.

    Returns
    -------
    tuple[pd.Series, int]
        (valid_widths, n_omitted) where valid_widths contains only non-null interval widths.
    """
    if (
        "prediction_interval_upper" not in data.columns
        or "prediction_interval_lower" not in data.columns
    ):
        return pd.Series(dtype=float), len(data)

    widths = data["prediction_interval_upper"] - data["prediction_interval_lower"]
    valid_mask = widths.notna()
    n_omitted = int((~valid_mask).sum())
    valid_widths = widths[valid_mask]

    return valid_widths, n_omitted


def _render_confidence_histogram(data: pd.DataFrame):
    """Render histogram of prediction interval widths.

    x-axis: interval width in rating-point units
    Minimum 10 bins (using nbins=20).
    Excludes bridges with missing interval data.
    Shows count of omitted bridges (Req 10.4).
    """
    valid_widths, n_omitted = _compute_interval_widths(data)

    if valid_widths.empty:
        st.info("No prediction interval data available to display.")
        return

    fig = px.histogram(
        x=valid_widths,
        nbins=20,
        labels={"x": "Interval Width (rating points)", "y": "Number of Bridges"},
    )
    fig.update_layout(
        xaxis_title="Interval Width (rating points)",
        yaxis_title="Number of Bridges",
        showlegend=False,
    )
    fig.update_xaxes(showticklabels=True)
    fig.update_yaxes(showticklabels=True)

    st.plotly_chart(fig, use_container_width=True)

    if n_omitted > 0:
        st.caption(
            f"{n_omitted} bridges omitted due to missing interval data"
        )


def _render_trust_indicators():
    """Display validation accuracy as plain-language trust tiers.

    Tiers (Req 10.2):
    - MAE < 0.5: "High Accuracy" (green)
    - 0.5 <= MAE <= 1.0: "Moderate Accuracy" (yellow/orange)
    - MAE > 1.0: "Low Accuracy" (red)
    """
    report = load_training_report()

    if not report:
        st.info(
            "Training report not available. Run the training pipeline to generate "
            "validation metrics."
        )
        return

    # Extract MAE — try ensemble average of regression models
    mae = _extract_mae(report)

    if mae is None:
        st.info(
            "Validation MAE metric not found in the training report."
        )
        return

    # Display the tier
    if mae < 0.5:
        st.success(
            f"**High Accuracy** — The model's average prediction error is "
            f"{mae:.3f} rating points, which is less than half a point. "
            f"Predictions are generally very close to actual outcomes."
        )
    elif mae <= 1.0:
        st.warning(
            f"**Moderate Accuracy** — The model's average prediction error is "
            f"{mae:.3f} rating points. Predictions are reasonably close but "
            f"may differ from actual outcomes by up to about one rating point."
        )
    else:
        st.error(
            f"**Low Accuracy** — The model's average prediction error is "
            f"{mae:.3f} rating points, which exceeds one full rating point. "
            f"Treat predictions with extra caution."
        )


def _extract_mae(report: dict) -> float | None:
    """Extract the best available MAE from the training report.

    Tries multiple paths in the report structure:
    1. Ensemble/overall metrics
    2. Average of regression_lgb and regression_xgb MAEs
    3. Individual model MAE

    Returns None if no MAE can be found.
    """
    # Try top-level metrics first
    if "metrics" in report:
        metrics = report["metrics"]
        if isinstance(metrics, dict) and "mae" in metrics:
            return float(metrics["mae"])
        if isinstance(metrics, dict) and "regression" in metrics:
            reg_metrics = metrics["regression"]
            if isinstance(reg_metrics, dict) and "mae" in reg_metrics:
                return float(reg_metrics["mae"])

    # Try averaging LGB and XGB regression MAEs
    mae_values = []
    for key in ("regression_lgb", "regression_xgb"):
        if key in report:
            model_data = report[key]
            if isinstance(model_data, dict) and "metrics" in model_data:
                model_metrics = model_data["metrics"]
                if isinstance(model_metrics, dict) and "mae" in model_metrics:
                    val = model_metrics["mae"]
                    if val is not None:
                        mae_values.append(float(val))

    if mae_values:
        return sum(mae_values) / len(mae_values)

    return None


def _render_reasonableness_checks(data: pd.DataFrame):
    """Display per-bridge reasonableness pass/flag labels.

    Logic (Req 10.3):
    - |predicted_change| <= 2: "Pass"
    - |predicted_change| > 2: "Flag"
    Where predicted_change = predicted_next_rating - lowest_applicable_rating.
    """
    if (
        "predicted_next_rating" not in data.columns
        or "lowest_applicable_rating" not in data.columns
    ):
        st.info("Insufficient data to perform reasonableness checks.")
        return

    # Compute predicted change
    df = data[["predicted_next_rating", "lowest_applicable_rating"]].copy()
    if "challenge_bridge_id" in data.columns:
        df["Bridge ID"] = data["challenge_bridge_id"]
    else:
        df["Bridge ID"] = data.index.astype(str)

    df["predicted_change"] = df["predicted_next_rating"] - df["lowest_applicable_rating"]

    # Drop rows where change can't be computed
    df = df.dropna(subset=["predicted_change"])

    if df.empty:
        st.info("No bridges with both predicted and last-known ratings available.")
        return

    df["abs_change"] = df["predicted_change"].abs()
    df["Status"] = df["abs_change"].apply(lambda x: "Pass" if x <= 2.0 else "Flag")

    # Summary counts
    pass_count = int((df["Status"] == "Pass").sum())
    flag_count = int((df["Status"] == "Flag").sum())

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Pass", pass_count)
    with col2:
        st.metric("Flag", flag_count)

    st.markdown(
        f"**{pass_count}** bridges have predicted changes within 2 rating points "
        f"(reasonable). **{flag_count}** bridges have predicted changes exceeding "
        f"2 rating points (flagged for review)."
    )

    # Show flagged bridges table
    if flag_count > 0:
        flagged = df[df["Status"] == "Flag"][
            ["Bridge ID", "lowest_applicable_rating", "predicted_next_rating",
             "predicted_change", "Status"]
        ].copy()
        flagged.columns = [
            "Bridge ID", "Last Known Rating", "Predicted Rating",
            "Predicted Change", "Status"
        ]
        flagged = flagged.sort_values("Predicted Change", key=abs, ascending=False)
        st.dataframe(flagged.reset_index(drop=True), use_container_width=True)
