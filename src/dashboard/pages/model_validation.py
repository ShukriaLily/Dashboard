"""Model Validation Dashboard View.

Renders the Metrics_Report contents for both Asset_Classes (bridge, pavement).
Panels per asset class for regression and classification; predicted-versus-actual
scatter with reference diagonal; residual distribution; ROC and precision-recall
curves with baseline reference lines; calibration plot; Baseline_Lift_Percentage;
plain-language interpretations; unavailable metrics with reason.

Validates: Requirements 27.1–27.13, 12.4, 12.5, 12.6, 12.7, 12.8
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve

from src.dashboard.components.charts import CB_SAFE_PALETTE, render_chart
from src.dashboard.components.disclaimer import show_disclaimer
from src.dashboard.pavement_loader import load_metrics_report

# Parquet paths for validation predictions
_VAL_PREDICTIONS_BRIDGE = "outputs/artifacts/validation_predictions_bridge.parquet"
_VAL_PREDICTIONS_PAVEMENT = "outputs/artifacts/validation_predictions_pavement.parquet"


def render():
    """Render the Model Validation page."""
    st.title("Model Validation")
    st.markdown(
        "*Accuracy evidence for both asset classes — regression and classification "
        "metrics evaluated on held-out data the models never saw during training.*"
    )
    show_disclaimer()

    # Load reports for both asset classes
    bridge_report = load_metrics_report("bridge")
    pavement_report = load_metrics_report("pavement")

    if not bridge_report and not pavement_report:
        st.error(
            "No Metrics_Report found for either asset class. "
            "Run: `make pipeline` to generate "
            "`outputs/reports/model_validation_bridge.json` and "
            "`outputs/reports/model_validation_pavement.json`."
        )
        return

    tab_bridge, tab_pavement = st.tabs(["Bridge", "Pavement"])

    with tab_bridge:
        if bridge_report:
            _render_asset_panel(bridge_report, "bridge")
        else:
            st.warning(
                "Bridge metrics report not found. "
                "Run `python -m src.models.validation_metrics` to generate "
                "`outputs/reports/model_validation_bridge.json`."
            )

    with tab_pavement:
        if pavement_report:
            _render_asset_panel(pavement_report, "pavement")
        else:
            st.warning(
                "Pavement metrics report not found. "
                "Run `python -m src.models.validation_metrics` to generate "
                "`outputs/reports/model_validation_pavement.json`."
            )


# ---------------------------------------------------------------------------
# Per-asset-class panel
# ---------------------------------------------------------------------------


def _render_asset_panel(report: dict, asset_class: str) -> None:
    """Render regression and classification panels for one asset class."""
    eval_rows = report.get("evaluation_rows", 0)

    if eval_rows == 0:
        # Show unavailable metrics with reasons
        _render_unavailable_metrics(report)
        return

    st.markdown(f"**Evaluation set**: {eval_rows:,} observations")

    # --- Regression panel ---
    reg_metrics = report.get("regression_metrics", {})
    if reg_metrics:
        st.markdown("---")
        st.subheader(f"Regression — {asset_class.title()}")
        _render_regression_metrics(reg_metrics, asset_class)

        # Load validation predictions for charts
        val_df = _load_val_predictions(asset_class)
        if val_df is not None and not val_df.empty:
            _render_regression_charts(val_df, asset_class)

    # --- Classification panel ---
    class_metrics = report.get("classification_metrics", {})
    if class_metrics:
        st.markdown("---")
        st.subheader(f"Classification — {asset_class.title()}")
        _render_classification_metrics(class_metrics)

        # Load validation predictions for curves
        val_df = _load_val_predictions(asset_class)
        if val_df is not None and not val_df.empty:
            _render_classification_charts(val_df, asset_class)

    # --- Baseline lifts ---
    baseline_lifts = class_metrics.get("baseline_lifts", [])
    if not baseline_lifts and reg_metrics:
        # Check if lifts are stored in regression section
        baseline_lifts = reg_metrics.get("baseline_lifts", [])
    if baseline_lifts:
        st.markdown("---")
        _render_baseline_lifts(baseline_lifts)

    # --- Unavailable metrics ---
    _render_unavailable_metrics(report)


# ---------------------------------------------------------------------------
# Regression metrics display (R27.2, R27.8, R27.9)
# ---------------------------------------------------------------------------


def _render_regression_metrics(reg: dict, asset_class: str) -> None:
    """Display headline regression metrics with plain-language interpretations."""
    cols = st.columns(5)

    # R_Squared (R27.2, R27.9)
    r2_metric = reg.get("r_squared", {})
    if r2_metric.get("available"):
        r2_val = r2_metric["value"]
        cols[0].metric("R² (Variance Explained)", f"{r2_val * 100:.1f}%")
        if r2_metric.get("plain_language"):
            st.info(f"📊 **R²**: {r2_metric['plain_language']}")

    # Within Tolerance (R27.2, R27.9)
    wt_metric = reg.get("within_tolerance_pct", {})
    if wt_metric.get("available"):
        cols[1].metric("Within Tolerance", f"{wt_metric['value']:.1f}%")
        if wt_metric.get("plain_language"):
            st.info(f"🎯 **Within Tolerance**: {wt_metric['plain_language']}")
    elif wt_metric.get("unavailable_reason"):
        cols[1].metric("Within Tolerance", "—")

    # RMSE
    rmse_metric = reg.get("rmse", {})
    if rmse_metric.get("available"):
        unit = rmse_metric.get("unit", "")
        cols[2].metric("RMSE", f"{rmse_metric['value']:.4f} {unit}")

    # MAE
    mae_metric = reg.get("mae", {})
    if mae_metric.get("available"):
        unit = mae_metric.get("unit", "")
        cols[3].metric("MAE", f"{mae_metric['value']:.4f} {unit}")

    # Interval Coverage (R27.2, R27.9)
    ic_metric = reg.get("interval_coverage", {})
    if ic_metric.get("available"):
        cols[4].metric("Interval Coverage", f"{ic_metric['value']:.1f}%")
        if ic_metric.get("plain_language"):
            st.info(f"📐 **Interval Coverage**: {ic_metric['plain_language']}")
    elif ic_metric.get("unavailable_reason"):
        cols[4].metric("Interval Coverage", "—")


# ---------------------------------------------------------------------------
# Regression charts (R27.4, R27.5)
# ---------------------------------------------------------------------------


def _render_regression_charts(val_df: pd.DataFrame, asset_class: str) -> None:
    """Scatter of predicted vs actual with diagonal, and residual distribution."""
    if "y_true" not in val_df.columns or "y_pred" not in val_df.columns:
        return

    y_true = val_df["y_true"].values
    y_pred = val_df["y_pred"].values
    n = len(val_df)

    col_left, col_right = st.columns(2)

    # --- Predicted vs Actual scatter (R27.4) ---
    with col_left:
        min_val = min(y_true.min(), y_pred.min()) - 0.5
        max_val = max(y_true.max(), y_pred.max()) + 0.5

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=y_true,
            y=y_pred,
            mode="markers",
            marker=dict(color=CB_SAFE_PALETTE[0], opacity=0.6, size=6),
            name="Predictions",
        ))
        # Reference diagonal (R27.4)
        fig.add_trace(go.Scatter(
            x=[min_val, max_val],
            y=[min_val, max_val],
            mode="lines",
            line=dict(color=CB_SAFE_PALETTE[4], dash="dash", width=2),
            name="Perfect prediction",
        ))
        fig.update_layout(
            title="Predicted vs. Actual",
            height=450,
            margin=dict(b=80),
        )
        unit = "IRI" if asset_class == "pavement" else "Rating"
        render_chart(
            fig,
            x_title=f"Actual ({unit})",
            y_title=f"Predicted ({unit})",
            caption=f"Points near the diagonal indicate accurate predictions for {asset_class}.",
            record_count=n,
        )

    # --- Residual distribution (R27.5) ---
    with col_right:
        residuals = y_true - y_pred  # actual minus predicted
        fig2 = go.Figure()
        fig2.add_trace(go.Histogram(
            x=residuals,
            nbinsx=30,
            marker_color=CB_SAFE_PALETTE[1],
            name="Residuals",
        ))
        fig2.add_vline(x=0, line_dash="dash", line_color=CB_SAFE_PALETTE[5])
        fig2.update_layout(
            title="Residual Distribution",
            height=450,
            margin=dict(b=80),
        )
        unit = "IRI" if asset_class == "pavement" else "Rating points"
        render_chart(
            fig2,
            x_title=f"Residual ({unit})",
            y_title="Count",
            caption="Residuals centered at zero indicate unbiased predictions.",
            record_count=n,
        )


# ---------------------------------------------------------------------------
# Classification metrics display (R27.3)
# ---------------------------------------------------------------------------


def _render_classification_metrics(class_metrics: dict) -> None:
    """Display headline classification metrics."""
    headline = class_metrics.get("headline", {})
    threshold_metrics = class_metrics.get("threshold_metrics", {})

    cols = st.columns(5)

    # AUC-ROC
    auc_roc = headline.get("auc_roc", {})
    if auc_roc.get("available"):
        cols[0].metric("AUC-ROC", f"{auc_roc['value']:.3f}")
    elif auc_roc.get("unavailable_reason"):
        cols[0].metric("AUC-ROC", "—")
        st.caption(f"Unavailable: {auc_roc['unavailable_reason']}")

    # PR-AUC
    pr_auc = headline.get("pr_auc", {})
    if pr_auc.get("available"):
        cols[1].metric("PR-AUC", f"{pr_auc['value']:.3f}")
    elif pr_auc.get("unavailable_reason"):
        cols[1].metric("PR-AUC", "—")

    # F1
    f1 = headline.get("f1", {})
    if f1.get("available"):
        cols[2].metric("F1", f"{f1['value']:.3f}")
    elif f1.get("unavailable_reason"):
        cols[2].metric("F1", "—")

    # Balanced accuracy
    ba = threshold_metrics.get("balanced_accuracy", {})
    if ba.get("available"):
        cols[3].metric("Balanced Accuracy", f"{ba['value']:.3f}")
        if ba.get("plain_language"):
            st.info(f"⚖️ **Balanced Accuracy**: {ba['plain_language']}")

    # Brier score
    brier = class_metrics.get("brier_score", {})
    if brier.get("available"):
        cols[4].metric("Brier Score", f"{brier['value']:.4f}")

    # Confusion matrix (R27.3)
    cm = class_metrics.get("confusion_matrix")
    if cm:
        st.markdown("**Confusion Matrix**")
        cm_data = {
            "": ["Actual Negative", "Actual Positive"],
            "Predicted Negative": [
                f"{cm['true_negatives']} ({cm['tn_pct']:.1f}%)",
                f"{cm['false_negatives']} ({cm['fn_pct']:.1f}%)",
            ],
            "Predicted Positive": [
                f"{cm['false_positives']} ({cm['fp_pct']:.1f}%)",
                f"{cm['true_positives']} ({cm['tp_pct']:.1f}%)",
            ],
        }
        st.dataframe(
            pd.DataFrame(cm_data).set_index(""),
            use_container_width=True,
        )
        st.caption(
            f"Total: {cm['total']:,} observations at threshold {cm['threshold']}"
        )


# ---------------------------------------------------------------------------
# Classification charts (R27.6, R27.7)
# ---------------------------------------------------------------------------


def _render_classification_charts(val_df: pd.DataFrame, asset_class: str) -> None:
    """ROC, Precision-Recall curves with baselines, and calibration plot."""
    if "y_true_class" not in val_df.columns or "y_prob" not in val_df.columns:
        return

    y_true = val_df["y_true_class"].values.astype(int)
    y_prob = val_df["y_prob"].values
    n = len(val_df)
    prevalence = y_true.mean()

    col_left, col_right = st.columns(2)

    # --- ROC curve (R27.6) ---
    with col_left:
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=fpr, y=tpr,
            mode="lines",
            line=dict(color=CB_SAFE_PALETTE[4], width=2),
            name="ROC curve",
        ))
        # Baseline diagonal (chance line)
        fig.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1],
            mode="lines",
            line=dict(color=CB_SAFE_PALETTE[7], dash="dash", width=1),
            name="Random (AUC=0.5)",
        ))
        fig.update_layout(title="ROC Curve", height=400, margin=dict(b=80))
        render_chart(
            fig,
            x_title="False Positive Rate",
            y_title="True Positive Rate",
            caption="The curve above the diagonal shows the classifier outperforms random.",
            record_count=n,
        )

    # --- Precision-Recall curve (R27.6) ---
    with col_right:
        precision, recall, _ = precision_recall_curve(y_true, y_prob)
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(
            x=recall, y=precision,
            mode="lines",
            line=dict(color=CB_SAFE_PALETTE[2], width=2),
            name="PR curve",
        ))
        # Baseline: positive-class prevalence line
        fig2.add_trace(go.Scatter(
            x=[0, 1], y=[prevalence, prevalence],
            mode="lines",
            line=dict(color=CB_SAFE_PALETTE[7], dash="dash", width=1),
            name=f"Prevalence ({prevalence:.3f})",
        ))
        fig2.update_layout(title="Precision-Recall Curve", height=400, margin=dict(b=80))
        render_chart(
            fig2,
            x_title="Recall",
            y_title="Precision",
            caption="Precision above the prevalence line shows the classifier has value over majority-class guessing.",
            record_count=n,
        )

    # --- Calibration plot (R27.7) ---
    st.markdown("##### Calibration")
    try:
        prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=10)
        fig3 = go.Figure()
        fig3.add_trace(go.Scatter(
            x=prob_pred, y=prob_true,
            mode="lines+markers",
            line=dict(color=CB_SAFE_PALETTE[0], width=2),
            marker=dict(size=8),
            name="Calibration",
        ))
        # Perfect calibration diagonal
        fig3.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1],
            mode="lines",
            line=dict(color=CB_SAFE_PALETTE[7], dash="dash", width=1),
            name="Perfect calibration",
        ))
        fig3.update_layout(title="Calibration Plot", height=400, margin=dict(b=80))
        render_chart(
            fig3,
            x_title="Mean Predicted Probability",
            y_title="Observed Positive Rate",
            caption="Points on the diagonal indicate well-calibrated probabilities.",
            record_count=n,
        )
    except Exception:
        st.info("Calibration plot unavailable — insufficient class diversity in predictions.")


# ---------------------------------------------------------------------------
# Baseline lift display (R27.8)
# ---------------------------------------------------------------------------


def _render_baseline_lifts(lifts: list[dict]) -> None:
    """Display Baseline_Lift_Percentage over the Persistence_Baseline."""
    st.subheader("Baseline Lift")
    for lift in lifts:
        if not lift.get("available"):
            continue
        metric_name = lift.get("metric_name", "metric")
        model_val = lift.get("model_value", 0)
        baseline_name = lift.get("baseline_name", "baseline")
        baseline_val = lift.get("baseline_value", 0)
        lift_pct = lift.get("lift_pct", 0)

        direction = "improvement" if lift_pct > 0 else "degradation"
        cols = st.columns(4)
        cols[0].metric(f"Model ({metric_name.upper()})", f"{model_val:.4f}")
        cols[1].metric(f"{baseline_name} ({metric_name.upper()})", f"{baseline_val:.4f}")
        cols[2].metric("Lift", f"{lift_pct:+.1f}%")
        cols[3].markdown(
            f"**{abs(lift_pct):.1f}%** {direction} over {baseline_name} "
            f"on {metric_name.upper()}"
        )


# ---------------------------------------------------------------------------
# Unavailable metrics display (R27.11)
# ---------------------------------------------------------------------------


def _render_unavailable_metrics(report: dict) -> None:
    """Show metrics that are unavailable with their reasons."""
    unavailable = report.get("unavailable_metrics", [])
    if not unavailable:
        return

    st.markdown("---")
    st.markdown("##### Unavailable Metrics")
    for item in unavailable:
        reason = item.get("reason", "No reason provided")
        st.warning(f"⚠️ Metric unavailable: {reason}")

    # Also check individual metrics for unavailable_reason
    _check_nested_unavailable(report.get("regression_metrics", {}))
    _check_nested_unavailable(
        report.get("classification_metrics", {}).get("headline", {})
    )


def _check_nested_unavailable(metrics: dict) -> None:
    """Show unavailable_reason for individual metrics that are not available."""
    for _key, metric in metrics.items():
        if isinstance(metric, dict) and not metric.get("available") and metric.get("unavailable_reason"):
            st.warning(
                f"⚠️ **{metric.get('name', _key)}**: {metric['unavailable_reason']}"
            )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


@st.cache_data(ttl=3600)
def _load_val_predictions(asset_class: str) -> pd.DataFrame | None:
    """Load validation predictions parquet for an asset class."""
    from pathlib import Path

    path = Path(
        _VAL_PREDICTIONS_BRIDGE
        if asset_class == "bridge"
        else _VAL_PREDICTIONS_PAVEMENT
    )
    if not path.exists():
        return None
    try:
        return pd.read_parquet(path)
    except Exception:
        return None
