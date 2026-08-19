"""Narrative panel component — displays a Bedrock-generated narrative.

Shows the narrative text with its status badge, source indicator,
and a regenerate button. Integrates on Bridge Explorer, Pavement Explorer,
and Model Confidence pages.

Validates: Requirements 15.8, 15.9, 17.1–17.11, 29.6
"""

from __future__ import annotations

import streamlit as st

from src.bedrock.config import BedrockConfig, load_config
from src.bedrock.narrative import (
    DISCLAIMER,
    NarrativeGenerator,
    NarrativeResult,
    PredictionContext,
)

# Status badge colors — R17.2
STATUS_COLORS: dict[str, str] = {
    "generated": "🟢",
    "cached": "🔵",
    "fallback": "🟠",
    "error": "🔴",
    "unavailable": "🔴",
    "skipped": "⚪",
}

STATUS_LABELS: dict[str, str] = {
    "generated": "AI Generated",
    "cached": "Cached",
    "fallback": "Template Fallback",
    "error": "Error",
    "unavailable": "Unavailable",
    "skipped": "Skipped",
}

SOURCE_LABELS: dict[str, str] = {
    "model": "Source: Amazon Bedrock",
    "cache": "Source: Cache",
    "fallback": "Source: Deterministic Template",
}


def render_narrative_panel(
    context: PredictionContext | None = None,
    generator: NarrativeGenerator | None = None,
    key_prefix: str = "narrative",
) -> None:
    """Render the narrative panel component.

    R17.10: Narrative + Disclaimer as one contiguous read-only block.
    R15.9: Source indicator as visible text.
    R29.6: Numeric_Precedence statement adjacent.
    R14.13: Word-count-outside-band notice.
    R17.8: Regenerate control that evicts both cache layers.
    R17.9: Progress indicator during regeneration.
    R17.11: No asset selected → instruction message, no invocation.
    """
    st.markdown("#### AI Narrative Explanation")

    # R17.11: No context → instruction message, no invocation.
    if context is None:
        st.info(
            "Select an asset above to generate a narrative explanation. "
            "The narrative summarizes the prediction context in plain language "
            "for inspection prioritization."
        )
        return

    # Initialize or retrieve the generator.
    if generator is None:
        config = load_config()
        generator = NarrativeGenerator(config=config)

    # Session state key for this panel instance.
    result_key = f"{key_prefix}_result"
    regenerating_key = f"{key_prefix}_regenerating"

    # Check if we need to regenerate.
    force_refresh = st.session_state.get(regenerating_key, False)
    if force_refresh:
        st.session_state[regenerating_key] = False

    # Generate or retrieve cached result.
    if result_key not in st.session_state or force_refresh:
        with st.spinner("Generating narrative explanation..."):
            result = generator.generate(context, force_refresh=force_refresh)
            st.session_state[result_key] = result
    else:
        result = st.session_state[result_key]

    # Render the panel.
    _render_result(result, key_prefix)


def _render_result(result: NarrativeResult, key_prefix: str) -> None:
    """Render a NarrativeResult in the panel."""
    # Status badge and source indicator.
    col1, col2, col3 = st.columns([1, 2, 2])

    with col1:
        badge = STATUS_COLORS.get(result.status, "⚪")
        label = STATUS_LABELS.get(result.status, result.status)
        st.markdown(f"{badge} **{label}**")

    with col2:
        source_text = SOURCE_LABELS.get(result.source, f"Source: {result.source}")
        st.caption(source_text)

    with col3:
        # R17.8: Regenerate button.
        regen_key = f"{key_prefix}_regen_btn"
        if st.button("🔄 Regenerate", key=regen_key, help="Generate a fresh narrative"):
            st.session_state[f"{key_prefix}_regenerating"] = True
            # Clear the cached result so it gets regenerated.
            st.session_state.pop(f"{key_prefix}_result", None)
            st.rerun()

    # R17.10: Narrative text and Disclaimer as one contiguous block.
    if result.text:
        # Display narrative in a container for visual grouping.
        with st.container():
            st.markdown(result.text)

            # Separator before disclaimer.
            st.markdown("---")

            # R15.8: Disclaimer appended to every displayed narrative.
            st.caption(f"⚠️ {DISCLAIMER}")

        # R29.6: Numeric_Precedence statement.
        st.caption(
            "📊 **Numeric Precedence:** Where the narrative and the numeric "
            "model prediction disagree, the numeric prediction produced by the "
            "trained model is authoritative."
        )

        # R14.13: Word count notice if outside band.
        if not result.within_word_band:
            st.caption(
                f"ℹ️ Narrative word count ({result.word_count}) is outside "
                f"the target band (80–150 words)."
            )
    else:
        # No narrative text — show appropriate message.
        if result.status == "skipped":
            st.info("Narrative generation was skipped due to insufficient input data.")
        elif result.status in ("error", "unavailable"):
            st.warning(
                "Narrative is currently unavailable. "
                "The numeric predictions above remain authoritative."
            )


def render_narrative_for_context(
    asset_class: str,
    asset_id: str,
    current_condition: float,
    predicted_condition: float,
    deterioration_probability: float,
    interval_lower: float | None = None,
    interval_upper: float | None = None,
    risk_score: float = 0.0,
    priority_tier: str = "Low",
    contributing_factors: list[dict] | None = None,
    key_prefix: str = "narrative",
) -> None:
    """Convenience function to render narrative panel from raw values.

    Builds a PredictionContext and renders the panel. Useful for direct
    integration into dashboard pages.
    """
    from src.bedrock.narrative import ContributingFactor

    factors = []
    if contributing_factors:
        for f in contributing_factors:
            factors.append(ContributingFactor(
                name=f.get("name", ""),
                raw_name=f.get("raw_name", ""),
                contribution=f.get("contribution", 0.0),
                method=f.get("method", "shap"),
            ))

    context = PredictionContext(
        asset_class=asset_class,
        asset_id=asset_id,
        current_condition=current_condition,
        predicted_condition=predicted_condition,
        deterioration_probability=deterioration_probability,
        interval_lower=interval_lower,
        interval_upper=interval_upper,
        risk_score=risk_score,
        priority_tier=priority_tier,
        contributing_factors=tuple(factors),
    )

    render_narrative_panel(context=context, key_prefix=key_prefix)
