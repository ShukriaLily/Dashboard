"""Cross-Asset Network Comparison page.

Compares bridge and pavement deterioration across functional-class corridors
using percentile-rank normalization. Identifies co-located high-priority
assets by functional class.

Key design points (from OQ-1):
- Co-location uses functional-class corridor granularity with NBI-to-HPMS crosswalk
- Pavement source has no county, route, latitude, or longitude column
- County co-location is unavailable — stated explicitly with reason
- Bridge rows without valid functional class mapping are excluded and counted

Validates: Requirements 11.1–11.7 (11.3 partial)
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.dashboard.artifact_io import (
    missing_artifact_message,
    read_csv_artifact,
)

# ---------------------------------------------------------------------------
# NBI bridge_functional_class → HPMS functional_system crosswalk
# Design OQ-1: NBI codes map to HPMS 1–7 system codes.
# Rural "COLLECTOR" (NBI 17) maps to HPMS 5 (Major Collector) and is flagged
# as an approximation.
# ---------------------------------------------------------------------------

_NBI_TO_HPMS: dict[int, int] = {
    11: 1,  # Principal Arterial - Interstate (Rural) → Interstate
    12: 2,  # Principal Arterial - Other Freeways or Express (Rural) → Other Freeway
    14: 3,  # Other Principal Arterial (Rural) → Other Principal Arterial
    2: 3,   # Principal Arterial - Other (Urban) → Other Principal Arterial
    16: 4,  # Minor Arterial (Rural) → Minor Arterial
    6: 4,   # Minor Arterial (Urban) → Minor Arterial
    7: 5,   # Major Collector (Urban) → Major Collector
    17: 5,  # Collector (Rural) → Major Collector (approximation)
    8: 6,   # Minor Collector (Urban) → Minor Collector
    9: 7,   # Local (Urban) → Local
    19: 7,  # Local (Rural) → Local
}

_HPMS_LABELS: dict[int, str] = {
    1: "Interstate",
    2: "Other Freeway/Expressway",
    3: "Other Principal Arterial",
    4: "Minor Arterial",
    5: "Major Collector",
    6: "Minor Collector",
    7: "Local",
}


def _load_bridge_data() -> pd.DataFrame:
    """Load prioritized bridges and join with inventory for functional class."""
    prioritized = read_csv_artifact("predictions", "prioritized_bridges.csv")
    if prioritized.empty:
        return pd.DataFrame()

    # Load inventory to get bridge_functional_class
    from src.dashboard.artifact_io import PROJECT_ROOT

    inv_path = PROJECT_ROOT / "bridge_track" / "bridge_inventory.csv"
    if not inv_path.exists():
        return prioritized

    inv = pd.read_csv(inv_path)
    # Keep last record per bridge for functional class
    inv_fc = (
        inv[["challenge_bridge_id", "bridge_functional_class"]]
        .drop_duplicates(subset=["challenge_bridge_id"], keep="last")
    )
    merged = prioritized.merge(inv_fc, on="challenge_bridge_id", how="left")
    return merged


def _load_pavement_data() -> pd.DataFrame:
    """Load prioritized pavement data."""
    return read_csv_artifact("predictions", "prioritized_pavement.csv")


def _compute_percentile_rank(series: pd.Series) -> pd.Series:
    """Compute percentile rank within an asset class.

    Method: rank(method='min') / count * 100

    This produces a value in (0, 100] where higher percentile means
    higher risk relative to peers within the same asset class.
    """
    count = series.notna().sum()
    if count == 0:
        return pd.Series(dtype=float, index=series.index)
    ranks = series.rank(method="min")
    return ranks / count * 100


def render() -> None:
    """Render the Cross-Asset Network Comparison page."""
    st.title("Cross-Asset Network Comparison")

    # ------------------------------------------------------------------
    # R11.6: Scale-inversion caveat
    # ------------------------------------------------------------------
    st.info(
        "**Scale-inversion caveat:** The two asset classes are measured on "
        "different condition scales. IRI increases as pavement condition "
        "worsens, while NBI ratings decrease as bridge condition worsens. "
        "This comparison uses percentile-rank normalization within each "
        "asset class so that a higher percentile always indicates higher "
        "predicted risk. The comparison is indicative rather than an equivalence."
    )

    # ------------------------------------------------------------------
    # Load data
    # ------------------------------------------------------------------
    bridge_df = _load_bridge_data()
    pavement_df = _load_pavement_data()

    missing: list[str] = []
    if bridge_df.empty:
        missing.append(missing_artifact_message("predictions", "prioritized_bridges.csv"))
    if pavement_df.empty:
        missing.append(missing_artifact_message("predictions", "prioritized_pavement.csv"))

    if missing:
        for msg in missing:
            st.warning(msg)
        return

    # ------------------------------------------------------------------
    # R11.1: Percentile-rank normalization within each asset class
    # ------------------------------------------------------------------
    st.markdown("---")
    st.subheader("Percentile-Rank Normalization")
    st.markdown(
        "Risk scores are normalized within each asset class using "
        "**percentile rank**: `rank(method='min') / count × 100`. "
        "A percentile of 90 means the asset's risk score is at or above "
        "90% of its asset-class peers."
    )

    # Compute percentile ranks
    bridge_df["risk_percentile"] = _compute_percentile_rank(bridge_df["risk_score"])
    pavement_df["risk_percentile"] = _compute_percentile_rank(pavement_df["risk_score"])

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Bridge Assets Scored", len(bridge_df))
        if not bridge_df["risk_percentile"].empty:
            st.caption(
                f"Mean risk percentile: {bridge_df['risk_percentile'].mean():.1f} | "
                f"Median: {bridge_df['risk_percentile'].median():.1f}"
            )
    with col2:
        st.metric("Pavement Segments Scored", len(pavement_df))
        if not pavement_df["risk_percentile"].empty:
            st.caption(
                f"Mean risk percentile: {pavement_df['risk_percentile'].mean():.1f} | "
                f"Median: {pavement_df['risk_percentile'].median():.1f}"
            )

    # ------------------------------------------------------------------
    # R11.2: Horizon comparison — 12 months pavement vs 24 months bridge
    # ------------------------------------------------------------------
    st.markdown("---")
    st.subheader("Prediction Horizon")
    st.markdown(
        "**Pavement** predictions cover a **12-month** horizon "
        "(median `months_to_next_measurement` = 12). "
        "**Bridge** predictions cover a **24-month** horizon "
        "(typical NBI inspection cycle). "
        "Pavement is the faster-cycling asset class on a per-month basis; "
        "its deterioration signal refreshes every 12 months versus 24 for bridges."
    )

    # ------------------------------------------------------------------
    # R11.3 (partial): Functional-class corridor co-location
    # ------------------------------------------------------------------
    st.markdown("---")
    st.subheader("Co-Location by Functional-Class Corridor")

    st.markdown(
        "Co-location analysis uses **functional-class corridor** granularity, "
        "crosswalking NBI `bridge_functional_class` codes to HPMS "
        "`functional_system` codes (1–7). This is the available spatial "
        "granularity because the pavement source has no county, route, "
        "latitude, or longitude column."
    )

    # R11.3 partial: County result unavailable with reason
    st.warning(
        "**County-level co-location: unavailable.** "
        "The pavement source data contains no county, route, latitude, or "
        "longitude column (all 27 source columns were checked). County-level "
        "or route-corridor co-location cannot be computed. This is a partial "
        "satisfaction of Requirement 11.3."
    )

    # Map bridge functional class to HPMS system
    bridge_df["functional_system"] = (
        bridge_df["bridge_functional_class"]
        .map(_NBI_TO_HPMS)
    )

    # R11.5: Report excluded bridge rows (those without functional_class mapping)
    excluded_bridges = bridge_df[bridge_df["functional_system"].isna()]
    included_bridges = bridge_df[bridge_df["functional_system"].notna()]

    st.caption(
        f"Excluded bridge rows (no valid functional-class mapping): "
        f"**{len(excluded_bridges)}** of {len(bridge_df)} "
        f"(bridge_functional_class values: 0, -1, -2, or unmapped). "
        f"Included: {len(included_bridges)}."
    )

    # Ensure pavement functional_system is numeric for matching
    pavement_df["functional_system"] = pd.to_numeric(
        pavement_df["functional_system"], errors="coerce"
    )

    # Build corridor summary table
    corridor_rows: list[dict] = []
    for fs_code, fs_label in sorted(_HPMS_LABELS.items()):
        b_corridor = included_bridges[included_bridges["functional_system"] == fs_code]
        p_corridor = pavement_df[pavement_df["functional_system"] == float(fs_code)]

        b_count = len(b_corridor)
        p_count = len(p_corridor)
        b_avg_pct = b_corridor["risk_percentile"].mean() if b_count > 0 else None
        p_avg_pct = p_corridor["risk_percentile"].mean() if p_count > 0 else None

        corridor_rows.append({
            "Functional Class": f"{fs_code} – {fs_label}",
            "Bridge Count": b_count,
            "Pavement Segments": p_count,
            "Avg Bridge Risk Percentile": b_avg_pct,
            "Avg Pavement Risk Percentile": p_avg_pct,
        })

    corridor_table = pd.DataFrame(corridor_rows)

    st.dataframe(
        corridor_table.style.format(
            {
                "Avg Bridge Risk Percentile": "{:.1f}",
                "Avg Pavement Risk Percentile": "{:.1f}",
            },
            na_rep="—",
        ),
        use_container_width=True,
        hide_index=True,
    )
    st.caption(
        "NBI-to-HPMS crosswalk: rural COLLECTOR (NBI 17) is mapped to "
        "Major Collector (HPMS 5) as an approximation."
    )

    # ------------------------------------------------------------------
    # R11.4: Co-located high-priority assets by functional class
    # ------------------------------------------------------------------
    st.markdown("---")
    st.subheader("High-Priority Co-Located Corridors")
    st.markdown(
        "Corridors where both bridges and pavement segments are ranked in "
        "the Critical or High priority tier."
    )

    high_priority_tiers = {"Critical", "High"}

    high_bridges = included_bridges[
        included_bridges["priority_tier"].isin(high_priority_tiers)
    ]
    high_pavement = pavement_df[
        pavement_df["priority_tier"].isin(high_priority_tiers)
    ]

    colocation_rows: list[dict] = []
    for fs_code, fs_label in sorted(_HPMS_LABELS.items()):
        b_high = high_bridges[high_bridges["functional_system"] == fs_code]
        p_high = high_pavement[high_pavement["functional_system"] == float(fs_code)]

        if len(b_high) > 0 and len(p_high) > 0:
            bridge_ids = b_high["challenge_bridge_id"].tolist()
            pavement_ids = p_high["challenge_segment_id"].unique().tolist()

            colocation_rows.append({
                "Functional Class": f"{fs_code} – {fs_label}",
                "High-Priority Bridges": len(b_high),
                "High-Priority Pavement Segments": len(p_high),
                "Bridge IDs (sample)": ", ".join(str(x) for x in bridge_ids[:5]),
                "Segment IDs (sample)": ", ".join(str(x) for x in pavement_ids[:5]),
            })

    if colocation_rows:
        colocation_table = pd.DataFrame(colocation_rows)
        st.dataframe(colocation_table, use_container_width=True, hide_index=True)
        st.caption(
            "Showing up to 5 sample identifiers per corridor. "
            "Full lists available in the prioritized prediction files."
        )
    else:
        st.info(
            "No functional-class corridors currently have both high-priority "
            "bridges and high-priority pavement segments."
        )

    # ------------------------------------------------------------------
    # R11.7: Combined deferred-maintenance relative index
    # ------------------------------------------------------------------
    st.markdown("---")
    st.subheader("Combined Deterioration Index by Corridor")
    st.markdown(
        "A relative index combining the average risk percentile across "
        "both asset classes per corridor. The index is the simple average "
        "of the bridge and pavement mean risk percentiles where both are "
        "present; corridors with only one asset class show that class alone. "
        "**Basis:** average of within-class percentile ranks (0–100 scale)."
    )

    index_rows: list[dict] = []
    for fs_code, fs_label in sorted(_HPMS_LABELS.items()):
        b_corridor = included_bridges[included_bridges["functional_system"] == fs_code]
        p_corridor = pavement_df[pavement_df["functional_system"] == float(fs_code)]

        b_avg = b_corridor["risk_percentile"].mean() if len(b_corridor) > 0 else None
        p_avg = p_corridor["risk_percentile"].mean() if len(p_corridor) > 0 else None

        if b_avg is not None and p_avg is not None:
            combined = (b_avg + p_avg) / 2
        elif b_avg is not None:
            combined = b_avg
        elif p_avg is not None:
            combined = p_avg
        else:
            combined = None

        index_rows.append({
            "Functional Class": f"{fs_code} – {fs_label}",
            "Combined Index": combined,
            "Bridge Avg Percentile": b_avg,
            "Pavement Avg Percentile": p_avg,
        })

    index_table = pd.DataFrame(index_rows)
    if not index_table.empty:
        st.dataframe(
            index_table.style.format(
                {
                    "Combined Index": "{:.1f}",
                    "Bridge Avg Percentile": "{:.1f}",
                    "Pavement Avg Percentile": "{:.1f}",
                },
                na_rep="—",
            ),
            use_container_width=True,
            hide_index=True,
        )
