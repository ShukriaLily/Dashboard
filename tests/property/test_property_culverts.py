"""Property-based test: Culvert handling consistency.

**Validates: Requirements 1.4**

Property 14 from the design document:
    For any culvert-type structure, deck_condition, superstructure_condition,
    and substructure_condition SHALL NOT be used as features (only
    culvert_condition applies). Specifically, rate-of-change features and
    interaction features derived from deck/super/sub conditions must be NaN
    or 0 (not computed from data that doesn't exist) for culvert structures.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from hypothesis import given, settings
from hypothesis import strategies as st

from src.feature_engine import FeatureConfig, FeatureEngine, InteractionFeatureDef


# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------

# Generate realistic bridge IDs for culvert structures
culvert_bridge_id_strategy = st.text(
    alphabet=st.characters(whitelist_categories=("Lu", "Nd")),
    min_size=4,
    max_size=8,
).map(lambda s: f"CUL-{s}")


@st.composite
def culvert_observation(draw: st.DrawFn) -> dict:
    """Generate a single culvert-type bridge observation.

    Culvert structures have:
    - culvert_condition populated (valid 0-9 rating)
    - deck_condition = NaN (not applicable)
    - superstructure_condition = NaN (not applicable)
    - substructure_condition = NaN (not applicable)
    - is_culvert = True
    - lowest_applicable_rating = culvert_condition (since it's the only applicable rating)
    """
    culvert_cond = float(draw(st.integers(min_value=0, max_value=9)))

    return {
        "challenge_bridge_id": draw(culvert_bridge_id_strategy),
        "inspection_sequence": draw(st.integers(min_value=1, max_value=5)),
        "deck_condition": float("nan"),
        "superstructure_condition": float("nan"),
        "substructure_condition": float("nan"),
        "culvert_condition": culvert_cond,
        "lowest_applicable_rating": culvert_cond,
        "is_culvert": True,
        "snapshot_year": draw(st.integers(min_value=2020, max_value=2025)),
        "year_built": draw(st.integers(min_value=1950, max_value=2015)),
        "aadt": float(draw(st.integers(min_value=100, max_value=50000))),
        "operating_rating": float(draw(st.integers(min_value=10, max_value=80))),
        "inventory_rating": float(draw(st.integers(min_value=10, max_value=80))),
        "months_since_previous_inspection": draw(
            st.one_of(st.just(float("nan")), st.floats(min_value=12.0, max_value=48.0))
        ),
        "scour_critical": draw(st.sampled_from(["N", "9", "8", "7", "5"])),
        "county": draw(st.sampled_from(["NewCastle", "Kent", "Sussex"])),
        "bridge_functional_class": draw(st.sampled_from(["02", "06", "07", "14"])),
        "structure_type_main": draw(
            st.sampled_from(["019", "119", "219", "319", "519"])
        ),
    }


@st.composite
def culvert_bridge_history(draw: st.DrawFn) -> pd.DataFrame:
    """Generate a DataFrame with multiple culvert-type bridge histories.

    Produces 1-4 culvert bridges, each with 2-5 consecutive inspections.
    All observations are culvert-type: deck/super/sub = NaN, culvert_condition
    populated.
    """
    n_bridges = draw(st.integers(min_value=1, max_value=4))
    rows: list[dict] = []

    for bridge_idx in range(n_bridges):
        bridge_id = f"CUL-{bridge_idx:04d}"
        n_inspections = draw(st.integers(min_value=2, max_value=5))
        year_built = draw(st.integers(min_value=1950, max_value=2010))
        county = draw(st.sampled_from(["NewCastle", "Kent", "Sussex"]))
        func_class = draw(st.sampled_from(["02", "06", "07", "14"]))
        structure_type = draw(st.sampled_from(["019", "119", "219", "319", "519"]))

        for seq in range(1, n_inspections + 1):
            culvert_cond = float(draw(st.integers(min_value=0, max_value=9)))
            snapshot_year = 2020 + seq

            row = {
                "challenge_bridge_id": bridge_id,
                "inspection_sequence": seq,
                "deck_condition": float("nan"),
                "superstructure_condition": float("nan"),
                "substructure_condition": float("nan"),
                "culvert_condition": culvert_cond,
                "lowest_applicable_rating": culvert_cond,
                "is_culvert": True,
                "snapshot_year": snapshot_year,
                "year_built": year_built,
                "aadt": float(draw(st.integers(min_value=100, max_value=50000))),
                "operating_rating": float(
                    draw(st.integers(min_value=10, max_value=80))
                ),
                "inventory_rating": float(
                    draw(st.integers(min_value=10, max_value=80))
                ),
                "months_since_previous_inspection": (
                    float("nan") if seq == 1 else float(draw(st.integers(min_value=12, max_value=48)))
                ),
                "scour_critical": draw(st.sampled_from(["N", "9", "8", "7", "5"])),
                "county": county,
                "bridge_functional_class": func_class,
                "structure_type_main": structure_type,
            }
            rows.append(row)

    df = pd.DataFrame(rows)
    # Ensure correct dtypes
    df["inspection_sequence"] = df["inspection_sequence"].astype("float64")
    df["deck_condition"] = df["deck_condition"].astype("float64")
    df["superstructure_condition"] = df["superstructure_condition"].astype("float64")
    df["substructure_condition"] = df["substructure_condition"].astype("float64")
    df["culvert_condition"] = df["culvert_condition"].astype("float64")
    df["lowest_applicable_rating"] = df["lowest_applicable_rating"].astype("float64")
    df["aadt"] = df["aadt"].astype("float64")
    df["months_since_previous_inspection"] = df[
        "months_since_previous_inspection"
    ].astype("float64")

    return df


# ---------------------------------------------------------------------------
# Property Test
# ---------------------------------------------------------------------------


def _make_culvert_feature_config() -> FeatureConfig:
    """Create a FeatureConfig suitable for testing culvert handling.

    Uses the standard rate_of_change_columns which include deck/super/sub,
    and standard interaction features. Geographic clusters are disabled to
    keep the test focused on the core feature handling.
    """
    return FeatureConfig(
        default_months_since_previous=24.0,
        feature_toggles={
            "rate_of_change": True,
            "age_features": True,
            "structural_features": True,
            "inspection_features": True,
            "interaction_features": True,
            "multi_component_indicator": True,
            "scour_risk": True,
            "geographic_clusters": False,  # Disable to focus on core logic
        },
        rate_of_change_columns=[
            "deck_condition",
            "superstructure_condition",
            "substructure_condition",
            "lowest_applicable_rating",
        ],
        interaction_features=[
            InteractionFeatureDef(
                name="condition_x_age",
                col_a="lowest_applicable_rating",
                col_b="bridge_age",
            ),
            InteractionFeatureDef(
                name="condition_x_traffic",
                col_a="lowest_applicable_rating",
                col_b="aadt",
            ),
            InteractionFeatureDef(
                name="scour_x_age",
                col_a="scour_risk_score",
                col_b="bridge_age",
            ),
        ],
    )


@settings(max_examples=200, deadline=None)
@given(df=culvert_bridge_history())
def test_culvert_deck_super_sub_roc_not_computed(df: pd.DataFrame) -> None:
    """Property 14: Culvert rate-of-change features for deck/super/sub are NaN or 0.

    **Validates: Requirements 1.4**

    For any culvert-type structure where deck_condition, superstructure_condition,
    and substructure_condition are NaN (not applicable), the feature engine SHALL
    produce rate-of-change values that are either NaN or 0.0 (the first-observation
    default) for those columns. The features are NOT computed from data that
    doesn't exist.

    Additionally, lowest_applicable_rating_roc SHOULD be computed validly
    (since culvert_condition feeds into lowest_applicable_rating).
    """
    config = _make_culvert_feature_config()
    engine = FeatureEngine(config)

    # Run the full feature engineering pipeline (minus geographic clusters)
    result = engine.engineer(df, output_path=None)

    # --- Assertion 1: deck_condition_roc is NaN or 0.0 for all culvert rows ---
    # Since deck_condition is NaN for culverts, diff() of NaN values produces NaN.
    # The first observation default fills with 0.0.
    # So valid values are only NaN or 0.0.
    deck_roc = result["deck_condition_roc"]
    for idx in deck_roc.index:
        val = deck_roc.loc[idx]
        assert pd.isna(val) or val == 0.0, (
            f"Row {idx}: deck_condition_roc should be NaN or 0.0 for culvert, "
            f"got {val}"
        )

    # --- Assertion 2: superstructure_condition_roc is NaN or 0.0 ---
    super_roc = result["superstructure_condition_roc"]
    for idx in super_roc.index:
        val = super_roc.loc[idx]
        assert pd.isna(val) or val == 0.0, (
            f"Row {idx}: superstructure_condition_roc should be NaN or 0.0 "
            f"for culvert, got {val}"
        )

    # --- Assertion 3: substructure_condition_roc is NaN or 0.0 ---
    sub_roc = result["substructure_condition_roc"]
    for idx in sub_roc.index:
        val = sub_roc.loc[idx]
        assert pd.isna(val) or val == 0.0, (
            f"Row {idx}: substructure_condition_roc should be NaN or 0.0 "
            f"for culvert, got {val}"
        )

    # --- Assertion 4: lowest_applicable_rating_roc IS computed for culverts ---
    # Since lowest_applicable_rating = culvert_condition (which is populated),
    # valid deltas should be computed for non-first observations.
    for bridge_id in result["challenge_bridge_id"].unique():
        bridge_data = result[result["challenge_bridge_id"] == bridge_id].sort_values(
            "inspection_sequence"
        )
        if len(bridge_data) >= 2:
            # Non-first observations should have a valid numeric _roc value
            subsequent = bridge_data.iloc[1:]
            lar_roc = subsequent["lowest_applicable_rating_roc"]
            n_valid = int(lar_roc.notna().sum())
            assert n_valid == len(subsequent), (
                f"Bridge {bridge_id}: expected {len(subsequent)} valid "
                f"lowest_applicable_rating_roc deltas for non-first "
                f"observations, got {n_valid}"
            )


@settings(max_examples=200, deadline=None)
@given(df=culvert_bridge_history())
def test_culvert_interaction_features_not_derived_from_deck_super_sub(
    df: pd.DataFrame,
) -> None:
    """Property 14: Interaction features involving deck/super/sub are not computed for culverts.

    **Validates: Requirements 1.4**

    For any culvert-type structure, interaction features that would multiply
    deck_condition, superstructure_condition, or substructure_condition with
    other features SHALL be NaN (since NaN * anything = NaN). The engine does
    not fabricate values from non-applicable data.

    Interaction features that use lowest_applicable_rating (which IS valid for
    culverts) SHOULD produce valid non-NaN values.
    """
    config = _make_culvert_feature_config()
    engine = FeatureEngine(config)

    # Run the full feature engineering pipeline (minus geographic clusters)
    result = engine.engineer(df, output_path=None)

    # --- Assertion 1: condition_x_age uses lowest_applicable_rating, should be valid ---
    # (lowest_applicable_rating is populated for culverts via culvert_condition)
    if "condition_x_age" in result.columns:
        condition_x_age = result["condition_x_age"]
        # Should be valid (non-NaN) where both lowest_applicable_rating and
        # bridge_age are non-NaN
        for idx in result.index:
            lar = result.loc[idx, "lowest_applicable_rating"]
            age = result.loc[idx, "bridge_age"] if "bridge_age" in result.columns else np.nan
            val = condition_x_age.loc[idx]

            if pd.notna(lar) and pd.notna(age):
                assert pd.notna(val), (
                    f"Row {idx}: condition_x_age should be valid when both "
                    f"lowest_applicable_rating ({lar}) and bridge_age ({age}) "
                    f"are valid, but got NaN"
                )

    # --- Assertion 2: condition_x_traffic uses lowest_applicable_rating, should be valid ---
    if "condition_x_traffic" in result.columns:
        condition_x_traffic = result["condition_x_traffic"]
        for idx in result.index:
            lar = result.loc[idx, "lowest_applicable_rating"]
            aadt = result.loc[idx, "aadt"]
            val = condition_x_traffic.loc[idx]

            if pd.notna(lar) and pd.notna(aadt):
                assert pd.notna(val), (
                    f"Row {idx}: condition_x_traffic should be valid when both "
                    f"lowest_applicable_rating ({lar}) and aadt ({aadt}) "
                    f"are valid, but got NaN"
                )

    # --- Assertion 3: Verify deck/super/sub columns remain NaN throughout ---
    # This confirms the engine doesn't fabricate values
    assert result["deck_condition"].isna().all(), (
        "deck_condition should remain NaN for all culvert observations "
        "after feature engineering"
    )
    assert result["superstructure_condition"].isna().all(), (
        "superstructure_condition should remain NaN for all culvert observations "
        "after feature engineering"
    )
    assert result["substructure_condition"].isna().all(), (
        "substructure_condition should remain NaN for all culvert observations "
        "after feature engineering"
    )
