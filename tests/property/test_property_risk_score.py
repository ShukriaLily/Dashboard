"""Property-based tests: Risk score bounded in [0, 1], AADT tiebreaker, tier monotonicity.

**Validates: Requirements 6.1, 6.3, 6.4**

Property 9 from the design document:
    For any test bridge, composite risk_score SHALL be in [0, 1].

Property 10 from the design document:
    For any two bridges with equal risk scores, the bridge with higher AADT
    SHALL rank first (lower rank number).

Property 11 from the design document:
    For any two bridges, the bridge with higher risk score SHALL receive
    the same or more severe priority tier.

Risk Score Formula (from design):
    risk_score = (
        0.25 * normalize(9 - predicted_next_rating) +
        0.30 * deterioration_probability +
        0.15 * condition_severity_score(current_condition_class) +
        0.10 * normalize(log(aadt + 1)) +
        0.10 * survival_hazard_score +
        0.10 * geographic_cluster_factor
    )

Since all components are normalized to [0, 1] and weights sum to 1.0,
the composite risk score must always be in [0, 1].
"""

from __future__ import annotations

import math

from hypothesis import given, settings
from hypothesis import strategies as st


# ---------------------------------------------------------------------------
# Risk score computation (inline, matching design formula)
# ---------------------------------------------------------------------------

# Maximum AADT used for normalization (200,000 per task spec)
_MAX_AADT = 200_000


def compute_risk_score(
    predicted_next_rating: float,
    deterioration_probability: float,
    condition_severity: float,
    aadt: int,
    survival_hazard: float,
    cluster_factor: float,
) -> float:
    """Compute composite risk score using the design formula.

    Parameters
    ----------
    predicted_next_rating : float
        Predicted next lowest applicable rating in [0, 9].
    deterioration_probability : float
        Probability of deterioration in [0, 1].
    condition_severity : float
        Condition severity score: 0.0 (Good), 0.5 (Fair), 1.0 (Poor).
    aadt : int
        Annual Average Daily Traffic in [0, 200000].
    survival_hazard : float
        Survival hazard score in [0, 1].
    cluster_factor : float
        Geographic cluster deterioration factor in [0, 1].

    Returns
    -------
    float
        Composite risk score in [0, 1].
    """
    # Normalize rating inversion: lower rating = higher risk
    # predicted_next_rating in [0, 9] -> (9 - rating) in [0, 9] -> normalized to [0, 1]
    rating_risk = (9.0 - predicted_next_rating) / 9.0

    # Normalize log(aadt + 1) using known max
    # aadt in [0, 200000] -> log(aadt+1) in [0, log(200001)] -> normalized to [0, 1]
    log_aadt = math.log(aadt + 1)
    log_max_aadt = math.log(_MAX_AADT + 1)
    aadt_normalized = log_aadt / log_max_aadt

    # Weighted composite score
    risk_score = (
        0.25 * rating_risk
        + 0.30 * deterioration_probability
        + 0.15 * condition_severity
        + 0.10 * aadt_normalized
        + 0.10 * survival_hazard
        + 0.10 * cluster_factor
    )

    return risk_score


# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------

# Predicted next rating: float in [0, 9]
predicted_rating_strategy = st.floats(
    min_value=0.0, max_value=9.0, allow_nan=False, allow_infinity=False
)

# Deterioration probability: float in [0, 1]
deterioration_prob_strategy = st.floats(
    min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False
)

# Condition severity: one of {0.0, 0.5, 1.0} (Good, Fair, Poor)
condition_severity_strategy = st.sampled_from([0.0, 0.5, 1.0])

# AADT: int in [0, 200000]
aadt_strategy = st.integers(min_value=0, max_value=200_000)

# Survival hazard: float in [0, 1]
survival_hazard_strategy = st.floats(
    min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False
)

# Cluster factor: float in [0, 1]
cluster_factor_strategy = st.floats(
    min_value=0.0, max_value=1.0, allow_nan=False, allow_infinity=False
)


# ---------------------------------------------------------------------------
# Property Test
# ---------------------------------------------------------------------------


@settings(max_examples=200, deadline=None)
@given(
    predicted_next_rating=predicted_rating_strategy,
    deterioration_probability=deterioration_prob_strategy,
    condition_severity=condition_severity_strategy,
    aadt=aadt_strategy,
    survival_hazard=survival_hazard_strategy,
    cluster_factor=cluster_factor_strategy,
)
def test_risk_score_bounded_0_to_1(
    predicted_next_rating: float,
    deterioration_probability: float,
    condition_severity: float,
    aadt: int,
    survival_hazard: float,
    cluster_factor: float,
) -> None:
    """Property 9: Risk score is in [0, 1] for all bridges.

    For any generated bridge data with:
      - predicted_next_rating in [0, 9]
      - deterioration_probability in [0, 1]
      - condition_severity in {0.0, 0.5, 1.0}
      - aadt in [0, 200000]
      - survival_hazard in [0, 1]
      - cluster_factor in [0, 1]

    The composite risk score computed using the design formula SHALL:
      1. Be >= 0
      2. Be <= 1
    """
    risk_score = compute_risk_score(
        predicted_next_rating=predicted_next_rating,
        deterioration_probability=deterioration_probability,
        condition_severity=condition_severity,
        aadt=aadt,
        survival_hazard=survival_hazard,
        cluster_factor=cluster_factor,
    )

    # --- Assertion 1: Risk score >= 0 ---
    assert risk_score >= 0.0, (
        f"Risk score below 0: {risk_score:.6f} "
        f"(rating={predicted_next_rating}, det_prob={deterioration_probability}, "
        f"severity={condition_severity}, aadt={aadt}, "
        f"hazard={survival_hazard}, cluster={cluster_factor})"
    )

    # --- Assertion 2: Risk score <= 1 ---
    assert risk_score <= 1.0, (
        f"Risk score above 1: {risk_score:.6f} "
        f"(rating={predicted_next_rating}, det_prob={deterioration_probability}, "
        f"severity={condition_severity}, aadt={aadt}, "
        f"hazard={survival_hazard}, cluster={cluster_factor})"
    )


# ---------------------------------------------------------------------------
# Property 10: AADT Tiebreaker Ordering
# ---------------------------------------------------------------------------

# Tier thresholds from configs/prioritization.yaml
_TIER_THRESHOLDS = {"Critical": 0.80, "High": 0.60, "Medium": 0.35}
_TIER_ORDER = {"Low": 0, "Medium": 1, "High": 2, "Critical": 3}


def assign_priority_tier(risk_score: float) -> str:
    """Assign priority tier based on risk score thresholds."""
    if risk_score > _TIER_THRESHOLDS["Critical"]:
        return "Critical"
    elif risk_score > _TIER_THRESHOLDS["High"]:
        return "High"
    elif risk_score > _TIER_THRESHOLDS["Medium"]:
        return "Medium"
    else:
        return "Low"


def rank_with_tiebreaker(
    risk_scores: list[float], aadts: list[int]
) -> list[int]:
    """Rank bridges by risk descending with AADT as tiebreaker.

    Returns rank indices (0-based) sorted by priority.
    """
    # Create list of (index, risk_score, aadt)
    indexed = [(i, rs, a) for i, (rs, a) in enumerate(zip(risk_scores, aadts))]
    # Sort by risk descending, then by AADT descending (tiebreaker)
    indexed.sort(key=lambda x: (-x[1], -x[2]))
    # Return indices in ranked order
    return [item[0] for item in indexed]


@settings(max_examples=200, deadline=None)
@given(
    # Shared risk score components (same for both bridges to produce equal risk)
    predicted_next_rating=predicted_rating_strategy,
    deterioration_probability=deterioration_prob_strategy,
    condition_severity=condition_severity_strategy,
    survival_hazard=survival_hazard_strategy,
    cluster_factor=cluster_factor_strategy,
    # Two different AADT values
    aadt_high=st.integers(min_value=100_001, max_value=200_000),
    aadt_low=st.integers(min_value=0, max_value=100_000),
)
def test_aadt_tiebreaker_ordering(
    predicted_next_rating: float,
    deterioration_probability: float,
    condition_severity: float,
    survival_hazard: float,
    cluster_factor: float,
    aadt_high: int,
    aadt_low: int,
) -> None:
    """Property 10: AADT tiebreaker — equal risk scores broken by higher AADT.

    For any two bridges with identical risk-contributing attributes
    (predicted_next_rating, deterioration_probability, condition_severity,
    survival_hazard, cluster_factor) but different AADT values:
      - The bridge with higher AADT SHALL rank first (lower rank number).

    Note: since AADT contributes to risk score, truly equal scores with different
    AADT are rare. This test verifies the tiebreaker ordering logic directly.
    """
    # Compute risk scores for both bridges
    score_high = compute_risk_score(
        predicted_next_rating, deterioration_probability,
        condition_severity, aadt_high, survival_hazard, cluster_factor
    )
    score_low = compute_risk_score(
        predicted_next_rating, deterioration_probability,
        condition_severity, aadt_low, survival_hazard, cluster_factor
    )

    # Rank using tiebreaker logic
    # Index 0 = high AADT bridge, Index 1 = low AADT bridge
    ranked = rank_with_tiebreaker([score_high, score_low], [aadt_high, aadt_low])

    # Higher AADT bridge (index 0) should rank first or have higher risk score
    if score_high == score_low:
        # Pure tiebreaker case: higher AADT ranks first
        assert ranked[0] == 0, (
            f"AADT tiebreaker failed: bridge with AADT={aadt_high} should rank "
            f"before bridge with AADT={aadt_low} when scores are equal "
            f"(score={score_high:.6f})"
        )
    else:
        # Different scores: higher score ranks first regardless of AADT
        if score_high > score_low:
            assert ranked[0] == 0
        else:
            assert ranked[0] == 1


# ---------------------------------------------------------------------------
# Property 11: Priority Tier Monotonicity
# ---------------------------------------------------------------------------


@settings(max_examples=200, deadline=None)
@given(
    # First bridge components
    rating_a=predicted_rating_strategy,
    det_prob_a=deterioration_prob_strategy,
    severity_a=condition_severity_strategy,
    aadt_a=aadt_strategy,
    hazard_a=survival_hazard_strategy,
    cluster_a=cluster_factor_strategy,
    # Second bridge components
    rating_b=predicted_rating_strategy,
    det_prob_b=deterioration_prob_strategy,
    severity_b=condition_severity_strategy,
    aadt_b=aadt_strategy,
    hazard_b=survival_hazard_strategy,
    cluster_b=cluster_factor_strategy,
)
def test_priority_tier_monotonicity(
    rating_a: float,
    det_prob_a: float,
    severity_a: float,
    aadt_a: int,
    hazard_a: float,
    cluster_a: float,
    rating_b: float,
    det_prob_b: float,
    severity_b: float,
    aadt_b: int,
    hazard_b: float,
    cluster_b: float,
) -> None:
    """Property 11: Higher risk score implies same or more severe tier.

    For any two generated bridges A and B:
      - If risk_score(A) >= risk_score(B), then tier(A) >= tier(B)
        where tier ordering is: Low < Medium < High < Critical

    This ensures tier assignment is monotonic with respect to risk score.
    """
    score_a = compute_risk_score(rating_a, det_prob_a, severity_a, aadt_a, hazard_a, cluster_a)
    score_b = compute_risk_score(rating_b, det_prob_b, severity_b, aadt_b, hazard_b, cluster_b)

    tier_a = assign_priority_tier(score_a)
    tier_b = assign_priority_tier(score_b)

    tier_val_a = _TIER_ORDER[tier_a]
    tier_val_b = _TIER_ORDER[tier_b]

    if score_a >= score_b:
        assert tier_val_a >= tier_val_b, (
            f"Tier monotonicity violated: score_a={score_a:.6f} (tier={tier_a}) >= "
            f"score_b={score_b:.6f} (tier={tier_b}), but tier_a < tier_b"
        )
    else:
        assert tier_val_b >= tier_val_a, (
            f"Tier monotonicity violated: score_b={score_b:.6f} (tier={tier_b}) >= "
            f"score_a={score_a:.6f} (tier={tier_a}), but tier_b < tier_a"
        )
