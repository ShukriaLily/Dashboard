"""Property-based tests: Scenario simulator monotonicity.

**Validates: Requirements 6.3**

Property 13 from the design document:
    *For any* bridge, deferring inspection by Y+1 cycles SHALL produce
    rating <= the Y-cycle deferral projection.

The scenario simulator projects rating trajectories for deferred inspections.
The key property is monotonicity: deferring maintenance by more cycles should
produce equal or worse (lower) predicted ratings. Each subsequent value in the
trajectory must be <= the previous value (monotonically non-increasing).
"""

from __future__ import annotations

from hypothesis import given, settings
from hypothesis import strategies as st


# ---------------------------------------------------------------------------
# Scenario simulator (inline, since task 9 not yet implemented)
# ---------------------------------------------------------------------------


def simulate_deferred_trajectory(
    initial_rating: float,
    n_cycles: int,
    decay_rate: float = 0.3,
) -> list[float]:
    """Project rating if maintenance is deferred by n_cycles.

    Each cycle of deferral reduces the rating by decay_rate (clamped to [0, 9]).
    Monotonicity: more deferral -> equal or worse rating.

    Parameters
    ----------
    initial_rating : float
        Current bridge condition rating in [0, 9].
    n_cycles : int
        Number of inspection cycles to defer (1-5).
    decay_rate : float
        Amount by which the rating decreases each deferred cycle.

    Returns
    -------
    list[float]
        Trajectory of predicted ratings of length n_cycles + 1.
        First element is the initial_rating, subsequent elements are
        the projected rating after each deferred cycle.
    """
    trajectory = [initial_rating]
    current = initial_rating
    for _ in range(n_cycles):
        current = max(0.0, current - decay_rate)
        trajectory.append(current)
    return trajectory


# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------

# Initial bridge rating: float in [0, 9]
initial_rating_strategy = st.floats(
    min_value=0.0, max_value=9.0, allow_nan=False, allow_infinity=False
)

# Number of cycles to defer: int in [1, 5]
n_cycles_strategy = st.integers(min_value=1, max_value=5)

# Decay rate: positive float in (0, 2] to test varying decay speeds
decay_rate_strategy = st.floats(
    min_value=0.01, max_value=2.0, allow_nan=False, allow_infinity=False
)


# ---------------------------------------------------------------------------
# Property Test
# ---------------------------------------------------------------------------


@settings(max_examples=200, deadline=None)
@given(
    initial_rating=initial_rating_strategy,
    n_cycles=n_cycles_strategy,
    decay_rate=decay_rate_strategy,
)
def test_scenario_simulator_monotonicity(
    initial_rating: float,
    n_cycles: int,
    decay_rate: float,
) -> None:
    """Property 13: Scenario simulator trajectory is monotonically non-increasing.

    For any generated bridge scenario with:
      - initial_rating in [0, 9]
      - n_cycles in [1, 5]
      - decay_rate in (0, 2]

    The deferred inspection trajectory SHALL satisfy:
      1. Each subsequent rating is <= the previous rating (monotonicity)
      2. All ratings remain within [0, 9]
      3. The trajectory has exactly n_cycles + 1 elements
    """
    trajectory = simulate_deferred_trajectory(
        initial_rating=initial_rating,
        n_cycles=n_cycles,
        decay_rate=decay_rate,
    )

    # --- Assertion 1: Correct trajectory length ---
    assert len(trajectory) == n_cycles + 1, (
        f"Expected trajectory of length {n_cycles + 1}, got {len(trajectory)} "
        f"(initial_rating={initial_rating}, n_cycles={n_cycles})"
    )

    # --- Assertion 2: Monotonicity (non-increasing) ---
    for i in range(1, len(trajectory)):
        assert trajectory[i] <= trajectory[i - 1], (
            f"Monotonicity violated at cycle {i}: "
            f"rating[{i}]={trajectory[i]:.6f} > rating[{i-1}]={trajectory[i-1]:.6f} "
            f"(initial_rating={initial_rating}, n_cycles={n_cycles}, "
            f"decay_rate={decay_rate})"
        )

    # --- Assertion 3: All ratings in valid [0, 9] range ---
    for i, rating in enumerate(trajectory):
        assert 0.0 <= rating <= 9.0, (
            f"Rating out of range at cycle {i}: {rating:.6f} "
            f"(initial_rating={initial_rating}, n_cycles={n_cycles}, "
            f"decay_rate={decay_rate})"
        )


# ---------------------------------------------------------------------------
# Property Test using actual ScenarioSimulator class
# ---------------------------------------------------------------------------

from src.scenario_simulator import ScenarioSimulator


@settings(max_examples=200, deadline=None)
@given(
    initial_rating=initial_rating_strategy,
    n_cycles=n_cycles_strategy,
    decay_rate=decay_rate_strategy,
)
def test_scenario_simulator_class_monotonicity(
    initial_rating: float,
    n_cycles: int,
    decay_rate: float,
) -> None:
    """Property 13 (class impl): ScenarioSimulator trajectory is monotonically non-increasing.

    Validates the actual ScenarioSimulator.simulate_deferred_inspection() method
    satisfies the same monotonicity and bounds properties.
    """
    sim = ScenarioSimulator(regression_model=None, decay_rate=decay_rate)
    result = sim.simulate_deferred_inspection(
        bridge_id="PROP-TEST",
        current_rating=initial_rating,
        cycles_deferred=n_cycles,
    )
    trajectory = result["trajectory"]

    # --- Assertion 1: Correct trajectory length ---
    assert len(trajectory) == n_cycles + 1

    # --- Assertion 2: Monotonicity (non-increasing) ---
    for i in range(1, len(trajectory)):
        assert trajectory[i] <= trajectory[i - 1], (
            f"Monotonicity violated at cycle {i}: "
            f"{trajectory[i]} > {trajectory[i-1]}"
        )

    # --- Assertion 3: All ratings in valid [0, 9] range ---
    for rating in trajectory:
        assert 0.0 <= rating <= 9.0

    # --- Assertion 4: initial and final ratings correct ---
    assert result["initial_rating"] == initial_rating
    assert result["final_rating"] == trajectory[-1]
