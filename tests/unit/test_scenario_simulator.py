"""Unit tests for the ScenarioSimulator class in src/scenario_simulator.py.

Tests validate scenario simulation behaviour based on design requirements:
- Monotonicity: trajectory values are non-increasing (more deferral -> worse rating)
- All ratings remain in valid [0, 9] range
- Network impact returns expected keys
- Cost multiplier increases with more deferred cycles
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.scenario_simulator import ScenarioSimulator


@pytest.fixture
def simulator() -> ScenarioSimulator:
    """Create a ScenarioSimulator with default parameters (no ML model)."""
    return ScenarioSimulator()


@pytest.fixture
def custom_simulator() -> ScenarioSimulator:
    """Create a ScenarioSimulator with custom decay and cost multiplier."""
    return ScenarioSimulator(decay_rate=0.5, cost_multiplier_per_cycle=1.5)


# =============================================================================
# Tests for simulate_deferred_inspection
# =============================================================================


class TestSimulateDeferredInspection:
    """Tests for ScenarioSimulator.simulate_deferred_inspection()."""

    def test_trajectory_length(self, simulator):
        """Trajectory has n_cycles + 1 elements (initial + one per cycle)."""
        for n in range(1, 6):
            result = simulator.simulate_deferred_inspection("BR001", 7.0, n)
            assert len(result["trajectory"]) == n + 1

    def test_first_element_is_initial_rating(self, simulator):
        """First element of trajectory equals the initial rating."""
        result = simulator.simulate_deferred_inspection("BR001", 8.5, 3)
        assert result["trajectory"][0] == 8.5

    def test_monotonicity_non_increasing(self, simulator):
        """Each element is <= the previous element (non-increasing)."""
        result = simulator.simulate_deferred_inspection("BR001", 7.0, 5)
        traj = result["trajectory"]
        for i in range(1, len(traj)):
            assert traj[i] <= traj[i - 1], (
                f"Monotonicity violated at index {i}: {traj[i]} > {traj[i-1]}"
            )

    def test_ratings_bounded_0_to_9(self, custom_simulator):
        """All ratings in trajectory remain in [0, 9]."""
        # Use higher decay rate to push towards 0
        result = custom_simulator.simulate_deferred_inspection("BR001", 2.0, 5)
        for i, rating in enumerate(result["trajectory"]):
            assert 0.0 <= rating <= 9.0, (
                f"Rating out of range at index {i}: {rating}"
            )

    def test_floor_at_zero(self, custom_simulator):
        """Rating never drops below 0 even with large decay."""
        result = custom_simulator.simulate_deferred_inspection("BR001", 1.0, 5)
        for rating in result["trajectory"]:
            assert rating >= 0.0

    def test_zero_initial_stays_zero(self, simulator):
        """A rating of 0 stays at 0 regardless of deferral."""
        result = simulator.simulate_deferred_inspection("BR001", 0.0, 5)
        for rating in result["trajectory"]:
            assert rating == 0.0

    def test_result_contains_expected_keys(self, simulator):
        """Result dict has all required keys."""
        result = simulator.simulate_deferred_inspection("BR001", 7.0, 3)
        expected_keys = {
            "bridge_id", "initial_rating", "trajectory",
            "cycles", "final_rating", "class_transition_cycle",
        }
        assert set(result.keys()) == expected_keys

    def test_bridge_id_preserved(self, simulator):
        """Bridge ID is preserved in the result."""
        result = simulator.simulate_deferred_inspection("MY_BRIDGE_42", 6.0, 2)
        assert result["bridge_id"] == "MY_BRIDGE_42"

    def test_final_rating_matches_last_trajectory(self, simulator):
        """final_rating equals the last element of trajectory."""
        result = simulator.simulate_deferred_inspection("BR001", 7.0, 4)
        assert result["final_rating"] == result["trajectory"][-1]

    def test_more_cycles_worse_or_equal_final_rating(self, simulator):
        """More deferred cycles produce worse or equal final rating."""
        initial = 7.0
        for n in range(1, 5):
            result_n = simulator.simulate_deferred_inspection("BR001", initial, n)
            result_n1 = simulator.simulate_deferred_inspection("BR001", initial, n + 1)
            assert result_n1["final_rating"] <= result_n["final_rating"]

    def test_class_transition_detected(self, simulator):
        """Detects when a bridge transitions to Poor (<=4)."""
        # Rating 5.0 with default decay 0.3: after ~4 cycles it hits <=4
        result = simulator.simulate_deferred_inspection("BR001", 5.0, 5)
        # Should detect transition
        if result["final_rating"] <= 4.0:
            assert result["class_transition_cycle"] is not None
            assert 1 <= result["class_transition_cycle"] <= 5

    def test_no_class_transition_for_already_poor(self, simulator):
        """No transition detected if bridge is already Poor."""
        result = simulator.simulate_deferred_inspection("BR001", 3.0, 3)
        assert result["class_transition_cycle"] is None

    def test_invalid_cycles_raises_error(self, simulator):
        """Raises ValueError for cycles outside [1, 5]."""
        with pytest.raises(ValueError):
            simulator.simulate_deferred_inspection("BR001", 7.0, 0)
        with pytest.raises(ValueError):
            simulator.simulate_deferred_inspection("BR001", 7.0, 6)

    def test_invalid_rating_raises_error(self, simulator):
        """Raises ValueError for rating outside [0, 9]."""
        with pytest.raises(ValueError):
            simulator.simulate_deferred_inspection("BR001", -1.0, 2)
        with pytest.raises(ValueError):
            simulator.simulate_deferred_inspection("BR001", 10.0, 2)

    def test_single_cycle_deferral(self, simulator):
        """Single cycle produces two-element trajectory."""
        result = simulator.simulate_deferred_inspection("BR001", 6.0, 1)
        assert len(result["trajectory"]) == 2
        assert result["trajectory"][0] == 6.0
        assert result["trajectory"][1] <= 6.0


# =============================================================================
# Tests for compute_network_impact
# =============================================================================


class TestComputeNetworkImpact:
    """Tests for ScenarioSimulator.compute_network_impact()."""

    def test_returns_expected_keys(self, simulator):
        """Result dict contains all expected keys."""
        df = pd.DataFrame({
            "challenge_bridge_id": ["A", "B", "C"],
            "current_rating": [7.0, 6.0, 5.0],
        })
        result = simulator.compute_network_impact(df, cycles=2)
        expected_keys = {
            "total_bridges_affected",
            "bridges_reaching_poor",
            "average_rating_decrease",
            "estimated_cost_multiplier",
        }
        assert set(result.keys()) == expected_keys

    def test_bridges_reaching_poor_count(self, simulator):
        """Counts bridges whose final rating drops to Poor (<=4)."""
        # With default decay=0.3, after 5 cycles: rating drops by 1.5
        # Rating 5.0 -> 3.5 (Poor), Rating 8.0 -> 6.5 (not Poor)
        df = pd.DataFrame({
            "challenge_bridge_id": ["A", "B"],
            "current_rating": [5.0, 8.0],
        })
        result = simulator.compute_network_impact(df, cycles=5)
        assert result["bridges_reaching_poor"] == 1

    def test_cost_multiplier_increases_with_cycles(self, simulator):
        """Cost multiplier increases with more deferred cycles."""
        df = pd.DataFrame({
            "challenge_bridge_id": ["A", "B"],
            "current_rating": [7.0, 6.0],
        })
        result_2 = simulator.compute_network_impact(df, cycles=2)
        result_4 = simulator.compute_network_impact(df, cycles=4)
        assert result_4["estimated_cost_multiplier"] > result_2["estimated_cost_multiplier"]

    def test_cost_multiplier_formula(self, simulator):
        """Cost multiplier = cost_multiplier_per_cycle ^ n_cycles."""
        df = pd.DataFrame({
            "challenge_bridge_id": ["A"],
            "current_rating": [7.0],
        })
        result = simulator.compute_network_impact(df, cycles=3)
        expected = 1.3**3
        assert result["estimated_cost_multiplier"] == pytest.approx(expected, abs=0.001)

    def test_average_rating_decrease_non_negative(self, simulator):
        """Average rating decrease is non-negative for positive decay."""
        df = pd.DataFrame({
            "challenge_bridge_id": ["A", "B", "C"],
            "current_rating": [7.0, 6.0, 5.0],
        })
        result = simulator.compute_network_impact(df, cycles=3)
        assert result["average_rating_decrease"] >= 0.0

    def test_all_bridges_already_poor(self, simulator):
        """Bridges already at Poor (<=4) are counted as reaching Poor."""
        df = pd.DataFrame({
            "challenge_bridge_id": ["A", "B", "C"],
            "current_rating": [3.0, 2.0, 1.0],
        })
        result = simulator.compute_network_impact(df, cycles=1)
        assert result["bridges_reaching_poor"] == 3

    def test_monotonicity_of_impact_with_cycles(self, simulator):
        """More deferred cycles -> higher or equal average rating decrease."""
        df = pd.DataFrame({
            "challenge_bridge_id": ["A", "B", "C"],
            "current_rating": [7.0, 6.5, 8.0],
        })
        results = []
        for n in range(1, 6):
            result = simulator.compute_network_impact(df, cycles=n)
            results.append(result["average_rating_decrease"])
        # Average decrease should be non-decreasing
        for i in range(len(results) - 1):
            assert results[i + 1] >= results[i]

    def test_invalid_cycles_raises_error(self, simulator):
        """Raises ValueError for cycles outside [1, 5]."""
        df = pd.DataFrame({
            "challenge_bridge_id": ["A"],
            "current_rating": [7.0],
        })
        with pytest.raises(ValueError):
            simulator.compute_network_impact(df, cycles=0)
        with pytest.raises(ValueError):
            simulator.compute_network_impact(df, cycles=6)

    def test_accepts_bridge_id_column(self, simulator):
        """Works with 'bridge_id' column name."""
        df = pd.DataFrame({
            "bridge_id": ["A", "B"],
            "current_rating": [7.0, 5.0],
        })
        result = simulator.compute_network_impact(df, cycles=2)
        assert result["total_bridges_affected"] >= 0


# =============================================================================
# Tests for ScenarioSimulator initialization
# =============================================================================


class TestScenarioSimulatorInit:
    """Tests for ScenarioSimulator constructor validation."""

    def test_default_initialization(self):
        """Default initialization succeeds."""
        sim = ScenarioSimulator()
        assert sim.decay_rate == 0.3
        assert sim.cost_multiplier_per_cycle == 1.3

    def test_custom_parameters(self):
        """Custom parameters are stored correctly."""
        sim = ScenarioSimulator(decay_rate=0.5, cost_multiplier_per_cycle=1.5)
        assert sim.decay_rate == 0.5
        assert sim.cost_multiplier_per_cycle == 1.5

    def test_negative_decay_rate_raises(self):
        """Negative decay_rate raises ValueError."""
        with pytest.raises(ValueError):
            ScenarioSimulator(decay_rate=-0.1)

    def test_cost_multiplier_below_one_raises(self):
        """cost_multiplier_per_cycle < 1.0 raises ValueError."""
        with pytest.raises(ValueError):
            ScenarioSimulator(cost_multiplier_per_cycle=0.9)
