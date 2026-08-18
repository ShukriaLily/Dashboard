"""Scenario Simulator for what-if analysis on deferred bridge inspections.

**Validates**: Requirement 9 (Creativity Features — Scenario Simulation & Advanced Analysis)

Provides:
- simulate_deferred_inspection(): Projects rating trajectory for 1-5 inspection
  cycles of deferral with enforced monotonicity.
- compute_network_impact(): Estimates network-level deterioration when a group
  of bridges is deferred.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Default months per inspection cycle (NBI biennial inspection interval)
_CYCLE_MONTHS: int = 24

# Maximum allowable deferred cycles
_MAX_DEFERRED_CYCLES: int = 5

# Rating bounds (NBI scale)
_RATING_MIN: float = 0.0
_RATING_MAX: float = 9.0

# Condition class thresholds
_POOR_THRESHOLD: float = 4.0  # rating <= 4 → Poor

# Default cost multiplier growth per deferred cycle
_DEFAULT_COST_MULTIPLIER_PER_CYCLE: float = 1.3

# Default decay rate per cycle (rating points lost per deferred cycle)
_DEFAULT_DECAY_RATE: float = 0.3


# ---------------------------------------------------------------------------
# Data Classes
# ---------------------------------------------------------------------------


@dataclass
class SimulationResult:
    """Result of a single-bridge deferred inspection simulation."""

    bridge_id: str
    initial_rating: float
    trajectory: list[float]
    cycles: int
    final_rating: float
    class_transition_cycle: int | None = None


@dataclass
class NetworkImpactResult:
    """Result of a network-level deferred inspection impact analysis."""

    total_bridges_affected: int
    bridges_reaching_poor: int
    average_rating_decrease: float
    estimated_cost_multiplier: float


# ---------------------------------------------------------------------------
# ScenarioSimulator
# ---------------------------------------------------------------------------


class ScenarioSimulator:
    """What-if analysis for deferred inspection decisions.

    Projects bridge rating trajectories under deferred inspection scenarios
    and computes network-level impacts. Enforces physical monotonicity:
    more deferral always leads to equal or worse (lower) predicted ratings.

    Parameters
    ----------
    regression_model : object, optional
        A trained regression model with a ``predict()`` method that accepts
        feature arrays. If provided, predictions incorporate learned decay
        patterns. If None, a simple linear decay model is used.
    decay_rate : float, default 0.3
        Rating points lost per deferred cycle when using the default
        (model-free) decay. Must be >= 0.
    cost_multiplier_per_cycle : float, default 1.3
        Factor by which the estimated maintenance cost increases for each
        additional cycle of deferral. E.g., 1.3 means costs grow 30% per cycle.
    """

    def __init__(
        self,
        regression_model=None,
        decay_rate: float = _DEFAULT_DECAY_RATE,
        cost_multiplier_per_cycle: float = _DEFAULT_COST_MULTIPLIER_PER_CYCLE,
    ):
        if decay_rate < 0:
            raise ValueError(f"decay_rate must be >= 0, got {decay_rate}")
        if cost_multiplier_per_cycle < 1.0:
            raise ValueError(
                f"cost_multiplier_per_cycle must be >= 1.0, got {cost_multiplier_per_cycle}"
            )

        self.regression_model = regression_model
        self.decay_rate = decay_rate
        self.cost_multiplier_per_cycle = cost_multiplier_per_cycle

    # ------------------------------------------------------------------
    # Task 9.5: simulate_deferred_inspection
    # ------------------------------------------------------------------

    def simulate_deferred_inspection(
        self,
        bridge_id: str,
        current_rating: float,
        cycles_deferred: int,
    ) -> dict:
        """Project rating trajectory if inspection is deferred by N cycles.

        Each deferred cycle (~24 months) causes the bridge rating to decay.
        Monotonicity is strictly enforced: each subsequent rating in the
        trajectory is <= the previous rating.

        Parameters
        ----------
        bridge_id : str
            Identifier for the bridge being simulated.
        current_rating : float
            The bridge's current condition rating in [0, 9].
        cycles_deferred : int
            Number of inspection cycles to defer (1-5).

        Returns
        -------
        dict
            Dictionary with keys:
            - bridge_id: str
            - initial_rating: float
            - trajectory: list[float] of length cycles_deferred + 1
              (starts at current_rating)
            - cycles: int
            - final_rating: float
            - class_transition_cycle: int | None — the cycle at which the
              bridge first drops to Poor (rating <= 4), or None if it
              does not reach Poor within the simulated horizon.

        Raises
        ------
        ValueError
            If cycles_deferred is not in [1, 5] or current_rating is not
            in [0, 9].
        """
        # --- Input validation ---
        if not (1 <= cycles_deferred <= _MAX_DEFERRED_CYCLES):
            raise ValueError(
                f"cycles_deferred must be between 1 and {_MAX_DEFERRED_CYCLES}, "
                f"got {cycles_deferred}"
            )
        if not (_RATING_MIN <= current_rating <= _RATING_MAX):
            raise ValueError(
                f"current_rating must be between {_RATING_MIN} and {_RATING_MAX}, "
                f"got {current_rating}"
            )

        # --- Build trajectory ---
        trajectory = self._compute_trajectory(current_rating, cycles_deferred)

        # --- Determine class transition cycle ---
        class_transition_cycle = self._find_class_transition_cycle(
            current_rating, trajectory
        )

        final_rating = trajectory[-1]

        logger.debug(
            "Simulated bridge %s: rating %.2f → %.2f over %d deferred cycles.",
            bridge_id,
            current_rating,
            final_rating,
            cycles_deferred,
        )

        return {
            "bridge_id": bridge_id,
            "initial_rating": current_rating,
            "trajectory": trajectory,
            "cycles": cycles_deferred,
            "final_rating": final_rating,
            "class_transition_cycle": class_transition_cycle,
        }

    # ------------------------------------------------------------------
    # Task 9.6: compute_network_impact
    # ------------------------------------------------------------------

    def compute_network_impact(
        self,
        bridge_data: pd.DataFrame,
        cycles: int,
    ) -> dict:
        """Estimate network-level impact if a group of bridges is deferred.

        Simulates the deferred inspection scenario for all bridges in the
        provided DataFrame and aggregates the results into network-level
        statistics.

        Parameters
        ----------
        bridge_data : pd.DataFrame
            DataFrame containing at minimum:
            - challenge_bridge_id (or bridge_id): str
            - current_rating: float in [0, 9]
        cycles : int
            Number of inspection cycles to defer for all bridges (1-5).

        Returns
        -------
        dict
            Dictionary with keys:
            - total_bridges_affected: int — count of bridges whose rating
              decreases (any amount).
            - bridges_reaching_poor: int — count of bridges whose final
              rating drops to <= 4.
            - average_rating_decrease: float — mean decrease in rating
              across all bridges.
            - estimated_cost_multiplier: float — cumulative cost multiplier
              for the given number of deferred cycles.

        Raises
        ------
        ValueError
            If cycles is not in [1, 5] or required columns are missing.
        """
        # --- Input validation ---
        if not (1 <= cycles <= _MAX_DEFERRED_CYCLES):
            raise ValueError(
                f"cycles must be between 1 and {_MAX_DEFERRED_CYCLES}, "
                f"got {cycles}"
            )

        # Determine bridge ID column
        id_col = self._resolve_id_column(bridge_data)

        # Determine rating column
        rating_col = self._resolve_rating_column(bridge_data)

        # --- Simulate each bridge ---
        total_bridges = len(bridge_data)
        bridges_affected = 0
        bridges_reaching_poor = 0
        total_decrease = 0.0

        for _, row in bridge_data.iterrows():
            bridge_id = str(row[id_col])
            current_rating = float(row[rating_col])

            # Clamp current_rating to valid range
            current_rating = max(_RATING_MIN, min(_RATING_MAX, current_rating))

            result = self.simulate_deferred_inspection(
                bridge_id=bridge_id,
                current_rating=current_rating,
                cycles_deferred=cycles,
            )

            decrease = current_rating - result["final_rating"]
            total_decrease += decrease

            if decrease > 0:
                bridges_affected += 1

            if result["final_rating"] <= _POOR_THRESHOLD:
                bridges_reaching_poor += 1

        # --- Aggregate statistics ---
        average_rating_decrease = total_decrease / total_bridges if total_bridges > 0 else 0.0

        # Cost multiplier compounds per cycle
        estimated_cost_multiplier = self.cost_multiplier_per_cycle ** cycles

        logger.info(
            "Network impact (%d bridges, %d cycles deferred): "
            "%d affected, %d reaching Poor, avg decrease=%.3f, "
            "cost multiplier=%.2f.",
            total_bridges,
            cycles,
            bridges_affected,
            bridges_reaching_poor,
            average_rating_decrease,
            estimated_cost_multiplier,
        )

        return {
            "total_bridges_affected": bridges_affected,
            "bridges_reaching_poor": bridges_reaching_poor,
            "average_rating_decrease": round(average_rating_decrease, 4),
            "estimated_cost_multiplier": round(estimated_cost_multiplier, 4),
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _compute_trajectory(
        self, current_rating: float, cycles: int
    ) -> list[float]:
        """Compute the monotonically non-increasing rating trajectory.

        If a regression model is available, uses model predictions and then
        enforces monotonicity. Otherwise, applies simple linear decay.

        Returns a list of length cycles + 1 (starts with current_rating).
        """
        trajectory = [current_rating]
        prev_rating = current_rating

        for cycle_idx in range(1, cycles + 1):
            if self.regression_model is not None:
                # Model-based prediction for this cycle
                raw_prediction = self._predict_with_model(prev_rating, cycle_idx)
            else:
                # Simple decay model
                raw_prediction = prev_rating - self.decay_rate

            # Enforce monotonicity: new rating cannot exceed previous
            new_rating = min(raw_prediction, prev_rating)

            # Clamp to valid [0, 9] range
            new_rating = max(_RATING_MIN, min(_RATING_MAX, new_rating))

            trajectory.append(new_rating)
            prev_rating = new_rating

        return trajectory

    def _predict_with_model(
        self, current_rating: float, cycle_offset: int
    ) -> float:
        """Use the regression model to predict next rating.

        Creates a simple feature vector incorporating the current rating
        and cycle offset for prediction. Falls back to decay if model
        prediction fails.
        """
        try:
            # Build minimal feature array for model prediction
            features = np.array([[current_rating, cycle_offset * _CYCLE_MONTHS]])
            prediction = self.regression_model.predict(features)

            # Handle array-like returns
            if hasattr(prediction, "__len__"):
                return float(prediction[0])
            return float(prediction)
        except Exception as e:
            logger.warning(
                "Model prediction failed (cycle %d), falling back to decay: %s",
                cycle_offset,
                e,
            )
            return current_rating - self.decay_rate

    def _find_class_transition_cycle(
        self, initial_rating: float, trajectory: list[float]
    ) -> int | None:
        """Find the first cycle where the bridge transitions to Poor.

        Returns the 1-based cycle number at which the rating first drops to
        <= 4 (Poor threshold), or None if the bridge was already Poor at
        the start or never reaches Poor within the trajectory.
        """
        # If already Poor, no transition to detect
        if initial_rating <= _POOR_THRESHOLD:
            return None

        # Check each cycle (skip index 0 which is the initial rating)
        for cycle_idx in range(1, len(trajectory)):
            if trajectory[cycle_idx] <= _POOR_THRESHOLD:
                return cycle_idx

        return None

    @staticmethod
    def _resolve_id_column(df: pd.DataFrame) -> str:
        """Resolve the bridge identifier column name."""
        candidates = ["challenge_bridge_id", "bridge_id"]
        for col in candidates:
            if col in df.columns:
                return col
        raise ValueError(
            f"DataFrame must contain one of {candidates}. "
            f"Available columns: {list(df.columns)}"
        )

    @staticmethod
    def _resolve_rating_column(df: pd.DataFrame) -> str:
        """Resolve the current rating column name."""
        candidates = [
            "current_rating",
            "predicted_next_rating",
            "lowest_applicable_rating",
            "next_lowest_applicable_rating",
        ]
        for col in candidates:
            if col in df.columns:
                return col
        raise ValueError(
            f"DataFrame must contain one of {candidates}. "
            f"Available columns: {list(df.columns)}"
        )
