"""Asset-class direction constants for pavement (IRI scale).

IRI is a roughness index where higher values indicate worse condition.
This is the inverse of bridge NBI ratings (0–9, lower is worse).

Requirements: 2.9, 2.10
"""
from __future__ import annotations

ASSET_CLASS = "pavement"
WORSE_IS_HIGHER = True  # bridge equivalent is False


def is_worsening(before: float, after: float) -> bool:
    """Return True when the condition change represents deterioration."""
    return after > before


def describe_condition_delta(before: float, after: float) -> str:
    """Return a human-readable description of the condition change."""
    delta = after - before
    if delta > 0:
        return f"Worsened by {delta:.1f} IRI"
    if delta < 0:
        return f"Improved by {abs(delta):.1f} IRI"
    return "Unchanged"
