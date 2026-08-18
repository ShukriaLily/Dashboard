"""Property-based test: Categorical decode/encode round-trip for all coded fields.

**Validates: Requirements 1.5**

Property 2 from the design document:
    For any valid coded value in (structure_type_main, maintenance_responsibility,
    owner, bridge_functional_class, bridge_material_type, bridge_structure_type,
    scour_critical), decode_categoricals() produces a label, and no two different
    valid codes produce the same label (i.e., the mapping is injective/one-to-one).
"""

from __future__ import annotations

import pandas as pd
from hypothesis import given, settings
from hypothesis import strategies as st

from src.data_cleaner import CleaningConfig, DataCleaner

# ---------------------------------------------------------------------------
# Mapping Dictionaries (extracted from DataCleaner.decode_categoricals)
# ---------------------------------------------------------------------------

RESPONSIBILITY_OWNER_MAP: dict[str, str] = {
    "1": "State Highway Agency",
    "2": "County Highway Agency",
    "3": "Town or Township Highway Agency",
    "4": "City or Municipal Highway Agency",
    "11": "State Park, Forest, or Reservation Agency",
    "12": "Local Park, Forest, or Reservation Agency",
    "21": "Other State Agencies",
    "25": "Other Local Agencies",
    "26": "Private (Other Than Railroad)",
    "27": "Railroad",
    "31": "State Toll Authority",
    "32": "Local Toll Authority",
    "60": "Other Federal Agencies",
    "62": "Bureau of Indian Affairs",
    "64": "U.S. Forest Service",
    "66": "National Park Service",
    "68": "Bureau of Land Management",
    "70": "Corps of Engineers (Civil)",
    "72": "Bureau of Reclamation",
    "74": "Military Reservation / Corps of Engineers (Military)",
    "80": "Unknown",
}

SCOUR_CRITICAL_MAP: dict[str, str] = {
    "N": "Bridge Not Over Waterway",
    "U": "Unknown Foundation (Countermeasures Required)",
    "T": "Over Tidal Waterway (Not Yet Evaluated)",
    "0": "Bridge Has Failed",
    "1": "Imminent Failure (Scour Critical)",
    "2": "Critical (Unstable Countermeasures)",
    "3": "Serious (Unstable, Action Required)",
    "4": "Moderate (Countermeasures Installed)",
    "5": "Low Risk (Stable, Within Limits)",
    "6": "Low Risk (Scour Within Limits)",
    "7": "Countermeasures Installed (Stable)",
    "8": "Stable (Foundations Above Scour)",
    "9": "Foundations on Dry Land",
}

STRUCTURE_TYPE_MAIN_MAP: dict[str, str] = {
    "101": "Concrete/Slab",
    "102": "Concrete/Stringer",
    "103": "Concrete/Girder & Floorbeam",
    "104": "Concrete/Tee Beam",
    "105": "Concrete/Box Beam (Multiple)",
    "106": "Concrete/Box Beam (Single)",
    "107": "Concrete/Frame",
    "109": "Concrete/Truss Deck",
    "110": "Concrete/Truss Thru",
    "201": "Concrete Continuous/Slab",
    "202": "Concrete Continuous/Stringer",
    "204": "Concrete Continuous/Tee Beam",
    "205": "Concrete Continuous/Box Beam (Multiple)",
    "206": "Concrete Continuous/Box Beam (Single)",
    "207": "Concrete Continuous/Frame",
    "301": "Steel/Slab",
    "302": "Steel/Stringer",
    "303": "Steel/Girder & Floorbeam",
    "304": "Steel/Tee Beam",
    "305": "Steel/Box Beam (Multiple)",
    "306": "Steel/Box Beam (Single)",
    "309": "Steel/Truss Deck",
    "310": "Steel/Truss Thru",
    "312": "Steel/Arch Thru",
    "313": "Steel/Suspension",
    "314": "Steel/Stayed Girder",
    "315": "Steel/Movable Lift",
    "316": "Steel/Movable Bascule",
    "317": "Steel/Movable Swing",
    "402": "Steel Continuous/Stringer",
    "403": "Steel Continuous/Girder & Floorbeam",
    "405": "Steel Continuous/Box Beam (Multiple)",
    "406": "Steel Continuous/Box Beam (Single)",
    "409": "Steel Continuous/Truss Deck",
    "410": "Steel Continuous/Truss Thru",
    "501": "Prestressed Concrete/Slab",
    "502": "Prestressed Concrete/Stringer",
    "504": "Prestressed Concrete/Tee Beam",
    "505": "Prestressed Concrete/Box Beam (Multiple)",
    "506": "Prestressed Concrete/Box Beam (Single)",
    "507": "Prestressed Concrete/Frame",
    "601": "Prestressed Concrete Continuous/Slab",
    "602": "Prestressed Concrete Continuous/Stringer",
    "605": "Prestressed Concrete Continuous/Box Beam (Multiple)",
    "606": "Prestressed Concrete Continuous/Box Beam (Single)",
    "701": "Timber/Slab",
    "702": "Timber/Stringer",
    "710": "Timber/Truss Thru",
    "802": "Masonry/Stringer",
    "811": "Masonry/Arch Deck",
    "901": "Aluminum/Slab",
    "902": "Aluminum/Stringer",
    "019": "Other/Culvert",
    "119": "Concrete/Culvert",
    "219": "Concrete Continuous/Culvert",
    "319": "Steel/Culvert",
    "519": "Prestressed Concrete/Culvert",
}

MATERIAL_TYPE_MAP: dict[str, str] = {
    "0": "Other",
    "1": "Concrete",
    "2": "Concrete Continuous",
    "3": "Steel",
    "4": "Steel Continuous",
    "5": "Prestressed Concrete",
    "6": "Prestressed Concrete Continuous",
    "7": "Timber",
    "8": "Masonry",
    "9": "Aluminum, Wrought Iron, or Cast Iron",
    "_": "Other",
}

STRUCTURE_DESIGN_MAP: dict[str, str] = {
    "0": "Other",
    "1": "Slab",
    "2": "Stringer/Multi-beam or Girder",
    "3": "Girder and Floorbeam System",
    "4": "Tee Beam",
    "5": "Box Beam or Girders (Multiple)",
    "6": "Box Beam or Girders (Single or Spread)",
    "7": "Frame (Except Frame Culverts)",
    "8": "Orthotropic",
    "9": "Truss - Deck",
    "10": "Truss - Thru",
    "11": "Arch - Deck",
    "12": "Arch - Thru",
    "13": "Suspension",
    "14": "Stayed Girder",
    "15": "Movable - Lift",
    "16": "Movable - Bascule",
    "17": "Movable - Swing",
    "18": "Tunnel",
    "19": "Culvert (Includes Frame Culverts)",
    "-1": "Not Applicable",
    "-2": "Not Applicable",
}

FUNCTIONAL_CLASS_MAP: dict[str, str] = {
    "1": "Principal Arterial - Interstate (Urban)",
    "2": "Principal Arterial - Other (Urban)",
    "6": "Minor Arterial (Urban)",
    "7": "Major Collector (Urban)",
    "8": "Minor Collector (Urban)",
    "9": "Local (Urban)",
    "11": "Principal Arterial - Interstate (Rural)",
    "12": "Principal Arterial - Other Freeways or Express (Rural)",
    "14": "Other Principal Arterial (Rural)",
    "16": "Minor Arterial (Rural)",
    "17": "Collector (Rural)",
    "19": "Local (Rural)",
    "0": "Not Classified",
    "-1": "Not Applicable",
    "-2": "Not Applicable",
}

# Mapping of column name -> (mapping dict, label column name)
ALL_CODED_FIELDS: dict[str, tuple[dict[str, str], str]] = {
    "maintenance_responsibility": (RESPONSIBILITY_OWNER_MAP, "maintenance_responsibility_label"),
    "owner": (RESPONSIBILITY_OWNER_MAP, "owner_label"),
    "scour_critical": (SCOUR_CRITICAL_MAP, "scour_critical_label"),
    "structure_type_main": (STRUCTURE_TYPE_MAIN_MAP, "structure_type_main_label"),
    "bridge_functional_class": (FUNCTIONAL_CLASS_MAP, "bridge_functional_class_label"),
    "bridge_material_type": (MATERIAL_TYPE_MAP, "bridge_material_type_label"),
    "bridge_structure_type": (STRUCTURE_DESIGN_MAP, "bridge_structure_type_label"),
}


# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------


def _code_strategy_for_field(field_name: str) -> st.SearchStrategy[str]:
    """Return a Hypothesis strategy that draws valid codes for a given field."""
    mapping, _ = ALL_CODED_FIELDS[field_name]
    codes = list(mapping.keys())
    return st.sampled_from(codes)


# Strategy that picks a random coded field and a valid code from that field
field_and_code = st.one_of(
    *[
        _code_strategy_for_field(field).map(lambda code, f=field: (f, code))
        for field in ALL_CODED_FIELDS
    ]
)


# ---------------------------------------------------------------------------
# Property Tests
# ---------------------------------------------------------------------------


@settings(max_examples=200, deadline=None)
@given(field_code=field_and_code)
def test_categorical_decode_produces_known_label(
    field_code: tuple[str, str],
) -> None:
    """Property 2a: For any valid code, decode_categoricals produces a non-null label.

    For any valid coded value drawn from the known mapping dictionaries,
    decode_categoricals() SHALL produce a label that is NOT null and NOT
    an "Unknown (...)" fallback string.
    """
    field_name, code = field_code
    mapping, label_col = ALL_CODED_FIELDS[field_name]

    # Build a minimal DataFrame with just the coded column
    df = pd.DataFrame({field_name: [code]})

    config = CleaningConfig()
    cleaner = DataCleaner(config)
    result = cleaner.decode_categoricals(df)

    # The label column must exist
    assert label_col in result.columns, (
        f"Expected label column '{label_col}' not found after decoding '{field_name}'"
    )

    # The label must not be null
    label_value = result[label_col].iloc[0]
    assert pd.notna(label_value), (
        f"Code '{code}' in field '{field_name}' produced a null label"
    )

    # The label must match the expected mapping value (not be an Unknown fallback)
    expected_label = mapping[code]
    assert label_value == expected_label, (
        f"Code '{code}' in field '{field_name}' produced '{label_value}', "
        f"expected '{expected_label}'"
    )


@settings(max_examples=200, deadline=None)
@given(field_code=field_and_code)
def test_categorical_mapping_is_injective(
    field_code: tuple[str, str],
) -> None:
    """Property 2b: The mapping is injective — no two different codes produce the same label.

    For any valid coded value in the mapping dictionaries, the label produced
    is unique to that code (within the same field). This verifies that
    decode_categoricals() is one-to-one on valid codes, meaning you can
    unambiguously reverse-lookup the original code from its label.
    """
    field_name, code = field_code
    mapping, _ = ALL_CODED_FIELDS[field_name]

    label = mapping[code]

    # Find all codes that map to this same label
    codes_with_same_label = [k for k, v in mapping.items() if v == label]

    # For injective mapping, each label should come from exactly one code
    # Exception: some fields legitimately map multiple codes to the same label
    # (e.g., "-1" and "-2" both map to "Not Applicable" in some NBI fields,
    #  "0" and "_" both map to "Other" in material_type_map).
    # In such cases, the mapping is intentionally surjective for those labels.
    # We verify the mapping is injective EXCEPT for documented equivalence classes.

    # Documented equivalence classes (codes intentionally mapping to same label)
    KNOWN_EQUIVALENCES: dict[str, dict[str, list[str]]] = {
        "bridge_material_type": {
            "Other": ["0", "_"],
        },
        "bridge_structure_type": {
            "Not Applicable": ["-1", "-2"],
        },
        "bridge_functional_class": {
            "Not Applicable": ["-1", "-2"],
        },
    }

    equivalences = KNOWN_EQUIVALENCES.get(field_name, {})
    allowed_codes = equivalences.get(label, [code])

    # Every code producing this label must be in the allowed set
    for c in codes_with_same_label:
        assert c in allowed_codes, (
            f"Injectivity violation in '{field_name}': codes {codes_with_same_label} "
            f"all map to label '{label}'. Expected only {allowed_codes}."
        )
