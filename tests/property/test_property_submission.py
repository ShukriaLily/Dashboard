"""Property-based tests: Submission builder identifier and output integrity.

# Feature: bedrock-dashboard-iac, Property 13: Identifier text survives the round trip

**Validates: Requirements 7.8**

Property 13 from the design document:
    For any identifier string, including leading zeros and long purely numeric
    strings, reading the evaluation file, building the submission, and reading
    it back yields byte-identical identifier text.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from hypothesis import given, settings, assume
from hypothesis import strategies as st

from src.submission.build import (
    SubmissionBuilder,
    SubmissionSpec,
)


# ---------------------------------------------------------------------------
# Strategies
# ---------------------------------------------------------------------------


@st.composite
def identifier_strings(draw: st.DrawFn) -> str:
    """Generate identifier strings that exercise dtype-coercion failure modes.

    Deliberately generates:
    - Leading zeros ("0001234")
    - Long purely numeric strings ("12345678901234567890")
    - Mixed alphanumeric ("P-a22bf06c772fee20")
    - Short numeric strings that pandas would coerce to int
    - Strings with hyphens and underscores

    Excludes strings that pandas interprets as NA values (e.g., "null", "NA",
    "NaN", "None") because real evaluation files use structured identifiers
    and the property under test is dtype coercion, not NA-sentinel handling.
    """
    # Strings pandas StringDtype interprets as NA on CSV read
    _PANDAS_NA_STRINGS = frozenset({
        "", "null", "nan", "na", "none", "n/a", "#n/a", "#na",
        "inf", "-inf", "#ref!", "#value!", "#null!",
    })

    strategy = st.one_of(
        # Leading zeros — the classic coercion trap
        st.integers(min_value=0, max_value=999_999_999).map(
            lambda n: f"{n:010d}"
        ),
        # Long purely numeric strings (exceed int64 range)
        st.integers(min_value=10**15, max_value=10**25 - 1).map(str),
        # Short numeric strings that look like integers
        st.integers(min_value=0, max_value=99999).map(str),
        # Mixed alphanumeric with prefix (typical pavement IDs like "P-a22bf06c772fee20")
        st.tuples(
            st.sampled_from(["P-", "B-", "OBS-", "ID_", ""]),
            st.text(
                alphabet=st.sampled_from("abcdef0123456789"),
                min_size=6,
                max_size=20,
            ),
        ).map(lambda t: t[0] + t[1]),
        # Pure alphabetic
        st.text(
            alphabet=st.sampled_from("abcdefghijklmnopqrstuvwxyz"),
            min_size=3,
            max_size=15,
        ),
    )
    value = draw(strategy)
    # Identifiers must be non-empty and must not contain newlines or commas
    # (they need to survive CSV round-trip)
    assume(len(value) > 0)
    assume("\n" not in value and "\r" not in value and "," not in value)
    # Exclude pandas NA-sentinel strings — real evaluation identifiers are
    # structured keys, never bare "null" or "NA"
    assume(value.lower().strip() not in _PANDAS_NA_STRINGS)
    return value


@st.composite
def identifier_lists(draw: st.DrawFn) -> list[str]:
    """Generate a list of unique identifiers for submission testing."""
    ids = draw(
        st.lists(
            identifier_strings(),
            min_size=1,
            max_size=50,
            unique=True,
        )
    )
    return ids


# ---------------------------------------------------------------------------
# Property 13 Test: Identifier text survives the round trip
# ---------------------------------------------------------------------------

# Feature: bedrock-dashboard-iac, Property 13: Identifier text survives the round trip


@settings(max_examples=100, deadline=None)
@given(ids=identifier_lists())
def test_identifier_text_fidelity_round_trip(ids: list[str]) -> None:
    """Property 13: Identifier text survives the round trip.

    For any identifier string, including leading zeros and long purely numeric
    strings, reading the evaluation file, building the submission, and reading
    it back yields byte-identical identifier text.

    **Validates: Requirements 7.8**

    Strategy:
    1. Generate a list of unique identifier strings with tricky formats.
    2. Write them as an evaluation file (CSV with string dtype).
    3. Create matching predictions for those identifiers.
    4. Use SubmissionBuilder to assemble, clamp, and write the submission.
    5. Read the written submission back.
    6. Assert every identifier in the output is byte-identical to the input.
    """
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        id_col = "pavement_observation_id"

        # --- Step 1: Write evaluation file with generated identifiers ---
        eval_dir = tmp_path / "pavement_track"
        eval_dir.mkdir(parents=True)
        eval_file = eval_dir / "pavement_test_observations.csv"

        eval_df = pd.DataFrame({id_col: ids})
        eval_df[id_col] = eval_df[id_col].astype("string")
        eval_df.to_csv(eval_file, index=False)

        # --- Step 2: Create predictions matching all identifiers ---
        rng = np.random.default_rng(42)
        predictions_df = pd.DataFrame(
            {
                id_col: ids,
                "predicted_next_iri": rng.uniform(50.0, 200.0, size=len(ids)),
                "prob_iri_increase_ge_10": rng.uniform(0.0, 1.0, size=len(ids)),
            }
        )
        predictions_df[id_col] = predictions_df[id_col].astype("string")

        # --- Step 3: Create a SubmissionSpec pointing to our temp files ---
        output_dir = tmp_path / "outputs" / "submission"
        output_dir.mkdir(parents=True)

        spec = SubmissionSpec(
            asset_class="pavement",
            identifier_column=id_col,
            evaluation_file="pavement_track/pavement_test_observations.csv",
            output_file="outputs/submission/pavement_predictions.csv",
            columns=(
                id_col,
                "predicted_next_iri",
                "prob_iri_increase_ge_10",
            ),
            domains={
                "predicted_next_iri": (0.0, float("inf")),
                "prob_iri_increase_ge_10": (0.0, 1.0),
            },
            source_column_map={
                "predicted_next_iri": "predicted_next_iri",
                "prob_iri_increase_ge_10": "prob_iri_increase_ge_10",
            },
        )

        # --- Step 4: Build submission using SubmissionBuilder ---
        builder = SubmissionBuilder(spec, project_root=tmp_path)
        frame, fallback_count = builder.assemble(predictions_df)
        frame = builder.clamp_domains(frame)
        output_path = builder.write(frame)

        # --- Step 5: Read the submission back ---
        result_df = pd.read_csv(
            output_path, dtype={id_col: "string"}
        )

        # --- Step 6: Assert byte-identical identifier text ---
        written_ids = set(result_df[id_col].tolist())
        original_ids = set(ids)

        # Every original identifier must appear in the output
        assert written_ids == original_ids, (
            f"Identifier set mismatch.\n"
            f"  Missing from output: {original_ids - written_ids}\n"
            f"  Unexpected in output: {written_ids - original_ids}"
        )

        # Verify byte-for-byte fidelity: each identifier string in the
        # output must exactly match the original (no numeric coercion,
        # no stripping of leading zeros, no reformatting)
        for original_id in ids:
            matches = result_df[result_df[id_col] == original_id]
            assert len(matches) == 1, (
                f"Identifier '{original_id}' appears {len(matches)} times "
                f"in output (expected exactly 1)"
            )
            written_value = matches[id_col].iloc[0]
            assert written_value == original_id, (
                f"Identifier text corrupted in round trip: "
                f"original={repr(original_id)}, written={repr(written_value)}"
            )


# ---------------------------------------------------------------------------
# Property 12 Test: Identifier coverage is exact at every stage
# ---------------------------------------------------------------------------

# Feature: bedrock-dashboard-iac, Property 12: Identifier coverage is exact at every stage


@st.composite
def identifier_coverage_scenario(draw: st.DrawFn) -> tuple[list[str], list[str]]:
    """Generate a scenario with required identifiers and a resolved subset.

    Uses pavement-style column names so the SubmissionBuilder's fallback
    logic resolves correctly (it is asset_class-aware).

    Returns:
        Tuple of (all_identifiers, resolved_identifiers) where
        resolved_identifiers is a subset of all_identifiers.
    """
    all_ids = draw(identifier_lists())
    # Draw a boolean mask — each identifier resolves or not
    mask = draw(
        st.lists(
            st.booleans(),
            min_size=len(all_ids),
            max_size=len(all_ids),
        )
    )
    resolved_ids = [id_ for id_, m in zip(all_ids, mask) if m]
    return all_ids, resolved_ids


@settings(max_examples=100, deadline=None)
@given(scenario=identifier_coverage_scenario())
def test_identifier_coverage_exact(
    scenario: tuple[list[str], list[str]],
) -> None:
    """Property 12: Identifier coverage is exact at every stage.

    For any set of required identifiers and any subset for which features
    resolve, the output contains each required identifier exactly once and
    no other identifier, unresolvable identifiers remain present carrying a
    documented fallback, and the reported fallback row count equals the
    number of unresolvable identifiers.

    **Validates: Requirements 3.6, 7.1, 7.3, 7.4, 7.9**

    Strategy:
    1. Generate a non-empty list of unique identifier strings.
    2. Randomly select a subset as "resolved" (have predictions).
    3. Write the full identifier set as the evaluation file.
    4. Create predictions only for the resolved subset.
    5. Assemble via SubmissionBuilder (using pavement spec shape for
       fallback resolution).
    6. Assert:
       a) Output contains each required ID exactly once.
       b) No extra IDs appear.
       c) Unresolvable IDs remain present with non-null fallback values.
       d) Reported fallback_count == number of unresolvable IDs.
    """
    all_ids, resolved_ids = scenario

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        id_col = "pavement_observation_id"

        # --- Write evaluation file with all identifiers ---
        eval_dir = tmp_path / "pavement_track"
        eval_dir.mkdir(parents=True)
        eval_file = eval_dir / "pavement_test_observations.csv"

        eval_df = pd.DataFrame({id_col: all_ids})
        eval_df[id_col] = eval_df[id_col].astype("string")
        eval_df.to_csv(eval_file, index=False)

        # --- Create predictions for the resolved subset only ---
        rng = np.random.default_rng(42)
        n_resolved = len(resolved_ids)
        if n_resolved > 0:
            predictions_df = pd.DataFrame(
                {
                    id_col: resolved_ids,
                    "predicted_next_iri": rng.uniform(50.0, 500.0, size=n_resolved),
                    "prob_iri_increase_ge_10": rng.uniform(0.0, 1.0, size=n_resolved),
                }
            )
        else:
            predictions_df = pd.DataFrame(
                {
                    id_col: pd.array([], dtype="string"),
                    "predicted_next_iri": pd.array([], dtype="float64"),
                    "prob_iri_increase_ge_10": pd.array([], dtype="float64"),
                }
            )
        predictions_df[id_col] = predictions_df[id_col].astype("string")

        # --- Create a SubmissionSpec (pavement asset class for fallback) ---
        spec = SubmissionSpec(
            asset_class="pavement",
            identifier_column=id_col,
            evaluation_file="pavement_track/pavement_test_observations.csv",
            output_file="outputs/submission/pavement_predictions.csv",
            columns=(
                id_col,
                "predicted_next_iri",
                "prob_iri_increase_ge_10",
            ),
            domains={
                "predicted_next_iri": (0.0, float("inf")),
                "prob_iri_increase_ge_10": (0.0, 1.0),
            },
            source_column_map={
                "predicted_next_iri": "predicted_next_iri",
                "prob_iri_increase_ge_10": "prob_iri_increase_ge_10",
            },
        )

        # --- Build using SubmissionBuilder ---
        builder = SubmissionBuilder(spec, project_root=tmp_path)
        frame, fallback_count = builder.assemble(predictions_df)

        # Determine expected unresolved identifiers
        resolved_set = set(resolved_ids)
        unresolved_ids = [id_ for id_ in all_ids if id_ not in resolved_set]
        expected_fallback_count = len(unresolved_ids)

        # --- Assertion 1: Every required identifier appears exactly once ---
        output_ids = frame[id_col].astype("string").tolist()
        output_id_set = set(output_ids)
        required_set = set(all_ids)

        missing_ids = required_set - output_id_set
        assert len(missing_ids) == 0, (
            f"Missing identifiers in output: {sorted(list(missing_ids))[:10]}"
        )

        # Row count must equal required count (no duplicates, no missing)
        assert len(output_ids) == len(all_ids), (
            f"Output row count {len(output_ids)} != required count {len(all_ids)}. "
            f"Possible duplicates or missing rows."
        )

        # --- Assertion 2: No extra identifiers beyond the required set ---
        extra_ids = output_id_set - required_set
        assert len(extra_ids) == 0, (
            f"Unexpected identifiers in output: {sorted(list(extra_ids))[:10]}"
        )

        # --- Assertion 3: Unresolvable identifiers carry fallback values ---
        prediction_cols = [col for col in spec.columns if col != id_col]

        if expected_fallback_count > 0:
            fallback_mask = frame["is_fallback"]
            fallback_rows = frame[fallback_mask]
            fallback_id_set = set(
                fallback_rows[id_col].astype("string").tolist()
            )

            # Every unresolved ID must be in the fallback set
            for uid in unresolved_ids:
                assert uid in fallback_id_set, (
                    f"Unresolvable identifier '{uid}' not marked as fallback"
                )

            # Fallback rows must have non-null prediction values (R7.9)
            for col in prediction_cols:
                null_fallbacks = fallback_rows[col].isna().sum()
                assert null_fallbacks == 0, (
                    f"Fallback rows have {null_fallbacks} NaN values in '{col}'"
                )

        # --- Assertion 4: Reported fallback_count == unresolvable count ---
        assert fallback_count == expected_fallback_count, (
            f"Reported fallback_count ({fallback_count}) != "
            f"expected unresolved count ({expected_fallback_count})"
        )

        # --- Cross-check with verify() ---
        verification = builder.verify(frame)
        assert verification.missing_count == 0, (
            f"Verification reports {verification.missing_count} missing identifiers"
        )
        assert verification.unexpected_count == 0, (
            f"Verification reports {verification.unexpected_count} unexpected identifiers"
        )
        assert verification.duplicate_count == 0, (
            f"Verification reports {verification.duplicate_count} duplicate identifiers"
        )
        assert verification.written_count == len(all_ids), (
            f"Verification written_count {verification.written_count} != {len(all_ids)}"
        )
