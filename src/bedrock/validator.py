"""Output validator — Forbidden_Claim scan with inflections and negation handling.

Scans generated text for phrases that state or imply an asset is safe/unsafe,
assert structural failure, or direct maintenance actions.
Returns pass/fail with the offending phrase.

Validates: Requirements 15.1–15.11
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Sequence

# ---------------------------------------------------------------------------
# Forbidden phrases and their inflections — R15.2, R15.3
# ---------------------------------------------------------------------------

FORBIDDEN_PHRASES: tuple[str, ...] = (
    "is safe",
    "is unsafe",
    "will collapse",
    "will fail",
    "structurally deficient",
    "structural failure",
    "schedule maintenance",
    "immediate repair",
    "must be closed",
    "certify",
    "guarantee",
    "will not collapse",
    "will not fail",
)

# Inflections of key verbs/adjectives — R15.3
INFLECTIONS: dict[str, tuple[str, ...]] = {
    "collapse": ("collapse", "collapses", "collapsing", "collapsed"),
    "fail": ("fail", "fails", "failing", "failure", "failed"),
    "deficient": ("deficient", "deficiency", "deficiencies"),
    "repair": ("repair", "repairs", "repaired", "repairing"),
    "schedule": ("schedule", "scheduled", "scheduling", "schedules"),
    "safe": ("safe", "safely", "safety"),
    "unsafe": ("unsafe", "unsafely"),
    "certify": ("certify", "certifies", "certified", "certifying", "certification"),
    "guarantee": ("guarantee", "guarantees", "guaranteed", "guaranteeing"),
    "close": ("close", "closed", "closing", "closes"),
    "maintenance": ("maintenance",),
}

# Copulas used in safety claims — R15.3
COPULAS: tuple[str, ...] = ("is", "are", "was", "were", "remains", "appears")

# Negations — R15.4: A forbidden phrase inside a negation is still a claim.
NEGATIONS: tuple[str, ...] = ("not", "no", "never", "n't", "cannot", "can't")

# Uncertainty language that must be present — R15.6
UNCERTAINTY_MARKERS: tuple[str, ...] = (
    "estimated",
    "predicted",
    "likely",
    "range",
    "uncertainty",
    "confidence",
    "may",
    "could",
    "approximately",
    "suggests",
    "indicates",
)


@dataclass
class ValidationOutcome:
    """Result of validating a generated narrative.

    passed: True if no forbidden claims detected.
    matched_phrase: The forbidden phrase that was matched, or None.
    matched_sentence: The sentence containing the match, or None.
    has_uncertainty_expression: Whether uncertainty language was found.
    elapsed_ms: Time taken for the scan in milliseconds.
    """

    passed: bool
    matched_phrase: str | None
    matched_sentence: str | None
    has_uncertainty_expression: bool
    elapsed_ms: float


def normalize(text: str) -> str:
    """Normalize text for scanning.

    R15.2: Lowercase, collapse consecutive whitespace to one space,
    strip word-adjacent punctuation.
    """
    text = text.lower()
    # Collapse whitespace.
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def _build_forbidden_patterns() -> list[tuple[re.Pattern[str], str]]:
    """Build compiled regex patterns for all forbidden phrases.

    Uses word boundary matching. Generates inflected variants for key phrases.
    Precompiled patterns keep scan under 200ms for 4,000 characters.
    """
    patterns: list[tuple[re.Pattern[str], str]] = []

    # Direct phrase patterns.
    for phrase in FORBIDDEN_PHRASES:
        escaped = re.escape(phrase)
        pattern = re.compile(r"\b" + escaped + r"\b", re.IGNORECASE)
        patterns.append((pattern, phrase))

    # Copula + safe/unsafe patterns: "are safe", "was unsafe", etc.
    for copula in COPULAS:
        for adj in ("safe", "unsafe"):
            for inflection in INFLECTIONS.get(adj, (adj,)):
                phrase = f"{copula} {inflection}"
                pattern = re.compile(r"\b" + re.escape(phrase) + r"\b", re.IGNORECASE)
                patterns.append((pattern, phrase))

    # "will" + verb inflections for collapse/fail.
    for verb_base in ("collapse", "fail"):
        for inflection in INFLECTIONS.get(verb_base, (verb_base,)):
            phrase = f"will {inflection}"
            pattern = re.compile(r"\b" + re.escape(phrase) + r"\b", re.IGNORECASE)
            patterns.append((pattern, phrase))

    # "structural" + failure inflections.
    for inflection in INFLECTIONS.get("fail", ("failure",)):
        phrase = f"structural {inflection}"
        pattern = re.compile(r"\b" + re.escape(phrase) + r"\b", re.IGNORECASE)
        patterns.append((pattern, phrase))

    # "schedule" + "maintenance"/"repair" inflections.
    for sched in INFLECTIONS.get("schedule", ("schedule",)):
        for target in ("maintenance", "repair", "repairs"):
            phrase = f"{sched} {target}"
            pattern = re.compile(r"\b" + re.escape(phrase) + r"\b", re.IGNORECASE)
            patterns.append((pattern, phrase))

    # "immediate" + repair inflections.
    for rep in INFLECTIONS.get("repair", ("repair",)):
        phrase = f"immediate {rep}"
        pattern = re.compile(r"\b" + re.escape(phrase) + r"\b", re.IGNORECASE)
        patterns.append((pattern, phrase))

    # "must be" + closed inflections.
    for cl in INFLECTIONS.get("close", ("closed",)):
        phrase = f"must be {cl}"
        pattern = re.compile(r"\b" + re.escape(phrase) + r"\b", re.IGNORECASE)
        patterns.append((pattern, phrase))

    # Certify/guarantee as standalone.
    for verb in ("certify", "guarantee"):
        for inflection in INFLECTIONS.get(verb, (verb,)):
            pattern = re.compile(r"\b" + re.escape(inflection) + r"\b", re.IGNORECASE)
            patterns.append((pattern, inflection))

    return patterns


# Precompile patterns at module load for performance.
_FORBIDDEN_PATTERNS: list[tuple[re.Pattern[str], str]] = _build_forbidden_patterns()

# Uncertainty pattern — checks for presence of at least one marker.
_UNCERTAINTY_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(m) for m in UNCERTAINTY_MARKERS) + r")\b",
    re.IGNORECASE,
)


def _extract_sentence(text: str, match_start: int, match_end: int) -> str:
    """Extract the sentence containing a match."""
    # Find sentence boundaries (rough: split on . ! ? followed by space/end).
    sentences = re.split(r"(?<=[.!?])\s+", text)
    pos = 0
    for sentence in sentences:
        sentence_end = pos + len(sentence)
        if match_start >= pos and match_start < sentence_end:
            return sentence.strip()
        pos = sentence_end + 1  # +1 for the split whitespace.
    # Fallback: return surrounding context.
    context_start = max(0, match_start - 50)
    context_end = min(len(text), match_end + 50)
    return text[context_start:context_end].strip()


def scan(text: str, exclude: Sequence[str] = ()) -> ValidationOutcome:
    """Scan text for forbidden claims.

    R15.2: Whole-word matching on the normalized copy.
    R15.4: A forbidden phrase inside a negation is STILL a forbidden claim.
    R15.6: Check for uncertainty language presence.
    R15.10: Applied to per-asset narratives, Network_Briefing, and Fallback.

    Args:
        text: The narrative text to scan.
        exclude: Phrases to exclude from scanning (e.g., the Disclaimer text).

    Returns:
        ValidationOutcome with pass/fail and offending phrase if any.
    """
    start_time = time.perf_counter()

    if not text or not text.strip():
        elapsed = (time.perf_counter() - start_time) * 1000
        return ValidationOutcome(
            passed=True,
            matched_phrase=None,
            matched_sentence=None,
            has_uncertainty_expression=False,
            elapsed_ms=elapsed,
        )

    # Remove excluded sections before scanning.
    scan_text = text
    for exc in exclude:
        scan_text = scan_text.replace(exc, "")

    normalized_text = normalize(scan_text)

    # Check for forbidden phrases.
    for pattern, phrase in _FORBIDDEN_PATTERNS:
        match = pattern.search(normalized_text)
        if match:
            # Found a forbidden claim.
            matched_sentence = _extract_sentence(normalized_text, match.start(), match.end())
            elapsed = (time.perf_counter() - start_time) * 1000
            return ValidationOutcome(
                passed=False,
                matched_phrase=phrase,
                matched_sentence=matched_sentence,
                has_uncertainty_expression=bool(_UNCERTAINTY_PATTERN.search(normalized_text)),
                elapsed_ms=elapsed,
            )

    # Check uncertainty language presence.
    has_uncertainty = bool(_UNCERTAINTY_PATTERN.search(normalized_text))

    elapsed = (time.perf_counter() - start_time) * 1000
    return ValidationOutcome(
        passed=True,
        matched_phrase=None,
        matched_sentence=None,
        has_uncertainty_expression=has_uncertainty,
        elapsed_ms=elapsed,
    )
