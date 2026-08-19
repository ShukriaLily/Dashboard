"""Narrative generator — prompt construction and Bedrock invocation.

Constructs asset-class-specific prompts from prediction context fields,
generates narratives via Bedrock, validates output, and provides a
deterministic Fallback_Narrative when Bedrock is unavailable.

Validates: Requirements 14.1–14.13, 15.1–15.11, 16.7–16.13, 17.1–17.11
"""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from src.bedrock.cache import CachedEntry, NarrativeCache, canonical_json, compute_cache_key
from src.bedrock.client import BedrockClient, InvocationResult
from src.bedrock.config import BedrockConfig, load_config
from src.bedrock.validator import ValidationOutcome, scan

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Status vocabulary — R14.11
STATUSES = (
    "generated",
    "cached",
    "fallback",
    "error",
    "unavailable",
    "skipped",
)

# Source vocabulary
SOURCES = ("model", "cache", "fallback")

PROMPT_VERSION = "pv1"
TEMPERATURE = 0.2
DEFAULT_MAX_OUTPUT_TOKENS = 400
WORD_BAND = (80, 150)
BRIEFING_WORD_BAND = (120, 250)
MAX_PROMPT_FACTORS = 5
MIN_ABS_CONTRIBUTION = 0.01

# Disclaimer text appended to every displayed narrative — R15.8
DISCLAIMER = (
    "This narrative is a model-derived decision-support aid for inspection "
    "prioritization only. It is not an engineering safety determination, "
    "a structural-failure certification, or an automated maintenance decision. "
    "Where the narrative and the numeric model prediction disagree, "
    "the numeric prediction is authoritative."
)


@dataclass(frozen=True)
class ContributingFactor:
    """A single contributing factor with its contribution value."""

    name: str  # Humanized via Feature_Label_Map.
    raw_name: str
    contribution: float  # Signed.
    method: str = "shap"


@dataclass(frozen=True)
class PredictionContext:
    """Input record for narrative generation.

    R14.1: Contains all fields needed to generate a narrative.
    """

    asset_class: str  # "bridge" | "pavement"
    asset_id: str
    current_condition: float  # NBI 0-9 | IRI >= 0
    predicted_condition: float
    deterioration_probability: float  # [0.0, 1.0]
    interval_lower: float | None = None
    interval_upper: float | None = None
    risk_score: float = 0.0
    priority_tier: str = "Low"
    contributing_factors: tuple[ContributingFactor, ...] = ()

    def is_valid(self) -> tuple[bool, str | None]:
        """Validate the prediction context.

        R14.3: Missing required fields or values out of range.
        """
        if not self.asset_class or self.asset_class not in ("bridge", "pavement"):
            return False, "missing or invalid asset_class"
        if not self.asset_id:
            return False, "missing asset_id"
        if self.current_condition is None:
            return False, "missing current_condition"
        if self.predicted_condition is None:
            return False, "missing predicted_condition"
        if self.deterioration_probability is None:
            return False, "missing deterioration_probability"

        # Range checks.
        if self.asset_class == "bridge":
            if not (0 <= self.current_condition <= 9):
                return False, f"bridge current_condition {self.current_condition} outside [0, 9]"
            if not (0 <= self.predicted_condition <= 9):
                return False, f"bridge predicted_condition {self.predicted_condition} outside [0, 9]"
        elif self.asset_class == "pavement":
            if self.current_condition < 0:
                return False, f"pavement current_condition {self.current_condition} < 0"
            if self.predicted_condition < 0:
                return False, f"pavement predicted_condition {self.predicted_condition} < 0"

        if not (0.0 <= self.deterioration_probability <= 1.0):
            return False, f"deterioration_probability {self.deterioration_probability} outside [0, 1]"

        if self.interval_lower is not None and self.interval_upper is not None:
            if self.interval_lower > self.interval_upper:
                return False, "interval_lower > interval_upper"

        return True, None

    def canonical_json(self) -> bytes:
        """Produce canonical JSON for cache key computation. R16.1."""
        data = {
            "asset_class": self.asset_class,
            "asset_id": self.asset_id,
            "current_condition": self.current_condition,
            "predicted_condition": self.predicted_condition,
            "deterioration_probability": self.deterioration_probability,
            "interval_lower": self.interval_lower,
            "interval_upper": self.interval_upper,
            "risk_score": self.risk_score,
            "priority_tier": self.priority_tier,
            "contributing_factors": [
                {
                    "name": f.name,
                    "raw_name": f.raw_name,
                    "contribution": f.contribution,
                    "method": f.method,
                }
                for f in self.contributing_factors
            ],
        }
        return canonical_json(data)


@dataclass(frozen=True)
class NarrativeResult:
    """Structured return value of narrative generation."""

    text: str
    status: str  # generated | cached | fallback | error | unavailable | skipped
    source: str  # model | cache | fallback
    model_id: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    word_count: int = 0
    prompt_version: str = PROMPT_VERSION
    within_word_band: bool = True


def _load_feature_label_map(path: str | Path) -> dict[str, str]:
    """Load the feature label map from YAML. R14.12."""
    full_path = _PROJECT_ROOT / path if not Path(path).is_absolute() else Path(path)
    try:
        with open(full_path, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        return {str(k): str(v) for k, v in data.items()}
    except (OSError, yaml.YAMLError):
        logger.warning("Could not load feature label map from %s", path)
        return {}


def _humanize_factor_name(raw_name: str, label_map: dict[str, str]) -> str:
    """Convert a raw feature name to a human-readable label. R14.12."""
    if raw_name in label_map:
        return label_map[raw_name]
    return raw_name.replace("_", " ").title()


def _count_words(text: str) -> int:
    """Count words in text (whitespace-delimited). R14.13."""
    return len(text.split())


def _build_prompt(context: PredictionContext, label_map: dict[str, str], config: BedrockConfig) -> str:
    """Build the prompt for Bedrock invocation.

    R14.6: Bridge-specific instructions.
    R14.7: Pavement-specific instructions.
    R14.8: Named factors and interval as uncertainty range.
    R14.9: Framed as prioritization signals for human inspection review.
    R15.1: Forbidden-claim prohibition included in prompt.
    R14.12: Raw feature names replaced with human-readable labels.
    """
    # Asset-class-specific context.
    if context.asset_class == "bridge":
        asset_instructions = (
            "This is a bridge asset. NBI condition ratings range from 0 (failed) to 9 (excellent). "
            "A lower rating indicates worse condition. A rating of 7 or above is Good, "
            "5 to 6 is Fair, and 4 or below is Poor. Changes are measured in rating points."
        )
        condition_unit = "NBI rating points"
        condition_direction = "lower is worse"
    else:
        asset_instructions = (
            "This is a pavement asset. IRI (International Roughness Index) values start at 0 "
            "with higher values indicating worse condition. IRI below 95 is Good, "
            "95 to 170 is Fair, and above 170 is Poor. Changes are measured in IRI units."
        )
        condition_unit = "IRI units"
        condition_direction = "higher is worse"

    # Contributing factors section.
    factors_text = ""
    factors = [
        f for f in context.contributing_factors
        if abs(f.contribution) >= MIN_ABS_CONTRIBUTION
    ][:MAX_PROMPT_FACTORS]

    if factors:
        factor_lines = []
        for f in factors:
            label = _humanize_factor_name(f.raw_name, label_map)
            direction = "increasing" if f.contribution > 0 else "decreasing"
            factor_lines.append(f"- {label}: {f.contribution:+.3f} ({direction} risk)")
        factors_text = "Top contributing factors:\n" + "\n".join(factor_lines)

    # Interval text.
    interval_text = ""
    if context.interval_lower is not None and context.interval_upper is not None:
        interval_text = (
            f"The prediction interval (90% confidence) ranges from "
            f"{context.interval_lower:.1f} to {context.interval_upper:.1f} {condition_unit}."
        )

    prompt = f"""You are a decision-support narrative generator for infrastructure asset maintenance prioritization.

{asset_instructions}

Generate a concise narrative (80-150 words) explaining the prediction context below.
The narrative should help human inspectors prioritize their review schedule.

IMPORTANT CONSTRAINTS:
- Frame all outputs as prioritization signals for human inspection review and condition estimates only.
- NEVER state or imply that an asset "is safe" or "is unsafe".
- NEVER assert structural failure, collapse, or certification of any kind.
- NEVER direct that maintenance be scheduled or performed.
- NEVER use negated forms of these prohibited phrases (e.g., "will not collapse" is also prohibited).
- Always include uncertainty language (e.g., "estimated", "predicted", "likely", "suggests").
- All values are estimates subject to model uncertainty.

PREDICTION CONTEXT:
- Asset: {context.asset_class} (ID: {context.asset_id})
- Current condition: {context.current_condition:.1f} {condition_unit} ({condition_direction})
- Predicted next condition: {context.predicted_condition:.1f} {condition_unit}
- Deterioration probability: {context.deterioration_probability:.1%}
- Risk score: {context.risk_score:.1f}
- Priority tier: {context.priority_tier}
{interval_text}

{factors_text}

Write a clear, factual summary that:
1. States the current and predicted condition.
2. Notes the deterioration probability and what it means for prioritization.
3. Mentions the key contributing factors in plain language.
4. Includes an appropriate uncertainty qualifier.
"""
    return prompt.strip()


def _fallback_narrative(context: PredictionContext, label_map: dict[str, str]) -> str:
    """Generate a deterministic fallback narrative from the prediction context.

    R16.10: States condition change, probability, interval bounds, and top 3 factors.
    R16.12: Byte-identical for identical input. Names any unavailable element.
    """
    if context.asset_class == "bridge":
        condition_unit = "rating points"
        direction_word = "decrease" if context.predicted_condition < context.current_condition else "increase"
    else:
        condition_unit = "IRI units"
        direction_word = "increase" if context.predicted_condition > context.current_condition else "decrease"

    change = abs(context.predicted_condition - context.current_condition)

    parts = [
        f"Based on model estimates, this {context.asset_class} asset (ID: {context.asset_id}) "
        f"has a current condition of {context.current_condition:.1f} {condition_unit} "
        f"with a predicted next condition of {context.predicted_condition:.1f} {condition_unit}, "
        f"representing an estimated {direction_word} of {change:.1f} {condition_unit}."
    ]

    parts.append(
        f"The estimated probability of significant deterioration is "
        f"{context.deterioration_probability:.1%}, placing this asset in the "
        f"{context.priority_tier} priority tier."
    )

    # Interval bounds.
    if context.interval_lower is not None and context.interval_upper is not None:
        parts.append(
            f"The 90% prediction interval ranges from {context.interval_lower:.1f} "
            f"to {context.interval_upper:.1f} {condition_unit}."
        )
    else:
        parts.append("Prediction interval bounds are unavailable for this estimate.")

    # Top 3 contributing factors.
    factors = [
        f for f in context.contributing_factors
        if abs(f.contribution) >= MIN_ABS_CONTRIBUTION
    ][:3]

    if factors:
        factor_descriptions = []
        for f in factors:
            label = _humanize_factor_name(f.raw_name, label_map)
            direction = "increasing" if f.contribution > 0 else "decreasing"
            factor_descriptions.append(f"{label} ({direction} risk, {f.contribution:+.3f})")
        parts.append(
            "The primary contributing factors are: " + "; ".join(factor_descriptions) + "."
        )
    else:
        parts.append("Contributing factor information is unavailable.")

    return " ".join(parts)


class NarrativeGenerator:
    """Generates narratives from prediction contexts using Bedrock.

    R14.1–14.13: Prompt construction and generation.
    R15.1–15.11: Output validation.
    R16.7–16.13: Fallback and degradation paths.
    """

    def __init__(
        self,
        config: BedrockConfig | None = None,
        client: BedrockClient | None = None,
        cache: NarrativeCache | None = None,
    ) -> None:
        """Initialize the generator.

        client is injectable for testing (R24.5, R24.8).
        When config.enabled is False no client is created and no credential
        resolution is attempted (R16.8).
        """
        if config is None:
            config = load_config()
        self._config = config
        self._label_map = _load_feature_label_map(config.feature_label_map_path)

        # Only create client if enabled.
        if config.enabled and client is None:
            self._client = BedrockClient(config)
        else:
            self._client = client

        # Cache — use provided or create default.
        if cache is None:
            self._cache = NarrativeCache(
                cache_dir=config.cache_dir,
                ttl_days=config.cache_ttl_days,
            )
        else:
            self._cache = cache

        # Session token tracking (P2, tracked but not enforced at P1).
        self._session_tokens_used = 0

    def generate(
        self,
        context: PredictionContext,
        force_refresh: bool = False,
    ) -> NarrativeResult:
        """Generate a narrative for a prediction context.

        Order: validate input -> cache lookup -> token budget ->
        invoke -> Output_Validator -> cache write on ok only.

        R17.8: force_refresh evicts both cache layers first.
        """
        # R14.3: Validate input.
        valid, reason = context.is_valid()
        if not valid:
            return NarrativeResult(
                text="",
                status="skipped",
                source="fallback",
                word_count=0,
                prompt_version=self._config.prompt_version,
            )

        # Compute cache key.
        cache_key = self._cache.key(
            context,
            model_id=self._config.primary_model,
            prompt_version=self._config.prompt_version,
        )

        # R17.8: Force refresh evicts cache.
        if force_refresh:
            self._cache.evict(cache_key)

        # R16.2/16.3: Cache lookup.
        if not force_refresh:
            cached = self._cache.get(cache_key)
            if cached is not None:
                return NarrativeResult(
                    text=cached.text,
                    status="cached",
                    source="cache",
                    model_id=cached.model_id,
                    input_tokens=cached.input_tokens,
                    output_tokens=cached.output_tokens,
                    word_count=cached.word_count,
                    prompt_version=cached.prompt_version,
                    within_word_band=WORD_BAND[0] <= cached.word_count <= WORD_BAND[1],
                )

        # R16.8: If not enabled, return fallback immediately.
        if not self._config.enabled or self._client is None:
            return self._generate_fallback(context)

        # R25.2: Token budget check (soft — tracked at P1, enforced at P2).
        # Build prompt.
        prompt = _build_prompt(context, self._label_map, self._config)

        # Invoke Bedrock.
        invocation_result = self._client.invoke(
            prompt=prompt,
            max_output_tokens=self._config.max_output_tokens_per_invocation,
            temperature=self._config.temperature,
        )

        # Handle invocation failure.
        if invocation_result.status == "unavailable":
            return self._generate_fallback(context)

        # Track tokens.
        self._session_tokens_used += invocation_result.output_tokens

        # R15: Validate output.
        validation = scan(invocation_result.text, exclude=[DISCLAIMER])

        if not validation.passed:
            logger.warning(
                "Narrative failed validation for %s %s: %s",
                context.asset_class,
                context.asset_id,
                validation.matched_phrase,
            )
            # R15.5: Rejected narrative → use fallback.
            return self._generate_fallback(context)

        if not validation.has_uncertainty_expression:
            logger.warning(
                "Narrative missing uncertainty language for %s %s",
                context.asset_class,
                context.asset_id,
            )
            # R15.7: Missing uncertainty → use fallback.
            return self._generate_fallback(context)

        # Narrative passed validation.
        word_count = _count_words(invocation_result.text)
        within_band = WORD_BAND[0] <= word_count <= WORD_BAND[1]

        # R16.4/16.5: Cache on success only.
        entry = CachedEntry(
            text=invocation_result.text,
            status="generated",
            model_id=invocation_result.model_id,
            input_tokens=invocation_result.input_tokens,
            output_tokens=invocation_result.output_tokens,
            word_count=word_count,
            prompt_version=self._config.prompt_version,
            source="model",
            created_at=time.time(),
        )
        self._cache.put(cache_key, entry)

        return NarrativeResult(
            text=invocation_result.text,
            status="generated",
            source="model",
            model_id=invocation_result.model_id,
            input_tokens=invocation_result.input_tokens,
            output_tokens=invocation_result.output_tokens,
            word_count=word_count,
            prompt_version=self._config.prompt_version,
            within_word_band=within_band,
        )

    def _generate_fallback(self, context: PredictionContext) -> NarrativeResult:
        """Generate a deterministic fallback narrative.

        R16.10–16.12: Template-based, validated, byte-identical for same input.
        """
        text = _fallback_narrative(context, self._label_map)

        # R16.11: Validate the fallback too.
        validation = scan(text, exclude=[DISCLAIMER])
        if not validation.passed:
            # Fallback itself is unsafe — this should not happen with our template.
            # Return numeric values only (R16.13).
            logger.error(
                "Fallback narrative failed validation: %s",
                validation.matched_phrase,
            )
            text = (
                f"Condition: {context.current_condition:.1f} → "
                f"{context.predicted_condition:.1f}. "
                f"Deterioration probability: {context.deterioration_probability:.1%}. "
                f"Priority: {context.priority_tier}."
            )

        word_count = _count_words(text)
        return NarrativeResult(
            text=text,
            status="fallback",
            source="fallback",
            model_id="",
            input_tokens=0,
            output_tokens=0,
            word_count=word_count,
            prompt_version=self._config.prompt_version,
            within_word_band=True,  # Fallback is always acceptable.
        )


def generate_narrative(prediction_context: dict) -> NarrativeResult:
    """Convenience function to generate a narrative from a dict context.

    This is the main public interface for the module.
    """
    # Convert dict to PredictionContext.
    factors = []
    for f in prediction_context.get("contributing_factors", []):
        if isinstance(f, dict):
            factors.append(ContributingFactor(
                name=f.get("name", ""),
                raw_name=f.get("raw_name", ""),
                contribution=f.get("contribution", 0.0),
                method=f.get("method", "shap"),
            ))
        elif isinstance(f, ContributingFactor):
            factors.append(f)

    context = PredictionContext(
        asset_class=prediction_context.get("asset_class", ""),
        asset_id=prediction_context.get("asset_id", ""),
        current_condition=prediction_context.get("current_condition", 0.0),
        predicted_condition=prediction_context.get("predicted_condition", 0.0),
        deterioration_probability=prediction_context.get("deterioration_probability", 0.0),
        interval_lower=prediction_context.get("interval_lower"),
        interval_upper=prediction_context.get("interval_upper"),
        risk_score=prediction_context.get("risk_score", 0.0),
        priority_tier=prediction_context.get("priority_tier", "Low"),
        contributing_factors=tuple(factors),
    )

    generator = NarrativeGenerator()
    return generator.generate(context)
