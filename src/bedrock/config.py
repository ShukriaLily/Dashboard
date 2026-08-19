"""Bedrock configuration resolution.

Loads configs/bedrock.yaml with the Permitted_Model_Set, primary model,
fallback model, region, timeouts, and feature_label_map_path.

Precedence: BEDROCK_<UPPER_SNAKE> env var > configs/bedrock.yaml > documented default.
Validates: Requirements 22.1, 22.3, 22.4, 22.5
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_CONFIG_PATH = _PROJECT_ROOT / "configs" / "bedrock.yaml"

# Sentinel for configuration errors that persist across Streamlit reruns.
_CONFIG_ERROR_CACHE: dict[str, str] = {}


class ConfigurationError(Exception):
    """Raised when a configuration value is invalid or out of range."""

    def __init__(self, key: str, value: Any, valid_range: Any = None) -> None:
        self.key = key
        self.value = value
        self.valid_range = valid_range
        msg = f"Invalid configuration: {key}={value!r}"
        if valid_range is not None:
            msg += f" (valid range: {valid_range})"
        super().__init__(msg)


@dataclass(frozen=True)
class BedrockConfig:
    """Resolved Bedrock configuration."""

    enabled: bool = False
    region: str = "us-east-1"
    primary_model: str = "anthropic.claude-haiku-4-5-20251001-v1:0"
    fallback_model: str = "anthropic.claude-3-haiku-20240307-v1:0"
    inference_profile: str = ""
    permitted_model_set: tuple[str, ...] = (
        "anthropic.claude-haiku-4-5-20251001-v1:0",
        "anthropic.claude-3-haiku-20240307-v1:0",
        "anthropic.claude-opus-5",
        "anthropic.claude-sonnet-5",
        "anthropic.claude-opus-4-8",
        "anthropic.claude-opus-4-7",
        "anthropic.claude-opus-4-6-v1",
        "anthropic.claude-sonnet-4-6",
        "amazon.nova-premier-v1:0",
        "amazon.nova-pro-v1:0",
        "amazon.nova-2-lite-v1:0",
    )
    read_timeout_s: int = 20
    connect_timeout_s: int = 5
    total_ceiling_s: int = 90
    max_retries: int = 3
    max_output_tokens_per_invocation: int = 400
    max_output_tokens_per_session: int = 10000
    temperature: float = 0.2
    prompt_version: str = "pv1"
    word_band_min: int = 80
    word_band_max: int = 150
    briefing_word_band_min: int = 120
    briefing_word_band_max: int = 250
    cache_ttl_days: int = 30
    cache_dir: str = "outputs/artifacts/narrative_cache"
    feature_label_map_path: str = "configs/feature_labels.yaml"
    metric_namespace: str = "PredictiveAssetMaintenance/Narratives"


def _env_key(config_key: str) -> str:
    """Convert a config key to its environment variable name."""
    return f"BEDROCK_{config_key.upper()}"


def _resolve_value(
    key: str,
    yaml_data: dict[str, Any],
    expected_type: type,
    default: Any,
    valid_range: tuple[Any, Any] | None = None,
) -> Any:
    """Resolve a single configuration value with precedence logic.

    Precedence: env var (BEDROCK_<UPPER_SNAKE>) > yaml > default.
    R22.3: env var overrides file value.
    R22.4: out-of-range or wrong type raises ConfigurationError.
    R22.5: env var disagreeing with file value is logged once.
    """
    # Check cached errors first — persistent across Streamlit reruns.
    if key in _CONFIG_ERROR_CACHE:
        raise ConfigurationError(key, _CONFIG_ERROR_CACHE[key], valid_range)

    env_name = _env_key(key)
    env_val = os.environ.get(env_name, "").strip()
    yaml_val = yaml_data.get(key)

    # Determine source and raw value.
    if env_val:
        raw = env_val
        source = "env"
        # R22.5: log disagreement with file value.
        if yaml_val is not None and str(yaml_val) != env_val:
            logger.info(
                "Bedrock config %s: env var %s=%r overrides file value %r",
                key,
                env_name,
                env_val,
                yaml_val,
            )
    elif yaml_val is not None:
        raw = yaml_val
        source = "file"
    else:
        return default

    # Type coercion.
    try:
        if expected_type is bool:
            if isinstance(raw, bool):
                value = raw
            elif isinstance(raw, str):
                value = raw.lower() in ("true", "1", "yes")
            else:
                value = bool(raw)
        elif expected_type is int:
            value = int(raw)
        elif expected_type is float:
            value = float(raw)
        elif expected_type is str:
            value = str(raw)
        else:
            value = raw
    except (ValueError, TypeError):
        _CONFIG_ERROR_CACHE[key] = str(raw)
        raise ConfigurationError(key, raw, valid_range)

    # Range validation.
    if valid_range is not None and expected_type in (int, float):
        lo, hi = valid_range
        if value < lo or value > hi:
            _CONFIG_ERROR_CACHE[key] = str(raw)
            raise ConfigurationError(key, value, valid_range)

    return value


def resolve(
    key: str,
    expected_type: type,
    valid_range: tuple[Any, Any] | None = None,
    default: Any = None,
    yaml_data: dict[str, Any] | None = None,
) -> Any:
    """Public resolution function per the design spec.

    R22.3: Precedence env var > file > default.
    R22.4: Invalid values raise ConfigurationError and cache the sentinel.
    R22.5: Disagreements are logged once.
    """
    if yaml_data is None:
        yaml_data = _load_yaml()
    return _resolve_value(key, yaml_data, expected_type, default, valid_range)


def _load_yaml(path: Path | None = None) -> dict[str, Any]:
    """Load the bedrock.yaml configuration file."""
    config_path = path or _DEFAULT_CONFIG_PATH
    if not config_path.exists():
        logger.warning("Bedrock config file not found at %s, using defaults", config_path)
        return {}
    with open(config_path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data


def load_config(path: Path | str | None = None) -> BedrockConfig:
    """Load and resolve the full Bedrock configuration.

    Returns a frozen BedrockConfig dataclass with all values resolved
    through the precedence chain.
    """
    config_path = Path(path) if path else _DEFAULT_CONFIG_PATH
    yaml_data = _load_yaml(config_path)

    enabled = _resolve_value("enabled", yaml_data, bool, False)
    region = _resolve_value("region", yaml_data, str, "us-east-1")
    primary_model = _resolve_value("primary_model", yaml_data, str, "anthropic.claude-haiku-4-5-20251001-v1:0")
    fallback_model = _resolve_value("fallback_model", yaml_data, str, "anthropic.claude-3-haiku-20240307-v1:0")
    inference_profile = _resolve_value("inference_profile", yaml_data, str, "")
    read_timeout_s = _resolve_value("read_timeout_s", yaml_data, int, 20, (5, 60))
    connect_timeout_s = _resolve_value("connect_timeout_s", yaml_data, int, 5, (1, 30))
    total_ceiling_s = _resolve_value("total_ceiling_s", yaml_data, int, 90, (10, 300))
    max_retries = _resolve_value("max_retries", yaml_data, int, 3, (0, 5))
    max_output_tokens_per_invocation = _resolve_value(
        "max_output_tokens_per_invocation", yaml_data, int, 400, (50, 4096)
    )
    max_output_tokens_per_session = _resolve_value(
        "max_output_tokens_per_session", yaml_data, int, 10000, (100, 100000)
    )
    temperature = _resolve_value("temperature", yaml_data, float, 0.2, (0.0, 1.0))
    prompt_version = _resolve_value("prompt_version", yaml_data, str, "pv1")
    word_band_min = _resolve_value("word_band_min", yaml_data, int, 80, (20, 500))
    word_band_max = _resolve_value("word_band_max", yaml_data, int, 150, (50, 1000))
    briefing_word_band_min = _resolve_value("briefing_word_band_min", yaml_data, int, 120, (20, 500))
    briefing_word_band_max = _resolve_value("briefing_word_band_max", yaml_data, int, 250, (50, 1000))
    cache_ttl_days = _resolve_value("cache_ttl_days", yaml_data, int, 30, (1, 365))
    cache_dir = _resolve_value("cache_dir", yaml_data, str, "outputs/artifacts/narrative_cache")
    feature_label_map_path = _resolve_value("feature_label_map_path", yaml_data, str, "configs/feature_labels.yaml")
    metric_namespace = _resolve_value("metric_namespace", yaml_data, str, "PredictiveAssetMaintenance/Narratives")

    # Resolve permitted_model_set from yaml (not overridable by env).
    permitted_model_set_raw = yaml_data.get("permitted_model_set", [])
    if not permitted_model_set_raw:
        permitted_model_set_raw = list(BedrockConfig.permitted_model_set)
    permitted_model_set = tuple(str(m) for m in permitted_model_set_raw)

    # Validate: per-session max must be >= per-invocation max (R22.4).
    if max_output_tokens_per_session < max_output_tokens_per_invocation:
        _CONFIG_ERROR_CACHE["max_output_tokens_per_session"] = str(max_output_tokens_per_session)
        raise ConfigurationError(
            "max_output_tokens_per_session",
            max_output_tokens_per_session,
            f">= max_output_tokens_per_invocation ({max_output_tokens_per_invocation})",
        )

    # Validate: models must be in permitted set.
    if primary_model not in permitted_model_set:
        logger.warning(
            "primary_model %r not in permitted_model_set — proceeding but may fail at invocation",
            primary_model,
        )
    if fallback_model not in permitted_model_set:
        logger.warning(
            "fallback_model %r not in permitted_model_set — proceeding but may fail at invocation",
            fallback_model,
        )

    return BedrockConfig(
        enabled=enabled,
        region=region,
        primary_model=primary_model,
        fallback_model=fallback_model,
        inference_profile=inference_profile,
        permitted_model_set=permitted_model_set,
        read_timeout_s=read_timeout_s,
        connect_timeout_s=connect_timeout_s,
        total_ceiling_s=total_ceiling_s,
        max_retries=max_retries,
        max_output_tokens_per_invocation=max_output_tokens_per_invocation,
        max_output_tokens_per_session=max_output_tokens_per_session,
        temperature=temperature,
        prompt_version=prompt_version,
        word_band_min=word_band_min,
        word_band_max=word_band_max,
        briefing_word_band_min=briefing_word_band_min,
        briefing_word_band_max=briefing_word_band_max,
        cache_ttl_days=cache_ttl_days,
        cache_dir=cache_dir,
        feature_label_map_path=feature_label_map_path,
        metric_namespace=metric_namespace,
    )
