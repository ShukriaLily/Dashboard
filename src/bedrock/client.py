"""Bedrock runtime client with attempt ladder and retry logic.

Attempt ladder: Primary -> Inference_Profile -> Fallback.
Retry with exponential backoff plus jitter.
20s read and 5s connect timeouts, 90s total ceiling.
Never raises to the caller — returns a structured InvocationResult.

Validates: Requirements 13.1–13.11
"""

from __future__ import annotations

import json
import logging
import random
import time
from dataclasses import dataclass
from typing import Any

from src.bedrock.config import BedrockConfig

logger = logging.getLogger(__name__)

DEFAULT_REGION = "us-east-1"
DEFAULT_READ_TIMEOUT_S = 20
READ_TIMEOUT_RANGE = (5, 60)
CONNECT_TIMEOUT_S = 5
DEFAULT_RETRIES = 3
RETRY_RANGE = (0, 5)
TOTAL_ELAPSED_CEILING_S = 90

RETRYABLE = (
    "ThrottlingException",
    "TooManyRequestsException",
    "ServiceQuotaExceededException",
    "ReadTimeout",
    "ReadTimeoutError",
    "ConnectTimeoutError",
)

MODEL_UNAVAILABLE = (
    "AccessDeniedException",
    "ResourceNotFoundException",
    "ModelNotReadyException",
    "ModelTimeoutException",
    "ValidationException",
)


@dataclass
class InvocationResult:
    """Structured result from a Bedrock invocation attempt.

    status: 'generated' | 'cached' | 'fallback' | 'error' | 'unavailable' | 'skipped'
    source: 'model' | 'cache' | 'fallback'
    """

    status: str
    source: str
    model_id: str
    text: str
    input_tokens: int
    output_tokens: int
    attempts: int
    message: str | None = None


def _get_boto3_client(region: str, read_timeout: int, connect_timeout: int) -> Any:
    """Lazily import boto3 and create a bedrock-runtime client.

    boto3 is imported only when called (lazy import per task spec).
    Retry is owned by our code, not botocore, so botocore retries are disabled.
    """
    import boto3
    from botocore.config import Config as BotoConfig

    boto_config = BotoConfig(
        region_name=region,
        read_timeout=read_timeout,
        connect_timeout=connect_timeout,
        retries={"max_attempts": 0},
    )
    return boto3.client("bedrock-runtime", config=boto_config)


def _invoke_single(
    client: Any,
    model_id: str,
    prompt: str,
    max_output_tokens: int,
    temperature: float,
) -> dict[str, Any]:
    """Invoke a single model and return parsed response.

    Raises on any error — caller handles retry and fallback logic.
    """
    # Build the request body for Claude/Nova models.
    body = json.dumps(
        {
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": max_output_tokens,
            "temperature": temperature,
            "messages": [{"role": "user", "content": prompt}],
        }
    )

    response = client.invoke_model(
        modelId=model_id,
        body=body,
        contentType="application/json",
        accept="application/json",
    )

    response_body = json.loads(response["body"].read())

    # Extract text from response.
    text = ""
    input_tokens = 0
    output_tokens = 0

    if "content" in response_body:
        # Claude response format.
        for block in response_body["content"]:
            if block.get("type") == "text":
                text += block.get("text", "")
    elif "output" in response_body:
        # Nova response format.
        text = response_body["output"].get("text", "")

    # Extract token usage.
    usage = response_body.get("usage", {})
    input_tokens = usage.get("input_tokens", 0)
    output_tokens = usage.get("output_tokens", 0)

    return {
        "text": text,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
    }


def _get_error_code(exc: Exception) -> str:
    """Extract the error code from a botocore exception."""
    if hasattr(exc, "response"):
        return exc.response.get("Error", {}).get("Code", type(exc).__name__)
    return type(exc).__name__


def _is_inference_profile_error(exc: Exception) -> bool:
    """Check if the error indicates model must be invoked via inference profile."""
    error_msg = str(exc).lower()
    return "inference profile" in error_msg or "invocation through" in error_msg


class BedrockClient:
    """Client wrapper implementing the attempt ladder and retry logic.

    R13.1: Wraps bedrock-runtime InvokeModel.
    R13.2: Tries Primary_Model first.
    R13.3: Falls back to Fallback_Model on availability/access error.
    R13.5: Exponential backoff with jitter on retryable errors.
    R13.6: Never raises to the caller.
    R13.8: Credentials from ambient chain only.
    R13.9: Tries Inference_Profile on profile validation error.
    R13.10: Any non-retryable error stops further attempts.
    R13.11: Unresolvable credentials yield no attempt at all.
    """

    def __init__(self, config: BedrockConfig) -> None:
        self._config = config
        self._client: Any = None

    def _ensure_client(self) -> Any | None:
        """Create the boto3 client lazily. Returns None if credentials fail."""
        if self._client is not None:
            return self._client
        try:
            self._client = _get_boto3_client(
                region=self._config.region,
                read_timeout=self._config.read_timeout_s,
                connect_timeout=self._config.connect_timeout_s,
            )
            return self._client
        except Exception as exc:
            logger.warning("Failed to create Bedrock client: %s", exc)
            return None

    def invoke(
        self,
        prompt: str,
        max_output_tokens: int,
        temperature: float = 0.2,
    ) -> InvocationResult:
        """Execute the attempt ladder. Never raises to the caller.

        Attempt order:
        1. Primary_Model with retry.
        2. Inference_Profile (single attempt) on profile validation error.
        3. Fallback_Model (single attempt) on model unavailable/access error.

        Returns InvocationResult with status and source fields.
        """
        total_attempts = 0
        start_time = time.monotonic()

        # R13.11: Unresolvable credentials — no attempt at all.
        client = self._ensure_client()
        if client is None:
            return InvocationResult(
                status="unavailable",
                source="fallback",
                model_id="",
                text="",
                input_tokens=0,
                output_tokens=0,
                attempts=0,
                message="credentials_unresolvable",
            )

        # --- Attempt 1: Primary_Model with retry ---
        primary_result, primary_error, attempts = self._try_with_retry(
            client, self._config.primary_model, prompt, max_output_tokens, temperature, start_time
        )
        total_attempts += attempts

        if primary_result is not None:
            return InvocationResult(
                status="generated",
                source="model",
                model_id=self._config.primary_model,
                text=primary_result["text"],
                input_tokens=primary_result["input_tokens"],
                output_tokens=primary_result["output_tokens"],
                attempts=total_attempts,
            )

        # Check ceiling.
        if self._ceiling_exceeded(start_time):
            return self._unavailable_result(total_attempts, "total_ceiling_exceeded")

        # --- Attempt 2: Inference_Profile (single attempt) ---
        if (
            primary_error is not None
            and _is_inference_profile_error(primary_error)
            and self._config.inference_profile
        ):
            profile_result, profile_error, attempts = self._try_with_retry(
                client,
                self._config.inference_profile,
                prompt,
                max_output_tokens,
                temperature,
                start_time,
                max_retries=0,  # Single attempt for inference profile.
            )
            total_attempts += attempts

            if profile_result is not None:
                return InvocationResult(
                    status="generated",
                    source="model",
                    model_id=self._config.inference_profile,
                    text=profile_result["text"],
                    input_tokens=profile_result["input_tokens"],
                    output_tokens=profile_result["output_tokens"],
                    attempts=total_attempts,
                )

        # Check ceiling.
        if self._ceiling_exceeded(start_time):
            return self._unavailable_result(total_attempts, "total_ceiling_exceeded")

        # --- Attempt 3: Fallback_Model (single attempt) ---
        if primary_error is not None:
            error_code = _get_error_code(primary_error)
            # Fall back on model unavailable/access errors.
            if error_code in MODEL_UNAVAILABLE or _is_inference_profile_error(primary_error):
                fallback_result, fallback_error, attempts = self._try_with_retry(
                    client,
                    self._config.fallback_model,
                    prompt,
                    max_output_tokens,
                    temperature,
                    start_time,
                    max_retries=0,  # Single attempt for fallback.
                )
                total_attempts += attempts

                if fallback_result is not None:
                    return InvocationResult(
                        status="generated",
                        source="model",
                        model_id=self._config.fallback_model,
                        text=fallback_result["text"],
                        input_tokens=fallback_result["input_tokens"],
                        output_tokens=fallback_result["output_tokens"],
                        attempts=total_attempts,
                    )

        # All attempts exhausted.
        last_error = primary_error
        error_msg = _get_error_code(last_error) if last_error else "unknown_error"
        return self._unavailable_result(total_attempts, error_msg)

    def _try_with_retry(
        self,
        client: Any,
        model_id: str,
        prompt: str,
        max_output_tokens: int,
        temperature: float,
        start_time: float,
        max_retries: int | None = None,
    ) -> tuple[dict[str, Any] | None, Exception | None, int]:
        """Try invoking a model with exponential backoff retry on retryable errors.

        Returns (result_dict, last_exception, attempt_count).
        """
        if max_retries is None:
            max_retries = self._config.max_retries

        last_error: Exception | None = None
        attempts = 0

        for attempt_idx in range(max_retries + 1):
            if self._ceiling_exceeded(start_time):
                break

            attempts += 1
            try:
                result = _invoke_single(client, model_id, prompt, max_output_tokens, temperature)
                return result, None, attempts
            except Exception as exc:
                last_error = exc
                error_code = _get_error_code(exc)
                logger.debug(
                    "Bedrock invoke attempt %d for %s failed: %s (%s)",
                    attempt_idx + 1,
                    model_id,
                    error_code,
                    exc,
                )

                # Non-retryable error — stop immediately (R13.10).
                if error_code not in RETRYABLE:
                    break

                # Sleep with exponential backoff + jitter before retry (R13.5).
                if attempt_idx < max_retries:
                    backoff = (2**attempt_idx) + random.uniform(0, 1.0)
                    # Don't sleep past the ceiling.
                    remaining = self._remaining_time(start_time)
                    sleep_time = min(backoff, remaining)
                    if sleep_time > 0:
                        time.sleep(sleep_time)

        return None, last_error, attempts

    def _ceiling_exceeded(self, start_time: float) -> bool:
        """Check if total elapsed time exceeds the ceiling."""
        elapsed = time.monotonic() - start_time
        return elapsed >= self._config.total_ceiling_s

    def _remaining_time(self, start_time: float) -> float:
        """Return remaining time before the ceiling is hit."""
        elapsed = time.monotonic() - start_time
        return max(0.0, self._config.total_ceiling_s - elapsed)

    def _unavailable_result(self, attempts: int, message: str) -> InvocationResult:
        """Construct an unavailable result."""
        return InvocationResult(
            status="unavailable",
            source="fallback",
            model_id="",
            text="",
            input_tokens=0,
            output_tokens=0,
            attempts=attempts,
            message=message,
        )
