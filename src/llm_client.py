"""LLM client for structured sales lead qualification with retries and error handling."""

from __future__ import annotations

import json
import logging
import os
import time
from dataclasses import dataclass
from typing import Any, Callable

import anthropic
import openai
from anthropic import Anthropic
from openai import OpenAI
from pydantic import ValidationError

from src.models import (
    LLMQualificationPayload,
    LeadInput,
    QualificationMethod,
    QualificationResult,
)

logger = logging.getLogger(__name__)

SUPPORTED_PROVIDERS: frozenset[str] = frozenset({"openai", "anthropic"})

DEFAULT_MODELS: dict[str, str] = {
    "openai": "gpt-4o-mini",
    "anthropic": "claude-3-5-haiku-latest",
}

DEFAULT_TIMEOUT_SECONDS = 15.0
DEFAULT_MAX_RETRIES = 2
DEFAULT_RETRY_BACKOFF_SECONDS = 1.0

SYSTEM_PROMPT = """You are a senior B2B sales lead qualification analyst.
Evaluate the provided lead based on budget, buying intent, urgency, company context, and acquisition source.

Scoring rubric:
- 70-100 ("hot"): Strong budget, clear timeline or immediate need, decision-making signals, high-intent source.
- 40-69 ("warm"): Moderate budget or legitimate business interest without immediate urgency.
- 0-39 ("cold"): Very low/no budget, personal/student/research inquiry, or low commercial fit.

Return ONLY a valid JSON object matching this exact schema (no extra keys, no markdown):
{
  "score": <integer from 0 to 100>,
  "category": "hot" | "warm" | "cold",
  "reason": "<one concise sentence explaining the score>",
  "next_action": "<one concrete next step for the sales team>"
}"""


class LLMConfigurationError(ValueError):
    """Raised when required LLM provider settings or API keys are missing or invalid."""


class LLMOutputError(ValueError):
    """Raised when the LLM returns malformed JSON or output failing schema validation."""


class LLMRequestError(RuntimeError):
    """Raised when an LLM request fails after exhausting configured retries."""


@dataclass(frozen=True)
class LLMConfig:
    """Runtime configuration for the LLM qualification client."""

    provider: str
    model: str
    api_key: str
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    max_retries: int = DEFAULT_MAX_RETRIES
    retry_backoff_seconds: float = DEFAULT_RETRY_BACKOFF_SECONDS

    @classmethod
    def from_env(cls) -> "LLMConfig":
        """Load LLM provider, model, API key, and retry settings from env vars."""
        provider = os.getenv("LLM_PROVIDER", "openai").strip().lower()
        if provider not in SUPPORTED_PROVIDERS:
            raise LLMConfigurationError(
                f"Unsupported LLM_PROVIDER '{provider}'. "
                f"Expected one of: {', '.join(sorted(SUPPORTED_PROVIDERS))}."
            )

        model = os.getenv("LLM_MODEL", "").strip() or DEFAULT_MODELS[provider]
        key_env_var = "OPENAI_API_KEY" if provider == "openai" else "ANTHROPIC_API_KEY"
        api_key = os.getenv(key_env_var, "").strip()
        if not api_key or api_key.startswith("your_"):
            raise LLMConfigurationError(
                f"Missing valid {key_env_var} environment variable for provider '{provider}'."
            )

        timeout_seconds = _parse_positive_float(
            os.getenv("LLM_TIMEOUT_SECONDS"),
            DEFAULT_TIMEOUT_SECONDS,
            "LLM_TIMEOUT_SECONDS",
        )
        max_retries = _parse_non_negative_int(
            os.getenv("LLM_MAX_RETRIES"),
            DEFAULT_MAX_RETRIES,
            "LLM_MAX_RETRIES",
        )
        retry_backoff_seconds = _parse_non_negative_float(
            os.getenv("LLM_RETRY_BACKOFF_SECONDS"),
            DEFAULT_RETRY_BACKOFF_SECONDS,
            "LLM_RETRY_BACKOFF_SECONDS",
        )

        return cls(
            provider=provider,
            model=model,
            api_key=api_key,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            retry_backoff_seconds=retry_backoff_seconds,
        )


def _parse_positive_float(raw: str | None, default: float, name: str) -> float:
    """Parse a strictly positive float environment variable."""
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise LLMConfigurationError(f"{name} must be a number, got '{raw}'.") from exc
    if value <= 0:
        raise LLMConfigurationError(f"{name} must be > 0, got {value}.")
    return value


def _parse_non_negative_float(raw: str | None, default: float, name: str) -> float:
    """Parse a non-negative float environment variable."""
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise LLMConfigurationError(f"{name} must be a number, got '{raw}'.") from exc
    if value < 0:
        raise LLMConfigurationError(f"{name} must be >= 0, got {value}.")
    return value


def _parse_non_negative_int(raw: str | None, default: int, name: str) -> int:
    """Parse a non-negative integer environment variable."""
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise LLMConfigurationError(f"{name} must be an integer, got '{raw}'.") from exc
    if value < 0:
        raise LLMConfigurationError(f"{name} must be >= 0, got {value}.")
    return value


def build_lead_user_prompt(lead: LeadInput) -> str:
    """Format a validated LeadInput into a structured prompt for the LLM."""
    return (
        "Qualify the following sales lead:\n"
        f"- Name: {lead.name}\n"
        f"- Email: {lead.email}\n"
        f"- Company: {lead.company}\n"
        f"- Budget (USD): {lead.budget:,.2f}\n"
        f"- Source: {lead.source}\n"
        f"- Message: {lead.message}"
    )


def _strip_markdown_fences(raw_text: str) -> str:
    """Remove optional markdown code fences around a JSON response."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    return cleaned


def parse_llm_qualification(raw_output: str | dict[str, Any]) -> QualificationResult:
    """Parse and validate raw LLM output against LLMQualificationPayload.

    Args:
        raw_output: JSON string (e.g. from OpenAI) or parsed dict (e.g. Anthropic tool input).

    Returns:
        Validated QualificationResult tagged with QualificationMethod.LLM.

    Raises:
        LLMOutputError: If JSON decoding or Pydantic validation fails.
    """
    payload_data: Any
    if isinstance(raw_output, str):
        cleaned = _strip_markdown_fences(raw_output)
        try:
            payload_data = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            raise LLMOutputError(f"Model returned invalid JSON: {exc}") from exc
    elif isinstance(raw_output, dict):
        payload_data = raw_output
    else:
        raise LLMOutputError(f"Unexpected LLM output type: {type(raw_output).__name__}")

    try:
        validated = LLMQualificationPayload.model_validate(payload_data)
    except ValidationError as exc:
        raise LLMOutputError(f"Model output failed schema validation: {exc}") from exc

    return validated.to_qualification_result(method=QualificationMethod.LLM)


def _is_retryable_error(exc: Exception) -> bool:
    """Determine whether an LLM failure is transient or worth retrying."""
    non_retryable = (
        LLMConfigurationError,
        openai.AuthenticationError,
        openai.PermissionDeniedError,
        openai.BadRequestError,
        anthropic.AuthenticationError,
        anthropic.PermissionDeniedError,
        anthropic.BadRequestError,
    )
    if isinstance(exc, non_retryable):
        return False

    retryable = (
        LLMOutputError,
        TimeoutError,
        ConnectionError,
        openai.APITimeoutError,
        openai.RateLimitError,
        openai.APIConnectionError,
        openai.InternalServerError,
        anthropic.APITimeoutError,
        anthropic.RateLimitError,
        anthropic.APIConnectionError,
        anthropic.InternalServerError,
    )
    if isinstance(exc, retryable):
        return True

    status_code = getattr(exc, "status_code", None)
    if isinstance(status_code, int):
        return status_code == 429 or status_code >= 500

    return isinstance(exc, (openai.APIError, anthropic.APIError))


def _describe_error(exc: Exception) -> str:
    """Produce a concise category prefix + error message for logging."""
    if isinstance(exc, (TimeoutError, openai.APITimeoutError, anthropic.APITimeoutError)):
        return f"timeout: {exc}"
    if isinstance(exc, (openai.RateLimitError, anthropic.RateLimitError)):
        return f"rate limit exceeded: {exc}"
    if isinstance(exc, LLMOutputError):
        return f"invalid model output: {exc}"
    if isinstance(exc, (openai.APIError, anthropic.APIError)):
        return f"API error: {exc}"
    return f"{type(exc).__name__}: {exc}"


class LLMLeadQualifier:
    """Qualifies sales leads using OpenAI or Anthropic with retry and timeout handling."""

    def __init__(
        self,
        config: LLMConfig | None = None,
        client: Any | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        """Initialize the qualifier from environment config and an optional SDK client.

        Args:
            config: Explicit LLMConfig; loaded from environment if omitted.
            client: Optional pre-built OpenAI/Anthropic client (useful for testing).
            sleep_fn: Sleep function used between retry attempts (injectable for tests).
        """
        self.config = config or LLMConfig.from_env()
        self._sleep = sleep_fn
        if client is not None:
            self._client = client
        elif self.config.provider == "openai":
            self._client = OpenAI(
                api_key=self.config.api_key,
                timeout=self.config.timeout_seconds,
                max_retries=0,
            )
        else:
            self._client = Anthropic(
                api_key=self.config.api_key,
                timeout=self.config.timeout_seconds,
                max_retries=0,
            )

    def _call_openai(self, user_prompt: str) -> str:
        """Call OpenAI Chat Completions with JSON object response mode."""
        response = self._client.chat.completions.create(
            model=self.config.model,
            temperature=0,
            timeout=self.config.timeout_seconds,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        )
        content = response.choices[0].message.content
        if not content:
            raise LLMOutputError("OpenAI returned an empty response body.")
        return content

    def _call_anthropic(self, user_prompt: str) -> dict[str, Any] | str:
        """Call Anthropic Messages API forcing structured JSON via tool_choice."""
        tool_schema = LLMQualificationPayload.model_json_schema()
        response = self._client.messages.create(
            model=self.config.model,
            max_tokens=512,
            temperature=0,
            timeout=self.config.timeout_seconds,
            system=SYSTEM_PROMPT,
            tools=[
                {
                    "name": "record_lead_qualification",
                    "description": "Record the structured lead qualification result.",
                    "input_schema": tool_schema,
                }
            ],
            tool_choice={"type": "tool", "name": "record_lead_qualification"},
            messages=[{"role": "user", "content": user_prompt}],
        )
        for block in response.content:
            if getattr(block, "type", None) == "tool_use" and isinstance(
                getattr(block, "input", None), dict
            ):
                return block.input
            if getattr(block, "type", None) == "text" and getattr(block, "text", None):
                return block.text
        raise LLMOutputError("Anthropic returned no structured tool output or text.")

    def _invoke_once(self, user_prompt: str) -> QualificationResult:
        """Execute a single LLM API call and validate its structured output."""
        if self.config.provider == "openai":
            raw_output: str | dict[str, Any] = self._call_openai(user_prompt)
        else:
            raw_output = self._call_anthropic(user_prompt)
        return parse_llm_qualification(raw_output)

    def qualify_lead(self, lead: LeadInput) -> QualificationResult:
        """Qualify a single validated lead with bounded retries and exponential backoff.

        Raises:
            LLMRequestError: If all retry attempts fail or a non-retryable API error occurs.
        """
        user_prompt = build_lead_user_prompt(lead)
        total_attempts = self.config.max_retries + 1
        last_error: Exception | None = None

        for attempt in range(total_attempts):
            try:
                logger.info(
                    "Qualifying lead '%s' (%s) via %s/%s (attempt %d/%d).",
                    lead.name,
                    lead.company,
                    self.config.provider,
                    self.config.model,
                    attempt + 1,
                    total_attempts,
                )
                result = self._invoke_once(user_prompt)
                logger.info(
                    "LLM qualified '%s' as %s (%d/100).",
                    lead.name,
                    result.category.value,
                    result.score,
                )
                return result
            except Exception as exc:
                last_error = exc
                error_detail = _describe_error(exc)
                retryable = _is_retryable_error(exc)
                has_more_attempts = attempt + 1 < total_attempts

                logger.error(
                    "LLM attempt %d/%d failed for '%s' (%s): %s",
                    attempt + 1,
                    total_attempts,
                    lead.name,
                    lead.company,
                    error_detail,
                )

                if not retryable or not has_more_attempts:
                    break

                delay = self.config.retry_backoff_seconds * (2**attempt)
                if delay > 0:
                    logger.info(
                        "Retrying lead '%s' in %.2fs.",
                        lead.name,
                        delay,
                    )
                    self._sleep(delay)

        raise LLMRequestError(
            f"LLM qualification failed after {total_attempts} attempt(s): "
            f"{_describe_error(last_error) if last_error else 'unknown error'}"
        ) from last_error
