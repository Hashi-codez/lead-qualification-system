"""Unit tests for LLM configuration, structured parsing, retries, and error handling."""

from __future__ import annotations

import json
import logging
from types import SimpleNamespace

import httpx
import openai
import pytest

from src.llm_client import (
    LLMConfig,
    LLMConfigurationError,
    LLMLeadQualifier,
    LLMOutputError,
    LLMRequestError,
    parse_llm_qualification,
)
from src.models import LeadCategory, LeadInput, QualificationMethod


def test_llm_config_from_env_openai(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("LLM_MODEL", "gpt-4o-mini")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-123")
    monkeypatch.setenv("LLM_TIMEOUT_SECONDS", "20")
    monkeypatch.setenv("LLM_MAX_RETRIES", "3")
    monkeypatch.setenv("LLM_RETRY_BACKOFF_SECONDS", "0.5")

    config = LLMConfig.from_env()

    assert config.provider == "openai"
    assert config.model == "gpt-4o-mini"
    assert config.api_key == "sk-test-123"
    assert config.timeout_seconds == 20.0
    assert config.max_retries == 3
    assert config.retry_backoff_seconds == 0.5


def test_llm_config_from_env_anthropic(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")

    config = LLMConfig.from_env()

    assert config.provider == "anthropic"
    assert config.model == "claude-3-5-haiku-latest"
    assert config.api_key == "sk-ant-test"


def test_llm_config_rejects_missing_or_placeholder_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("OPENAI_API_KEY", "your_openai_api_key_here")

    with pytest.raises(LLMConfigurationError):
        LLMConfig.from_env()


def test_llm_config_rejects_unsupported_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "unknown-vendor")
    with pytest.raises(LLMConfigurationError):
        LLMConfig.from_env()


def test_parse_llm_qualification_handles_markdown_fences() -> None:
    fenced = (
        "```json\n"
        '{"score": 78, "category": "hot", "reason": "Strong budget.", "next_action": "Call today."}'
        "\n```"
    )
    result = parse_llm_qualification(fenced)

    assert result.score == 78
    assert result.category == LeadCategory.HOT
    assert result.method == QualificationMethod.LLM


def test_parse_llm_qualification_rejects_bad_json() -> None:
    with pytest.raises(LLMOutputError):
        parse_llm_qualification("{bad json")


def test_openai_qualifier_succeeds(sample_hot_lead: LeadInput) -> None:
    payload = json.dumps(
        {
            "score": 91,
            "category": "hot",
            "reason": "Enterprise migration with $75k budget.",
            "next_action": "Schedule technical demo.",
        }
    )
    fake_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **kw: SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content=payload))]
                )
            )
        )
    )
    qualifier = LLMLeadQualifier(
        config=LLMConfig(provider="openai", model="gpt-4o-mini", api_key="test-key"),
        client=fake_client,
    )

    result = qualifier.qualify_lead(sample_hot_lead)

    assert result.score == 91
    assert result.category == LeadCategory.HOT
    assert result.method == QualificationMethod.LLM


def test_anthropic_qualifier_succeeds(sample_hot_lead: LeadInput) -> None:
    fake_client = SimpleNamespace(
        messages=SimpleNamespace(
            create=lambda **kw: SimpleNamespace(
                content=[
                    SimpleNamespace(
                        type="tool_use",
                        input={
                            "score": 60,
                            "category": "warm",
                            "reason": "Moderate urgency.",
                            "next_action": "Send case studies.",
                        },
                    )
                ]
            )
        )
    )
    qualifier = LLMLeadQualifier(
        config=LLMConfig(
            provider="anthropic",
            model="claude-3-5-haiku-latest",
            api_key="test-key",
        ),
        client=fake_client,
    )

    result = qualifier.qualify_lead(sample_hot_lead)

    assert result.score == 60
    assert result.category == LeadCategory.WARM
    assert result.method == QualificationMethod.LLM


def test_retries_on_invalid_json_and_rate_limit_then_succeeds(
    sample_hot_lead: LeadInput,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    attempts = {"count": 0}
    sleep_calls: list[float] = []

    def flaky_create(**_: object) -> SimpleNamespace:
        attempts["count"] += 1
        if attempts["count"] == 1:
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="not-json"))]
            )
        if attempts["count"] == 2:
            req = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
            resp = httpx.Response(429, request=req)
            raise openai.RateLimitError("Rate limit exceeded", response=resp, body=None)
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=json.dumps(
                            {
                                "score": 85,
                                "category": "hot",
                                "reason": "Recovered on retry.",
                                "next_action": "Book demo.",
                            }
                        )
                    )
                )
            ]
        )

    qualifier = LLMLeadQualifier(
        config=LLMConfig(
            provider="openai",
            model="gpt-4o-mini",
            api_key="test-key",
            max_retries=2,
            retry_backoff_seconds=1.0,
        ),
        client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=flaky_create))),
        sleep_fn=sleep_calls.append,
    )

    result = qualifier.qualify_lead(sample_hot_lead)

    assert attempts["count"] == 3
    assert sleep_calls == [1.0, 2.0]
    assert result.score == 85
    assert any(rec.levelno == logging.ERROR for rec in caplog.records)
    assert any(rec.levelno == logging.INFO for rec in caplog.records)


def test_exhausts_retries_on_timeout_and_raises(sample_hot_lead: LeadInput) -> None:
    attempts = {"count": 0}

    def timeout_create(**_: object) -> None:
        attempts["count"] += 1
        raise TimeoutError("Timed out")

    qualifier = LLMLeadQualifier(
        config=LLMConfig(
            provider="openai",
            model="gpt-4o-mini",
            api_key="test-key",
            max_retries=2,
            retry_backoff_seconds=0.0,
        ),
        client=SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=timeout_create))
        ),
        sleep_fn=lambda _: None,
    )

    with pytest.raises(LLMRequestError):
        qualifier.qualify_lead(sample_hot_lead)

    assert attempts["count"] == 3


def test_non_retryable_auth_error_does_not_retry(sample_hot_lead: LeadInput) -> None:
    attempts = {"count": 0}

    def auth_fail(**_: object) -> None:
        attempts["count"] += 1
        req = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
        resp = httpx.Response(401, request=req)
        raise openai.AuthenticationError("Invalid key", response=resp, body=None)

    qualifier = LLMLeadQualifier(
        config=LLMConfig(
            provider="openai",
            model="gpt-4o-mini",
            api_key="bad-key",
            max_retries=2,
            retry_backoff_seconds=0.0,
        ),
        client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=auth_fail))),
        sleep_fn=lambda _: None,
    )

    with pytest.raises(LLMRequestError):
        qualifier.qualify_lead(sample_hot_lead)

    assert attempts["count"] == 1
