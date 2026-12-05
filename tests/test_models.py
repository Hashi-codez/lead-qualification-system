"""Unit tests for Pydantic input and LLM output validation models."""

from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from src.models import (
    LLMQualificationPayload,
    LeadCategory,
    LeadInput,
    QualificationMethod,
)


def test_lead_input_strips_messy_whitespace() -> None:
    lead = LeadInput(
        name="  David Chen  ",
        email="  dchen@brightretail.co  ",
        company="  BrightRetail ",
        message="  Requesting pricing details.  ",
        budget="12000",
        source="  linkedin  ",
    )

    assert lead.name == "David Chen"
    assert str(lead.email) == "dchen@brightretail.co"
    assert lead.company == "BrightRetail"
    assert lead.message == "Requesting pricing details."
    assert lead.budget == 12000.0
    assert lead.source == "linkedin"


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        ("email", "not-an-email"),
        ("email", "missing-domain@"),
        ("name", "   "),
        ("company", ""),
        ("message", "   "),
        ("source", ""),
        ("budget", "TBD"),
        ("budget", -500),
        ("budget", True),
        ("budget", math.nan),
        ("budget", math.inf),
    ],
)
def test_lead_input_rejects_invalid_fields(field: str, bad_value: object) -> None:
    payload: dict[str, object] = {
        "name": "Jane Doe",
        "email": "jane@acme.com",
        "company": "Acme Corp",
        "message": "Interested in a demo.",
        "budget": 10000,
        "source": "website",
    }
    payload[field] = bad_value

    with pytest.raises(ValidationError):
        LeadInput.model_validate(payload)


def test_llm_payload_validates_and_converts() -> None:
    payload = LLMQualificationPayload(
        score=88,
        category=LeadCategory.HOT,
        reason="High budget and immediate timeline.",
        next_action="Schedule demo today.",
    )
    result = payload.to_qualification_result()

    assert result.score == 88
    assert result.category == LeadCategory.HOT
    assert result.method == QualificationMethod.LLM


@pytest.mark.parametrize(
    "bad_payload",
    [
        {"score": 101, "category": "hot", "reason": "ok", "next_action": "call"},
        {"score": -1, "category": "cold", "reason": "ok", "next_action": "nurture"},
        {"score": 50, "category": "lukewarm", "reason": "ok", "next_action": "email"},
        {"score": 50, "category": "warm", "reason": "   ", "next_action": "email"},
        {
            "score": 50,
            "category": "warm",
            "reason": "ok",
            "next_action": "email",
            "unexpected": "extra",
        },
    ],
)
def test_llm_payload_rejects_invalid_output(bad_payload: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        LLMQualificationPayload.model_validate(bad_payload)
