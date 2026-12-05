"""Unit tests for deterministic rule-based lead scoring."""

from __future__ import annotations

import pytest

from src.models import LeadCategory, LeadInput, QualificationMethod
from src.scoring import categorize_score, score_lead_rule_based


def test_hot_lead_scoring(sample_hot_lead: LeadInput) -> None:
    result = score_lead_rule_based(sample_hot_lead)

    assert result.score >= 70
    assert result.score <= 100
    assert result.category == LeadCategory.HOT
    assert result.method == QualificationMethod.RULE_BASED
    assert "referral" in result.reason
    assert result.next_action


def test_warm_lead_scoring() -> None:
    lead = LeadInput(
        name="Priya Nair",
        email="priya@vervehealth.org",
        company="Verve Health",
        message="Interested in learning more about workflow automation next quarter.",
        budget=18000,
        source="webinar",
    )
    result = score_lead_rule_based(lead)

    assert 40 <= result.score < 70
    assert result.category == LeadCategory.WARM


def test_cold_lead_scoring(sample_cold_lead: LeadInput) -> None:
    result = score_lead_rule_based(sample_cold_lead)

    assert result.score < 40
    assert result.category == LeadCategory.COLD


def test_fallback_method_tag_preserved(sample_hot_lead: LeadInput) -> None:
    result = score_lead_rule_based(
        sample_hot_lead,
        method=QualificationMethod.RULE_BASED_FALLBACK,
    )
    assert result.method == QualificationMethod.RULE_BASED_FALLBACK


@pytest.mark.parametrize(
    ("score", "expected"),
    [
        (100, LeadCategory.HOT),
        (70, LeadCategory.HOT),
        (69, LeadCategory.WARM),
        (40, LeadCategory.WARM),
        (39, LeadCategory.COLD),
        (0, LeadCategory.COLD),
    ],
)
def test_categorize_score_boundaries(score: int, expected: LeadCategory) -> None:
    assert categorize_score(score) == expected
