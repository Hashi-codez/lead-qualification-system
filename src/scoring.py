"""Deterministic rule-based lead scoring logic."""

from __future__ import annotations

from src.models import LeadCategory, LeadInput, QualificationMethod, QualificationResult

HOT_THRESHOLD = 70
WARM_THRESHOLD = 40

FREE_EMAIL_DOMAINS: frozenset[str] = frozenset(
    {
        "gmail.com",
        "yahoo.com",
        "hotmail.com",
        "outlook.com",
        "icloud.com",
        "aol.com",
        "protonmail.com",
    }
)

SOURCE_SCORES: dict[str, int] = {
    "referral": 25,
    "partner": 25,
    "demo_request": 22,
    "website": 18,
    "inbound": 18,
    "webinar": 14,
    "event": 14,
    "linkedin": 12,
    "organic": 8,
    "cold_outreach": 5,
}

HIGH_INTENT_KEYWORDS: tuple[str, ...] = (
    "asap",
    "urgent",
    "immediate",
    "approved",
    "enterprise",
    "pricing",
    "quote",
    "demo",
    "security review",
    "migrate",
    "contract",
    "sla",
    "q1",
    "q2",
    "q3",
    "q4",
)

LOW_INTENT_KEYWORDS: tuple[str, ...] = (
    "just browsing",
    "class project",
    "student",
    "side project",
    "free",
    "research",
)


def _score_budget(budget: float) -> tuple[int, str]:
    """Assign up to 40 points based on stated budget."""
    if budget >= 50_000:
        return 40, f"high budget (${budget:,.0f})"
    if budget >= 20_000:
        return 30, f"strong budget (${budget:,.0f})"
    if budget >= 5_000:
        return 20, f"moderate budget (${budget:,.0f})"
    if budget > 0:
        return 10, f"small budget (${budget:,.0f})"
    return 0, "no stated budget ($0)"


def _score_source(source: str) -> tuple[int, str]:
    """Assign up to 25 points based on lead acquisition source."""
    normalized = source.strip().lower().replace(" ", "_")
    points = SOURCE_SCORES.get(normalized, 5)
    return points, f"source '{source.strip()}' (+{points})"


def _score_message_intent(message: str) -> tuple[int, str]:
    """Assign up to 25 points based on buying-intent signals in the message."""
    lowered = message.lower()
    high_hits = [kw for kw in HIGH_INTENT_KEYWORDS if kw in lowered]
    low_hits = [kw for kw in LOW_INTENT_KEYWORDS if kw in lowered]

    if high_hits:
        points = min(25, 10 + len(high_hits) * 5)
        matched = ", ".join(high_hits[:3])
        return points, f"high-intent signals ({matched})"
    if low_hits:
        return 0, f"low-intent signals ({low_hits[0]})"
    return 10, "general inquiry intent"


def _score_email_domain(email: str) -> tuple[int, str]:
    """Award 10 points for a corporate/organizational email domain."""
    domain = email.rsplit("@", maxsplit=1)[-1].lower()
    if domain in FREE_EMAIL_DOMAINS:
        return 0, f"personal email domain ({domain})"
    return 10, f"business email domain ({domain})"


def categorize_score(score: int) -> LeadCategory:
    """Map a numeric 0-100 score to hot, warm, or cold."""
    if score >= HOT_THRESHOLD:
        return LeadCategory.HOT
    if score >= WARM_THRESHOLD:
        return LeadCategory.WARM
    return LeadCategory.COLD


def _suggest_next_action(category: LeadCategory) -> str:
    """Return a standard follow-up recommendation for the qualification tier."""
    if category == LeadCategory.HOT:
        return "Assign to an account executive for same-day outreach and demo scheduling."
    if category == LeadCategory.WARM:
        return "Send tailored product overview and schedule a discovery call within 48 hours."
    return "Enroll in an automated nurture sequence and revisit if engagement increases."


def score_lead_rule_based(
    lead: LeadInput,
    method: QualificationMethod = QualificationMethod.RULE_BASED,
) -> QualificationResult:
    """Score a validated lead using deterministic rules.

    Args:
        lead: Validated lead input model.
        method: Scoring method tag to attach to the result.

    Returns:
        A validated QualificationResult with score, category, reason, and next_action.
    """
    budget_pts, budget_note = _score_budget(lead.budget)
    source_pts, source_note = _score_source(lead.source)
    intent_pts, intent_note = _score_message_intent(lead.message)
    email_pts, email_note = _score_email_domain(str(lead.email))

    total_score = max(0, min(100, budget_pts + source_pts + intent_pts + email_pts))
    category = categorize_score(total_score)
    reason = f"Rule-based score ({total_score}/100): {budget_note}; {intent_note}; {source_note}; {email_note}."

    return QualificationResult(
        score=total_score,
        category=category,
        reason=reason,
        next_action=_suggest_next_action(category),
        method=method,
    )
