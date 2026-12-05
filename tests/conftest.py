"""Shared pytest fixtures and path configuration."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from src.models import LeadInput

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture
def sample_hot_lead() -> LeadInput:
    """Return a high-intent, high-budget enterprise sales lead."""
    return LeadInput(
        name="Sarah Jenkins",
        email="sarah.jenkins@cloudscale.io",
        company="CloudScale Inc",
        message="We need to migrate 200 seats before Q2 and want enterprise pricing ASAP.",
        budget=75000.0,
        source="referral",
    )


@pytest.fixture
def sample_cold_lead() -> LeadInput:
    """Return a low-budget, low-intent lead."""
    return LeadInput(
        name="Alex Rivera",
        email="alex.rivera92@gmail.com",
        company="Freelance Studio",
        message="Just browsing tools for a side project later this year.",
        budget=500.0,
        source="website",
    )
