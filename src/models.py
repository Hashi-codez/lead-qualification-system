"""Pydantic data models for lead input, qualification results, and batch output."""

from __future__ import annotations

import math
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator


class LeadCategory(str, Enum):
    """Qualification tier assigned to a sales lead."""

    HOT = "hot"
    WARM = "warm"
    COLD = "cold"


class QualificationMethod(str, Enum):
    """Indicates which scoring engine produced the qualification result."""

    RULE_BASED = "rule_based"
    LLM = "llm"
    RULE_BASED_FALLBACK = "rule_based_fallback"


class LeadInput(BaseModel):
    """Validated representation of a raw incoming sales lead."""

    model_config = ConfigDict(str_strip_whitespace=True)

    name: str = Field(min_length=1, description="Full name of the lead contact.")
    email: EmailStr = Field(description="Valid email address for the lead.")
    company: str = Field(min_length=1, description="Company or organization name.")
    message: str = Field(min_length=1, description="Inquiry or context provided by the lead.")
    budget: float = Field(ge=0, description="Estimated budget in USD (must be >= 0).")
    source: str = Field(min_length=1, description="Acquisition channel (e.g., referral, website).")

    @field_validator("budget", mode="before")
    @classmethod
    def reject_boolean_budget(cls, value: Any) -> Any:
        """Prevent booleans from coercing to 0.0 or 1.0."""
        if isinstance(value, bool):
            raise ValueError("Budget must be a numeric value, not a boolean.")
        return value

    @field_validator("budget")
    @classmethod
    def validate_finite_budget(cls, value: float) -> float:
        """Ensure the numeric budget is finite (not NaN or infinity)."""
        if not math.isfinite(value):
            raise ValueError("Budget must be a finite number.")
        return value


class LLMQualificationPayload(BaseModel):
    """Exact JSON schema expected from the LLM qualification response."""

    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")

    score: int = Field(ge=0, le=100, description="Lead quality score from 0 to 100.")
    category: LeadCategory = Field(description="Qualification tier: hot, warm, or cold.")
    reason: str = Field(min_length=1, description="Concise explanation of the qualification score.")
    next_action: str = Field(min_length=1, description="Recommended follow-up step for sales.")

    def to_qualification_result(
        self,
        method: QualificationMethod = QualificationMethod.LLM,
    ) -> "QualificationResult":
        """Convert validated LLM output into the unified QualificationResult model."""
        return QualificationResult(
            score=self.score,
            category=self.category,
            reason=self.reason,
            next_action=self.next_action,
            method=method,
        )


class QualificationResult(BaseModel):
    """Structured qualification output produced for a validated lead."""

    score: int = Field(ge=0, le=100, description="Lead quality score from 0 to 100.")
    category: LeadCategory = Field(description="Qualification tier: hot, warm, or cold.")
    reason: str = Field(min_length=1, description="Concise explanation of the qualification score.")
    next_action: str = Field(min_length=1, description="Recommended follow-up step for sales.")
    method: QualificationMethod = Field(
        default=QualificationMethod.RULE_BASED,
        description="Scoring method used to generate this result.",
    )


class QualifiedLead(BaseModel):
    """Pairs a validated lead with its qualification outcome."""

    row_number: int | None = Field(
        default=None,
        description="1-based data row index when loaded from a CSV file.",
    )
    lead: LeadInput
    qualification: QualificationResult


class LeadError(BaseModel):
    """Captures a lead row that failed validation or processing."""

    row_number: int = Field(description="1-based data row index from the input batch.")
    raw_data: dict[str, Any] = Field(description="Original unvalidated row payload.")
    error: str = Field(description="Human-readable validation or processing error details.")


class BatchQualificationResult(BaseModel):
    """Summary payload written to disk or returned for a batch of leads."""

    total_processed: int = Field(ge=0)
    qualified_count: int = Field(ge=0)
    failed_count: int = Field(ge=0)
    results: list[QualifiedLead]
    errors: list[LeadError]


class BatchLeadRequest(BaseModel):
    """Request wrapper containing a list of raw lead objects for batch qualification."""

    leads: list[dict[str, Any]] = Field(
        min_length=1,
        description="Non-empty list of lead dictionaries to validate and qualify.",
    )


class CsvUploadRequest(BaseModel):
    """Raw CSV text payload submitted from the web workspace."""

    csv_text: str = Field(
        min_length=1,
        description="UTF-8 CSV content including header row.",
    )


class HealthResponse(BaseModel):
    """Health check response describing service and LLM configuration readiness."""

    status: str = Field(default="ok")
    llm_provider: str
    llm_model: str
    llm_configured: bool

