"""End-to-end lead processing pipeline with logging, retries, and rule-based fallback."""

from __future__ import annotations

import csv
import io
import logging
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any, TextIO

from pydantic import ValidationError

from src.llm_client import LLMConfigurationError, LLMLeadQualifier, LLMRequestError
from src.models import (
    BatchQualificationResult,
    LeadError,
    LeadInput,
    QualificationMethod,
    QualificationResult,
    QualifiedLead,
)
from src.scoring import score_lead_rule_based

logger = logging.getLogger(__name__)

REQUIRED_CSV_COLUMNS: frozenset[str] = frozenset(
    {"name", "email", "company", "message", "budget", "source"}
)


def configure_logging(level: str | None = None) -> None:
    """Configure application-wide standard library logging."""
    resolved_level_name = (level or os.getenv("LOG_LEVEL", "INFO")).strip().upper()
    resolved_level = getattr(logging, resolved_level_name, logging.INFO)

    root_logger = logging.getLogger()
    if not root_logger.handlers:
        logging.basicConfig(
            level=resolved_level,
            format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        )
    else:
        root_logger.setLevel(resolved_level)


def parse_csv_stream(handle: TextIO, source_label: str = "CSV") -> list[tuple[int, dict[str, str]]]:
    """Parse raw lead rows from an open text stream and validate required columns."""
    reader = csv.DictReader(handle)
    if reader.fieldnames is None:
        raise ValueError(f"Input CSV is empty ({source_label}).")

    present_columns = {col.strip() for col in reader.fieldnames if col is not None}
    missing_columns = sorted(REQUIRED_CSV_COLUMNS - present_columns)
    if missing_columns:
        raise ValueError(
            f"Input CSV is missing required columns: {', '.join(missing_columns)}"
        )

    rows: list[tuple[int, dict[str, str]]] = []
    for row_number, raw_row in enumerate(reader, start=1):
        cleaned_row = {
            (key.strip() if key is not None else ""): (value if value is not None else "")
            for key, value in raw_row.items()
        }
        rows.append((row_number, cleaned_row))

    logger.info("Loaded %d row(s) from %s.", len(rows), source_label)
    return rows


def load_leads_from_csv(csv_path: Path) -> list[tuple[int, dict[str, str]]]:
    """Read raw lead rows from a CSV file.

    Args:
        csv_path: Path to the input CSV file.

    Returns:
        List of (1-based data row number, normalized row dictionary) tuples.

    Raises:
        FileNotFoundError: If csv_path does not exist.
        ValueError: If the CSV header is missing required lead columns.
    """
    if not csv_path.exists():
        raise FileNotFoundError(f"Input CSV file not found: {csv_path}")

    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        return parse_csv_stream(handle, source_label=f"CSV '{csv_path}'")


def qualify_csv_text(
    csv_text: str,
    use_llm: bool = True,
    llm_client: LLMLeadQualifier | None = None,
    fallback_to_rules: bool = True,
) -> BatchQualificationResult:
    """Parse, validate, and qualify leads from raw CSV text."""
    cleaned_text = csv_text.lstrip("\ufeff")
    raw_rows = parse_csv_stream(io.StringIO(cleaned_text, newline=""), source_label="uploaded CSV")
    if not raw_rows:
        raise ValueError("Uploaded CSV contains a header but no lead rows.")
    return qualify_lead_records(
        raw_rows,
        use_llm=use_llm,
        llm_client=llm_client,
        fallback_to_rules=fallback_to_rules,
    )


def validate_lead_row(raw_row: dict[str, Any]) -> LeadInput:
    """Validate a raw lead dictionary against the LeadInput schema."""
    return LeadInput.model_validate(raw_row)


def _format_validation_error(exc: ValidationError) -> str:
    """Condense Pydantic ValidationError details into a single readable string."""
    parts = []
    for err in exc.errors():
        field = ".".join(str(loc) for loc in err["loc"]) or "input"
        parts.append(f"{field}: {err['msg']}")
    return "; ".join(parts)


def _init_llm_qualifier(
    use_llm: bool,
    llm_client: LLMLeadQualifier | None,
    fallback_to_rules: bool,
) -> LLMLeadQualifier | None:
    """Initialize the LLM qualifier or degrade gracefully if fallback is enabled."""
    if not use_llm:
        return None
    if llm_client is not None:
        return llm_client
    try:
        return LLMLeadQualifier()
    except LLMConfigurationError as exc:
        if not fallback_to_rules:
            raise
        logger.error(
            "LLM initialization failed (%s). Falling back to rule-based scoring.",
            exc,
        )
        return None


def qualify_single_lead(
    lead: LeadInput,
    use_llm: bool = True,
    llm_client: LLMLeadQualifier | None = None,
    fallback_to_rules: bool = True,
) -> QualificationResult:
    """Qualify a single validated lead via LLM with optional rule-based fallback."""
    if not use_llm:
        result = score_lead_rule_based(lead)
        logger.info(
            "Rule-based qualification for '%s': %s (%d/100).",
            lead.name,
            result.category.value,
            result.score,
        )
        return result

    qualifier = _init_llm_qualifier(use_llm, llm_client, fallback_to_rules)
    if qualifier is None:
        return score_lead_rule_based(lead, method=QualificationMethod.RULE_BASED_FALLBACK)

    try:
        return qualifier.qualify_lead(lead)
    except (LLMRequestError, LLMConfigurationError, Exception) as exc:
        if not fallback_to_rules:
            raise
        logger.error(
            "LLM qualification failed for '%s' (%s): %s. Falling back to rule-based scoring.",
            lead.name,
            lead.company,
            exc,
        )
        fallback_result = score_lead_rule_based(
            lead,
            method=QualificationMethod.RULE_BASED_FALLBACK,
        )
        logger.info(
            "Fallback rule-based score for '%s': %s (%d/100).",
            lead.name,
            fallback_result.category.value,
            fallback_result.score,
        )
        return fallback_result


def qualify_lead_records(
    records: Sequence[tuple[int, dict[str, Any]]],
    use_llm: bool = True,
    llm_client: LLMLeadQualifier | None = None,
    fallback_to_rules: bool = True,
) -> BatchQualificationResult:
    """Validate and qualify indexed lead records without crashing on bad leads."""
    qualifier = _init_llm_qualifier(use_llm, llm_client, fallback_to_rules)

    qualified: list[QualifiedLead] = []
    errors: list[LeadError] = []

    for row_number, raw_row in records:
        try:
            lead = validate_lead_row(raw_row)
        except ValidationError as exc:
            error_msg = _format_validation_error(exc)
            logger.error("Row %d failed validation and was skipped: %s", row_number, error_msg)
            errors.append(
                LeadError(
                    row_number=row_number,
                    raw_data=raw_row,
                    error=error_msg,
                )
            )
            continue

        try:
            if not use_llm:
                qualification = qualify_single_lead(lead, use_llm=False)
            elif qualifier is None:
                qualification = score_lead_rule_based(
                    lead,
                    method=QualificationMethod.RULE_BASED_FALLBACK,
                )
            else:
                qualification = qualify_single_lead(
                    lead,
                    use_llm=True,
                    llm_client=qualifier,
                    fallback_to_rules=fallback_to_rules,
                )
        except (LLMConfigurationError, LLMRequestError):
            if not fallback_to_rules:
                raise
            qualification = score_lead_rule_based(
                lead,
                method=QualificationMethod.RULE_BASED_FALLBACK,
            )
        except Exception as exc:
            logger.error("Row %d failed during qualification and was skipped: %s", row_number, exc)
            errors.append(
                LeadError(
                    row_number=row_number,
                    raw_data=raw_row,
                    error=str(exc),
                )
            )
            continue

        qualified.append(
            QualifiedLead(
                row_number=row_number,
                lead=lead,
                qualification=qualification,
            )
        )

    logger.info(
        "Batch complete: %d processed, %d qualified, %d failed.",
        len(records),
        len(qualified),
        len(errors),
    )

    return BatchQualificationResult(
        total_processed=len(records),
        qualified_count=len(qualified),
        failed_count=len(errors),
        results=qualified,
        errors=errors,
    )


def qualify_batch_leads(
    raw_leads: Sequence[dict[str, Any]],
    use_llm: bool = True,
    llm_client: LLMLeadQualifier | None = None,
    fallback_to_rules: bool = True,
) -> BatchQualificationResult:
    """Validate and qualify an in-memory sequence of raw lead payloads."""
    indexed_records = [(index, payload) for index, payload in enumerate(raw_leads, start=1)]
    return qualify_lead_records(
        indexed_records,
        use_llm=use_llm,
        llm_client=llm_client,
        fallback_to_rules=fallback_to_rules,
    )


def qualify_csv_leads(
    input_path: Path,
    use_llm: bool = True,
    llm_client: LLMLeadQualifier | None = None,
    fallback_to_rules: bool = True,
) -> BatchQualificationResult:
    """Load, validate, and qualify leads from a CSV file without crashing on bad rows."""
    raw_rows = load_leads_from_csv(input_path)
    return qualify_lead_records(
        raw_rows,
        use_llm=use_llm,
        llm_client=llm_client,
        fallback_to_rules=fallback_to_rules,
    )


def save_results_to_json(result: BatchQualificationResult, output_path: Path) -> None:
    """Serialize batch qualification results to a formatted JSON file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(result.model_dump_json(indent=2), encoding="utf-8")
    logger.info("Saved qualification results to '%s'.", output_path)


def run_csv_pipeline(
    input_path: Path,
    output_path: Path,
    use_llm: bool = True,
    llm_client: LLMLeadQualifier | None = None,
    fallback_to_rules: bool = True,
) -> BatchQualificationResult:
    """Execute the CSV-to-JSON lead qualification pipeline."""
    result = qualify_csv_leads(
        input_path,
        use_llm=use_llm,
        llm_client=llm_client,
        fallback_to_rules=fallback_to_rules,
    )
    save_results_to_json(result, output_path)
    return result
