"""FastAPI application exposing HTTP endpoints for sales lead qualification."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Query, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.llm_client import (
    DEFAULT_MODELS,
    LLMConfig,
    LLMConfigurationError,
    LLMLeadQualifier,
    LLMRequestError,
)
from src.models import (
    BatchLeadRequest,
    BatchQualificationResult,
    CsvUploadRequest,
    HealthResponse,
    LeadInput,
    QualifiedLead,
)
from src.pipeline import (
    configure_logging,
    qualify_batch_leads,
    qualify_csv_leads,
    qualify_csv_text,
    qualify_single_lead,
)

logger = logging.getLogger(__name__)

STATIC_INDEX_PATH = Path(__file__).resolve().parent / "static" / "index.html"
SAMPLE_CSV_PATH = BASE_DIR / "data" / "sample_leads.csv"


def get_llm_qualifier(request: Request) -> LLMLeadQualifier | None:
    """Resolve an optional injected LLMLeadQualifier from app state."""
    return getattr(request.app.state, "llm_client", None)


def _check_llm_configured() -> tuple[str, str, bool]:
    """Inspect environment settings to report LLM provider readiness safely."""
    provider = os.getenv("LLM_PROVIDER", "openai").strip().lower() or "openai"
    default_model = DEFAULT_MODELS.get(provider, "unknown")
    model = os.getenv("LLM_MODEL", "").strip() or default_model
    try:
        config = LLMConfig.from_env()
        return config.provider, config.model, True
    except LLMConfigurationError:
        return provider, model, False


def _handle_llm_error(exc: Exception) -> HTTPException:
    """Map LLM configuration and upstream request failures to HTTP status codes."""
    if isinstance(exc, LLMConfigurationError):
        return HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"LLM service is not configured: {exc}",
        )
    if isinstance(exc, LLMRequestError):
        return HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Upstream LLM request failed: {exc}",
        )
    return HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail="Unexpected internal error while qualifying lead.",
    )


def create_app(llm_client: LLMLeadQualifier | None = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    load_dotenv()
    configure_logging()

    app = FastAPI(
        title="AI Lead Qualification System",
        description="Validate and qualify sales leads via LLM with rule-based fallback.",
        version="1.0.0",
    )
    app.state.llm_client = llm_client

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        """Return clear, structured 422 validation errors."""
        formatted_errors = []
        for err in exc.errors():
            location = ".".join(str(part) for part in err.get("loc", []))
            formatted_errors.append({"field": location, "message": err.get("msg", "Invalid input")})
        logger.error("Request validation failed on %s: %s", request.url.path, formatted_errors)
        return JSONResponse(
            status_code=getattr(status, "HTTP_422_UNPROCESSABLE_CONTENT", 422),
            content={
                "detail": "Request validation failed.",
                "errors": formatted_errors,
            },
        )

    @app.get("/", include_in_schema=False)
    def serve_ui() -> HTMLResponse:
        """Serve the LeadIQ interactive web workspace."""
        if not STATIC_INDEX_PATH.exists():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="LeadIQ web UI asset not found.",
            )
        return HTMLResponse(content=STATIC_INDEX_PATH.read_text(encoding="utf-8"))

    @app.get("/health", response_model=HealthResponse, status_code=status.HTTP_200_OK)
    def health_check(
        qualifier: LLMLeadQualifier | None = Depends(get_llm_qualifier),
    ) -> HealthResponse:
        """Return service health and LLM configuration status."""
        if qualifier is not None:
            return HealthResponse(
                status="ok",
                llm_provider=qualifier.config.provider,
                llm_model=qualifier.config.model,
                llm_configured=True,
            )
        provider, model, configured = _check_llm_configured()
        return HealthResponse(
            status="ok",
            llm_provider=provider,
            llm_model=model,
            llm_configured=configured,
        )

    @app.post("/qualify-lead", response_model=QualifiedLead, status_code=status.HTTP_200_OK)
    def qualify_lead_endpoint(
        lead: LeadInput,
        use_llm: bool = Query(default=True, description="Use LLM scoring when true; rule-based when false."),
        fallback_to_rules: bool = Query(
            default=True,
            description="Fall back to rule-based scoring if the LLM fails.",
        ),
        qualifier: LLMLeadQualifier | None = Depends(get_llm_qualifier),
    ) -> QualifiedLead:
        """Validate and qualify a single sales lead."""
        logger.info("POST /qualify-lead received for '%s' (%s).", lead.name, lead.company)
        try:
            qualification = qualify_single_lead(
                lead=lead,
                use_llm=use_llm,
                llm_client=qualifier,
                fallback_to_rules=fallback_to_rules,
            )
        except (LLMConfigurationError, LLMRequestError) as exc:
            logger.error("POST /qualify-lead failed: %s", exc)
            raise _handle_llm_error(exc) from exc
        except Exception as exc:
            logger.exception("Unexpected error in POST /qualify-lead: %s", exc)
            raise _handle_llm_error(exc) from exc

        return QualifiedLead(lead=lead, qualification=qualification)

    @app.post(
        "/qualify-batch",
        response_model=BatchQualificationResult,
        status_code=status.HTTP_200_OK,
    )
    def qualify_batch_endpoint(
        payload: BatchLeadRequest | list[dict[str, Any]],
        use_llm: bool = Query(default=True, description="Use LLM scoring when true; rule-based when false."),
        fallback_to_rules: bool = Query(
            default=True,
            description="Fall back to rule-based scoring if the LLM fails.",
        ),
        qualifier: LLMLeadQualifier | None = Depends(get_llm_qualifier),
    ) -> BatchQualificationResult:
        """Validate and qualify a list of leads, isolating invalid rows per item."""
        raw_leads = payload.leads if isinstance(payload, BatchLeadRequest) else payload
        if not raw_leads:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Lead batch must contain at least one lead.",
            )

        logger.info("POST /qualify-batch received %d lead(s).", len(raw_leads))
        try:
            return qualify_batch_leads(
                raw_leads=raw_leads,
                use_llm=use_llm,
                llm_client=qualifier,
                fallback_to_rules=fallback_to_rules,
            )
        except (LLMConfigurationError, LLMRequestError) as exc:
            logger.error("POST /qualify-batch failed: %s", exc)
            raise _handle_llm_error(exc) from exc
        except Exception as exc:
            logger.exception("Unexpected error in POST /qualify-batch: %s", exc)
            raise _handle_llm_error(exc) from exc

    @app.post(
        "/qualify-csv",
        response_model=BatchQualificationResult,
        status_code=status.HTTP_200_OK,
    )
    def qualify_csv_endpoint(
        payload: CsvUploadRequest,
        use_llm: bool = Query(default=True, description="Use LLM scoring when true; rule-based when false."),
        fallback_to_rules: bool = Query(
            default=True,
            description="Fall back to rule-based scoring if the LLM fails.",
        ),
        qualifier: LLMLeadQualifier | None = Depends(get_llm_qualifier),
    ) -> BatchQualificationResult:
        """Parse, validate, and qualify leads from uploaded CSV text."""
        logger.info("POST /qualify-csv received (%d chars).", len(payload.csv_text))
        try:
            return qualify_csv_text(
                csv_text=payload.csv_text,
                use_llm=use_llm,
                llm_client=qualifier,
                fallback_to_rules=fallback_to_rules,
            )
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except (LLMConfigurationError, LLMRequestError) as exc:
            logger.error("POST /qualify-csv failed: %s", exc)
            raise _handle_llm_error(exc) from exc
        except Exception as exc:
            logger.exception("Unexpected error in POST /qualify-csv: %s", exc)
            raise _handle_llm_error(exc) from exc

    @app.post(
        "/qualify-sample",
        response_model=BatchQualificationResult,
        status_code=status.HTTP_200_OK,
    )
    def qualify_sample_endpoint(
        use_llm: bool = Query(default=True, description="Use LLM scoring when true; rule-based when false."),
        fallback_to_rules: bool = Query(
            default=True,
            description="Fall back to rule-based scoring if the LLM fails.",
        ),
        qualifier: LLMLeadQualifier | None = Depends(get_llm_qualifier),
    ) -> BatchQualificationResult:
        """Qualify the built-in sample_leads.csv dataset for quick workspace exploration."""
        if not SAMPLE_CSV_PATH.exists():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Built-in sample_leads.csv dataset was not found.",
            )
        logger.info("POST /qualify-sample running built-in dataset.")
        try:
            return qualify_csv_leads(
                input_path=SAMPLE_CSV_PATH,
                use_llm=use_llm,
                llm_client=qualifier,
                fallback_to_rules=fallback_to_rules,
            )
        except (LLMConfigurationError, LLMRequestError) as exc:
            logger.error("POST /qualify-sample failed: %s", exc)
            raise _handle_llm_error(exc) from exc
        except Exception as exc:
            logger.exception("Unexpected error in POST /qualify-sample: %s", exc)
            raise _handle_llm_error(exc) from exc

    return app


app = create_app()
