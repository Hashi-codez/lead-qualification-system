# AI Lead Qualification System (LeadIQ)

A full-stack Python CLI, FastAPI service, and interactive **LeadIQ Web Workspace** that validates raw sales leads, qualifies them using a configurable LLM (**OpenAI** or **Anthropic**) with strict Pydantic structured outputs, and automatically falls back to deterministic rule-based scoring when upstream APIs are unavailable.

---

## Problem Statement

Sales teams receive inbound leads from websites, referrals, webinars, and outbound campaigns—often containing incomplete fields, malformed emails, non-numeric budgets, and vague inquiry text. Manually triaging every lead wastes Account Executive time, while naive LLM scripts break in production due to rate limits, timeouts, invalid JSON responses, or single bad records crashing entire batches.

This project solves that by combining strict input/output validation, resilient LLM orchestration, deterministic fallback scoring, a clean web triage UI, a REST API, and a batch CLI.

---

## Tech Stack

- **Language:** Python 3.11+
- **API & Web Server:** FastAPI + Uvicorn
- **Validation & Schemas:** Pydantic v2 (`pydantic[email]`)
- **LLM Providers:** OpenAI SDK & Anthropic SDK (configurable via `.env`)
- **Frontend Workspace:** Semantic HTML/CSS/JS (LeadIQ Design System, Light & Dark modes)
- **Configuration & Logging:** `python-dotenv` & Python standard-library `logging`
- **Testing:** `pytest` + FastAPI `TestClient` (100% offline with mocked LLM calls)

---

## Features

- **LeadIQ Interactive Web Workspace (`/`):** Triage leads visually with Light/Dark mode, KPI filter cards, Hot/Warm/Cold tier distribution bar, single-lead form with presets, drag-and-drop CSV upload, slide-over detail drawer, outreach tracking, and CSV export.
- **Strict Validation (Pydantic v2):** Validates required fields, trims messy whitespace, verifies email syntax, and enforces finite non-negative numeric budgets.
- **Provider-Agnostic LLM Scoring:** Supports **OpenAI** (`response_format={"type": "json_object"}`) and **Anthropic** (forced `tool_choice` JSON schema), configured via environment variables.
- **Structured Output Contract:** Guarantees every qualification response conforms to `score` (`0–100`), `category` (`hot | warm | cold`), `reason`, and `next_action`.
- **Production Hardening:**
  - Configurable timeouts and bounded retries with exponential backoff (`LLM_TIMEOUT_SECONDS`, `LLM_MAX_RETRIES`, `LLM_RETRY_BACKOFF_SECONDS`).
  - Automatic fallback to deterministic rule-based scoring (`rule_based_fallback`) if the LLM fails or is unconfigured.
  - Per-lead fault isolation: bad rows are logged (`ERROR`) and recorded in `errors` without crashing the batch.
- **Three Interfaces:** Web Dashboard (`/`), REST API (`/qualify-lead`, `/qualify-batch`, `/qualify-csv`, `/health`), and CSV-to-JSON CLI (`src.cli`).
- **Offline Test Suite:** 46 `pytest` unit and integration tests using mocked LLM clients.

---

## Architecture Overview

```text
  LeadIQ Web UI (/)  │  CSV File (CLI)  │  FastAPI JSON Request
                     └────────┬─────────┘
                              ▼
                  LeadInput Validation (src/models.py)
                     ├── Invalid ──▶ Log ERROR + record in BatchQualificationResult.errors
                     └── Valid
                              │
                              ▼
                  Qualification Pipeline (src/pipeline.py)
                     ├── mode == "rule" ──────────────────▶ Rule-Based Scorer (src/scoring.py)
                     └── mode == "llm"  ──▶ LLMLeadQualifier (src/llm_client.py)
                                               │   (OpenAI / Anthropic + retries + backoff)
                                               ├── Success ──▶ LLMQualificationPayload -> QualificationResult
                                               └── Exhausted ─▶ Log ERROR + Fallback to src/scoring.py
```

### Project Structure

```text
lead-qualification-system/
├── src/
│   ├── __init__.py
│   ├── models.py            # Pydantic v2 input, LLM output, batch, and API schemas
│   ├── scoring.py           # Deterministic rule-based scoring & fallback engine
│   ├── llm_client.py        # OpenAI/Anthropic client, prompting, retries, JSON validation
│   ├── pipeline.py          # Shared CSV/batch orchestration, logging, fault isolation
│   ├── api.py               # FastAPI app & endpoints (/, /health, /qualify-lead, /qualify-batch, /qualify-csv)
│   ├── cli.py               # Command-line entry point
│   └── static/
│       └── index.html       # LeadIQ interactive web workspace (light & dark themes)
├── tests/
│   ├── conftest.py
│   ├── test_models.py
│   ├── test_scoring.py
│   ├── test_llm_client.py
│   └── test_pipeline_and_api.py
├── data/
│   └── sample_leads.csv     # 10 sample leads (valid hot/warm/cold + messy/bad rows)
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Setup Steps

**Prerequisites:** Python 3.11+

1. **Clone the repository and enter the directory:**
   ```bash
   git clone https://github.com/<your-username>/lead-qualification-system.git
   cd lead-qualification-system
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv .venv
   ```
   - Windows (PowerShell):
     ```powershell
     .\.venv\Scripts\Activate.ps1
     ```
   - macOS / Linux:
     ```bash
     source .venv/bin/activate
     ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment variables (optional—works offline without a key via rule fallback):**
   ```bash
   cp .env.example .env
   ```
   Edit `.env` with your provider, model, and API key:
   ```env
   LLM_PROVIDER=openai
   LLM_MODEL=gpt-4o-mini
   OPENAI_API_KEY=your_real_key_here
   LLM_TIMEOUT_SECONDS=15
   LLM_MAX_RETRIES=2
   LLM_RETRY_BACKOFF_SECONDS=1.0
   LOG_LEVEL=INFO
   ```
   > To use Anthropic instead, set `LLM_PROVIDER=anthropic`, `LLM_MODEL=claude-3-5-haiku-latest`, and `ANTHROPIC_API_KEY`.

---

## Usage

### 1. LeadIQ Web Workspace & FastAPI Server

Start the server:
```bash
uvicorn src.api:app --reload --port 8000
```

- **LeadIQ Web Workspace:** `http://127.0.0.1:8000/`
- **Interactive API Docs (Swagger):** `http://127.0.0.1:8000/docs`

API Endpoints:
- `GET /` — Serves the LeadIQ web workspace.
- `GET /health` — Returns service health and LLM configuration readiness.
- `POST /qualify-lead` — Qualifies a single lead (`422` on validation errors, `502`/`503` if `fallback_to_rules=false` and LLM fails).
- `POST /qualify-batch` — Qualifies a JSON array `[...]` or `{"leads": [...]}` (`400` if empty; per-row errors isolated in `errors`).
- `POST /qualify-csv` — Parses, validates, and qualifies uploaded CSV text.
- `POST /qualify-sample` — Qualifies the built-in `data/sample_leads.csv` dataset.

### 2. Command-Line Interface (CLI)

Run with LLM scoring (falls back to rule-based scoring if no API key is configured or upstream calls fail):
```bash
python -m src.cli --input data/sample_leads.csv --output output/qualified_leads.json
```

Run strictly offline with rule-based scoring only:
```bash
python -m src.cli --mode rule --input data/sample_leads.csv --output output/qualified_leads.json
```

Fail instead of falling back when the LLM is unavailable:
```bash
python -m src.cli --mode llm --no-fallback
```

---

## Example Input & Output

### Example CSV Input (`data/sample_leads.csv`)

```csv
name,email,company,message,budget,source
Sarah Jenkins,sarah.jenkins@cloudscale.io,CloudScale Inc,"We are looking to migrate 200 seats before Q2 and need enterprise pricing and a security review ASAP.",75000,referral
Tom Hardy,not-a-valid-email,Apex Logistics,"Need a quote for 30 users this month.",25000,referral
```

### Example API Request (`POST /qualify-lead`)

```json
{
  "name": "Sarah Jenkins",
  "email": "sarah.jenkins@cloudscale.io",
  "company": "CloudScale Inc",
  "message": "We are looking to migrate 200 seats before Q2 and need enterprise pricing and a security review ASAP.",
  "budget": 75000,
  "source": "referral"
}
```

### Example JSON Output

```json
{
  "row_number": 1,
  "lead": {
    "name": "Sarah Jenkins",
    "email": "sarah.jenkins@cloudscale.io",
    "company": "CloudScale Inc",
    "message": "We are looking to migrate 200 seats before Q2 and need enterprise pricing and a security review ASAP.",
    "budget": 75000.0,
    "source": "referral"
  },
  "qualification": {
    "score": 95,
    "category": "hot",
    "reason": "High $75,000 budget, urgent Q2 migration timeline, 200-seat enterprise scope, and referral source.",
    "next_action": "Assign to an enterprise account executive for same-day outreach and security review.",
    "method": "llm"
  }
}
```

Invalid leads in a batch (such as `not-a-valid-email` or `"TBD"` budget) are skipped and captured under `"errors"`:

```json
{
  "row_number": 7,
  "raw_data": {
    "name": "Tom Hardy",
    "email": "not-a-valid-email",
    "company": "Apex Logistics",
    "message": "Need a quote for 30 users this month.",
    "budget": "25000",
    "source": "referral"
  },
  "error": "email: value is not a valid email address: An email address must have an @-sign."
}
```

---

## Running Tests

All tests mock LLM SDK calls and run offline without external API keys:

```bash
pytest -v
```

---

## Future Improvements

- **Async Batch Concurrency:** Use `asyncio` + `AsyncOpenAI` / `AsyncAnthropic` with bounded concurrency (`asyncio.Semaphore`) to process large CSV/API batches faster.
- **CRM & Webhook Integrations:** Push `hot` leads automatically to HubSpot, Salesforce, or Slack alerts.
- **Prompt & Rubric Versioning:** Externalize scoring rubrics into YAML/JSON config files per product line and track prompt version in `QualificationResult`.
- **Caching & Deduplication:** Deduplicate repeat leads by email/domain and cache recent LLM evaluations in Redis or SQLite.
- **Observability:** Export Prometheus metrics (LLM latency, retry rate, fallback rate, category distribution) and structured JSON logs.
