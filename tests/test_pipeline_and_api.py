"""Integration tests for the CSV/batch pipeline, CLI, and FastAPI endpoints."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from src.api import create_app
from src.cli import main as cli_main
from src.llm_client import LLMConfig, LLMLeadQualifier
from src.models import LeadInput, QualificationMethod
from src.pipeline import qualify_csv_leads, run_csv_pipeline

SAMPLE_CSV_PATH = Path(__file__).resolve().parent.parent / "data" / "sample_leads.csv"


def _make_mock_qualifier(responses: list[object]) -> LLMLeadQualifier:
    """Create an LLMLeadQualifier backed by a deterministic sequence of responses/errors."""
    iterator = iter(responses)

    def create(**_: object) -> SimpleNamespace:
        item = next(iterator)
        if isinstance(item, Exception):
            raise item
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(item)))]
        )

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    return LLMLeadQualifier(
        config=LLMConfig(
            provider="openai",
            model="gpt-4o-mini",
            api_key="test-key",
            max_retries=1,
            retry_backoff_seconds=0.0,
        ),
        client=fake_client,
        sleep_fn=lambda _: None,
    )


def test_csv_pipeline_rule_mode_isolates_bad_leads(tmp_path: Path) -> None:
    output_file = tmp_path / "out.json"
    result = run_csv_pipeline(SAMPLE_CSV_PATH, output_file, use_llm=False)

    assert result.total_processed == 10
    assert result.qualified_count == 6
    assert result.failed_count == 4
    assert output_file.exists()

    written = json.loads(output_file.read_text(encoding="utf-8"))
    assert written["qualified_count"] == 6
    assert len(written["errors"]) == 4


def test_csv_pipeline_falls_back_on_llm_failure_and_continues(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    ok_payload = {
        "score": 90,
        "category": "hot",
        "reason": "Strong enterprise fit.",
        "next_action": "Book demo.",
    }
    # Row 1: fails both attempts -> triggers fallback. Remaining 5 valid rows: succeed via LLM.
    mock_qualifier = _make_mock_qualifier(
        [
            TimeoutError("timeout 1"),
            TimeoutError("timeout 2"),
            ok_payload,
            ok_payload,
            ok_payload,
            ok_payload,
            ok_payload,
        ]
    )

    batch = qualify_csv_leads(
        SAMPLE_CSV_PATH,
        use_llm=True,
        llm_client=mock_qualifier,
        fallback_to_rules=True,
    )

    assert batch.qualified_count == 6
    assert batch.failed_count == 4
    assert batch.results[0].qualification.method == QualificationMethod.RULE_BASED_FALLBACK
    assert batch.results[1].qualification.method == QualificationMethod.LLM
    assert any(rec.levelno == logging.ERROR for rec in caplog.records)


def test_csv_pipeline_missing_file_and_missing_columns(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        qualify_csv_leads(tmp_path / "does_not_exist.csv", use_llm=False)

    bad_csv = tmp_path / "bad_header.csv"
    bad_csv.write_text("name,email\nAlice,alice@acme.com\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required columns"):
        qualify_csv_leads(bad_csv, use_llm=False)


def test_cli_exit_codes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out_file = tmp_path / "cli_out.json"
    code_ok = cli_main(["--input", str(SAMPLE_CSV_PATH), "--output", str(out_file), "--mode", "rule"])
    assert code_ok == 0
    assert out_file.exists()

    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    code_strict_fail = cli_main(
        ["--input", str(SAMPLE_CSV_PATH), "--output", str(out_file), "--mode", "llm", "--no-fallback"]
    )
    assert code_strict_fail == 1


def test_api_health_and_single_lead_endpoints(
    monkeypatch: pytest.MonkeyPatch,
    sample_hot_lead: LeadInput,
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    # 1. Unconfigured app reports llm_configured=False and falls back gracefully
    with TestClient(create_app()) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"
        assert health.json()["llm_configured"] is False

        lead_dict = sample_hot_lead.model_dump(mode="json")
        res_fallback = client.post("/qualify-lead", json=lead_dict)
        assert res_fallback.status_code == 200
        assert res_fallback.json()["qualification"]["method"] == "rule_based_fallback"

        res_strict = client.post("/qualify-lead?fallback_to_rules=false", json=lead_dict)
        assert res_strict.status_code == 503

        res_invalid = client.post("/qualify-lead", json={**lead_dict, "email": "bad", "budget": -1})
        assert res_invalid.status_code == 422
        assert len(res_invalid.json()["errors"]) == 2

    # 2. Configured mocked LLM succeeds and returns 502 if upstream fails with fallback=False
    mock_q = _make_mock_qualifier(
        [
            {
                "score": 95,
                "category": "hot",
                "reason": "Immediate timeline.",
                "next_action": "Call now.",
            },
            TimeoutError("t1"),
            TimeoutError("t2"),
        ]
    )
    with TestClient(create_app(llm_client=mock_q)) as llm_client:
        res_ok = llm_client.post("/qualify-lead", json=lead_dict)
        assert res_ok.status_code == 200
        assert res_ok.json()["qualification"]["method"] == "llm"
        assert res_ok.json()["qualification"]["score"] == 95

        res_502 = llm_client.post("/qualify-lead?fallback_to_rules=false", json=lead_dict)
        assert res_502.status_code == 502


def test_api_batch_endpoint_handles_mixed_and_empty_batches(
    sample_hot_lead: LeadInput,
) -> None:
    valid = sample_hot_lead.model_dump(mode="json")
    invalid = {**valid, "email": "not-valid"}
    mock_q = _make_mock_qualifier(
        [
            {
                "score": 89,
                "category": "hot",
                "reason": "Good fit.",
                "next_action": "Schedule call.",
            },
            {
                "score": 89,
                "category": "hot",
                "reason": "Good fit.",
                "next_action": "Schedule call.",
            },
        ]
    )

    with TestClient(create_app(llm_client=mock_q)) as client:
        res_list = client.post("/qualify-batch", json=[valid, invalid])
        assert res_list.status_code == 200
        assert res_list.json()["qualified_count"] == 1
        assert res_list.json()["failed_count"] == 1

        res_wrapped = client.post("/qualify-batch", json={"leads": [valid, invalid]})
        assert res_wrapped.status_code == 200
        assert res_wrapped.json()["qualified_count"] == 1

        res_empty = client.post("/qualify-batch", json=[])
        assert res_empty.status_code == 400


def test_api_ui_and_csv_endpoints() -> None:
    with TestClient(create_app()) as client:
        ui = client.get("/")
        assert ui.status_code == 200
        assert "LeadIQ" in ui.text

        sample = client.post("/qualify-sample")
        assert sample.status_code == 200
        assert sample.json()["qualified_count"] == 6
        assert sample.json()["failed_count"] == 4

        csv_ok = client.post(
            "/qualify-csv",
            json={
                "csv_text": (
                    "name,email,company,message,budget,source\n"
                    "Alice,alice@acme.com,Acme,Need enterprise demo ASAP,50000,referral\n"
                    "Bob,bad-email,Acme,Hi,1000,website\n"
                )
            },
        )
        assert csv_ok.status_code == 200
        assert csv_ok.json()["qualified_count"] == 1
        assert csv_ok.json()["failed_count"] == 1

        csv_bad_cols = client.post("/qualify-csv", json={"csv_text": "name,email\nA,a@b.com\n"})
        assert csv_bad_cols.status_code == 400
