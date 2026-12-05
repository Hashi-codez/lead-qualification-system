"""Command-line entry point for the AI Lead Qualification System."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from dotenv import load_dotenv

from src.llm_client import LLMConfigurationError, LLMOutputError, LLMRequestError
from src.pipeline import configure_logging, run_csv_pipeline

logger = logging.getLogger(__name__)

DEFAULT_INPUT_PATH = Path("data/sample_leads.csv")
DEFAULT_OUTPUT_PATH = Path("output/qualified_leads.json")


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        description="Qualify sales leads from a CSV file and save results as JSON.",
    )
    parser.add_argument(
        "-i",
        "--input",
        type=Path,
        default=DEFAULT_INPUT_PATH,
        help=f"Path to input CSV file (default: {DEFAULT_INPUT_PATH}).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=f"Path to output JSON file (default: {DEFAULT_OUTPUT_PATH}).",
    )
    parser.add_argument(
        "-m",
        "--mode",
        choices=["llm", "rule"],
        default="llm",
        help="Scoring mode: 'llm' (default, with rule fallback) or 'rule' (offline only).",
    )
    parser.add_argument(
        "--no-fallback",
        action="store_true",
        help="Fail instead of falling back to rule-based scoring when LLM calls fail.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments, run the qualification pipeline, and print a summary."""
    load_dotenv()
    configure_logging()
    args = build_parser().parse_args(argv)
    use_llm = args.mode == "llm"
    fallback_to_rules = not args.no_fallback

    try:
        summary = run_csv_pipeline(
            args.input,
            args.output,
            use_llm=use_llm,
            fallback_to_rules=fallback_to_rules,
        )
    except (FileNotFoundError, ValueError, LLMConfigurationError, LLMOutputError, LLMRequestError) as exc:
        logger.error("Pipeline terminated with error: %s", exc)
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(
        f"Processed {summary.total_processed} leads ({args.mode} mode): "
        f"{summary.qualified_count} qualified, {summary.failed_count} failed validation."
    )
    for item in summary.results:
        print(
            f"  [Row {item.row_number}] {item.lead.name} ({item.lead.company}) -> "
            f"{item.qualification.category.value.upper()} ({item.qualification.score}/100) "
            f"[{item.qualification.method.value}]"
        )
    if summary.errors:
        print("Validation / processing errors:")
        for err in summary.errors:
            print(f"  [Row {err.row_number}] Skipped: {err.error}")

    print(f"Saved results to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
