"""Typer CLI entrypoint for ``regime-desk`` (demo, analyze, eval)."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
from pathlib import Path
from types import ModuleType
from typing import Annotated

import typer

from regime_desk.config import DeskSettings, redact_secrets
from regime_desk.graph import RegimeDeskApp
from regime_desk.quant import SCENARIOS, RegimeLabService
from regime_desk.schemas import (
    DatasetProfile,
    FinalCommitteeResponse,
    OutputFormat,
    RiskProfile,
    coerce_asof_date,
)

app = typer.Typer(
    name="regime-desk",
    help="Auditable multi-agent market regime & risk committee copilot.",
    no_args_is_help=True,
)


def _build_quant_service(settings: DeskSettings) -> RegimeLabService:
    """Construct the read-only ``RegimeLabService`` (patched in fast offline CLI tests)."""
    return RegimeLabService(
        cache_dir=settings.cache_dir,
        fixtures_dir=settings.fixtures_dir,
    )


def _load_eval_runner() -> ModuleType:
    """Load ``evals.runner`` whether invoked from repo root or installed console script."""
    try:
        import evals.runner as runner_mod  # noqa: PLC0415

        return runner_mod
    except ImportError:
        runner_path = Path(__file__).resolve().parents[2] / "evals" / "runner.py"
        if not runner_path.is_file():
            msg = f"Evaluation runner not found at {runner_path}"
            raise FileNotFoundError(msg) from None
        spec = importlib.util.spec_from_file_location("evals.runner", runner_path)
        if spec is None or spec.loader is None:
            msg = f"Could not load spec for {runner_path}"
            raise RuntimeError(msg) from None
        mod = importlib.util.module_from_spec(spec)
        sys.modules["evals.runner"] = mod
        spec.loader.exec_module(mod)
        return mod


def _format_response_markdown(resp: FinalCommitteeResponse) -> str:
    verdict = "PASS" if resp.audit.passed else "FAIL"
    weights = resp.memo.recommended_weights
    nodes = " -> ".join(t.node for t in resp.traces)
    lines = [
        f"## Market Risk Committee Output (`{resp.asof_date.isoformat()}`)",
        "",
        f"- **Thread:** `{resp.thread_id}` | **Intent:** `{resp.intent}`",
        f"- **Regime:** `{resp.memo.regime_assessment.value}` | **Action:** `{resp.memo.action}`",
        f"- **Model Tier:** `{resp.model_tier}` ({resp.routing_reason})",
        (
            f"- **Auditor Verdict:** `{verdict}` "
            f"(checked={resp.audit.checked_numbers_count}, "
            f"grounded={resp.audit.grounded_numbers_count}, "
            f"citations={resp.audit.checked_citations_count})"
        ),
        (
            f"- **Fallback / Escalation:** `{resp.fallback_triggered}` / "
            f"`{resp.escalation_required}`"
        ),
        (
            f"- **Cost & Tokens:** `${resp.total_cost_usd:.6f}` | "
            f"`{resp.total_tokens}` tokens"
        ),
        f"- **Traces:** `{nodes}`",
        "",
        "### Recommended Weights",
        "",
        "| Asset | Weight |",
        "| :--- | ---: |",
    ]
    lines.extend(
        f"| `{asset}` | {weights[asset]:.2%} |"
        for asset in ("SPY", "TLT", "GLD", "CASH")
        if asset in weights
    )

    lines.extend(["", "### Executive Summary", "", resp.memo.executive_summary])

    if resp.memo.data_quality_acknowledgement:
        lines.extend(["", "### Data Quality & Governance Acknowledgements", ""])
        lines.extend(f"- {item}" for item in resp.memo.data_quality_acknowledgement)

    if resp.memo.cited_chunk_ids:
        lines.extend(
            ["", f"**Cited Policy Chunks:** `{', '.join(resp.memo.cited_chunk_ids)}`"]
        )

    if resp.audit.violations:
        lines.extend(["", "### Audit Violations", ""])
        lines.extend(
            f"- `[{v.code}]` ({v.severity}): {v.message}" for v in resp.audit.violations
        )

    if resp.editorial_brief is not None:
        lines.extend(
            [
                "",
                "### Institutional Market Research Note",
                "",
                f"**{resp.editorial_brief.headline}**",
                "",
                resp.editorial_brief.market_note,
                "",
                f"_{resp.editorial_brief.risk_disclaimer}_",
            ]
        )

    return "\n".join(lines)


@app.command()
def demo(
    live: Annotated[
        bool,
        typer.Option("--live", help="Use real Gemini API instead of deterministic offline mock."),
    ] = False,
) -> None:
    """Run an end-to-end showcase (crisis, multi-turn follow-up, and correlation breakdown)."""
    base_settings = DeskSettings()
    with tempfile.TemporaryDirectory() as tmpdir:
        settings = base_settings.model_copy(
            update={
                "llm_provider": "gemini" if live else "mock",
                "db_path": Path(tmpdir) / "demo.sqlite",
            }
        )
        quant_service = _build_quant_service(settings)
        try:
            with RegimeDeskApp(settings=settings, quant_service=quant_service) as desk:
                crisis = SCENARIOS["crisis_risk_off"]
                r1 = desk.analyze(
                    asof_date=crisis.asof_date,
                    dataset_profile=crisis.dataset_profile,
                    user_query="Crisis committee review: assess systemic stress and SPY limits.",
                    thread_id="demo-committee",
                )
                typer.echo("=== [1/3] Crisis Risk-Off Review ===")
                typer.echo(_format_response_markdown(r1))

                r2 = desk.analyze(
                    asof_date=crisis.asof_date,
                    dataset_profile=crisis.dataset_profile,
                    user_query="Follow-up: explain why SPY is capped at 15% under active policy.",
                    thread_id="demo-committee",
                )
                typer.echo("\n=== [2/3] Multi-Turn Follow-Up (Same Thread, Cached Quant) ===")
                typer.echo(_format_response_markdown(r2))

                corr = SCENARIOS["corr_break_stress"]
                r3 = desk.analyze(
                    asof_date=corr.asof_date,
                    dataset_profile=corr.dataset_profile,
                    user_query=(
                        "Evaluate duration hedge risk under positive stock-bond correlation."
                    ),
                    thread_id="demo-corr-break",
                )
                typer.echo("\n=== [3/3] Bond-Equity Correlation Breakdown (POL-CORR-001) ===")
                typer.echo(_format_response_markdown(r3))
        except Exception as exc:
            typer.secho(f"Error running demo: {redact_secrets(str(exc), settings)}", err=True)
            raise typer.Exit(code=1) from None


@app.command()
def analyze(  # noqa: PLR0917
    asof: Annotated[str, typer.Option("--asof", help="Point-in-time date YYYY-MM-DD.")],
    query: Annotated[
        str,
        typer.Option("--query", help="Committee or telemetry question."),
    ] = (
        "Provide a complete Market Risk Committee assessment, cross-model diagnostics, "
        "policy limits, and Institutional Market Research Note."
    ),
    profile: Annotated[
        DatasetProfile,
        typer.Option(
            "--profile",
            help="Dataset profile: synthetic|parquet_stale|parquet_corr_break|yahoo.",
        ),
    ] = "synthetic",
    output_format: Annotated[
        OutputFormat,
        typer.Option("--format", help="Output format: committee_memo|research_brief."),
    ] = "committee_memo",
    risk_profile: Annotated[
        RiskProfile,
        typer.Option("--risk-profile", help="Risk profile: conservative|balanced|aggressive."),
    ] = "balanced",
    thread_id: Annotated[
        str | None,
        typer.Option("--thread-id", help="Optional thread ID for multi-turn continuity."),
    ] = None,
    live: Annotated[
        bool,
        typer.Option("--live", help="Use live Gemini API instead of offline mock."),
    ] = False,
    as_json: Annotated[
        bool,
        typer.Option("--json", help="Emit structured JSON response instead of Markdown."),
    ] = False,
) -> None:
    """Analyze market regime and risk policy compliance as of ``--asof``."""
    try:
        asof_date = coerce_asof_date(asof)
    except ValueError as exc:
        typer.secho(f"Invalid --asof date: {exc}", err=True)
        raise typer.Exit(code=2) from None

    base_settings = DeskSettings()
    settings = base_settings.model_copy(
        update={"llm_provider": "gemini" if live else "mock"}
    )
    quant_service = _build_quant_service(settings)
    try:
        with RegimeDeskApp(settings=settings, quant_service=quant_service) as desk:
            resp = desk.analyze(
                asof_date=asof_date,
                dataset_profile=profile,
                user_query=query,
                output_format=output_format,
                risk_profile=risk_profile,
                thread_id=thread_id,
            )
    except Exception as exc:
        typer.secho(f"Analysis failed: {redact_secrets(str(exc), settings)}", err=True)
        raise typer.Exit(code=1) from None

    if as_json:
        typer.echo(resp.model_dump_json(indent=2))
    else:
        typer.echo(_format_response_markdown(resp))


@app.command("eval")
def eval_cmd(
    live: Annotated[
        bool,
        typer.Option("--live/--offline", help="Run live Gemini benchmark or offline benchmark."),
    ] = False,
    output: Annotated[
        Path | None,
        typer.Option("--output", help="Custom JSON output file path."),
    ] = None,
) -> None:
    """Run offline (RAG + Auditor + Contract E2E) or live Gemini benchmark suite."""
    settings = DeskSettings()
    quant_service = _build_quant_service(settings)
    try:
        runner = _load_eval_runner()
        if live:
            report = runner.run_live_eval(
                settings=settings,
                quant_service=quant_service,
                output_path=output,
            )
        else:
            report = runner.run_offline_eval(
                quant_service=quant_service,
                output_path=output,
            )
        typer.echo(runner.render_markdown_summary(report))
    except Exception as exc:
        typer.secho(f"Evaluation failed: {redact_secrets(str(exc), settings)}", err=True)
        raise typer.Exit(code=1) from None


__all__ = ["analyze", "app", "demo", "eval_cmd"]
