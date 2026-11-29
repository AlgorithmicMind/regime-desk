"""Tests for the Typer CLI (``demo``, ``analyze``, ``eval``) and offline eval runner."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

import regime_desk.cli as cli_mod
from regime_desk.quant import RegimeLabService


def _patch_cli_env(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    quant_service: RegimeLabService,
) -> None:
    monkeypatch.setenv("REGIME_DESK_LLM_PROVIDER", "mock")
    monkeypatch.setenv("REGIME_DESK_DB_PATH", str(tmp_path / "cli.sqlite"))
    monkeypatch.setenv("REGIME_DESK_CACHE_DIR", str(quant_service._cache_dir))
    monkeypatch.setenv("REGIME_DESK_FIXTURES_DIR", str(quant_service._fixtures_dir))
    monkeypatch.setattr(cli_mod, "_build_quant_service", lambda _settings: quant_service)


def test_cli_demo_runs_offline_showcase(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    quant_service: RegimeLabService,
) -> None:
    _patch_cli_env(monkeypatch, tmp_path, quant_service)
    runner = CliRunner()
    result = runner.invoke(cli_mod.app, ["demo"])
    assert result.exit_code == 0, result.output
    assert "[1/3] Crisis Risk-Off Review" in result.output
    assert "[2/3] Multi-Turn Follow-Up" in result.output
    assert "[3/3] Bond-Equity Correlation Breakdown" in result.output
    assert "follow_up" in result.output
    assert "POL-CORR-001" in result.output
    assert "PASS" in result.output


def test_cli_analyze_json_research_brief_and_bad_date(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    quant_service: RegimeLabService,
) -> None:
    _patch_cli_env(monkeypatch, tmp_path, quant_service)
    runner = CliRunner()

    res = runner.invoke(
        cli_mod.app,
        [
            "analyze",
            "--asof",
            "2018-02-08",
            "--query",
            "Produce an Institutional Market Research Note on BULL_TREND.",
            "--format",
            "research_brief",
            "--json",
        ],
    )
    assert res.exit_code == 0, res.output
    payload = json.loads(res.stdout)
    assert payload["audit"]["passed"] is True
    assert payload["memo"]["regime_assessment"] == "BULL_TREND"
    assert payload["editorial_brief"] is not None

    bad = runner.invoke(
        cli_mod.app,
        ["analyze", "--asof", "not-a-date", "--query", "Check regime."],
    )
    assert bad.exit_code == 2


def test_cli_eval_offline_reports_real_metrics(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    quant_service: RegimeLabService,
) -> None:
    _patch_cli_env(monkeypatch, tmp_path, quant_service)
    out_file = tmp_path / "offline_report.json"
    runner = CliRunner()

    res = runner.invoke(
        cli_mod.app,
        ["eval", "--offline", "--output", str(out_file)],
    )
    assert res.exit_code == 0, res.output
    assert out_file.is_file()

    report = json.loads(out_file.read_text(encoding="utf-8"))
    assert report["mode"] == "offline"

    rag = report["rag"]
    for mode in ("bm25", "vector", "hybrid"):
        assert rag[mode]["pit_leakage_rate"] == 0.0
    assert rag["hybrid"]["recall_at_3"] >= 0.9
    assert rag["hybrid"]["abstention_accuracy"] == 1.0

    aud = report["auditor"]
    assert aud["hallucination_catch_rate"] == 1.0
    assert aud["false_positive_audit_rate"] == 0.0
    assert aud["self_repair_recovery_rate"] == 1.0
    assert aud["safe_fallback_activation_rate"] == 1.0

    e2e = report["e2e_contracts"]
    assert "ScriptedMockLLM" in e2e["provider"]
    assert e2e["contract_pass_rate"] == 1.0
    assert e2e["routing_accuracy"] == 1.0
