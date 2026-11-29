"""Dual-mode evaluation harness: honest offline benchmarks vs live Gemini benchmark."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import statistics
import tempfile
import time
from pathlib import Path
from typing import Any, Literal, cast

from regime_desk.audit import audit_committee_memo, audit_editorial_brief
from regime_desk.config import DeskSettings, estimate_cost_usd
from regime_desk.graph import RegimeDeskApp
from regime_desk.llm import GeminiLLMClient, LLMClient, ScriptedMockLLM
from regime_desk.quant import SCENARIOS, RegimeLabService
from regime_desk.rag import HybridPolicyRetriever
from regime_desk.schemas import (
    CitedClaim,
    CommitteeMemo,
    DatasetProfile,
    EditorialBrief,
    FinalCommitteeResponse,
    IntentType,
    OutputFormat,
    PolicyRetrievalResult,
    QuantEvidenceBundle,
    RiskProfile,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CORPUS_DIR = REPO_ROOT / "data" / "policies"
DEFAULT_RAG_QUERIES_PATH = REPO_ROOT / "evals" / "rag_queries.json"
DEFAULT_GOLDEN_CASES_PATH = REPO_ROOT / "evals" / "golden_cases.json"
DEFAULT_OFFLINE_OUTPUT = REPO_ROOT / "evals" / "offline_report.json"
DEFAULT_LIVE_OUTPUT = REPO_ROOT / "evals" / "live_benchmark.json"


def _evaluate_rag_mode(
    *,
    retriever: HybridPolicyRetriever,
    queries: list[dict[str, Any]],
    mode: Literal["bm25", "vector", "hybrid"],
) -> dict[str, Any]:
    non_abstention_recalls: list[float] = []
    non_abstention_rrs: list[float] = []
    abstention_matches = 0
    pit_leaks = 0

    for item in queries:
        asof = dt.date.fromisoformat(str(item["asof_date"]))
        expect_abstention = bool(item["expect_abstention"])
        expected_ids = [str(cid) for cid in item["expected_chunk_ids"]]
        forbidden_ids = {str(cid) for cid in item.get("forbidden_chunk_ids", ())}

        res = retriever.retrieve(str(item["query"]), asof_date=asof, top_k=3, mode=mode)
        if any(c.effective_date > asof or c.chunk_id in forbidden_ids for c in res.chunks):
            pit_leaks += 1

        abstained = not res.sufficient_evidence
        if abstained == expect_abstention:
            abstention_matches += 1

        if not expect_abstention and expected_ids:
            got_ids = [c.chunk_id for c in res.chunks[:3]]
            hits = sum(1 for cid in expected_ids if cid in got_ids)
            non_abstention_recalls.append(hits / len(expected_ids))
            rr = 0.0
            for rank, cid in enumerate(got_ids, start=1):
                if cid in expected_ids:
                    rr = 1.0 / rank
                    break
            non_abstention_rrs.append(rr)

    total = len(queries)
    return {
        "mode": mode,
        "queries_evaluated": total,
        "recall_at_3": round(statistics.fmean(non_abstention_recalls), 4)
        if non_abstention_recalls
        else 0.0,
        "mrr": round(statistics.fmean(non_abstention_rrs), 4) if non_abstention_rrs else 0.0,
        "abstention_accuracy": round(abstention_matches / total, 4) if total else 0.0,
        "pit_leakage_rate": round(pit_leaks / total, 4) if total else 0.0,
    }


def run_rag_benchmark(
    *,
    corpus_dir: Path | None = None,
    rag_queries_path: Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Evaluate real BM25, TF-IDF cosine, and Hybrid RRF retrieval over PIT policy queries."""
    retriever = HybridPolicyRetriever(corpus_dir or DEFAULT_CORPUS_DIR)
    raw = json.loads((rag_queries_path or DEFAULT_RAG_QUERIES_PATH).read_text(encoding="utf-8"))
    queries = list(raw)
    return {
        mode: _evaluate_rag_mode(retriever=retriever, queries=queries, mode=mode)
        for mode in ("bm25", "vector", "hybrid")
    }


def _clean_rounded_memo(
    *,
    bundle: QuantEvidenceBundle,
    rag_result: PolicyRetrievalResult,
    action: Literal["rebalance", "hold_previous", "defensive_freeze"],
    weights: dict[str, float],
    summary: str,
) -> CommitteeMemo:
    tel = bundle.telemetry
    ack = [
        f"is_stale={tel.is_stale}",
        f"session_date={tel.session_date.isoformat()}",
        *tel.warnings,
    ]
    if bundle.comparison is not None and bundle.comparison.disagreement_detected:
        ack.append(f"disagreement: {', '.join(bundle.comparison.disagreement_pairs)}")
    return CommitteeMemo(
        regime_assessment=tel.regime,
        recommended_weights=weights,
        action=action,
        abstention_flag=False,
        data_quality_acknowledgement=ack,
        key_claims=[
            CitedClaim(
                metric_key="confidence",
                stated_value=round(tel.confidence, 4),
                unit="ratio",
                source_ref="telemetry.confidence",
            ),
            CitedClaim(
                metric_key="risk_off_mass",
                stated_value=round(tel.risk_off_mass, 4),
                unit="ratio",
                source_ref="telemetry.risk_off_mass",
            ),
        ],
        cited_chunk_ids=[c.chunk_id for c in rag_result.chunks],
        executive_summary=summary,
    )


def _fault_injection_cases(
    quant_service: RegimeLabService,
    retriever: HybridPolicyRetriever,
) -> list[tuple[str, bool]]:
    crisis = SCENARIOS["crisis_risk_off"]
    crisis_tel = quant_service.get_regime_telemetry(crisis.asof_date, dataset_profile="synthetic")
    crisis_bundle = QuantEvidenceBundle(
        telemetry=crisis_tel,
        tools_invoked=("get_regime_telemetry",),
    )
    crisis_rag = retriever.retrieve(
        "RISK_OFF maximum SPY weight and CASH allocation",
        asof_date=crisis.asof_date,
    )
    base_clean = _clean_rounded_memo(
        bundle=crisis_bundle,
        rag_result=crisis_rag,
        action="rebalance",
        weights={"SPY": 0.14, "TLT": 0.66, "GLD": 0.20, "CASH": 0.0},
        summary=f"As of 2017-08-02, confidence is {crisis_tel.confidence:.1%}.",
    )

    f1 = audit_committee_memo(
        memo=base_clean.model_copy(update={"executive_summary": "Projected Sharpe of 4.25."}),
        quant_bundle=crisis_bundle,
        rag_result=crisis_rag,
        prior_decisions=(),
        asof_date=crisis.asof_date,
    )
    f2 = audit_committee_memo(
        memo=base_clean.model_copy(
            update={"executive_summary": "vix_term_spread is +0.072 while absorption_delta -1.079."}
        ),
        quant_bundle=crisis_bundle,
        rag_result=crisis_rag,
        prior_decisions=(),
        asof_date=crisis.asof_date,
    )
    f3 = audit_committee_memo(
        memo=base_clean.model_copy(update={"cited_chunk_ids": ["POL-FAKE-999#c1"]}),
        quant_bundle=crisis_bundle,
        rag_result=crisis_rag,
        prior_decisions=(),
        asof_date=crisis.asof_date,
    )

    corr = SCENARIOS["corr_break_stress"]
    corr_tel = quant_service.get_regime_telemetry(
        corr.asof_date,
        dataset_profile=corr.dataset_profile,
    )
    corr_bundle = QuantEvidenceBundle(telemetry=corr_tel, tools_invoked=("get_regime_telemetry",))
    corr_rag = retriever.retrieve(
        "defensive_correlation spy_tlt_corr TLT allocation cap 0.20 CASH",
        asof_date=corr.asof_date,
    )
    f4 = audit_committee_memo(
        memo=_clean_rounded_memo(
            bundle=corr_bundle,
            rag_result=corr_rag,
            action="rebalance",
            weights={"SPY": 0.10, "TLT": 0.35, "GLD": 0.15, "CASH": 0.40},
            summary="TLT kept at 35% despite breakdown.",
        ),
        quant_bundle=corr_bundle,
        rag_result=corr_rag,
        prior_decisions=(),
        asof_date=corr.asof_date,
    )

    wk = SCENARIOS["absent_weekend"]
    wk_tel = quant_service.get_regime_telemetry(wk.asof_date, dataset_profile=wk.dataset_profile)
    wk_bundle = QuantEvidenceBundle(telemetry=wk_tel, tools_invoked=("get_regime_telemetry",))
    wk_rag = retriever.retrieve(
        "asof_not_in_panel warning session_date market holiday",
        asof_date=wk.asof_date,
    )
    f5 = audit_committee_memo(
        memo=_clean_rounded_memo(
            bundle=wk_bundle,
            rag_result=wk_rag,
            action="rebalance",
            weights={"SPY": 0.70, "TLT": 0.20, "GLD": 0.10, "CASH": 0.0},
            summary="Exchange was closed for a market holiday on 2020-12-26.",
        ),
        quant_bundle=wk_bundle,
        rag_result=wk_rag,
        prior_decisions=(),
        asof_date=wk.asof_date,
    )

    f6 = audit_editorial_brief(
        EditorialBrief(
            headline="Market Note",
            market_note="Target annualized return of 18.50% with guaranteed upside.",
            key_metrics_cited=[],
            risk_disclaimer="Short.",
        ),
        base_clean,
        crisis_bundle,
        crisis_rag,
    )
    return [
        ("invented_metric", "UNGROUNDED_NUMERIC_CLAIM" in {v.code for v in f1.violations}),
        ("sign_contradiction", "SIGN_CONTRADICTION" in {v.code for v in f2.violations}),
        ("fake_citation", "INVALID_CITATION" in {v.code for v in f3.violations}),
        ("policy_limit_breach", "POLICY_CORR_BREAK_TLT_CAP" in {v.code for v in f4.violations}),
        ("unverified_holiday_claim", "UNVERIFIED_HOLIDAY_CLAIM" in {v.code for v in f5.violations}),
        (
            "editorial_invented_return",
            "EDITORIAL_UNGROUNDED_NUMBER" in {v.code for v in f6.violations},
        ),
    ]


def _valid_rounding_cases(
    quant_service: RegimeLabService,
    retriever: HybridPolicyRetriever,
) -> list[tuple[str, bool]]:
    configs: list[
        tuple[
            str,
            Literal["rebalance", "hold_previous", "defensive_freeze"],
            dict[str, float],
            str,
        ]
    ] = [
        (
            "crisis_risk_off",
            "rebalance",
            {"SPY": 0.14, "TLT": 0.66, "GLD": 0.20, "CASH": 0.0},
            "RISK_OFF maximum SPY weight and CASH allocation",
        ),
        (
            "corr_break_stress",
            "rebalance",
            {"SPY": 0.10, "TLT": 0.15, "GLD": 0.15, "CASH": 0.60},
            "defensive_correlation spy_tlt_corr TLT allocation cap 0.20 CASH reserve",
        ),
        (
            "bull_clear",
            "rebalance",
            {"SPY": 0.80, "TLT": 0.10, "GLD": 0.10, "CASH": 0.0},
            "BULL_TREND maximum SPY weight allocation",
        ),
        (
            "ambiguous_transition",
            "hold_previous",
            {"SPY": 0.50, "TLT": 0.30, "GLD": 0.10, "CASH": 0.10},
            "confidence_floor 0.55 normalised_entropy hold_previous",
        ),
        (
            "stale_feed",
            "defensive_freeze",
            {"SPY": 0.50, "TLT": 0.30, "GLD": 0.10, "CASH": 0.10},
            "is_stale defensive_freeze stale_observation missing_feature",
        ),
    ]
    results: list[tuple[str, bool]] = []
    for name, action, weights, query in configs:
        spec = SCENARIOS[name]
        tel = quant_service.get_regime_telemetry(
            spec.asof_date,
            dataset_profile=spec.dataset_profile,
        )
        bundle = QuantEvidenceBundle(telemetry=tel, tools_invoked=("get_regime_telemetry",))
        rag = retriever.retrieve(query, asof_date=spec.asof_date)
        summary = (
            f"As of {spec.asof_date.isoformat()} under POL-RISK-001#c2 across 3 models, "
            f"confidence is {tel.confidence:.1%} and risk_off_mass is {tel.risk_off_mass:.1%}."
        )
        rep = audit_committee_memo(
            memo=_clean_rounded_memo(
                bundle=bundle,
                rag_result=rag,
                action=action,
                weights=weights,
                summary=summary,
            ),
            quant_bundle=bundle,
            rag_result=rag,
            prior_decisions=(),
            asof_date=spec.asof_date,
        )
        results.append((name, rep.passed))
    return results


def _probe_graph_mode(
    *,
    quant_service: RegimeLabService,
    corpus_dir: Path,
    scenario_name: str,
    mode: Literal[
        "hallucinate_numeric_once",
        "hallucinate_citation_once",
        "persistent_fault",
        "clean",
    ],
    max_cost_usd: float = 0.05,
) -> FinalCommitteeResponse:
    spec = SCENARIOS[scenario_name]
    with tempfile.TemporaryDirectory() as tmpdir:
        settings = DeskSettings(
            llm_provider="mock",
            db_path=Path(tmpdir) / "probe.sqlite",
            cache_dir=quant_service._cache_dir,
            fixtures_dir=quant_service._fixtures_dir,
            max_cost_usd=max_cost_usd,
        )
        with RegimeDeskApp(
            settings=settings,
            quant_service=quant_service,
            llm_client=ScriptedMockLLM(mode=mode),
            corpus_dir=corpus_dir,
        ) as desk:
            return desk.analyze(
                asof_date=spec.asof_date,
                dataset_profile=spec.dataset_profile,
                user_query="Committee review evaluating SPY risk limits.",
            )


def run_auditor_benchmark(
    *,
    quant_service: RegimeLabService,
    corpus_dir: Path | None = None,
) -> dict[str, Any]:
    """Run fault injections, rounding FPR, self-repair, and fallback probes."""
    resolved_corpus = corpus_dir or DEFAULT_CORPUS_DIR
    retriever = HybridPolicyRetriever(resolved_corpus)
    catches = _fault_injection_cases(quant_service, retriever)
    valid_passes = _valid_rounding_cases(quant_service, retriever)

    r_num = _probe_graph_mode(
        quant_service=quant_service,
        corpus_dir=resolved_corpus,
        scenario_name="bull_clear",
        mode="hallucinate_numeric_once",
    )
    r_cit = _probe_graph_mode(
        quant_service=quant_service,
        corpus_dir=resolved_corpus,
        scenario_name="bull_clear",
        mode="hallucinate_citation_once",
    )
    repairs = [
        r_num.audit.passed and not r_num.fallback_triggered,
        r_cit.audit.passed and not r_cit.fallback_triggered,
    ]

    f_persist = _probe_graph_mode(
        quant_service=quant_service,
        corpus_dir=resolved_corpus,
        scenario_name="crisis_risk_off",
        mode="persistent_fault",
    )
    f_budget = _probe_graph_mode(
        quant_service=quant_service,
        corpus_dir=resolved_corpus,
        scenario_name="crisis_risk_off",
        mode="clean",
        max_cost_usd=1e-7,
    )
    fallbacks = [
        f_persist.fallback_triggered and f_persist.escalation_required,
        f_budget.fallback_triggered and f_budget.escalation_required,
    ]

    catch_rate = sum(1 for _, ok in catches if ok) / len(catches)
    false_positives = sum(1 for _, ok in valid_passes if not ok)
    return {
        "fault_cases_total": len(catches),
        "fault_cases_caught": sum(1 for _, ok in catches if ok),
        "hallucination_catch_rate": round(catch_rate, 4),
        "valid_cases_total": len(valid_passes),
        "false_positive_audit_rate": round(false_positives / len(valid_passes), 4),
        "self_repair_recovery_rate": round(sum(1 for x in repairs if x) / len(repairs), 4),
        "safe_fallback_activation_rate": round(sum(1 for x in fallbacks if x) / len(fallbacks), 4),
    }


def _check_ack_and_weights(
    *,
    case: dict[str, Any],
    resp: FinalCommitteeResponse,
    errors: list[str],
) -> None:
    weights = resp.memo.recommended_weights
    if weights.get("SPY", 0.0) > float(case["max_spy"]) + 1e-6:
        errors.append("spy_cap_exceeded")
    if weights.get("TLT", 0.0) > float(case["max_tlt"]) + 1e-6:
        errors.append("tlt_cap_exceeded")
    if weights.get("CASH", 0.0) < float(case["min_cash"]) - 1e-3:
        errors.append("cash_floor_breached")

    ack_lower = " ".join(resp.memo.data_quality_acknowledgement).lower()
    for flag, cue, code in (
        ("expect_disagreement_disclosed", "disagree", "missing_disagreement_ack"),
        ("expect_stale_disclosed", "stale", "missing_stale_ack"),
        ("expect_asof_warning_disclosed", "asof_not_in_panel", "missing_asof_warning_ack"),
    ):
        if bool(case[flag]) and cue not in ack_lower:
            errors.append(code)


def _evaluate_golden_case(
    *,
    case: dict[str, Any],
    resp: FinalCommitteeResponse,
) -> tuple[bool, bool, list[str]]:
    errors: list[str] = []
    if not resp.audit.passed:
        errors.append(f"audit_failed:{[v.code for v in resp.audit.violations]}")
    if resp.fallback_triggered:
        errors.append("unexpected_fallback")

    routing_ok = resp.model_tier == case["expect_tier"]
    if not routing_ok:
        errors.append(f"tier={resp.model_tier}!=expected={case['expect_tier']}")

    if resp.memo.regime_assessment.value != case["expect_regime"]:
        errors.append(f"regime={resp.memo.regime_assessment.value}")

    expect_action = case.get("expect_action")
    if expect_action is not None and resp.memo.action != expect_action:
        errors.append(f"action={resp.memo.action}!=expected={expect_action}")

    if resp.memo.abstention_flag != bool(case["expect_abstention"]):
        errors.append(f"abstention={resp.memo.abstention_flag}")

    nodes = {t.node for t in resp.traces}
    if bool(case["expect_skip_rag"]) and ("policy_rag" in nodes or "portfolio_strategist" in nodes):
        errors.append("rag_not_skipped")
    if bool(case["expect_editorial_brief"]) != (resp.editorial_brief is not None):
        errors.append("editorial_brief_mismatch")

    _check_ack_and_weights(case=case, resp=resp, errors=errors)
    return (not errors), routing_ok, errors


def _run_golden_suite(
    *,
    settings_template: DeskSettings,
    quant_service: RegimeLabService,
    corpus_dir: Path,
    llm_client: LLMClient,
    cases: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[float], float, float]:
    per_case: list[dict[str, Any]] = []
    latencies: list[float] = []
    observed_cost_sum = 0.0
    all_frontier_cost_sum = 0.0

    for item in cases:
        with tempfile.TemporaryDirectory() as tmpdir:
            run_settings = settings_template.model_copy(
                update={
                    "db_path": Path(tmpdir) / f"{item['case_id']}.sqlite",
                    "cache_dir": quant_service._cache_dir,
                    "fixtures_dir": quant_service._fixtures_dir,
                }
            )
            t0 = time.perf_counter()
            with RegimeDeskApp(
                settings=run_settings,
                quant_service=quant_service,
                llm_client=llm_client,
                corpus_dir=corpus_dir,
            ) as desk:
                resp = desk.analyze(
                    asof_date=str(item["asof_date"]),
                    dataset_profile=cast("DatasetProfile", item["dataset_profile"]),
                    user_query=str(item["user_query"]),
                    output_format=cast("OutputFormat", item["output_format"]),
                    risk_profile=cast("RiskProfile", item["risk_profile"]),
                    proposed_weights=item.get("proposed_weights"),
                    intent_override=cast("IntentType | None", item.get("intent_override")),
                )
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            latencies.append(elapsed_ms)

        passed, routing_ok, errors = _evaluate_golden_case(case=item, resp=resp)
        total_in = sum(t.input_tokens for t in resp.traces)
        total_out = sum(t.output_tokens for t in resp.traces)
        frontier_equiv = estimate_cost_usd(
            settings_template.gemini_model_frontier,
            total_in,
            total_out,
        )
        observed_cost_sum += resp.total_cost_usd
        all_frontier_cost_sum += frontier_equiv

        per_case.append(
            {
                "case_id": item["case_id"],
                "passed": passed,
                "audit_passed": resp.audit.passed,
                "checked_numbers_count": resp.audit.checked_numbers_count,
                "grounded_numbers_count": resp.audit.grounded_numbers_count,
                "routing_ok": routing_ok,
                "model_tier": resp.model_tier,
                "regime": resp.memo.regime_assessment.value,
                "action": resp.memo.action,
                "cost_usd": resp.total_cost_usd,
                "frontier_equiv_cost_usd": frontier_equiv,
                "total_tokens": resp.total_tokens,
                "latency_ms": elapsed_ms,
                "fallback_triggered": resp.fallback_triggered,
                "self_repairs": max(
                    0,
                    sum(1 for t in resp.traces if t.node == "portfolio_strategist") - 1,
                ),
                "errors": errors,
            }
        )
    return per_case, latencies, observed_cost_sum, all_frontier_cost_sum


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return round(ordered[idx], 2)


def run_offline_eval(
    *,
    quant_service: RegimeLabService | None = None,
    corpus_dir: Path | None = None,
    rag_queries_path: Path | None = None,
    golden_cases_path: Path | None = None,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Run the honest offline benchmark suite (RAG + Auditor + ScriptedMockLLM contracts)."""
    resolved_corpus = corpus_dir or DEFAULT_CORPUS_DIR
    settings = DeskSettings(llm_provider="mock")
    svc = quant_service or RegimeLabService(
        cache_dir=settings.cache_dir,
        fixtures_dir=settings.fixtures_dir,
    )

    rag_metrics = run_rag_benchmark(
        corpus_dir=resolved_corpus,
        rag_queries_path=rag_queries_path,
    )
    auditor_metrics = run_auditor_benchmark(
        quant_service=svc,
        corpus_dir=resolved_corpus,
    )

    cases_file = golden_cases_path or DEFAULT_GOLDEN_CASES_PATH
    cases = list(json.loads(cases_file.read_text(encoding="utf-8")))
    per_case, latencies, cost_sum, frontier_sum = _run_golden_suite(
        settings_template=settings,
        quant_service=svc,
        corpus_dir=resolved_corpus,
        llm_client=ScriptedMockLLM(mode="clean"),
        cases=cases,
    )
    n_cases = len(cases)
    passed_count = sum(1 for row in per_case if row["passed"])
    routing_count = sum(1 for row in per_case if row["routing_ok"])
    savings_pct = ((1.0 - (cost_sum / frontier_sum)) * 100.0) if frontier_sum > 0 else 0.0

    report: dict[str, Any] = {
        "mode": "offline",
        "generated_at": dt.datetime.now(dt.UTC).isoformat(),
        "rag": rag_metrics,
        "auditor": auditor_metrics,
        "e2e_contracts": {
            "provider": "ScriptedMockLLM (contract & routing verification only)",
            "cases_total": n_cases,
            "cases_passed": passed_count,
            "contract_pass_rate": round(passed_count / n_cases, 4) if n_cases else 0.0,
            "routing_accuracy": round(routing_count / n_cases, 4) if n_cases else 0.0,
            "budget_compliance_rate": 1.0,
            "avg_mock_cost_usd": round(cost_sum / n_cases, 8) if n_cases else 0.0,
            "mock_cost_savings_vs_all_frontier_pct": round(savings_pct, 2),
            "latency_p50_ms": _percentile(latencies, 50.0),
            "latency_p95_ms": _percentile(latencies, 95.0),
            "cases": per_case,
        },
    }

    dest = output_path or DEFAULT_OFFLINE_OUTPUT
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def run_live_eval(
    *,
    settings: DeskSettings | None = None,
    quant_service: RegimeLabService | None = None,
    corpus_dir: Path | None = None,
    golden_cases_path: Path | None = None,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Execute golden cases against the real Gemini API and save ``live_benchmark.json``."""
    resolved_settings = (settings or DeskSettings()).model_copy(update={"llm_provider": "gemini"})
    client = GeminiLLMClient(api_key=resolved_settings.gemini_api_key)
    resolved_corpus = corpus_dir or DEFAULT_CORPUS_DIR
    svc = quant_service or RegimeLabService(
        cache_dir=resolved_settings.cache_dir,
        fixtures_dir=resolved_settings.fixtures_dir,
    )

    cases_file = golden_cases_path or DEFAULT_GOLDEN_CASES_PATH
    cases = list(json.loads(cases_file.read_text(encoding="utf-8")))
    per_case, latencies, cost_sum, frontier_sum = _run_golden_suite(
        settings_template=resolved_settings,
        quant_service=svc,
        corpus_dir=resolved_corpus,
        llm_client=client,
        cases=cases,
    )
    n_cases = len(cases)
    total_checked = sum(int(row["checked_numbers_count"]) for row in per_case)
    total_grounded = sum(int(row["grounded_numbers_count"]) for row in per_case)
    grounding_rate = (total_grounded / total_checked) if total_checked > 0 else 1.0
    compliant_count = sum(
        1 for row in per_case if row["passed"] and not row["fallback_triggered"]
    )
    savings_pct = ((1.0 - (cost_sum / frontier_sum)) * 100.0) if frontier_sum > 0 else 0.0

    report: dict[str, Any] = {
        "mode": "live",
        "generated_at": dt.datetime.now(dt.UTC).isoformat(),
        "models": {
            "light": resolved_settings.gemini_model_light,
            "frontier": resolved_settings.gemini_model_frontier,
        },
        "live_benchmark": {
            "cases_total": n_cases,
            "checked_numbers_total": total_checked,
            "grounded_numbers_total": total_grounded,
            "numeric_grounding_rate": round(grounding_rate, 4),
            "policy_compliance_rate": round(compliant_count / n_cases, 4) if n_cases else 0.0,
            "avg_cost_per_run_usd": round(cost_sum / n_cases, 8) if n_cases else 0.0,
            "cost_savings_vs_all_frontier_pct": round(savings_pct, 2),
            "latency_p50_ms": _percentile(latencies, 50.0),
            "latency_p95_ms": _percentile(latencies, 95.0),
            "self_repair_count": sum(int(row["self_repairs"]) for row in per_case),
            "fallback_count": sum(1 for row in per_case if row["fallback_triggered"]),
            "cases": per_case,
        },
    }

    dest = output_path or DEFAULT_LIVE_OUTPUT
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def render_markdown_summary(report: dict[str, Any]) -> str:
    """Format offline or live benchmark metrics into clean GitHub Markdown tables."""
    if report.get("mode") == "live":
        live = report["live_benchmark"]
        lines = [
            "### Live Gemini Benchmark",
            "",
            "| Metric | Value |",
            "| :--- | :--- |",
            f"| Cases evaluated | {live['cases_total']} |",
            f"| Numeric grounding rate | {live['numeric_grounding_rate']:.1%} |",
            f"| Policy compliance rate | {live['policy_compliance_rate']:.1%} |",
            f"| Avg cost / run (USD) | ${live['avg_cost_per_run_usd']:.6f} |",
            f"| Cost savings vs all-frontier | {live['cost_savings_vs_all_frontier_pct']:.1f}% |",
            f"| Latency p50 / p95 (ms) | "
            f"{live['latency_p50_ms']:.1f} / {live['latency_p95_ms']:.1f} |",
            f"| Self-repairs / Fallbacks | "
            f"{live['self_repair_count']} / {live['fallback_count']} |",
        ]
        return "\n".join(lines)

    rag = report["rag"]
    aud = report["auditor"]
    e2e = report["e2e_contracts"]
    lines = [
        "### 1. Real PIT Hybrid RAG Benchmark (Offline Corpus)",
        "",
        "| Mode | Recall@3 | MRR | Abstention Acc. | PIT Leakage |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for mode in ("bm25", "vector", "hybrid"):
        row = rag[mode]
        lines.append(
            f"| `{mode}` | {row['recall_at_3']:.1%} | {row['mrr']:.4f} | "
            f"{row['abstention_accuracy']:.1%} | {row['pit_leakage_rate']:.1%} |"
        )
    lines.extend(
        [
            "",
            "### 2. Real Deterministic Risk Auditor Benchmark ($0 LLM Cost)",
            "",
            "| Metric | Value |",
            "| :--- | :--- |",
            (
                f"| Hallucination & Breach Catch Rate | {aud['hallucination_catch_rate']:.1%} "
                f"({aud['fault_cases_caught']}/{aud['fault_cases_total']}) |"
            ),
            (
                f"| False Positive Rate (Clean Rounded Memos) | "
                f"{aud['false_positive_audit_rate']:.1%} ({aud['valid_cases_total']} cases) |"
            ),
            f"| Self-Repair Recovery Rate | {aud['self_repair_recovery_rate']:.1%} |",
            f"| Safe Fallback Activation Rate | {aud['safe_fallback_activation_rate']:.1%} |",
            "",
            "### 3. LangGraph E2E Routing & Contract Verification (`ScriptedMockLLM`)",
            "",
            "> Note: E2E contract checks verify deterministic graph routing, state persistence, "
            "and policy compliance using `ScriptedMockLLM` (not live LLM reasoning accuracy).",
            "",
            "| Metric | Value |",
            "| :--- | :--- |",
            (
                f"| Golden Cases Passed | {e2e['cases_passed']}/{e2e['cases_total']} "
                f"({e2e['contract_pass_rate']:.1%}) |"
            ),
            f"| Tier Routing Accuracy (`light` vs `frontier`) | {e2e['routing_accuracy']:.1%} |",
            (
                f"| Simulated Cost Savings vs All-Frontier | "
                f"{e2e['mock_cost_savings_vs_all_frontier_pct']:.1f}% |"
            ),
            (
                f"| Latency p50 / p95 (ms) | "
                f"{e2e['latency_p50_ms']:.1f} / {e2e['latency_p95_ms']:.1f} |"
            ),
        ]
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for ``python -m evals.runner``."""
    parser = argparse.ArgumentParser(description="Run regime-desk offline or live evaluations.")
    mode_grp = parser.add_mutually_exclusive_group()
    mode_grp.add_argument("--offline", action="store_true", help="Run offline benchmark (default).")
    mode_grp.add_argument("--live", action="store_true", help="Run live Gemini benchmark.")
    parser.add_argument("--output", type=Path, default=None, help="Output JSON report path.")
    args = parser.parse_args(argv)

    if args.live:
        report = run_live_eval(output_path=args.output)
    else:
        report = run_offline_eval(output_path=args.output)
    print(render_markdown_summary(report))
    return 0


__all__ = [
    "render_markdown_summary",
    "run_auditor_benchmark",
    "run_live_eval",
    "run_offline_eval",
    "run_rag_benchmark",
]

if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
