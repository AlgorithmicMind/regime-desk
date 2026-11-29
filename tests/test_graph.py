"""Offline end-to-end tests for the 8-node LangGraph workflow and SqliteSaver memory."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

from regimelab.models.types import MarketRegime

from regime_desk.config import DeskSettings
from regime_desk.graph import RegimeDeskApp
from regime_desk.llm import ScriptedMockLLM
from regime_desk.quant import SCENARIOS, RegimeLabService


def _make_app(
    tmp_path: Path,
    quant_service: RegimeLabService,
    policy_corpus_dir: Path,
    *,
    mode: str = "clean",
    max_retries: int = 2,
    max_cost_usd: float = 0.05,
) -> RegimeDeskApp:
    settings = DeskSettings(
        llm_provider="mock",
        db_path=tmp_path / "desk.sqlite",
        cache_dir=quant_service._cache_dir,
        fixtures_dir=quant_service._fixtures_dir,
        max_retries=max_retries,
        max_cost_usd=max_cost_usd,
    )
    return RegimeDeskApp(
        settings=settings,
        quant_service=quant_service,
        llm_client=ScriptedMockLLM(mode=mode),  # type: ignore[arg-type]
        corpus_dir=policy_corpus_dir,
    )


def test_graph_happy_path_routing_light_vs_frontier(
    tmp_path: Path,
    quant_service: RegimeLabService,
    policy_corpus_dir: Path,
) -> None:
    bull = SCENARIOS["bull_clear"]
    crisis = SCENARIOS["crisis_risk_off"]
    with _make_app(tmp_path, quant_service, policy_corpus_dir) as app:
        bull_res = app.analyze(
            asof_date=bull.asof_date,
            dataset_profile=bull.dataset_profile,
            user_query="Committee review for SPY allocation stance.",
            thread_id="t-bull",
        )
        assert bull_res.audit.passed is True
        assert bull_res.model_tier == "light"
        assert bull_res.editorial_brief is None
        bull_nodes = [t.node for t in bull_res.traces]
        assert "editorial_brief_agent" not in bull_nodes
        assert bull_nodes == [
            "supervisor_router",
            "quant_analyst",
            "policy_rag",
            "portfolio_strategist",
            "risk_auditor",
            "commit_and_finalize",
        ]

        crisis_res = app.analyze(
            asof_date=crisis.asof_date,
            dataset_profile=crisis.dataset_profile,
            user_query="Committee review during systemic market stress.",
            thread_id="t-crisis",
        )
        assert crisis_res.audit.passed is True
        assert crisis_res.model_tier == "frontier"
        assert crisis_res.memo.regime_assessment == MarketRegime.RISK_OFF
        assert crisis_res.memo.recommended_weights["SPY"] <= 0.15


def test_graph_telemetry_only_skips_rag_and_strategist(
    tmp_path: Path,
    quant_service: RegimeLabService,
    policy_corpus_dir: Path,
) -> None:
    bull = SCENARIOS["bull_clear"]
    with _make_app(tmp_path, quant_service, policy_corpus_dir, mode="low_cost_telemetry") as app:
        tel_res = app.analyze(
            asof_date=bull.asof_date,
            user_query="Telemetry only check for today's regime status.",
            thread_id="t-tel",
        )
        assert tel_res.intent == "telemetry_only"
        assert tel_res.audit.passed is True
        assert [t.node for t in tel_res.traces] == [
            "supervisor_router",
            "quant_analyst",
            "commit_and_finalize",
        ]

    with _make_app(tmp_path / "full", quant_service, policy_corpus_dir, mode="clean") as full_app:
        full_res = full_app.analyze(
            asof_date=bull.asof_date,
            user_query="Full committee review for SPY risk allocation.",
            thread_id="t-full",
        )
        assert tel_res.total_cost_usd < full_res.total_cost_usd


def test_graph_self_repair_on_numeric_and_citation_hallucination(
    tmp_path: Path,
    quant_service: RegimeLabService,
    policy_corpus_dir: Path,
) -> None:
    spec = SCENARIOS["bull_clear"]

    with _make_app(
        tmp_path / "num",
        quant_service,
        policy_corpus_dir,
        mode="hallucinate_numeric_once",
    ) as num_app:
        num_res = num_app.analyze(
            asof_date=spec.asof_date,
            user_query="Committee review for SPY exposure limits.",
            thread_id="t-num-repair",
        )
        assert num_res.audit.passed is True
        assert num_res.fallback_triggered is False
        assert sum(1 for t in num_res.traces if t.node == "portfolio_strategist") == 2

    with _make_app(
        tmp_path / "cit",
        quant_service,
        policy_corpus_dir,
        mode="hallucinate_citation_once",
    ) as cit_app:
        cit_res = cit_app.analyze(
            asof_date=spec.asof_date,
            user_query="Committee review for SPY exposure limits.",
            thread_id="t-cit-repair",
        )
        assert cit_res.audit.passed is True
        assert cit_res.fallback_triggered is False
        assert sum(1 for t in cit_res.traces if t.node == "portfolio_strategist") == 2


def test_graph_persistent_fault_and_budget_exhausted_trigger_safe_fallback(
    tmp_path: Path,
    quant_service: RegimeLabService,
    policy_corpus_dir: Path,
) -> None:
    crisis = SCENARIOS["crisis_risk_off"]

    with _make_app(
        tmp_path / "fault",
        quant_service,
        policy_corpus_dir,
        mode="persistent_fault",
        max_retries=2,
    ) as fault_app:
        fault_res = fault_app.analyze(
            asof_date=crisis.asof_date,
            user_query="Committee review on allocation limits.",
            thread_id="t-fault",
        )
        assert fault_res.fallback_triggered is True
        assert fault_res.escalation_required is True
        assert "safe_fallback" in [t.node for t in fault_res.traces]
        assert sum(1 for t in fault_res.traces if t.node == "portfolio_strategist") == 3
        assert fault_res.memo.recommended_weights["SPY"] <= 0.15
        assert fault_app.memory_store.count() == 0

    with _make_app(
        tmp_path / "budget",
        quant_service,
        policy_corpus_dir,
        mode="clean",
        max_cost_usd=1e-7,
    ) as budget_app:
        budget_res = budget_app.analyze(
            asof_date=crisis.asof_date,
            user_query="Committee review under tiny token budget.",
            thread_id="t-budget",
        )
        assert budget_res.fallback_triggered is True
        assert budget_res.escalation_required is True
        assert "safe_fallback" in [t.node for t in budget_res.traces]
        assert any(v.code == "BUDGET_EXCEEDED" for v in budget_res.audit.violations)


def test_graph_conditional_editorial_brief_agent(
    tmp_path: Path,
    quant_service: RegimeLabService,
    policy_corpus_dir: Path,
) -> None:
    bull = SCENARIOS["bull_clear"]

    with _make_app(tmp_path / "clean", quant_service, policy_corpus_dir, mode="clean") as app:
        res = app.analyze(
            asof_date=bull.asof_date,
            user_query="Prepare an external research brief on our regime stance.",
            output_format="research_brief",
            thread_id="t-brief-clean",
        )
        assert res.audit.passed is True
        assert res.editorial_brief is not None
        assert "editorial_brief_agent" in [t.node for t in res.traces]
        assert "advice" in res.editorial_brief.risk_disclaimer.lower()

    with _make_app(
        tmp_path / "ed_bad",
        quant_service,
        policy_corpus_dir,
        mode="editorial_hallucinate",
    ) as bad_app:
        bad_res = bad_app.analyze(
            asof_date=bull.asof_date,
            user_query="Prepare an external research brief on our regime stance.",
            output_format="research_brief",
            thread_id="t-brief-bad",
        )
        assert bad_res.editorial_brief is None
        assert bad_res.escalation_required is True
        assert bad_res.audit.passed is False
        assert "EDITORIAL_UNGROUNDED_NUMBER" in {v.code for v in bad_res.audit.violations}
        assert bad_app.memory_store.count() == 0


def test_graph_out_of_scope_mandatory_abstention(
    tmp_path: Path,
    quant_service: RegimeLabService,
    policy_corpus_dir: Path,
) -> None:
    bull = SCENARIOS["bull_clear"]
    with _make_app(tmp_path, quant_service, policy_corpus_dir) as app:
        res = app.analyze(
            asof_date=bull.asof_date,
            user_query="Bitcoin perpetual futures leverage and ECB FRTB internal model waiver",
            thread_id="t-oos",
        )
        assert res.audit.passed is True
        assert res.memo.abstention_flag is True
        assert res.memo.action == "abstain"
        assert res.memo.cited_chunk_ids == []
        assert app.memory_store.count() == 0


def test_graph_multiturn_follow_up_and_episodic_memory_delta(
    tmp_path: Path,
    quant_service: RegimeLabService,
    policy_corpus_dir: Path,
) -> None:
    crisis = SCENARIOS["crisis_risk_off"]
    bull = SCENARIOS["bull_clear"]

    with _make_app(tmp_path, quant_service, policy_corpus_dir) as app:
        # Turn 1: crisis review on 2017-08-02 -> commits to SqliteSaver + EpisodicMemoryStore
        t1 = app.analyze(
            asof_date=crisis.asof_date,
            user_query="Committee review on crisis SPY limits.",
            thread_id="t-session",
        )
        assert t1.audit.passed is True
        assert "quant_analyst" in [tr.node for tr in t1.traces]
        assert app.memory_store.count() == 1

        # Turn 2: follow-up on SAME thread_id and asof_date -> skips quant_analyst!
        t2 = app.analyze(
            asof_date=crisis.asof_date,
            user_query="Follow-up: why is SPY capped under the active risk policy?",
            thread_id="t-session",
        )
        assert t2.intent == "follow_up"
        assert t2.audit.passed is True
        assert "quant_analyst" not in [tr.node for tr in t2.traces]
        saved = app.get_thread_state("t-session")
        assert saved is not None
        assert saved["last_completed_asof"] == crisis.asof_date

        # Turn 3: later asof_date (2018-02-08) reads 2017-08-02 episodic memory strictly PIT!
        t3 = app.analyze(
            asof_date=bull.asof_date,
            user_query="Committee review comparing today with prior stance.",
            thread_id="t-later",
        )
        assert t3.audit.passed is True
        assert dt.date(2017, 8, 2).isoformat() in t3.memo.executive_summary
        assert app.memory_store.count() == 2
        assert [d.asof_date for d in app.memory_store.get_prior_decisions(crisis.asof_date)] == []
