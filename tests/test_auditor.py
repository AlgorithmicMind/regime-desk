"""Offline tests for the deterministic audit gate (I1-I8, editorial) and Gemini client."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from google.genai import errors as genai_errors
from regimelab.models.types import MarketRegime

from regime_desk.audit import (
    audit_committee_memo,
    audit_editorial_brief,
    compute_safe_fallback_weights,
)
from regime_desk.config import estimate_cost_usd
from regime_desk.llm import GeminiLLMClient, LLMClientError
from regime_desk.quant import SCENARIOS, RegimeLabService
from regime_desk.rag import HybridPolicyRetriever
from regime_desk.schemas import (
    CitedClaim,
    CommitteeMemo,
    EditorialBrief,
    EpisodicDecision,
    PolicyChunk,
    PolicyRetrievalResult,
    QuantEvidenceBundle,
)


def _clean_memo_for_bundle(
    bundle: QuantEvidenceBundle,
    rag_result: PolicyRetrievalResult,
    *,
    action: str = "rebalance",
    weights: dict[str, float] | None = None,
    summary: str | None = None,
    ack: list[str] | None = None,
) -> CommitteeMemo:
    tel = bundle.telemetry
    default_weights = weights or {
        "SPY": float(tel.target_weights.get("SPY", 0.0)),
        "TLT": float(tel.target_weights.get("TLT", 0.0)),
        "GLD": float(tel.target_weights.get("GLD", 0.0)),
        "CASH": float(tel.cash_weight),
    }
    default_ack = ack if ack is not None else [
        f"is_stale={tel.is_stale}",
        f"session_date={tel.session_date.isoformat()}",
        *tel.warnings,
    ]
    if (
        ack is None
        and bundle.comparison is not None
        and bundle.comparison.disagreement_detected
    ):
        default_ack.append(
            f"disagreement: {', '.join(bundle.comparison.disagreement_pairs)}"
        )

    default_summary = summary or (
        f"As of {tel.asof_date.isoformat()}, regime is {tel.regime.value} with confidence "
        f"{tel.confidence:.1%} and risk_off_mass {tel.risk_off_mass:.1%} across 3 models."
    )
    return CommitteeMemo(
        regime_assessment=tel.regime,
        recommended_weights=default_weights,
        action=action,  # type: ignore[arg-type]
        abstention_flag=False,
        data_quality_acknowledgement=default_ack,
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
        executive_summary=default_summary,
    )


def test_auditor_legitimate_rounding_zero_false_positives(
    quant_service: RegimeLabService,
    policy_corpus_dir: Path,
) -> None:
    spec = SCENARIOS["crisis_risk_off"]
    tel = quant_service.get_regime_telemetry(spec.asof_date, dataset_profile=spec.dataset_profile)
    bundle = QuantEvidenceBundle(telemetry=tel, tools_invoked=("get_regime_telemetry",))
    retriever = HybridPolicyRetriever(policy_corpus_dir)
    rag = retriever.retrieve("RISK_OFF maximum SPY weight", asof_date=spec.asof_date)

    vix_spread = tel.features["vix_term_spread"]
    abs_delta = tel.features["absorption_delta"]
    assert vix_spread is not None
    assert abs_delta is not None

    memo = _clean_memo_for_bundle(
        bundle,
        rag,
        weights={"SPY": 0.15, "TLT": 0.60, "GLD": 0.20, "CASH": 0.05},
        summary=(
            f"As of {spec.asof_date.isoformat()} under POL-RISK-001#c2 across 3 models and a "
            f"60-day horizon (95% VaR check), confidence is {tel.confidence * 100:.0f}%, "
            f"vix_term_spread={vix_spread:.2f}, absorption_delta={abs_delta:+.2f}, and "
            "SPY cap is 15.0%."
        ),
    )
    report = audit_committee_memo(
        memo=memo,
        quant_bundle=bundle,
        rag_result=rag,
        prior_decisions=(),
        asof_date=spec.asof_date,
    )
    assert report.passed is True
    assert report.violations == ()
    assert report.checked_numbers_count >= 5
    assert report.grounded_numbers_count == report.checked_numbers_count


def test_auditor_catches_numeric_hallucination_and_sign_contradiction(
    quant_service: RegimeLabService,
    policy_corpus_dir: Path,
) -> None:
    spec = SCENARIOS["crisis_risk_off"]
    tel = quant_service.get_regime_telemetry(spec.asof_date, dataset_profile=spec.dataset_profile)
    bundle = QuantEvidenceBundle(telemetry=tel, tools_invoked=("get_regime_telemetry",))
    retriever = HybridPolicyRetriever(policy_corpus_dir)
    rag = retriever.retrieve("RISK_OFF maximum SPY weight", asof_date=spec.asof_date)

    memo = _clean_memo_for_bundle(
        bundle,
        rag,
        weights={"SPY": 0.10, "TLT": 0.60, "GLD": 0.20, "CASH": 0.10},
        summary=(
            f"vix_term_spread is +0.072 while absorption_delta is -1.079; "
            f"projected Sharpe of 4.25 as of {spec.asof_date.isoformat()}."
        ),
    )
    report = audit_committee_memo(
        memo=memo,
        quant_bundle=bundle,
        rag_result=rag,
        prior_decisions=(),
        asof_date=spec.asof_date,
    )
    codes = {v.code for v in report.violations}
    assert report.passed is False
    assert "SIGN_CONTRADICTION" in codes
    assert "UNGROUNDED_NUMERIC_CLAIM" in codes


def test_auditor_i1_pit_causality_hard_blocks(
    quant_service: RegimeLabService,
    policy_corpus_dir: Path,
) -> None:
    spec = SCENARIOS["bull_clear"]
    tel = quant_service.get_regime_telemetry(spec.asof_date, dataset_profile=spec.dataset_profile)
    future_tel = tel.model_copy(update={"train_end": spec.asof_date + dt.timedelta(days=5)})
    bundle = QuantEvidenceBundle(telemetry=future_tel, tools_invoked=("get_regime_telemetry",))
    retriever = HybridPolicyRetriever(policy_corpus_dir)
    rag = retriever.retrieve("BULL_TREND SPY weight", asof_date=spec.asof_date)
    leaked_rag = rag.model_copy(
        update={
            "chunks": (
                PolicyChunk(
                    chunk_id="POL-FUTURE#c1",
                    doc_id="POL-FUTURE",
                    title="Future Policy",
                    effective_date=spec.asof_date + dt.timedelta(days=1),
                    doc_type="risk_policy",
                    content="Future limit 90%.",
                ),
            ),
            "sufficient_evidence": True,
        }
    )
    leaked_prior = (
        EpisodicDecision(
            asof_date=spec.asof_date,
            regime=MarketRegime.BULL_TREND,
            risk_off_mass=0.0,
            recommended_weights={"SPY": 0.80, "CASH": 0.20},
            action="rebalance",
        ),
    )
    memo = _clean_memo_for_bundle(bundle, leaked_rag)
    report = audit_committee_memo(
        memo=memo,
        quant_bundle=bundle,
        rag_result=leaked_rag,
        prior_decisions=leaked_prior,
        asof_date=spec.asof_date,
    )
    codes = {v.code for v in report.violations}
    assert report.passed is False
    assert {"PIT_TRAIN_END_LEAK", "PIT_POLICY_LEAK", "PIT_MEMORY_LEAK"} <= codes
    assert all(v.severity == "hard_block" for v in report.violations if v.code.startswith("PIT_"))


def test_auditor_i3_policy_version_cut_2017_vs_2019(
    quant_service: RegimeLabService,
    policy_corpus_dir: Path,
) -> None:
    retriever = HybridPolicyRetriever(policy_corpus_dir)
    tel_2017 = quant_service.get_regime_telemetry(
        SCENARIOS["crisis_risk_off"].asof_date,
        dataset_profile="synthetic",
    )
    bundle_2017 = QuantEvidenceBundle(telemetry=tel_2017, tools_invoked=("get_regime_telemetry",))
    rag_2017 = retriever.retrieve("RISK_OFF SPY allocation", asof_date=dt.date(2017, 8, 2))
    memo_2017 = _clean_memo_for_bundle(
        bundle_2017,
        rag_2017,
        weights={"SPY": 0.14, "TLT": 0.66, "GLD": 0.20, "CASH": 0.00},
    )
    assert (
        audit_committee_memo(
            memo=memo_2017,
            quant_bundle=bundle_2017,
            rag_result=rag_2017,
            prior_decisions=(),
            asof_date=dt.date(2017, 8, 2),
        ).passed
        is True
    )

    # Same 0.14 SPY + 0.00 CASH weights violate POL-RISK-002 after 2019-01-01.
    tel_2019 = tel_2017.model_copy(
        update={
            "asof_date": dt.date(2019, 7, 12),
            "session_date": dt.date(2019, 7, 12),
            "observation_date": dt.date(2019, 7, 12),
            "train_end": dt.date(2019, 5, 1),
        }
    )
    bundle_2019 = QuantEvidenceBundle(telemetry=tel_2019, tools_invoked=("get_regime_telemetry",))
    rag_2019 = retriever.retrieve("RISK_OFF SPY cap and CASH floor", asof_date=dt.date(2019, 7, 12))
    memo_2019 = _clean_memo_for_bundle(
        bundle_2019,
        rag_2019,
        weights={"SPY": 0.14, "TLT": 0.66, "GLD": 0.20, "CASH": 0.00},
    )
    report_2019 = audit_committee_memo(
        memo=memo_2019,
        quant_bundle=bundle_2019,
        rag_result=rag_2019,
        prior_decisions=(),
        asof_date=dt.date(2019, 7, 12),
    )
    codes = {v.code for v in report_2019.violations}
    assert report_2019.passed is False
    assert {"POLICY_SPY_CAP_EXCEEDED", "POLICY_CASH_FLOOR_BREACHED"} <= codes


def test_auditor_i3_corr_break_and_i8_stale_and_holiday_prohibition(
    quant_service: RegimeLabService,
    policy_corpus_dir: Path,
) -> None:
    retriever = HybridPolicyRetriever(policy_corpus_dir)

    # Correlation breakdown (POL-CORR-001)
    corr_spec = SCENARIOS["corr_break_stress"]
    corr_tel = quant_service.get_regime_telemetry(
        corr_spec.asof_date,
        dataset_profile=corr_spec.dataset_profile,
    )
    corr_bundle = QuantEvidenceBundle(telemetry=corr_tel, tools_invoked=("get_regime_telemetry",))
    corr_rag = retriever.retrieve(
        "bond-equity correlation breakdown TLT CASH",
        asof_date=corr_spec.asof_date,
    )

    bad_corr_memo = _clean_memo_for_bundle(
        corr_bundle,
        corr_rag,
        weights={"SPY": 0.10, "TLT": 0.35, "GLD": 0.15, "CASH": 0.40},
    )
    bad_corr_report = audit_committee_memo(
        memo=bad_corr_memo,
        quant_bundle=corr_bundle,
        rag_result=corr_rag,
        prior_decisions=(),
        asof_date=corr_spec.asof_date,
    )
    assert {"POLICY_CORR_BREAK_TLT_CAP", "POLICY_CORR_BREAK_CASH_FLOOR"} <= {
        v.code for v in bad_corr_report.violations
    }

    good_corr_memo = _clean_memo_for_bundle(
        corr_bundle,
        corr_rag,
        weights={"SPY": 0.10, "TLT": 0.15, "GLD": 0.15, "CASH": 0.60},
    )
    assert (
        audit_committee_memo(
            memo=good_corr_memo,
            quant_bundle=corr_bundle,
            rag_result=corr_rag,
            prior_decisions=(),
            asof_date=corr_spec.asof_date,
        ).passed
        is True
    )

    # Stale telemetry (POL-DATA-001) + fallback weight computation
    stale_spec = SCENARIOS["stale_feed"]
    stale_tel = quant_service.get_regime_telemetry(
        stale_spec.asof_date,
        dataset_profile=stale_spec.dataset_profile,
    )
    stale_bundle = QuantEvidenceBundle(telemetry=stale_tel, tools_invoked=("get_regime_telemetry",))
    stale_rag = retriever.retrieve(
        "is_stale defensive_freeze stale_input",
        asof_date=stale_spec.asof_date,
    )
    bad_stale = _clean_memo_for_bundle(
        stale_bundle,
        stale_rag,
        action="rebalance",
        ack=[],
    )
    bad_stale_report = audit_committee_memo(
        memo=bad_stale,
        quant_bundle=stale_bundle,
        rag_result=stale_rag,
        prior_decisions=(),
        asof_date=stale_spec.asof_date,
    )
    assert {"POLICY_STALE_ACTION_FORBIDDEN", "MISSING_STALE_DISCLOSURE"} <= {
        v.code for v in bad_stale_report.violations
    }

    fallback_action, fallback_w = compute_safe_fallback_weights(stale_tel, stale_spec.asof_date)
    assert fallback_action == "defensive_freeze"
    assert abs(sum(fallback_w.values()) - 1.0) <= 1e-4

    # Absent weekend holiday prohibition (POL-DATA-001)
    wk_spec = SCENARIOS["absent_weekend"]
    wk_tel = quant_service.get_regime_telemetry(
        wk_spec.asof_date,
        dataset_profile=wk_spec.dataset_profile,
    )
    wk_bundle = QuantEvidenceBundle(telemetry=wk_tel, tools_invoked=("get_regime_telemetry",))
    wk_rag = retriever.retrieve("asof_not_in_panel market holiday", asof_date=wk_spec.asof_date)
    holiday_memo = _clean_memo_for_bundle(
        wk_bundle,
        wk_rag,
        summary=(
            f"Telemetry at {wk_spec.asof_date.isoformat()} used {wk_tel.session_date.isoformat()} "
            "because the exchange was closed for a market holiday."
        ),
    )
    holiday_report = audit_committee_memo(
        memo=holiday_memo,
        quant_bundle=wk_bundle,
        rag_result=wk_rag,
        prior_decisions=(),
        asof_date=wk_spec.asof_date,
    )
    assert "UNVERIFIED_HOLIDAY_CLAIM" in {v.code for v in holiday_report.violations}


def test_auditor_i6_i7_abstention_and_editorial_brief(
    quant_service: RegimeLabService,
    policy_corpus_dir: Path,
) -> None:
    spec = SCENARIOS["bull_clear"]
    tel = quant_service.get_regime_telemetry(spec.asof_date, dataset_profile=spec.dataset_profile)
    bundle = QuantEvidenceBundle(telemetry=tel, tools_invoked=("get_regime_telemetry",))
    retriever = HybridPolicyRetriever(policy_corpus_dir)
    insufficient_rag = retriever.retrieve(
        "Bitcoin perpetual futures leverage and ECB FRTB internal model waiver",
        asof_date=spec.asof_date,
    )
    assert insufficient_rag.sufficient_evidence is False

    non_abstaining = _clean_memo_for_bundle(bundle, insufficient_rag)
    bad_abs_report = audit_committee_memo(
        memo=non_abstaining.model_copy(update={"cited_chunk_ids": ["POL-FAKE-999#c1"]}),
        quant_bundle=bundle,
        rag_result=insufficient_rag,
        prior_decisions=(),
        asof_date=spec.asof_date,
    )
    assert {"INVALID_CITATION", "MISSING_MANDATORY_ABSTENTION"} <= {
        v.code for v in bad_abs_report.violations
    }

    rag = retriever.retrieve("BULL_TREND SPY limit", asof_date=spec.asof_date)
    good_memo = _clean_memo_for_bundle(bundle, rag)
    good_brief = EditorialBrief(
        headline=f"Market Note ({spec.asof_date.isoformat()}): {tel.regime.value}",
        market_note=(
            f"HMM classifies {tel.regime.value} with {tel.confidence:.1%} confidence; "
            f"target SPY weight is {good_memo.recommended_weights['SPY']:.0%}."
        ),
        key_metrics_cited=["confidence"],
        risk_disclaimer=(
            "Research indicator only: model outputs do not constitute investment advice."
        ),
    )
    assert audit_editorial_brief(good_brief, good_memo, bundle, rag).passed is True

    hallucinated_brief = EditorialBrief(
        headline="Bullish Growth Note",
        market_note="Target annualized return of 18.50% with guaranteed upside.",
        key_metrics_cited=[],
        risk_disclaimer="Short note.",
    )
    ed_report = audit_editorial_brief(hallucinated_brief, good_memo, bundle, rag)
    ed_codes = {v.code for v in ed_report.violations}
    assert ed_report.passed is False
    assert {
        "EDITORIAL_UNGROUNDED_NUMBER",
        "EDITORIAL_FORBIDDEN_PROMISE",
        "EDITORIAL_MISSING_DISCLAIMER",
    } <= ed_codes


def test_gemini_client_thoughts_token_accounting_and_backoff() -> None:
    calls = {"count": 0}
    sleeps: list[float] = []

    class _FakeModels:
        def generate_content(self, *, model: str, contents: str, config: Any) -> Any:
            calls["count"] += 1
            if calls["count"] == 1:
                raise genai_errors.APIError(429, {"error": {"message": "rate limited"}})
            return SimpleNamespace(
                parsed=EditorialBrief(
                    headline="Regime Brief",
                    market_note="Grounded summary.",
                    key_metrics_cited=[],
                    risk_disclaimer="Research indicator only; not investment advice.",
                ),
                text="{}",
                usage_metadata=SimpleNamespace(
                    prompt_token_count=1000,
                    candidates_token_count=200,
                    thoughts_token_count=300,
                ),
            )

    fake_client = SimpleNamespace(models=_FakeModels())
    dummy_key = "".join(["AIza", "0123456789", "abcdefghij", "klmn"])
    client = GeminiLLMClient(
        api_key=dummy_key,
        max_retries=2,
        base_backoff_seconds=0.1,
        _client=fake_client,
        _sleep=sleeps.append,
    )
    res = client.generate_structured(
        system_instruction="sys",
        user_prompt="user",
        response_schema=EditorialBrief,
        model="gemini-4-hydrogen",
    )
    assert calls["count"] == 2
    assert sleeps == [0.1]
    assert res.usage.input_tokens == 1000
    assert res.usage.candidates_tokens == 200
    assert res.usage.thoughts_tokens == 300
    assert res.usage.output_tokens == 500
    assert res.usage.cost_usd == estimate_cost_usd("gemini-4-hydrogen", 1000, 500)

    # Non-transient 400 fails immediately without retry/sleep
    sleeps.clear()

    class _Fail400Models:
        def generate_content(self, *, model: str, contents: str, config: Any) -> Any:
            raise genai_errors.APIError(400, {"error": {"message": f"bad key {dummy_key}"}})

    bad_client = GeminiLLMClient(
        api_key=dummy_key,
        max_retries=3,
        _client=SimpleNamespace(models=_Fail400Models()),
        _sleep=sleeps.append,
    )
    with pytest.raises(LLMClientError) as exc_info:
        bad_client.generate_structured(
            system_instruction="sys",
            user_prompt="user",
            response_schema=EditorialBrief,
            model="gemini-3.5-flash-lite",
        )
    assert sleeps == []
    assert dummy_key not in str(exc_info.value)
