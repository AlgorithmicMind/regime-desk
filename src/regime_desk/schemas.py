"""Pydantic v2 contracts shared across quant tools, RAG, memory, audit, and LangGraph."""

from __future__ import annotations

import datetime as dt
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from regimelab.models.types import MarketRegime

DatasetProfile = Literal["synthetic", "parquet_stale", "parquet_corr_break", "yahoo"]
ClassifierName = Literal["hmm", "hamilton", "gmm"]
IntentType = Literal[
    "telemetry_only",
    "committee_review",
    "proposal_stress_test",
    "follow_up",
]
ModelTier = Literal["light", "frontier"]
OutputFormat = Literal["committee_memo", "research_brief"]
RiskProfile = Literal["conservative", "balanced", "aggressive"]


def coerce_asof_date(value: object) -> dt.date:
    """Parse ``value`` into a plain ``datetime.date`` for PIT ``regimelab`` calls."""
    if isinstance(value, dt.datetime):
        return value.date()
    if isinstance(value, dt.date):
        return value
    if isinstance(value, str):
        cleaned = value.strip()
        try:
            return dt.date.fromisoformat(cleaned)
        except ValueError as exc:
            msg = f"invalid ISO asof date {value!r}; expected YYYY-MM-DD"
            raise ValueError(msg) from exc
    msg = f"unsupported asof date type: {type(value).__name__}"
    raise ValueError(msg)


class _FrozenModel(BaseModel):
    """Base immutable schema rejecting unknown keys and non-finite floats."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class RegimeTelemetryOutput(_FrozenModel):
    """Validated point-in-time regime telemetry produced by ``regimelab``."""

    asof_date: dt.date
    session_date: dt.date
    observation_date: dt.date
    is_stale: bool
    regime: MarketRegime
    probabilities: dict[str, float]
    confidence: float = Field(ge=0.0, le=1.0)
    entropy: float = Field(ge=0.0)
    normalised_entropy: float = Field(ge=0.0, le=1.0)
    risk_off_mass: float = Field(ge=0.0, le=1.0)
    features: dict[str, float | None]
    target_weights: dict[str, float]
    cash_weight: float = Field(ge=0.0, le=1.0)
    model_name: ClassifierName
    n_states: int = Field(ge=2, le=4)
    train_start: dt.date
    train_end: dt.date
    converged: bool
    warnings: tuple[str, ...] = ()
    fresh_symbols: tuple[str, ...] = ()
    cache_hit: bool = False


class ClassifierSnapshot(_FrozenModel):
    """Single classifier's filtered reading at ``asof_date``."""

    classifier: ClassifierName
    status: Literal["ok", "unavailable"]
    regime: MarketRegime | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    normalised_entropy: float | None = Field(default=None, ge=0.0, le=1.0)
    risk_off_mass: float | None = Field(default=None, ge=0.0, le=1.0)
    train_end: dt.date | None = None
    converged: bool | None = None
    expected_duration_days: float | None = None
    error_message: str | None = None
    cache_hit: bool = False


class ModelComparisonOutput(_FrozenModel):
    """Cross-model consensus and disagreement diagnostics across HMM, Hamilton, and GMM."""

    asof_date: dt.date
    snapshots: tuple[ClassifierSnapshot, ...]
    consensus_regime: MarketRegime | None = None
    disagreement_detected: bool
    disagreement_pairs: tuple[str, ...] = ()
    cache_hit: bool = False


class PortfolioMetricsSummary(_FrozenModel):
    """Subset of ``regimelab.backtest.metrics.PerformanceMetrics`` for agent tools."""

    n_observations: int = Field(ge=0)
    start: str | None = None
    end: str | None = None
    total_return: float
    cagr: float
    annual_volatility: float
    sharpe: float
    sortino: float
    max_drawdown: float
    calmar: float
    var_95: float
    cvar_95: float
    annual_turnover: float | None = None
    total_cost: float | None = None


class AllocationStressOutput(_FrozenModel):
    """Causal counterfactual backtest comparing proposed vs regime-default weights."""

    asof_date: dt.date
    lookback_days: int = Field(ge=2)
    proposed_weights: dict[str, float]
    default_weights: dict[str, float]
    proposed_metrics: PortfolioMetricsSummary
    default_metrics: PortfolioMetricsSummary
    benchmark_metrics: PortfolioMetricsSummary
    sharpe_delta_vs_default: float
    max_drawdown_delta_vs_default: float


class QuantEvidenceBundle(_FrozenModel):
    """Aggregated deterministic evidence produced by ``quant_analyst``."""

    telemetry: RegimeTelemetryOutput
    comparison: ModelComparisonOutput | None = None
    stress_test: AllocationStressOutput | None = None
    tools_invoked: tuple[str, ...] = ()


class PolicyChunk(_FrozenModel):
    """Retrieved policy passage with PIT metadata and injection screening flag."""

    chunk_id: str
    doc_id: str
    title: str
    effective_date: dt.date
    superseded_date: dt.date | None = None
    doc_type: str
    content: str
    bm25_score: float = 0.0
    vector_score: float = 0.0
    rrf_score: float = 0.0
    injection_suspected: bool = False


class PolicyRetrievalResult(_FrozenModel):
    """Hybrid PIT RAG retrieval output."""

    query: str
    asof_date: dt.date
    chunks: tuple[PolicyChunk, ...] = ()
    top_rrf_score: float = 0.0
    sufficient_evidence: bool = False
    abstention_reason: str | None = None


class EpisodicDecision(_FrozenModel):
    """Persisted committee decision loaded strictly with ``asof_date < current_asof``."""

    asof_date: dt.date
    regime: MarketRegime
    risk_off_mass: float = Field(ge=0.0, le=1.0)
    recommended_weights: dict[str, float]
    action: str


class CitedClaim(_FrozenModel):
    """Traceable numeric or policy claim emitted by ``portfolio_strategist``."""

    metric_key: str
    stated_value: float | str
    unit: Literal["ratio", "percent", "bps", "days", "zscore", "raw"]
    source_ref: str


class CommitteeMemo(BaseModel):
    """Structured investment committee memo synthesized by ``portfolio_strategist``."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    regime_assessment: MarketRegime
    recommended_weights: dict[str, float]
    action: Literal["rebalance", "hold_previous", "defensive_freeze", "abstain"]
    abstention_flag: bool = False
    abstention_reason: str | None = None
    data_quality_acknowledgement: list[str] = Field(default_factory=list)
    key_claims: list[CitedClaim] = Field(default_factory=list)
    cited_chunk_ids: list[str] = Field(default_factory=list)
    executive_summary: str


class EditorialBrief(BaseModel):
    """Optional Institutional Market Research Note derived strictly from an audited memo."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    headline: str
    market_note: str
    key_metrics_cited: list[str] = Field(default_factory=list)
    risk_disclaimer: str


class AuditViolation(_FrozenModel):
    """Deterministic compliance, causality, or hallucination finding."""

    code: str
    severity: Literal["retryable", "hard_block"]
    message: str
    expected: str | None = None
    found: str | None = None


class AuditReport(_FrozenModel):
    """Outcome of the zero-cost Python verification gate."""

    passed: bool
    violations: tuple[AuditViolation, ...] = ()
    checked_numbers_count: int = 0
    grounded_numbers_count: int = 0
    checked_citations_count: int = 0


class NodeTrace(_FrozenModel):
    """Structured telemetry per LangGraph node execution."""

    node: str
    latency_ms: float = Field(ge=0.0)
    model_used: str | None = None
    model_tier: ModelTier | None = None
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    cost_usd: float = Field(default=0.0, ge=0.0)
    cache_hit: bool = False
    status: Literal["ok", "degraded", "error"] = "ok"


class FinalCommitteeResponse(_FrozenModel):
    """Top-level response returned by the graph, CLI, and FastAPI endpoints."""

    request_id: str
    thread_id: str
    asof_date: dt.date
    intent: IntentType
    model_tier: ModelTier
    routing_reason: str
    memo: CommitteeMemo
    editorial_brief: EditorialBrief | None = None
    audit: AuditReport
    fallback_triggered: bool = False
    escalation_required: bool = False
    total_cost_usd: float = Field(ge=0.0)
    total_tokens: int = Field(ge=0)
    traces: tuple[NodeTrace, ...] = ()


__all__ = [
    "AllocationStressOutput",
    "AuditReport",
    "AuditViolation",
    "CitedClaim",
    "ClassifierName",
    "ClassifierSnapshot",
    "CommitteeMemo",
    "DatasetProfile",
    "EditorialBrief",
    "EpisodicDecision",
    "FinalCommitteeResponse",
    "IntentType",
    "ModelComparisonOutput",
    "ModelTier",
    "NodeTrace",
    "OutputFormat",
    "PolicyChunk",
    "PolicyRetrievalResult",
    "PortfolioMetricsSummary",
    "QuantEvidenceBundle",
    "RegimeTelemetryOutput",
    "RiskProfile",
    "coerce_asof_date",
]
