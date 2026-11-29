"""Compiled LangGraph ``StateGraph`` and ``SqliteSaver`` application facade."""

from __future__ import annotations

import datetime as dt
import sqlite3
import uuid
from pathlib import Path
from typing import Any, Self

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from regime_desk.config import DeskSettings
from regime_desk.graph.nodes import DeskDependencies, DeskNodes, DeskState
from regime_desk.llm.client import GeminiLLMClient, LLMClient, ScriptedMockLLM
from regime_desk.memory.store import EpisodicMemoryStore
from regime_desk.quant.service import RegimeLabService
from regime_desk.rag.retriever import HybridPolicyRetriever
from regime_desk.schemas import (
    DatasetProfile,
    FinalCommitteeResponse,
    IntentType,
    OutputFormat,
    RiskProfile,
    coerce_asof_date,
)

ALLOWED_MSGPACK_MODULES: tuple[tuple[str, str], ...] = (
    ("regime_desk.graph.nodes", "DeskState"),
    ("regimelab.models.types", "MarketRegime"),
    ("regime_desk.schemas", "AllocationStressOutput"),
    ("regime_desk.schemas", "AuditReport"),
    ("regime_desk.schemas", "AuditViolation"),
    ("regime_desk.schemas", "CitedClaim"),
    ("regime_desk.schemas", "ClassifierSnapshot"),
    ("regime_desk.schemas", "CommitteeMemo"),
    ("regime_desk.schemas", "EditorialBrief"),
    ("regime_desk.schemas", "EpisodicDecision"),
    ("regime_desk.schemas", "FinalCommitteeResponse"),
    ("regime_desk.schemas", "ModelComparisonOutput"),
    ("regime_desk.schemas", "NodeTrace"),
    ("regime_desk.schemas", "PolicyChunk"),
    ("regime_desk.schemas", "PolicyRetrievalResult"),
    ("regime_desk.schemas", "PortfolioMetricsSummary"),
    ("regime_desk.schemas", "QuantEvidenceBundle"),
    ("regime_desk.schemas", "RegimeTelemetryOutput"),
)


def _route_after_supervisor(state: DeskState) -> str:
    return "policy_rag" if state.intent == "follow_up" else "quant_analyst"


def _route_after_quant(state: DeskState) -> str:
    return "commit_and_finalize" if state.intent == "telemetry_only" else "policy_rag"


def _route_after_auditor(state: DeskState) -> str:
    if state.should_retry:
        return "portfolio_strategist"
    if state.audit_report is not None and state.audit_report.passed:
        memo = state.committee_memo
        if (
            state.output_format == "research_brief"
            and memo is not None
            and not memo.abstention_flag
        ):
            return "editorial_brief_agent"
        return "commit_and_finalize"
    return "safe_fallback"


def build_regime_desk_graph(
    deps: DeskDependencies,
    *,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
) -> Any:
    """Build and compile the 8-node audited LangGraph workflow."""
    nodes = DeskNodes(deps)
    graph: StateGraph[DeskState] = StateGraph(DeskState)

    graph.add_node("supervisor_router", nodes.supervisor_router)
    graph.add_node("quant_analyst", nodes.quant_analyst)
    graph.add_node("policy_rag", nodes.policy_rag)
    graph.add_node("portfolio_strategist", nodes.portfolio_strategist)
    graph.add_node("risk_auditor", nodes.risk_auditor)
    graph.add_node("safe_fallback", nodes.safe_fallback)
    graph.add_node("editorial_brief_agent", nodes.editorial_brief_agent)
    graph.add_node("commit_and_finalize", nodes.commit_and_finalize)

    graph.add_edge(START, "supervisor_router")
    graph.add_conditional_edges(
        "supervisor_router",
        _route_after_supervisor,
        {
            "policy_rag": "policy_rag",
            "quant_analyst": "quant_analyst",
        },
    )
    graph.add_conditional_edges(
        "quant_analyst",
        _route_after_quant,
        {
            "commit_and_finalize": "commit_and_finalize",
            "policy_rag": "policy_rag",
        },
    )
    graph.add_edge("policy_rag", "portfolio_strategist")
    graph.add_edge("portfolio_strategist", "risk_auditor")
    graph.add_conditional_edges(
        "risk_auditor",
        _route_after_auditor,
        {
            "portfolio_strategist": "portfolio_strategist",
            "editorial_brief_agent": "editorial_brief_agent",
            "commit_and_finalize": "commit_and_finalize",
            "safe_fallback": "safe_fallback",
        },
    )
    graph.add_edge("safe_fallback", "commit_and_finalize")
    graph.add_edge("editorial_brief_agent", "commit_and_finalize")
    graph.add_edge("commit_and_finalize", END)

    return graph.compile(checkpointer=checkpointer)


def _default_corpus_dir() -> Path:
    candidates = (
        Path(__file__).resolve().parents[3] / "data" / "policies",
        Path.cwd() / "data" / "policies",
        Path("/app/data/policies"),
    )
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return candidates[0]


class RegimeDeskApp:
    """High-level facade owning SQLite checkpointing, episodic memory, and graph execution."""

    def __init__(
        self,
        *,
        settings: DeskSettings | None = None,
        quant_service: RegimeLabService | None = None,
        retriever: HybridPolicyRetriever | None = None,
        memory_store: EpisodicMemoryStore | None = None,
        llm_client: LLMClient | None = None,
        corpus_dir: Path | None = None,
    ) -> None:
        self.settings = settings or DeskSettings()
        self.quant_service = quant_service or RegimeLabService(
            cache_dir=self.settings.cache_dir,
            fixtures_dir=self.settings.fixtures_dir,
        )
        self.retriever = retriever or HybridPolicyRetriever(corpus_dir or _default_corpus_dir())

        self.settings.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._owns_memory_store = memory_store is None
        self.memory_store = memory_store or EpisodicMemoryStore(self.settings.db_path)

        if llm_client is not None:
            self.llm_client: LLMClient = llm_client
        elif self.settings.llm_provider == "gemini":
            self.llm_client = GeminiLLMClient(api_key=self.settings.gemini_api_key)
        else:
            self.llm_client = ScriptedMockLLM(mode="clean")

        self._ckpt_conn = sqlite3.connect(str(self.settings.db_path), check_same_thread=False)
        serde = JsonPlusSerializer(
            pickle_fallback=False,
            allowed_msgpack_modules=ALLOWED_MSGPACK_MODULES,
        )
        self.checkpointer = SqliteSaver(self._ckpt_conn, serde=serde)
        self.checkpointer.setup()

        deps = DeskDependencies(
            settings=self.settings,
            quant_service=self.quant_service,
            retriever=self.retriever,
            memory_store=self.memory_store,
            llm_client=self.llm_client,
        )
        self.graph = build_regime_desk_graph(deps, checkpointer=self.checkpointer)

    def analyze(
        self,
        *,
        asof_date: dt.date | dt.datetime | str,
        user_query: str,
        thread_id: str | None = None,
        dataset_profile: DatasetProfile = "synthetic",
        output_format: OutputFormat = "committee_memo",
        risk_profile: RiskProfile = "balanced",
        proposed_weights: dict[str, float] | None = None,
        intent_override: IntentType | None = None,
        max_retries: int | None = None,
        max_cost_usd: float | None = None,
    ) -> FinalCommitteeResponse:
        """Execute a full (or multi-turn follow-up) risk committee workflow."""
        resolved_thread = thread_id or f"thread-{uuid.uuid4().hex[:12]}"
        resolved_request = f"req-{uuid.uuid4().hex[:12]}"
        asof = coerce_asof_date(asof_date)

        inputs: dict[str, Any] = {
            "request_id": resolved_request,
            "thread_id": resolved_thread,
            "asof_date": asof,
            "dataset_profile": dataset_profile,
            "user_query": user_query,
            "output_format": output_format,
            "risk_profile": risk_profile,
            "proposed_weights": proposed_weights,
            "intent_override": intent_override,
            "max_retries": self.settings.max_retries if max_retries is None else max_retries,
            "max_cost_usd": self.settings.max_cost_usd if max_cost_usd is None else max_cost_usd,
        }
        config: dict[str, Any] = {"configurable": {"thread_id": resolved_thread}}
        result = self.graph.invoke(inputs, config=config)
        final_resp = result["final_response"]
        if not isinstance(final_resp, FinalCommitteeResponse):  # pragma: no cover
            msg = "graph did not produce a valid FinalCommitteeResponse"
            raise RuntimeError(msg)
        return final_resp

    def get_thread_state(self, thread_id: str) -> dict[str, Any] | None:
        """Read persisted LangGraph state for ``thread_id`` if present."""
        snap = self.graph.get_state({"configurable": {"thread_id": thread_id}})
        if not snap or not snap.values:
            return None
        return dict(snap.values)

    def close(self) -> None:
        """Close owned SQLite connections cleanly."""
        self._ckpt_conn.close()
        if self._owns_memory_store:
            self.memory_store.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


__all__ = [
    "ALLOWED_MSGPACK_MODULES",
    "RegimeDeskApp",
    "build_regime_desk_graph",
]
