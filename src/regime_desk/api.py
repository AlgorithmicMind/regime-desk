"""Minimalist institutional FastAPI REST API with shared SQLite-checkpointed lifecycle."""

from __future__ import annotations

import datetime as dt
import math
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal, cast

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator

from regime_desk import __version__
from regime_desk.audit.verifier import ALLOWED_ASSETS, ALLOWED_RISK_ASSETS
from regime_desk.config import DeskSettings, redact_secrets
from regime_desk.graph import RegimeDeskApp
from regime_desk.llm import LLMClient
from regime_desk.quant import RegimeLabService
from regime_desk.schemas import (
    DatasetProfile,
    FinalCommitteeResponse,
    IntentType,
    ModelTier,
    OutputFormat,
    RiskProfile,
)


class HealthResponse(BaseModel):
    """Service readiness payload omitting all credentials."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: Literal["ok"]
    version: str
    llm_provider: Literal["mock", "gemini"]
    model_light: str
    model_frontier: str


class AnalyzeRequest(BaseModel):
    """Validated HTTP request contract for ``POST /v1/analyze``."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    asof_date: dt.date
    query: str = Field(min_length=1, max_length=2000)
    dataset_profile: DatasetProfile = "synthetic"
    output_format: OutputFormat = "committee_memo"
    risk_profile: RiskProfile = "balanced"
    thread_id: str | None = Field(default=None, min_length=1, max_length=128)
    proposed_weights: dict[str, float] | None = None
    intent_override: IntentType | None = None

    @field_validator("proposed_weights")
    @classmethod
    def _validate_weights(cls, value: dict[str, float] | None) -> dict[str, float] | None:
        if value is None:
            return None
        unknown = sorted(set(value) - ALLOWED_ASSETS)
        if unknown:
            msg = f"unsupported asset symbol(s): {', '.join(unknown)}"
            raise ValueError(msg)
        for asset, weight in value.items():
            if not math.isfinite(weight) or weight < 0.0 or weight > 1.0:
                msg = f"weight for {asset} must lie within [0.0, 1.0]"
                raise ValueError(msg)
        risk_sum = math.fsum(
            float(w) for asset, w in value.items() if asset in ALLOWED_RISK_ASSETS
        )
        if risk_sum > 1.0 + 1e-6:
            msg = f"sum of risky asset weights ({risk_sum:.4f}) exceeds 1.0"
            raise ValueError(msg)
        if "CASH" in value and abs(float(value["CASH"]) - max(0.0, 1.0 - risk_sum)) > 1e-3:
            msg = "explicit CASH weight does not reconcile with 1 - sum(risk_weights)"
            raise ValueError(msg)
        return value


class ThreadStateResponse(BaseModel):
    """Persisted checkpoint snapshot returned by ``GET /v1/threads/{thread_id}``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    thread_id: str
    last_completed_asof: dt.date | None = None
    last_completed_profile: DatasetProfile | None = None
    intent: IntentType
    model_tier: ModelTier
    fallback_triggered: bool = False
    escalation_required: bool = False
    final_response: FinalCommitteeResponse | None = None


def create_app(
    *,
    settings: DeskSettings | None = None,
    quant_service: RegimeLabService | None = None,
    llm_client: LLMClient | None = None,
    corpus_dir: Path | None = None,
) -> FastAPI:
    """Create the FastAPI application managing one shared ``RegimeDeskApp`` lifespan."""
    resolved_settings = settings or DeskSettings()

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI) -> AsyncIterator[None]:
        desk = RegimeDeskApp(
            settings=resolved_settings,
            quant_service=quant_service,
            llm_client=llm_client,
            corpus_dir=corpus_dir,
        )
        fastapi_app.state.desk = desk
        try:
            yield
        finally:
            desk.close()

    fastapi_app = FastAPI(
        title="regime-desk API",
        version=__version__,
        description="Auditable multi-agent market regime & risk committee API.",
        lifespan=lifespan,
    )

    def _desk() -> RegimeDeskApp:
        return cast("RegimeDeskApp", fastapi_app.state.desk)

    @fastapi_app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        desk = _desk()
        return HealthResponse(
            status="ok",
            version=__version__,
            llm_provider=desk.settings.llm_provider,
            model_light=desk.settings.gemini_model_light,
            model_frontier=desk.settings.gemini_model_frontier,
        )

    @fastapi_app.post("/v1/analyze", response_model=FinalCommitteeResponse)
    def analyze_endpoint(payload: AnalyzeRequest) -> FinalCommitteeResponse:
        desk = _desk()
        try:
            return desk.analyze(
                asof_date=payload.asof_date,
                user_query=payload.query,
                thread_id=payload.thread_id,
                dataset_profile=payload.dataset_profile,
                output_format=payload.output_format,
                risk_profile=payload.risk_profile,
                proposed_weights=payload.proposed_weights,
                intent_override=payload.intent_override,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=422,
                detail=redact_secrets(str(exc), desk.settings),
            ) from None
        except Exception:
            raise HTTPException(status_code=500, detail="Internal analysis error.") from None

    @fastapi_app.get("/v1/threads/{thread_id}", response_model=ThreadStateResponse)
    def get_thread(thread_id: str) -> ThreadStateResponse:
        state = _desk().get_thread_state(thread_id)
        if state is None:
            raise HTTPException(status_code=404, detail=f"Thread {thread_id!r} not found.")
        return ThreadStateResponse(
            thread_id=thread_id,
            last_completed_asof=state.get("last_completed_asof"),
            last_completed_profile=state.get("last_completed_profile"),
            intent=state["intent"],
            model_tier=state["model_tier"],
            fallback_triggered=bool(state.get("fallback_triggered", False)),
            escalation_required=bool(state.get("escalation_required", False)),
            final_response=state.get("final_response"),
        )

    return fastapi_app


app = create_app()

__all__ = [
    "AnalyzeRequest",
    "HealthResponse",
    "ThreadStateResponse",
    "app",
    "create_app",
]
