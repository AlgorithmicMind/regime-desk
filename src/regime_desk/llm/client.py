"""LLM client protocol, official ``google-genai`` implementation, and deterministic mock."""

from __future__ import annotations

import datetime as dt
import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol, TypeVar, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, SecretStr
from regimelab.models.types import MarketRegime

from regime_desk.audit.verifier import (
    ALLOWED_RISK_ASSETS,
    PolicyLimits,
    clamp_weights_to_policy,
    compute_policy_limits,
)
from regime_desk.config import estimate_cost_usd, redact_secrets
from regime_desk.schemas import (
    CitedClaim,
    CommitteeMemo,
    EditorialBrief,
    EpisodicDecision,
    PolicyRetrievalResult,
    QuantEvidenceBundle,
)

TModel = TypeVar("TModel", bound=BaseModel)

MockMode = Literal[
    "clean",
    "hallucinate_numeric_once",
    "hallucinate_citation_once",
    "persistent_fault",
    "low_cost_telemetry",
    "editorial_hallucinate",
]

_TRANSIENT_HTTP_CODES = frozenset({429, 500, 502, 503, 504})


class LLMClientError(RuntimeError):
    """Sanitized exception raised when an LLM backend fails irrecoverably."""


class LLMUsage(BaseModel):
    """Token accounting including reasoning ``thoughts_tokens`` and USD cost."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    model: str
    input_tokens: int = Field(default=0, ge=0)
    candidates_tokens: int = Field(default=0, ge=0)
    thoughts_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    cost_usd: float = Field(default=0.0, ge=0.0)
    latency_ms: float = Field(default=0.0, ge=0.0)


class ToolSpec(BaseModel):
    """JSON-schema tool declaration passed to Gemini function calling."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    description: str
    parameters_json_schema: dict[str, Any]


class ToolCall(BaseModel):
    """Single tool invocation requested by an agent."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    call_id: str | None = None


@dataclass(frozen=True, slots=True)
class ToolTurnResult:
    """Output of a tool-planning LLM turn."""

    tool_calls: tuple[ToolCall, ...]
    rationale: str
    usage: LLMUsage


@dataclass(frozen=True, slots=True)
class StructuredResult[TModel: BaseModel]:
    """Output of a schema-constrained structured generation turn."""

    parsed: TModel
    raw_text: str
    usage: LLMUsage


@runtime_checkable
class LLMClient(Protocol):
    """Unified interface for Gemini production calls and offline deterministic mocks."""

    def generate_structured(
        self,
        *,
        system_instruction: str,
        user_prompt: str,
        response_schema: type[TModel],
        model: str,
        temperature: float = 0.0,
        max_output_tokens: int = 8192,
        context: Mapping[str, Any] | None = None,
    ) -> StructuredResult[TModel]:
        """Generate a validated Pydantic response matching ``response_schema``."""
        ...

    def plan_tool_calls(
        self,
        *,
        system_instruction: str,
        user_prompt: str,
        tools: Sequence[ToolSpec],
        model: str,
        temperature: float = 0.0,
        max_output_tokens: int = 1024,
        context: Mapping[str, Any] | None = None,
    ) -> ToolTurnResult:
        """Select zero or more read-only tool invocations for the next step."""
        ...


def _unwrap_secret(api_key: SecretStr | str | None) -> str:
    if isinstance(api_key, SecretStr):
        return api_key.get_secret_value().strip()
    if isinstance(api_key, str):
        return api_key.strip()
    return ""


class GeminiLLMClient:
    """Official ``google-genai`` client with hard timeout, bounded retry, and cost accounting."""

    def __init__(
        self,
        *,
        api_key: SecretStr | str | None,
        timeout_seconds: float = 30.0,
        max_retries: int = 3,
        base_backoff_seconds: float = 0.5,
        _client: Any | None = None,
        _sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._max_retries = max(0, max_retries)
        self._base_backoff = max(0.05, base_backoff_seconds)
        self._sleep = _sleep

        try:
            from google import genai  # noqa: PLC0415
            from google.genai import errors, types  # noqa: PLC0415
        except ImportError as exc:  # pragma: no cover - verified when extra is omitted
            msg = "google-genai is required for GeminiLLMClient; install with `uv sync --extra llm`"
            raise ImportError(msg) from exc

        self._api_error_cls = errors.APIError
        self._types = types

        if _client is not None:
            self._client = _client
        else:
            raw_key = _unwrap_secret(api_key)
            if not raw_key:
                msg = "GEMINI_API_KEY is required when llm_provider='gemini'"
                raise ValueError(msg)
            timeout_ms = max(1000, int(timeout_seconds * 1000))
            self._client = genai.Client(
                api_key=raw_key,
                http_options=types.HttpOptions(timeout=timeout_ms),
            )

    def _call_with_backoff(self, *, model: str, contents: str, config: Any) -> Any:
        attempt = 0
        while True:
            try:
                return self._client.models.generate_content(
                    model=model,
                    contents=contents,
                    config=config,
                )
            except Exception as exc:
                is_transient = (
                    isinstance(exc, self._api_error_cls)
                    and getattr(exc, "code", None) in _TRANSIENT_HTTP_CODES
                )
                if is_transient and attempt < self._max_retries:
                    delay = min(self._base_backoff * (2**attempt), 8.0)
                    self._sleep(delay)
                    attempt += 1
                    continue
                msg = f"Gemini request failed for {model}: {redact_secrets(str(exc))}"
                raise LLMClientError(msg) from exc

    @staticmethod
    def _extract_usage(response: Any, *, model: str, latency_ms: float) -> LLMUsage:
        meta = getattr(response, "usage_metadata", None)
        input_tokens = int(getattr(meta, "prompt_token_count", None) or 0)
        candidates_tokens = int(getattr(meta, "candidates_token_count", None) or 0)
        thoughts_tokens = int(getattr(meta, "thoughts_token_count", None) or 0)
        output_tokens = candidates_tokens + thoughts_tokens
        cost = estimate_cost_usd(
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )
        return LLMUsage(
            model=model,
            input_tokens=input_tokens,
            candidates_tokens=candidates_tokens,
            thoughts_tokens=thoughts_tokens,
            output_tokens=output_tokens,
            cost_usd=cost,
            latency_ms=round(latency_ms, 3),
        )

    def generate_structured(
        self,
        *,
        system_instruction: str,
        user_prompt: str,
        response_schema: type[TModel],
        model: str,
        temperature: float = 0.0,
        max_output_tokens: int = 8192,
        context: Mapping[str, Any] | None = None,  # noqa: ARG002
    ) -> StructuredResult[TModel]:
        types = self._types
        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            response_mime_type="application/json",
            response_json_schema=response_schema.model_json_schema(),
        )
        t0 = time.perf_counter()
        response = self._call_with_backoff(model=model, contents=user_prompt, config=config)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        usage = self._extract_usage(response, model=model, latency_ms=latency_ms)

        parsed_obj = getattr(response, "parsed", None)
        raw_text = str(getattr(response, "text", None) or "")
        if isinstance(parsed_obj, response_schema):
            return StructuredResult(parsed=parsed_obj, raw_text=raw_text, usage=usage)
        try:
            validated = response_schema.model_validate_json(raw_text)
        except Exception as exc:
            msg = f"Failed to validate structured output for {response_schema.__name__}: {exc}"
            raise LLMClientError(msg) from exc
        return StructuredResult(parsed=validated, raw_text=raw_text, usage=usage)

    def plan_tool_calls(
        self,
        *,
        system_instruction: str,
        user_prompt: str,
        tools: Sequence[ToolSpec],
        model: str,
        temperature: float = 0.0,
        max_output_tokens: int = 1024,
        context: Mapping[str, Any] | None = None,  # noqa: ARG002
    ) -> ToolTurnResult:
        types = self._types
        declarations = [
            types.FunctionDeclaration(
                name=spec.name,
                description=spec.description,
                parameters_json_schema=spec.parameters_json_schema,
            )
            for spec in tools
        ]
        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            tools=[types.Tool(function_declarations=declarations)],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        t0 = time.perf_counter()
        response = self._call_with_backoff(model=model, contents=user_prompt, config=config)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        usage = self._extract_usage(response, model=model, latency_ms=latency_ms)

        raw_calls = getattr(response, "function_calls", None) or []
        calls = tuple(
            ToolCall(
                name=str(getattr(call, "name", "")),
                arguments=dict(getattr(call, "args", None) or {}),
                call_id=getattr(call, "id", None),
            )
            for call in raw_calls
            if getattr(call, "name", None)
        )
        rationale = str(getattr(response, "text", None) or "").strip()
        return ToolTurnResult(tool_calls=calls, rationale=rationale, usage=usage)


def _mock_usage(model: str, prompt_text: str, output_text: str, *, latency_ms: float) -> LLMUsage:
    input_tokens = max(80, len(prompt_text) // 4)
    candidates_tokens = max(40, len(output_text) // 4)
    thoughts_tokens = 24 if "hydrogen" in model or "carbon" in model else 0
    output_tokens = candidates_tokens + thoughts_tokens
    cost = estimate_cost_usd(model=model, input_tokens=input_tokens, output_tokens=output_tokens)
    return LLMUsage(
        model=model,
        input_tokens=input_tokens,
        candidates_tokens=candidates_tokens,
        thoughts_tokens=thoughts_tokens,
        output_tokens=output_tokens,
        cost_usd=cost,
        latency_ms=latency_ms,
    )


def _select_mock_weights_and_action(
    *,
    quant_bundle: QuantEvidenceBundle,
    asof_date: dt.date,
    proposed_weights: dict[str, float] | None,
    prior_decisions: Sequence[EpisodicDecision],
    limits: PolicyLimits,
) -> tuple[Literal["rebalance", "hold_previous", "defensive_freeze"], dict[str, float]]:
    tel = quant_bundle.telemetry
    spy_ceiling: float | None = None
    if tel.is_stale and prior_decisions:
        spy_ceiling = float(prior_decisions[0].recommended_weights.get("SPY", limits.max_spy))

    if tel.is_stale:
        base = {asset: float(tel.target_weights.get(asset, 0.0)) for asset in ALLOWED_RISK_ASSETS}
        return "defensive_freeze", clamp_weights_to_policy(base, limits, spy_ceiling=spy_ceiling)

    if asof_date >= dt.date(2017, 1, 1) and (
        tel.confidence < 0.55 or tel.normalised_entropy >= 0.55
    ):
        base = (
            dict(prior_decisions[0].recommended_weights)
            if prior_decisions
            else {asset: float(tel.target_weights.get(asset, 0.0)) for asset in ALLOWED_RISK_ASSETS}
        )
        return "hold_previous", clamp_weights_to_policy(base, limits, spy_ceiling=spy_ceiling)

    if proposed_weights is not None:
        base = {asset: float(proposed_weights.get(asset, 0.0)) for asset in ALLOWED_RISK_ASSETS}
    else:
        base = {asset: float(tel.target_weights.get(asset, 0.0)) for asset in ALLOWED_RISK_ASSETS}
    return "rebalance", clamp_weights_to_policy(base, limits, spy_ceiling=spy_ceiling)


def _build_mock_claims(quant_bundle: QuantEvidenceBundle) -> list[CitedClaim]:
    tel = quant_bundle.telemetry
    claims: list[CitedClaim] = [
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
        CitedClaim(
            metric_key="normalised_entropy",
            stated_value=round(tel.normalised_entropy, 4),
            unit="ratio",
            source_ref="telemetry.normalised_entropy",
        ),
    ]
    for feat_key in (
        "vix_term_spread",
        "absorption_delta",
        "defensive_correlation",
        "spy_tlt_corr",
    ):
        feat_val = tel.features.get(feat_key)
        if feat_val is not None:
            claims.append(
                CitedClaim(
                    metric_key=feat_key,
                    stated_value=round(feat_val, 4),
                    unit="ratio",
                    source_ref=f"telemetry.features.{feat_key}",
                )
            )
    if quant_bundle.stress_test is not None:
        pm = quant_bundle.stress_test.proposed_metrics
        claims.extend(
            [
                CitedClaim(
                    metric_key="var_95",
                    stated_value=round(pm.var_95, 4),
                    unit="ratio",
                    source_ref="stress_test.proposed_metrics.var_95",
                ),
                CitedClaim(
                    metric_key="cvar_95",
                    stated_value=round(pm.cvar_95, 4),
                    unit="ratio",
                    source_ref="stress_test.proposed_metrics.cvar_95",
                ),
                CitedClaim(
                    metric_key="max_drawdown",
                    stated_value=round(pm.max_drawdown, 4),
                    unit="ratio",
                    source_ref="stress_test.proposed_metrics.max_drawdown",
                ),
                CitedClaim(
                    metric_key="sharpe_delta_vs_default",
                    stated_value=round(quant_bundle.stress_test.sharpe_delta_vs_default, 4),
                    unit="ratio",
                    source_ref="stress_test.sharpe_delta_vs_default",
                ),
            ]
        )
    return claims


def _build_clean_memo(context: Mapping[str, Any]) -> CommitteeMemo:
    quant_bundle: QuantEvidenceBundle = context["quant_bundle"]
    rag_result: PolicyRetrievalResult = context["rag_result"]
    prior_decisions: Sequence[EpisodicDecision] = context.get("prior_decisions", ())
    asof_date: dt.date = context["asof_date"]
    proposed_weights: dict[str, float] | None = context.get("proposed_weights")
    tel = quant_bundle.telemetry

    ack: list[str] = [f"is_stale={tel.is_stale}", f"session_date={tel.session_date.isoformat()}"]
    ack.extend(tel.warnings)
    if quant_bundle.comparison is not None and quant_bundle.comparison.disagreement_detected:
        pairs = ", ".join(quant_bundle.comparison.disagreement_pairs)
        ack.append(f"cross-model disagreement detected: {pairs}")

    claims = _build_mock_claims(quant_bundle)

    if not rag_result.sufficient_evidence:
        return CommitteeMemo(
            regime_assessment=tel.regime,
            recommended_weights=clamp_weights_to_policy(
                {asset: float(tel.target_weights.get(asset, 0.0)) for asset in ALLOWED_RISK_ASSETS},
                compute_policy_limits(tel.regime, asof_date, tel),
            ),
            action="abstain",
            abstention_flag=True,
            abstention_reason=rag_result.abstention_reason or "Insufficient policy evidence.",
            data_quality_acknowledgement=ack,
            key_claims=claims,
            cited_chunk_ids=[],
            executive_summary=(
                f"As of {asof_date.isoformat()} (session {tel.session_date.isoformat()}), HMM "
                f"reports {tel.regime.value} with confidence {tel.confidence:.2%}. Policy evidence "
                "was insufficient, so the committee abstains cleanly without ungrounded citations."
            ),
        )

    limits = compute_policy_limits(tel.regime, asof_date, tel)
    action, weights = _select_mock_weights_and_action(
        quant_bundle=quant_bundle,
        asof_date=asof_date,
        proposed_weights=proposed_weights,
        prior_decisions=prior_decisions,
        limits=limits,
    )
    cited_ids = [chunk.chunk_id for chunk in rag_result.chunks]

    summary_parts = [
        f"As of {asof_date.isoformat()} (session {tel.session_date.isoformat()}), HMM "
        f"classifies {tel.regime.value} with {tel.confidence:.1%} confidence, "
        f"risk_off_mass {tel.risk_off_mass:.1%}, and normalised_entropy "
        f"{tel.normalised_entropy:.2f}.",
        f"Action={action} under {limits.policy_id}: SPY={weights['SPY']:.2%}, "
        f"TLT={weights['TLT']:.2%}, GLD={weights['GLD']:.2%}, CASH={weights['CASH']:.2%}.",
    ]
    vix_spread = tel.features.get("vix_term_spread")
    abs_delta = tel.features.get("absorption_delta")
    if vix_spread is not None and abs_delta is not None:
        summary_parts.append(
            f"Macro stress features show vix_term_spread={vix_spread:+.3f} and "
            f"absorption_delta={abs_delta:+.3f}."
        )
    if limits.corr_break_active:
        summary_parts.append(
            f"POL-CORR-001 triggered (defensive_correlation="
            f"{tel.features.get('defensive_correlation', 0.0):.3f}, "
            f"spy_tlt_corr={tel.features.get('spy_tlt_corr', 0.0):.3f})."
        )
    if tel.is_stale:
        summary_parts.append(
            "Telemetry is stale (is_stale=True); defensive_freeze prohibits SPY risk expansion."
        )
    elif any(w.startswith("asof_not_in_panel:") for w in tel.warnings):
        summary_parts.append(
            f"asof_not_in_panel noted using last available session {tel.session_date.isoformat()} "
            "without assuming a market holiday."
        )
    if prior_decisions:
        prev = prior_decisions[0]
        summary_parts.append(
            f"Prior episodic committee decision on {prev.asof_date.isoformat()} was "
            f"{prev.regime.value} ({prev.action})."
        )

    return CommitteeMemo(
        regime_assessment=tel.regime,
        recommended_weights=weights,
        action=action,
        abstention_flag=False,
        abstention_reason=None,
        data_quality_acknowledgement=ack,
        key_claims=claims,
        cited_chunk_ids=cited_ids,
        executive_summary=" ".join(summary_parts),
    )


class ScriptedMockLLM:
    """Deterministic offline ``LLMClient`` supporting fault-injection & telemetry modes."""

    def __init__(self, mode: MockMode = "clean") -> None:
        self.mode: MockMode = mode
        self.tool_call_turns = 0
        self.structured_calls = 0

    def plan_tool_calls(
        self,
        *,
        system_instruction: str,
        user_prompt: str,
        tools: Sequence[ToolSpec],  # noqa: ARG002
        model: str,
        temperature: float = 0.0,  # noqa: ARG002
        max_output_tokens: int = 1024,  # noqa: ARG002
        context: Mapping[str, Any] | None = None,
    ) -> ToolTurnResult:
        self.tool_call_turns += 1
        ctx = context or {}
        asof_date: dt.date = ctx["asof_date"]
        dataset_profile: str = str(ctx.get("dataset_profile", "synthetic"))
        intent: str = str(ctx.get("intent", "committee_review"))
        query_lower = str(ctx.get("user_query", user_prompt)).lower()
        already_called = set(ctx.get("already_called_tools", ()))
        telemetry = ctx.get("telemetry")
        proposed_weights = ctx.get("proposed_weights")

        calls: list[ToolCall] = []
        if "get_regime_telemetry" not in already_called:
            calls.append(
                ToolCall(
                    name="get_regime_telemetry",
                    arguments={
                        "asof": asof_date.isoformat(),
                        "dataset_profile": dataset_profile,
                        "classifier": "hmm",
                    },
                    call_id="mock_tel_1",
                )
            )
            rationale = "Fetch canonical HMM point-in-time regime telemetry."
        elif (
            telemetry is not None
            and intent != "telemetry_only"
            and self.mode != "low_cost_telemetry"
        ):
            needs_cmp = (
                telemetry.regime != MarketRegime.BULL_TREND
                or telemetry.confidence < 0.85
                or telemetry.is_stale
                or any(
                    kw in query_lower
                    for kw in (
                        "compare",
                        "disagree",
                        "consensus",
                        "hamilton",
                        "gmm",
                        "cross-model",
                        "multi-model",
                    )
                )
            )
            if needs_cmp and "compare_regime_models" not in already_called:
                calls.append(
                    ToolCall(
                        name="compare_regime_models",
                        arguments={
                            "asof": asof_date.isoformat(),
                            "dataset_profile": dataset_profile,
                        },
                        call_id="mock_cmp_1",
                    )
                )

            needs_stress = (
                proposed_weights is not None
                or intent == "proposal_stress_test"
                or (
                    asof_date >= dt.date(2019, 1, 1)
                    and not telemetry.is_stale
                    and telemetry.confidence >= 0.55
                    and telemetry.normalised_entropy < 0.55
                )
            )
            if needs_stress and "simulate_allocation_stress" not in already_called:
                limits = compute_policy_limits(telemetry.regime, asof_date, telemetry)
                stress_weights = proposed_weights or clamp_weights_to_policy(
                    {
                        asset: float(telemetry.target_weights.get(asset, 0.0))
                        for asset in ALLOWED_RISK_ASSETS
                    },
                    limits,
                )
                calls.append(
                    ToolCall(
                        name="simulate_allocation_stress",
                        arguments={
                            "asof": asof_date.isoformat(),
                            "proposed_weights": stress_weights,
                            "dataset_profile": dataset_profile,
                        },
                        call_id="mock_stress_1",
                    )
                )
            rationale = "Run follow-up diagnostic tools driven by regime signal."
        else:
            rationale = "Quant tool sequence complete."

        prompt_text = f"{system_instruction}\n{user_prompt}"
        out_text = json.dumps([c.model_dump() for c in calls], sort_keys=True)
        usage = _mock_usage(model, prompt_text, out_text, latency_ms=2.5)
        return ToolTurnResult(tool_calls=tuple(calls), rationale=rationale, usage=usage)

    def generate_structured(
        self,
        *,
        system_instruction: str,
        user_prompt: str,
        response_schema: type[TModel],
        model: str,
        temperature: float = 0.0,  # noqa: ARG002
        max_output_tokens: int = 2048,  # noqa: ARG002
        context: Mapping[str, Any] | None = None,
    ) -> StructuredResult[TModel]:
        self.structured_calls += 1
        ctx = context or {}
        retry_count = int(ctx.get("retry_count", 0))

        if response_schema is CommitteeMemo:
            memo = _build_clean_memo(ctx)
            if self.mode == "hallucinate_numeric_once" and retry_count == 0:
                memo = memo.model_copy(
                    update={
                        "executive_summary": (
                            f"{memo.executive_summary} Projected portfolio Sharpe of 4.25 "
                            "and stress VaR of -1.20%."
                        )
                    }
                )
            elif self.mode == "hallucinate_citation_once" and retry_count == 0:
                memo = memo.model_copy(
                    update={"cited_chunk_ids": [*memo.cited_chunk_ids, "POL-FAKE-999#c1"]}
                )
            elif self.mode == "persistent_fault":
                memo = memo.model_copy(
                    update={
                        "recommended_weights": {"SPY": 0.98, "TLT": 0.02, "GLD": 0.0, "CASH": 0.0},
                        "action": "rebalance",
                        "executive_summary": (
                            f"{memo.executive_summary} Projected Sharpe of 4.85."
                        ),
                    }
                )
            parsed: BaseModel = memo
        elif response_schema is EditorialBrief:
            committee_memo: CommitteeMemo = ctx["committee_memo"]
            asof_date: dt.date = ctx["asof_date"]
            weights = committee_memo.recommended_weights
            market_note = (
                f"Committee note as of {asof_date.isoformat()}: regime assessed as "
                f"{committee_memo.regime_assessment.value} with action "
                f"{committee_memo.action}. Target allocation stands at "
                f"SPY {weights.get('SPY', 0.0):.2%}, TLT {weights.get('TLT', 0.0):.2%}, "
                f"GLD {weights.get('GLD', 0.0):.2%}, CASH {weights.get('CASH', 0.0):.2%}."
            )
            if self.mode == "editorial_hallucinate":
                market_note = (
                    f"{market_note} Target annualized return of 18.50% with guaranteed upside."
                )
            parsed = EditorialBrief(
                headline=(
                    f"Macro Regime Brief ({asof_date.isoformat()}): "
                    f"{committee_memo.regime_assessment.value}"
                ),
                market_note=market_note,
                key_metrics_cited=[claim.metric_key for claim in committee_memo.key_claims[:4]],
                risk_disclaimer=(
                    "Research indicator only: regime probabilities and historical stress metrics "
                    "are model-based analytical outputs and do not constitute investment advice."
                ),
            )
        else:  # pragma: no cover - defensive branch for future schemas
            msg = f"ScriptedMockLLM does not support schema {response_schema.__name__}"
            raise ValueError(msg)

        validated = response_schema.model_validate(parsed.model_dump())
        raw_text = validated.model_dump_json()
        usage = _mock_usage(
            model,
            f"{system_instruction}\n{user_prompt}",
            raw_text,
            latency_ms=4.0,
        )
        return StructuredResult(parsed=validated, raw_text=raw_text, usage=usage)


__all__ = [
    "GeminiLLMClient",
    "LLMClient",
    "LLMClientError",
    "LLMUsage",
    "MockMode",
    "ScriptedMockLLM",
    "StructuredResult",
    "ToolCall",
    "ToolSpec",
    "ToolTurnResult",
]
