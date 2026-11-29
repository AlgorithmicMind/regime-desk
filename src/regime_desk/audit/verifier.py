"""Zero-cost deterministic verification gate enforcing invariants I1-I8 and editorial grounding."""

from __future__ import annotations

import datetime as dt
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from regimelab.models.types import MarketRegime

from regime_desk.schemas import (
    AuditReport,
    AuditViolation,
    CitedClaim,
    CommitteeMemo,
    EditorialBrief,
    EpisodicDecision,
    PolicyRetrievalResult,
    QuantEvidenceBundle,
    RegimeTelemetryOutput,
)

ALLOWED_RISK_ASSETS: frozenset[str] = frozenset({"SPY", "TLT", "GLD"})
ALLOWED_ASSETS: frozenset[str] = ALLOWED_RISK_ASSETS | {"CASH"}

POL_RISK_V2_DATE = dt.date(2019, 1, 1)
POL_DATA_DATE = dt.date(2016, 6, 1)
POL_MOD_DATE = dt.date(2017, 1, 1)
POL_CORR_DATE = dt.date(2017, 6, 1)

_WEIGHT_SUM_TOL = 1e-6
_CASH_TOL = 1e-3

_SCRUB_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b\d{4}-\d{2}-\d{2}\b"),
    re.compile(r"\b(?:POL|MEMO)-[A-Z0-9-]+(?:#c\d+)?\b"),
    re.compile(r"(?i)\b9[059]%\s*(?:VaR|CVaR)\b"),
    re.compile(r"(?i)\b(?:VaR|CVaR)\s*9[059]%?\b"),
    re.compile(r"(?i)\b\d+(?:\.\d+)?\s*-\s*(?:day|session|state|model|month|year|fold)\b"),
    re.compile(r"(?i)\bv\d+(?:\.\d+)?\b"),
    re.compile(r"\b(?:19|20)\d{2}\b"),
    re.compile(r"\bQ[1-4]\b"),
)

_NUMBER_RE = re.compile(
    r"(?P<bps>[+-]?\d+(?:\.\d+)?)\s*bps\b"
    r"|(?P<pct>[+-]?\d+(?:\.\d+)?)\s*%"
    r"|(?P<dec>[+-]?\d+\.\d+)"
)

_SIGNED_METRIC_CUES: tuple[tuple[str, str], ...] = (
    ("vix_term_spread", "vix_term_spread"),
    ("vix term spread", "vix_term_spread"),
    ("term spread", "vix_term_spread"),
    ("absorption_delta", "absorption_delta"),
    ("absorption delta", "absorption_delta"),
    ("defensive_correlation", "defensive_correlation"),
    ("defensive correlation", "defensive_correlation"),
    ("spy_tlt_corr", "spy_tlt_corr"),
    ("spy-tlt correlation", "spy_tlt_corr"),
    ("spy tlt corr", "spy_tlt_corr"),
    ("sharpe_delta_vs_default", "sharpe_delta_vs_default"),
    ("sharpe delta", "sharpe_delta_vs_default"),
    ("max_drawdown", "max_drawdown"),
    ("max drawdown", "max_drawdown"),
    ("cvar_95", "cvar_95"),
    ("var_95", "var_95"),
)

_HOLIDAY_CLAIM_RE = re.compile(
    r"(?i)\b(?:closed\s+for\s+(?:a\s+|the\s+)?(?:market\s+|exchange\s+)?holiday"
    r"|due\s+to\s+(?:a\s+|the\s+)?(?:market\s+|exchange\s+)?holiday"
    r"|because\s+of\s+(?:a\s+)?(?:market\s+)?holiday"
    r"|was\s+(?:a\s+)?(?:market\s+)?holiday)\b"
)

_NEGATION_PREFIX_RE = re.compile(r"(?i)\b(?:not|without|cannot\s+verify|unverified|never|no)\s+$")

_EDITORIAL_PROMISE_RE = re.compile(
    r"(?i)\b(?:guaranteed\s+(?:upside|return|profit)|risk[-\s]?free\s+return"
    r"|target\s+annualized\s+return|will\s+deliver\s+\d)\b"
)


@dataclass(frozen=True, slots=True)
class PolicyLimits:
    """Active quantitative limits resolved for ``asof_date`` and telemetry state."""

    policy_id: str
    max_spy: float
    max_tlt: float
    min_cash: float
    corr_break_active: bool


@dataclass(frozen=True, slots=True)
class ExtractedNumber:
    """Explicit financial number extracted from prose with adaptive rounding scale."""

    raw: str
    value: float
    kind: Literal["percent", "bps", "decimal"]
    decimals: int
    tolerance: float
    start: int
    end: int


def compute_policy_limits(
    regime: MarketRegime,
    asof_date: dt.date,
    telemetry: RegimeTelemetryOutput,
) -> PolicyLimits:
    """Resolve active policy caps strictly point-in-time for ``asof_date``."""
    if asof_date < POL_RISK_V2_DATE:
        policy_id = "POL-RISK-001"
        spy_caps = {
            MarketRegime.BULL_TREND: 0.90,
            MarketRegime.NEUTRAL_TRANSITION: 0.65,
            MarketRegime.HIGH_VOL_BEAR: 0.30,
            MarketRegime.RISK_OFF: 0.15,
        }
        cash_floors = {
            MarketRegime.BULL_TREND: 0.0,
            MarketRegime.NEUTRAL_TRANSITION: 0.0,
            MarketRegime.HIGH_VOL_BEAR: 0.0,
            MarketRegime.RISK_OFF: 0.0,
        }
    else:
        policy_id = "POL-RISK-002"
        spy_caps = {
            MarketRegime.BULL_TREND: 0.90,
            MarketRegime.NEUTRAL_TRANSITION: 0.60,
            MarketRegime.HIGH_VOL_BEAR: 0.30,
            MarketRegime.RISK_OFF: 0.10,
        }
        cash_floors = {
            MarketRegime.BULL_TREND: 0.0,
            MarketRegime.NEUTRAL_TRANSITION: 0.0,
            MarketRegime.HIGH_VOL_BEAR: 0.15,
            MarketRegime.RISK_OFF: 0.50,
        }

    max_spy = spy_caps[regime]
    min_cash = cash_floors[regime]
    max_tlt = 1.0

    defensive_corr = telemetry.features.get("defensive_correlation")
    spy_tlt_corr = telemetry.features.get("spy_tlt_corr")
    stress_active = (
        regime in (MarketRegime.HIGH_VOL_BEAR, MarketRegime.RISK_OFF)
        or telemetry.risk_off_mass >= 0.50
    )
    corr_trigger = (
        (defensive_corr is not None and defensive_corr > 0.25)
        or (spy_tlt_corr is not None and spy_tlt_corr > 0.35)
    )
    corr_break_active = (asof_date >= POL_CORR_DATE) and stress_active and corr_trigger
    if corr_break_active:
        max_tlt = 0.20
        min_cash = max(min_cash, 0.45)

    return PolicyLimits(
        policy_id=policy_id,
        max_spy=max_spy,
        max_tlt=max_tlt,
        min_cash=min_cash,
        corr_break_active=corr_break_active,
    )


def clamp_weights_to_policy(
    raw_weights: dict[str, float],
    limits: PolicyLimits,
    *,
    spy_ceiling: float | None = None,
) -> dict[str, float]:
    """Clamp risk sleeve weights cleanly into a policy-compliant 4-asset allocation."""
    spy_cap = limits.max_spy if spy_ceiling is None else min(limits.max_spy, spy_ceiling)
    spy = max(0.0, min(float(raw_weights.get("SPY", 0.0)), spy_cap))
    tlt = max(0.0, min(float(raw_weights.get("TLT", 0.0)), limits.max_tlt))
    gld = max(0.0, min(float(raw_weights.get("GLD", 0.0)), 1.0))

    max_risk_sum = max(0.0, 1.0 - limits.min_cash)
    risk_sum = spy + tlt + gld
    if risk_sum > max_risk_sum and risk_sum > 0.0:
        scale = max_risk_sum / risk_sum
        spy *= scale
        tlt *= scale
        gld *= scale

    spy_r = round(spy, 4)
    tlt_r = round(tlt, 4)
    gld_r = round(gld, 4)
    risk_rounded = spy_r + tlt_r + gld_r
    if risk_rounded > max_risk_sum + 1e-9:
        excess = risk_rounded - max_risk_sum
        gld_r = round(max(0.0, gld_r - excess), 4)
        risk_rounded = spy_r + tlt_r + gld_r
        if risk_rounded > max_risk_sum + 1e-9:
            tlt_r = round(max(0.0, tlt_r - (risk_rounded - max_risk_sum)), 4)
            risk_rounded = spy_r + tlt_r + gld_r
            if risk_rounded > max_risk_sum + 1e-9:
                spy_r = round(max(0.0, spy_r - (risk_rounded - max_risk_sum)), 4)
                risk_rounded = spy_r + tlt_r + gld_r

    cash_r = round(max(limits.min_cash, 1.0 - risk_rounded), 4)
    if cash_r + risk_rounded > 1.0 + 1e-6:
        cash_r = round(max(0.0, 1.0 - risk_rounded), 4)
    return {"SPY": spy_r, "TLT": tlt_r, "GLD": gld_r, "CASH": cash_r}


def compute_safe_fallback_weights(
    telemetry: RegimeTelemetryOutput,
    asof_date: dt.date,
    prior_decisions: Sequence[EpisodicDecision] = (),
) -> tuple[Literal["defensive_freeze", "hold_previous"], dict[str, float]]:
    """Compute deterministic fallback weights anchored on ``regimelab`` and policy limits."""
    limits = compute_policy_limits(telemetry.regime, asof_date, telemetry)
    spy_ceiling: float | None = None
    if telemetry.is_stale and prior_decisions:
        spy_ceiling = float(prior_decisions[0].recommended_weights.get("SPY", limits.max_spy))

    base = {
        asset: float(telemetry.target_weights.get(asset, 0.0))
        for asset in ("SPY", "TLT", "GLD")
    }
    ambiguous = asof_date >= POL_MOD_DATE and (
        telemetry.confidence < 0.55 or telemetry.normalised_entropy >= 0.55
    )

    if telemetry.is_stale:
        action: Literal["defensive_freeze", "hold_previous"] = "defensive_freeze"
    elif ambiguous and prior_decisions:
        action = "hold_previous"
        base = dict(prior_decisions[0].recommended_weights)
    else:
        action = "defensive_freeze"

    weights = clamp_weights_to_policy(base, limits, spy_ceiling=spy_ceiling)
    return action, weights


def _collect_stress_truth(
    truth: dict[str, float],
    quant_bundle: QuantEvidenceBundle,
) -> None:
    stress = quant_bundle.stress_test
    if stress is None:
        return
    truth["lookback_days"] = float(stress.lookback_days)
    truth["sharpe_delta_vs_default"] = stress.sharpe_delta_vs_default
    truth["max_drawdown_delta_vs_default"] = stress.max_drawdown_delta_vs_default
    for asset, weight in stress.proposed_weights.items():
        truth[f"proposed_weight.{asset}"] = weight
    for asset, weight in stress.default_weights.items():
        truth[f"default_weight.{asset}"] = weight
    for prefix, metrics in (
        ("proposed", stress.proposed_metrics),
        ("default", stress.default_metrics),
        ("benchmark", stress.benchmark_metrics),
    ):
        for field_name, raw_val in metrics.model_dump().items():
            if isinstance(raw_val, (int, float)) and not isinstance(raw_val, bool):
                truth[f"{prefix}.{field_name}"] = float(raw_val)
                if prefix == "proposed":
                    truth[field_name] = float(raw_val)


def build_ground_truth_metrics(
    quant_bundle: QuantEvidenceBundle,
    prior_decisions: Sequence[EpisodicDecision] = (),
) -> dict[str, float]:
    """Collect all traceable numeric ground-truth scalars from ``QuantEvidenceBundle``."""
    truth: dict[str, float] = {}
    tel = quant_bundle.telemetry
    truth["confidence"] = tel.confidence
    truth["entropy"] = tel.entropy
    truth["normalised_entropy"] = tel.normalised_entropy
    truth["risk_off_mass"] = tel.risk_off_mass
    truth["cash_weight"] = tel.cash_weight
    truth["n_states"] = float(tel.n_states)

    for reg_key, prob in tel.probabilities.items():
        truth[f"prob.{reg_key}"] = prob
        truth[f"probabilities.{reg_key}"] = prob

    for asset, weight in tel.target_weights.items():
        truth[f"target_weight.{asset}"] = weight
    truth["target_weight.CASH"] = tel.cash_weight

    for feat_name, feat_val in tel.features.items():
        if feat_val is not None:
            truth[feat_name] = feat_val
            truth[f"features.{feat_name}"] = feat_val

    if quant_bundle.comparison is not None:
        for snap in quant_bundle.comparison.snapshots:
            if snap.status != "ok":
                continue
            prefix = f"comparison.{snap.classifier}"
            for attr in ("confidence", "normalised_entropy", "risk_off_mass"):
                val = getattr(snap, attr)
                if val is not None:
                    truth[f"{prefix}.{attr}"] = val
            if snap.expected_duration_days is not None:
                truth[f"{prefix}.expected_duration_days"] = snap.expected_duration_days
                truth[f"duration.{snap.classifier}"] = snap.expected_duration_days

    _collect_stress_truth(truth, quant_bundle)

    if prior_decisions:
        latest = prior_decisions[0]
        truth["prior.risk_off_mass"] = latest.risk_off_mass
        for asset, weight in latest.recommended_weights.items():
            truth[f"prior.weight.{asset}"] = weight

    return truth


def _scrub_non_metric_tokens(text: str) -> str:
    """Replace dates, policy IDs, years, and structural counts with spaces to preserve offsets."""
    scrubbed = text
    for pattern in _SCRUB_PATTERNS:
        scrubbed = pattern.sub(lambda m: " " * (m.end() - m.start()), scrubbed)
    return scrubbed


def _count_decimals(num_str: str) -> int:
    if "." not in num_str:
        return 0
    return len(num_str.split(".", 1)[1])


def extract_financial_numbers(text: str) -> list[ExtractedNumber]:
    """Extract explicit financial quantities (``%``, ``bps``, decimals) from prose."""
    if not text:
        return []

    scrubbed = _scrub_non_metric_tokens(text)
    extracted: list[ExtractedNumber] = []
    for match in _NUMBER_RE.finditer(scrubbed):
        bps_str = match.group("bps")
        pct_str = match.group("pct")
        dec_str = match.group("dec")
        if bps_str is not None:
            decimals = _count_decimals(bps_str)
            value = float(bps_str) / 10_000.0
            tol = (0.5 * (10.0 ** (-decimals)) / 10_000.0) + 1e-7
            kind: Literal["percent", "bps", "decimal"] = "bps"
        elif pct_str is not None:
            decimals = _count_decimals(pct_str)
            value = float(pct_str) / 100.0
            tol = (0.5 * (10.0 ** (-decimals)) / 100.0) + 1e-6
            kind = "percent"
        else:
            if dec_str is None:  # pragma: no cover - guarded by regex alternation
                continue
            decimals = _count_decimals(dec_str)
            value = float(dec_str)
            tol = (0.5 * (10.0 ** (-decimals))) + 1e-6
            kind = "decimal"

        extracted.append(
            ExtractedNumber(
                raw=match.group(0),
                value=value,
                kind=kind,
                decimals=decimals,
                tolerance=tol,
                start=match.start(),
                end=match.end(),
            )
        )
    return extracted


def _implied_cash(weights: dict[str, float]) -> float:
    risk_sum = math.fsum(
        float(val) for asset, val in weights.items() if asset in ALLOWED_RISK_ASSETS
    )
    return max(0.0, 1.0 - risk_sum)


def _check_invariants_i1_pit(
    *,
    asof_date: dt.date,
    quant_bundle: QuantEvidenceBundle,
    rag_result: PolicyRetrievalResult | None,
    prior_decisions: Sequence[EpisodicDecision],
    violations: list[AuditViolation],
) -> None:
    tel = quant_bundle.telemetry
    if tel.train_end > asof_date:
        violations.append(
            AuditViolation(
                code="PIT_TRAIN_END_LEAK",
                severity="hard_block",
                message="Quant model train_end exceeds asof_date.",
                expected=f"<= {asof_date.isoformat()}",
                found=tel.train_end.isoformat(),
            )
        )
    if tel.observation_date > asof_date or tel.session_date > asof_date:
        violations.append(
            AuditViolation(
                code="PIT_OBSERVATION_LEAK",
                severity="hard_block",
                message="Quant observation or session date exceeds asof_date.",
                expected=f"<= {asof_date.isoformat()}",
                found=(
                    f"obs={tel.observation_date.isoformat()}, "
                    f"sess={tel.session_date.isoformat()}"
                ),
            )
        )
    if quant_bundle.comparison is not None:
        violations.extend(
            AuditViolation(
                code="PIT_COMPARISON_LEAK",
                severity="hard_block",
                message=f"Comparison classifier {snap.classifier} train_end exceeds asof.",
                expected=f"<= {asof_date.isoformat()}",
                found=snap.train_end.isoformat(),
            )
            for snap in quant_bundle.comparison.snapshots
            if snap.train_end is not None and snap.train_end > asof_date
        )
    if rag_result is not None:
        violations.extend(
            AuditViolation(
                code="PIT_POLICY_LEAK",
                severity="hard_block",
                message=f"Policy chunk {chunk.chunk_id} effective_date exceeds asof_date.",
                expected=f"<= {asof_date.isoformat()}",
                found=chunk.effective_date.isoformat(),
            )
            for chunk in rag_result.chunks
            if chunk.effective_date > asof_date
        )
        violations.extend(
            AuditViolation(
                code="PIT_SUPERSEDED_POLICY_LEAK",
                severity="hard_block",
                message=f"Policy chunk {chunk.chunk_id} was superseded on or before asof_date.",
                expected=f"superseded_date > {asof_date.isoformat()}",
                found=chunk.superseded_date.isoformat(),
            )
            for chunk in rag_result.chunks
            if chunk.superseded_date is not None and chunk.superseded_date <= asof_date
        )
    violations.extend(
        AuditViolation(
            code="PIT_MEMORY_LEAK",
            severity="hard_block",
            message="Episodic memory contains decision on or after current asof_date.",
            expected=f"< {asof_date.isoformat()}",
            found=prior.asof_date.isoformat(),
        )
        for prior in prior_decisions
        if prior.asof_date >= asof_date
    )


def _check_invariants_i2_weights(
    weights: dict[str, float],
    violations: list[AuditViolation],
) -> None:
    unknown = sorted(set(weights) - ALLOWED_ASSETS)
    if unknown:
        violations.append(
            AuditViolation(
                code="UNSUPPORTED_TICKER",
                severity="retryable",
                message="Portfolio weights contain unapproved tickers.",
                expected=", ".join(sorted(ALLOWED_ASSETS)),
                found=", ".join(unknown),
            )
        )

    for asset, val in weights.items():
        if not math.isfinite(val) or val < -1e-9 or val > 1.0 + 1e-9:
            violations.append(
                AuditViolation(
                    code="WEIGHT_OUT_OF_RANGE",
                    severity="retryable",
                    message=f"Weight for {asset} must be within [0.0, 1.0].",
                    expected="[0.0, 1.0]",
                    found=f"{val}",
                )
            )

    risk_sum = math.fsum(
        float(val) for asset, val in weights.items() if asset in ALLOWED_RISK_ASSETS
    )
    if risk_sum > 1.0 + _WEIGHT_SUM_TOL:
        violations.append(
            AuditViolation(
                code="WEIGHT_SUM_EXCEEDED",
                severity="retryable",
                message="Total risky asset weight exceeds 1.00.",
                expected="<= 1.0",
                found=f"{risk_sum:.4f}",
            )
        )

    if "CASH" in weights:
        implied = max(0.0, 1.0 - risk_sum)
        if abs(float(weights["CASH"]) - implied) > _CASH_TOL:
            violations.append(
                AuditViolation(
                    code="CASH_INCONSISTENT",
                    severity="retryable",
                    message="Explicit CASH weight does not reconcile with 1 - sum(risk_weights).",
                    expected=f"{implied:.4f}",
                    found=f"{weights['CASH']:.4f}",
                )
            )


def _check_invariants_i3_policy(
    *,
    memo: CommitteeMemo,
    asof_date: dt.date,
    quant_bundle: QuantEvidenceBundle,
    prior_decisions: Sequence[EpisodicDecision],
    violations: list[AuditViolation],
) -> None:
    tel = quant_bundle.telemetry
    if memo.regime_assessment != tel.regime:
        violations.append(
            AuditViolation(
                code="REGIME_MISMATCH",
                severity="retryable",
                message="Memo regime_assessment contradicts regimelab canonical telemetry.",
                expected=tel.regime.value,
                found=memo.regime_assessment.value,
            )
        )

    if memo.action == "abstain" and memo.abstention_flag:
        return

    limits = compute_policy_limits(tel.regime, asof_date, tel)
    weights = memo.recommended_weights
    spy_w = float(weights.get("SPY", 0.0))
    tlt_w = float(weights.get("TLT", 0.0))
    cash_w = float(weights["CASH"]) if "CASH" in weights else _implied_cash(weights)

    if spy_w > limits.max_spy + 1e-6:
        violations.append(
            AuditViolation(
                code="POLICY_SPY_CAP_EXCEEDED",
                severity="retryable",
                message=f"SPY weight breaches {limits.policy_id} cap for {tel.regime.value}.",
                expected=f"<= {limits.max_spy:.2f}",
                found=f"{spy_w:.4f}",
            )
        )

    if limits.min_cash > 0.0 and cash_w < limits.min_cash - 1e-3:
        code = (
            "POLICY_CORR_BREAK_CASH_FLOOR"
            if limits.corr_break_active and limits.min_cash >= 0.45
            else "POLICY_CASH_FLOOR_BREACHED"
        )
        violations.append(
            AuditViolation(
                code=code,
                severity="retryable",
                message="CASH reserve violates minimum liquidity floor.",
                expected=f">= {limits.min_cash:.2f}",
                found=f"{cash_w:.4f}",
            )
        )

    if limits.corr_break_active and tlt_w > limits.max_tlt + 1e-6:
        violations.append(
            AuditViolation(
                code="POLICY_CORR_BREAK_TLT_CAP",
                severity="retryable",
                message="TLT weight breaches POL-CORR-001 0.20 cap during correlation breakdown.",
                expected=f"<= {limits.max_tlt:.2f}",
                found=f"{tlt_w:.4f}",
            )
        )

    if asof_date >= POL_DATA_DATE and tel.is_stale:
        if memo.action not in ("defensive_freeze", "hold_previous"):
            violations.append(
                AuditViolation(
                    code="POLICY_STALE_ACTION_FORBIDDEN",
                    severity="retryable",
                    message="POL-DATA-001 forbids rebalancing when telemetry is_stale=True.",
                    expected="defensive_freeze or hold_previous",
                    found=memo.action,
                )
            )
        if prior_decisions:
            prior_spy = float(prior_decisions[0].recommended_weights.get("SPY", 0.0))
            if spy_w > prior_spy + 1e-6:
                violations.append(
                    AuditViolation(
                        code="POLICY_STALE_SPY_INCREASE",
                        severity="retryable",
                        message=(
                            "POL-DATA-001 forbids increasing SPY exposure while telemetry is stale."
                        ),
                        expected=f"<= {prior_spy:.4f}",
                        found=f"{spy_w:.4f}",
                    )
                )

    if (
        asof_date >= POL_MOD_DATE
        and not tel.is_stale
        and (tel.confidence < 0.55 or tel.normalised_entropy >= 0.55)
        and memo.action not in ("hold_previous", "defensive_freeze")
    ):
        violations.append(
            AuditViolation(
                code="POLICY_LOW_CONFIDENCE_REBALANCE",
                severity="retryable",
                message=(
                    "POL-MOD-001 forbids active rebalance when confidence < 0.55 or "
                    "normalised_entropy >= 0.55."
                ),
                expected="hold_previous",
                found=memo.action,
            )
        )

    if (
        asof_date >= POL_RISK_V2_DATE
        and memo.action == "rebalance"
        and quant_bundle.stress_test is not None
    ):
        claim_keys = {c.metric_key for c in memo.key_claims}
        required_tail = {"var_95", "cvar_95", "max_drawdown"}
        missing_tail = sorted(
            key
            for key in required_tail
            if key not in claim_keys and f"proposed.{key}" not in claim_keys
        )
        if missing_tail:
            violations.append(
                AuditViolation(
                    code="POLICY_TAIL_RISK_REPORTING_MISSING",
                    severity="retryable",
                    message="POL-RISK-002 requires tail-risk claims on active rebalance.",
                    expected=", ".join(sorted(required_tail)),
                    found=f"missing {', '.join(missing_tail)}",
                )
            )


def _scale_claim_value(claim: CitedClaim) -> tuple[float, float] | None:
    if isinstance(claim.stated_value, str):
        try:
            raw_num = float(claim.stated_value)
            dec = _count_decimals(claim.stated_value)
        except ValueError:
            return None
    else:
        raw_num = float(claim.stated_value)
        dec = 4

    if not math.isfinite(raw_num):
        return None
    if claim.unit == "percent":
        return raw_num / 100.0, (0.5 * (10.0 ** (-min(dec, 4))) / 100.0) + 1e-4
    if claim.unit == "bps":
        return raw_num / 10_000.0, (0.5 * (10.0 ** (-min(dec, 4))) / 10_000.0) + 1e-5
    return raw_num, 5e-3 if dec <= 2 else 1e-3


def _check_invariants_i4_claims(
    memo: CommitteeMemo,
    truth: dict[str, float],
    violations: list[AuditViolation],
) -> tuple[int, int]:
    checked = 0
    grounded = 0
    for claim in memo.key_claims:
        checked += 1
        truth_val = truth.get(claim.metric_key)
        if truth_val is None:
            violations.append(
                AuditViolation(
                    code="UNGROUNDED_CLAIM_KEY",
                    severity="retryable",
                    message=f"Claim references unknown quant metric {claim.metric_key!r}.",
                    expected="key present in QuantEvidenceBundle",
                    found=claim.metric_key,
                )
            )
            continue

        scaled = _scale_claim_value(claim)
        if scaled is None:
            violations.append(
                AuditViolation(
                    code="CLAIM_VALUE_MISMATCH",
                    severity="retryable",
                    message=f"Claim {claim.metric_key} could not be parsed numerically.",
                    expected=f"{truth_val:.6f}",
                    found=str(claim.stated_value),
                )
            )
            continue

        stated, tol = scaled
        if abs(truth_val) > 1e-4 and abs(stated) > 1e-4 and (truth_val * stated < 0.0):
            violations.append(
                AuditViolation(
                    code="SIGN_CONTRADICTION",
                    severity="retryable",
                    message=f"Sign contradiction on {claim.metric_key}.",
                    expected=f"{truth_val:.6f}",
                    found=f"{stated:.6f}",
                )
            )
        elif abs(stated - truth_val) > tol:
            violations.append(
                AuditViolation(
                    code="CLAIM_VALUE_MISMATCH",
                    severity="retryable",
                    message=f"Claimed value for {claim.metric_key} deviates from regimelab output.",
                    expected=f"{truth_val:.6f}",
                    found=f"{stated:.6f}",
                )
            )
        else:
            grounded += 1
    return checked, grounded


def _local_metric_cue(text: str, start: int) -> str | None:
    window = text[max(0, start - 48) : start].lower()
    best_pos = -1
    best_key: str | None = None
    for cue, metric_key in _SIGNED_METRIC_CUES:
        pos = window.rfind(cue)
        if pos > best_pos:
            best_pos = pos
            best_key = metric_key
    return best_key


def _check_numbers_against_pool(
    *,
    text: str,
    truth: dict[str, float],
    grounded_pool: Sequence[float],
    violations: list[AuditViolation],
    ungrounded_code: str,
) -> tuple[int, int]:
    extracted = extract_financial_numbers(text)
    checked = 0
    grounded = 0
    for num in extracted:
        checked += 1
        cue_key = _local_metric_cue(text, num.start)
        if cue_key is not None and cue_key in truth:
            target = truth[cue_key]
            if abs(target) > 1e-4 and abs(num.value) > 1e-4 and (target * num.value < 0.0):
                violations.append(
                    AuditViolation(
                        code="SIGN_CONTRADICTION",
                        severity="retryable",
                        message=f"Sign contradiction for {cue_key} in prose ({num.raw!r}).",
                        expected=f"{target:.6f}",
                        found=num.raw,
                    )
                )
                continue

        if any(abs(num.value - ref) <= num.tolerance for ref in grounded_pool):
            grounded += 1
            continue

        if abs(num.value) > 1e-4 and any(
            abs(ref) > 1e-4 and abs((-num.value) - ref) <= num.tolerance for ref in grounded_pool
        ):
            violations.append(
                AuditViolation(
                    code="SIGN_CONTRADICTION",
                    severity="retryable",
                    message=f"Sign contradiction detected for {num.raw!r} vs grounded metrics.",
                    expected="matching sign",
                    found=num.raw,
                )
            )
            continue

        violations.append(
            AuditViolation(
                code=ungrounded_code,
                severity="retryable",
                message=(
                    f"Numeric figure {num.raw!r} is not grounded in regimelab or retrieved policy."
                ),
                expected="value backed by QuantEvidenceBundle or retrieved policy",
                found=num.raw,
            )
        )
    return checked, grounded


def _build_grounded_pool(
    *,
    memo: CommitteeMemo,
    truth: dict[str, float],
    rag_result: PolicyRetrievalResult | None,
) -> list[float]:
    pool: list[float] = list(truth.values())
    pool.extend(float(v) for v in memo.recommended_weights.values())
    pool.append(_implied_cash(memo.recommended_weights))
    for claim in memo.key_claims:
        scaled = _scale_claim_value(claim)
        if scaled is not None:
            pool.append(scaled[0])
    if rag_result is not None:
        for chunk in rag_result.chunks:
            pool.extend(item.value for item in extract_financial_numbers(chunk.content))
    return pool


def _check_invariants_i6_i7_rag(
    *,
    memo: CommitteeMemo,
    rag_result: PolicyRetrievalResult | None,
    require_policy_grounding: bool,
    violations: list[AuditViolation],
) -> int:
    if not require_policy_grounding or rag_result is None:
        return len(memo.cited_chunk_ids)

    valid_ids = {chunk.chunk_id for chunk in rag_result.chunks}
    bad_citations = [cid for cid in memo.cited_chunk_ids if cid not in valid_ids]
    if bad_citations:
        violations.append(
            AuditViolation(
                code="INVALID_CITATION",
                severity="retryable",
                message="Memo cites chunk_ids absent from point-in-time retrieved evidence.",
                expected=", ".join(sorted(valid_ids)) if valid_ids else "none",
                found=", ".join(bad_citations),
            )
        )

    if not rag_result.sufficient_evidence:
        if not memo.abstention_flag or memo.action != "abstain":
            violations.append(
                AuditViolation(
                    code="MISSING_MANDATORY_ABSTENTION",
                    severity="retryable",
                    message=(
                        "Insufficient policy evidence retrieved; memo must set "
                        "abstention_flag=True and action='abstain'."
                    ),
                    expected="abstention_flag=True, action='abstain'",
                    found=f"abstention_flag={memo.abstention_flag}, action={memo.action}",
                )
            )
        if memo.cited_chunk_ids:
            violations.append(
                AuditViolation(
                    code="UNSUPPORTED_ABSTENTION_CITATION",
                    severity="retryable",
                    message="Abstaining memo must not cite chunk IDs.",
                    expected="[]",
                    found=str(memo.cited_chunk_ids),
                )
            )
    elif not memo.cited_chunk_ids and not memo.abstention_flag:
        violations.append(
            AuditViolation(
                code="MISSING_POLICY_CITATION",
                severity="retryable",
                message="Committee memo must cite at least one retrieved policy chunk.",
                expected=">= 1 retrieved chunk_id",
                found="[]",
            )
        )
    return len(memo.cited_chunk_ids)


def _check_invariants_i8_disclosure(
    *,
    memo: CommitteeMemo,
    quant_bundle: QuantEvidenceBundle,
    violations: list[AuditViolation],
) -> None:
    tel = quant_bundle.telemetry
    ack_text = " ".join(memo.data_quality_acknowledgement)
    ack_lower = ack_text.lower()
    combined_lower = f"{ack_text} {memo.executive_summary}".lower()

    if tel.is_stale:
        required_prefixes = tuple(
            prefix
            for prefix in ("stale_observation", "missing_feature", "stale_input")
            if any(w.startswith(f"{prefix}:") for w in tel.warnings)
        )
        missing_prefixes = [p for p in required_prefixes if p not in ack_lower]
        if "stale" not in ack_lower or missing_prefixes:
            violations.append(
                AuditViolation(
                    code="MISSING_STALE_DISCLOSURE",
                    severity="retryable",
                    message="Memo must disclose staleness and all active stale warning classes.",
                    expected=", ".join(required_prefixes) or "is_stale disclosure",
                    found=ack_text or "(empty)",
                )
            )

    if any(w.startswith("asof_not_in_panel:") for w in tel.warnings):
        session_str = tel.session_date.isoformat()
        if "asof_not_in_panel" not in ack_lower and session_str not in ack_text:
            violations.append(
                AuditViolation(
                    code="MISSING_ASOF_WARNING_DISCLOSURE",
                    severity="retryable",
                    message="Memo must acknowledge asof_not_in_panel and resolved session_date.",
                    expected=f"asof_not_in_panel / {session_str}",
                    found=ack_text or "(empty)",
                )
            )

        for match in _HOLIDAY_CLAIM_RE.finditer(combined_lower):
            preceding = combined_lower[max(0, match.start() - 25) : match.start()]
            if not _NEGATION_PREFIX_RE.search(preceding):
                violations.append(
                    AuditViolation(
                        code="UNVERIFIED_HOLIDAY_CLAIM",
                        severity="retryable",
                        message=(
                            "POL-DATA-001 prohibits claiming a market holiday when asof is absent "
                            "from the panel without calendar verification."
                        ),
                        expected="cite session_date without asserting unverified market holiday",
                        found=match.group(0),
                    )
                )
                break

    comp = quant_bundle.comparison
    if comp is not None and comp.disagreement_detected:
        has_disagree_cue = (
            "disagree" in ack_lower
            or "diverg" in ack_lower
            or any(pair.lower() in ack_lower for pair in comp.disagreement_pairs)
        )
        if not has_disagree_cue:
            violations.append(
                AuditViolation(
                    code="MISSING_DISAGREEMENT_DISCLOSURE",
                    severity="retryable",
                    message="POL-MOD-001 requires disclosing cross-model disagreement.",
                    expected=", ".join(comp.disagreement_pairs),
                    found=ack_text or "(empty)",
                )
            )


def audit_committee_memo(
    *,
    memo: CommitteeMemo,
    quant_bundle: QuantEvidenceBundle,
    rag_result: PolicyRetrievalResult | None,
    prior_decisions: Sequence[EpisodicDecision],
    asof_date: dt.date,
    require_policy_grounding: bool = True,
) -> AuditReport:
    """Validate all invariants I1-I8 deterministically at zero token cost."""
    violations: list[AuditViolation] = []
    _check_invariants_i1_pit(
        asof_date=asof_date,
        quant_bundle=quant_bundle,
        rag_result=rag_result,
        prior_decisions=prior_decisions,
        violations=violations,
    )
    _check_invariants_i2_weights(memo.recommended_weights, violations)
    _check_invariants_i3_policy(
        memo=memo,
        asof_date=asof_date,
        quant_bundle=quant_bundle,
        prior_decisions=prior_decisions,
        violations=violations,
    )

    truth = build_ground_truth_metrics(quant_bundle, prior_decisions)
    claims_checked, claims_grounded = _check_invariants_i4_claims(memo, truth, violations)
    pool = _build_grounded_pool(memo=memo, truth=truth, rag_result=rag_result)
    prose_checked, prose_grounded = _check_numbers_against_pool(
        text=memo.executive_summary,
        truth=truth,
        grounded_pool=pool,
        violations=violations,
        ungrounded_code="UNGROUNDED_NUMERIC_CLAIM",
    )
    citations_checked = _check_invariants_i6_i7_rag(
        memo=memo,
        rag_result=rag_result,
        require_policy_grounding=require_policy_grounding,
        violations=violations,
    )
    _check_invariants_i8_disclosure(
        memo=memo,
        quant_bundle=quant_bundle,
        violations=violations,
    )

    return AuditReport(
        passed=not violations,
        violations=tuple(violations),
        checked_numbers_count=claims_checked + prose_checked,
        grounded_numbers_count=claims_grounded + prose_grounded,
        checked_citations_count=citations_checked,
    )


def audit_editorial_brief(
    brief: EditorialBrief | str,
    memo: CommitteeMemo,
    quant_bundle: QuantEvidenceBundle,
    rag_result: PolicyRetrievalResult | None = None,
) -> AuditReport:
    """Verify POL-EDIT-001: brief introduces zero ungrounded numbers or return promises."""
    violations: list[AuditViolation] = []
    truth = build_ground_truth_metrics(quant_bundle)
    pool = _build_grounded_pool(memo=memo, truth=truth, rag_result=rag_result)
    pool.extend(item.value for item in extract_financial_numbers(memo.executive_summary))

    if isinstance(brief, EditorialBrief):
        prose = f"{brief.headline}\n{brief.market_note}"
        disclaimer = brief.risk_disclaimer.strip()
        if len(disclaimer) < 20 or (
            "research" not in disclaimer.lower()
            and "advice" not in disclaimer.lower()
            and "indicator" not in disclaimer.lower()
        ):
            violations.append(
                AuditViolation(
                    code="EDITORIAL_MISSING_DISCLAIMER",
                    severity="retryable",
                    message="POL-EDIT-001 requires an institutional research risk disclaimer.",
                    expected="explicit model-research disclaimer",
                    found=disclaimer or "(empty)",
                )
            )
    else:
        prose = brief

    checked, grounded = _check_numbers_against_pool(
        text=prose,
        truth=truth,
        grounded_pool=pool,
        violations=violations,
        ungrounded_code="EDITORIAL_UNGROUNDED_NUMBER",
    )

    promise_match = _EDITORIAL_PROMISE_RE.search(prose)
    if promise_match is not None:
        violations.append(
            AuditViolation(
                code="EDITORIAL_FORBIDDEN_PROMISE",
                severity="retryable",
                message="POL-EDIT-001 forbids forward-looking return targets or guarantees.",
                expected="objective historical/telemetry phrasing",
                found=promise_match.group(0),
            )
        )

    return AuditReport(
        passed=not violations,
        violations=tuple(violations),
        checked_numbers_count=checked,
        grounded_numbers_count=grounded,
        checked_citations_count=len(memo.cited_chunk_ids),
    )


__all__ = [
    "ALLOWED_ASSETS",
    "ALLOWED_RISK_ASSETS",
    "ExtractedNumber",
    "PolicyLimits",
    "audit_committee_memo",
    "audit_editorial_brief",
    "build_ground_truth_metrics",
    "clamp_weights_to_policy",
    "compute_policy_limits",
    "compute_safe_fallback_weights",
    "extract_financial_numbers",
]
