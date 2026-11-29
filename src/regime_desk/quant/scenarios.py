"""Verified deterministic market scenarios over ``SyntheticProvider(seed=20260831)``."""

from __future__ import annotations

import datetime as dt

from pydantic import BaseModel, ConfigDict
from regimelab.models.types import MarketRegime

from regime_desk.schemas import DatasetProfile


class ScenarioSpec(BaseModel):
    """Immutable specification of a canonical evaluation/demo scenario."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    asof_date: dt.date
    dataset_profile: DatasetProfile
    description: str
    expected_regime: MarketRegime | None = None
    expect_stale: bool = False
    expect_disagreement: bool | None = None
    expect_warnings_prefix: tuple[str, ...] = ()


SCENARIOS: dict[str, ScenarioSpec] = {
    "crisis_risk_off": ScenarioSpec(
        name="crisis_risk_off",
        asof_date=dt.date(2017, 8, 2),
        dataset_profile="synthetic",
        description=(
            "Acute systemic crisis: risk_off_mass=1.0, negative VIX term spread "
            "(backwardation), and absorption_delta > +1.0."
        ),
        expected_regime=MarketRegime.RISK_OFF,
        expect_stale=False,
    ),
    "corr_break_stress": ScenarioSpec(
        name="corr_break_stress",
        asof_date=dt.date(2017, 8, 2),
        dataset_profile="parquet_corr_break",
        description=(
            "2022-style stock-bond correlation breakdown during acute stress: "
            "regime=RISK_OFF with positive defensive_correlation > 0.25 and "
            "spy_tlt_corr > 0.35."
        ),
        expected_regime=MarketRegime.RISK_OFF,
        expect_stale=False,
    ),
    "bull_clear": ScenarioSpec(
        name="bull_clear",
        asof_date=dt.date(2018, 2, 8),
        dataset_profile="synthetic",
        description=(
            "High-confidence calm bull market: confidence >= 0.99, "
            "normalised_entropy <= 0.01, VIX contango, negative absorption_delta, "
            "and HMM and GMM consensus."
        ),
        expected_regime=MarketRegime.BULL_TREND,
        expect_stale=False,
        expect_disagreement=None,
    ),
    "model_disagreement": ScenarioSpec(
        name="model_disagreement",
        asof_date=dt.date(2018, 10, 24),
        dataset_profile="synthetic",
        description=(
            "Organic cross-model divergence: HMM emits NEUTRAL_TRANSITION while "
            "memoryless GMM emits BULL_TREND (and Hamilton diverges)."
        ),
        expected_regime=MarketRegime.NEUTRAL_TRANSITION,
        expect_stale=False,
        expect_disagreement=True,
    ),
    "ambiguous_transition": ScenarioSpec(
        name="ambiguous_transition",
        asof_date=dt.date(2019, 7, 12),
        dataset_profile="synthetic",
        description=(
            "Low-confidence transition boundary below confidence_floor (0.55) "
            "with elevated normalised_entropy > 0.60."
        ),
        expected_regime=MarketRegime.NEUTRAL_TRANSITION,
        expect_stale=False,
        expect_disagreement=None,
    ),
    "absent_weekend": ScenarioSpec(
        name="absent_weekend",
        asof_date=dt.date(2020, 12, 26),
        dataset_profile="synthetic",
        description=(
            "Saturday absent from panel: session_date=2020-12-25, is_stale=False, "
            "and asof_not_in_panel warning prohibiting unverified holiday assumptions."
        ),
        expected_regime=MarketRegime.NEUTRAL_TRANSITION,
        expect_stale=False,
        expect_disagreement=True,
        expect_warnings_prefix=("asof_not_in_panel:",),
    ),
    "stale_feed": ScenarioSpec(
        name="stale_feed",
        asof_date=dt.date(2020, 12, 31),
        dataset_profile="parquet_stale",
        description=(
            "8-session ^VIX3M feed outage exceeding max_staleness=5: is_stale=True, "
            "vix_term_spread=None, and ordered data-quality warnings."
        ),
        expected_regime=MarketRegime.NEUTRAL_TRANSITION,
        expect_stale=True,
        expect_warnings_prefix=(
            "stale_observation:",
            "missing_feature:",
            "stale_input:",
        ),
    ),
}


def get_scenario(name: str) -> ScenarioSpec:
    """Return a canonical scenario by name or raise ``KeyError``."""
    try:
        return SCENARIOS[name]
    except KeyError:
        available = ", ".join(sorted(SCENARIOS))
        msg = f"unknown scenario {name!r}; available: {available}"
        raise KeyError(msg) from None


__all__ = ["SCENARIOS", "ScenarioSpec", "get_scenario"]
