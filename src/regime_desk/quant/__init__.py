"""Quantitative adapters and deterministic scenario fixtures backed by regimelab."""

from __future__ import annotations

from regime_desk.quant.scenarios import SCENARIOS, ScenarioSpec, get_scenario
from regime_desk.quant.service import (
    DEFAULT_CORR_BREAK_END,
    RegimeLabService,
    ensure_parquet_fixtures,
)

__all__ = [
    "DEFAULT_CORR_BREAK_END",
    "SCENARIOS",
    "RegimeLabService",
    "ScenarioSpec",
    "ensure_parquet_fixtures",
    "get_scenario",
]
