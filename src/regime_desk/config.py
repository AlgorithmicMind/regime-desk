"""Configuration, secret management, model pricing, and regimelab settings builders."""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict
from regimelab.settings import (
    BacktestSettings,
    DataSettings,
    FeatureSettings,
    ModelSettings,
    Settings,
)

from regime_desk.schemas import ClassifierName

DEFAULT_SYNTHETIC_START = dt.date(2015, 1, 1)
DEFAULT_SYNTHETIC_END = dt.date(2020, 12, 31)
DEFAULT_SEED = 20260831

_API_KEY_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{12,}\b"),
    re.compile(r"\bAIza[A-Za-z0-9_-]{20,}\b"),
    re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._-]{10,}\b"),
)


class ModelPricing(BaseModel):
    """USD pricing per 1M input/output tokens for a Gemini model."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    input_per_1m_usd: float = Field(ge=0.0)
    output_per_1m_usd: float = Field(ge=0.0)


MODEL_COST_TABLE: dict[str, ModelPricing] = {
    "gemini-3.5-flash-lite": ModelPricing(input_per_1m_usd=0.30, output_per_1m_usd=2.50),
    "gemini-4-hydrogen": ModelPricing(input_per_1m_usd=1.50, output_per_1m_usd=7.50),
    "gemini-3.8-flash": ModelPricing(input_per_1m_usd=0.50, output_per_1m_usd=3.00),
    "gemini-4-carbon": ModelPricing(input_per_1m_usd=2.50, output_per_1m_usd=12.00),
}


def estimate_cost_usd(
    model: str,
    input_tokens: int,
    output_tokens: int,
    cost_table: Mapping[str, ModelPricing] = MODEL_COST_TABLE,
) -> float:
    """Estimate USD cost for a model call, falling back conservatively to frontier pricing."""
    pricing = cost_table.get(model) or cost_table.get(
        "gemini-4-hydrogen",
        ModelPricing(input_per_1m_usd=1.50, output_per_1m_usd=7.50),
    )
    in_cost = (max(0, input_tokens) / 1_000_000.0) * pricing.input_per_1m_usd
    out_cost = (max(0, output_tokens) / 1_000_000.0) * pricing.output_per_1m_usd
    return round(in_cost + out_cost, 8)


class DeskSettings(BaseSettings):
    """Runtime settings for regime-desk loaded from environment or `.env`."""

    model_config = SettingsConfigDict(
        env_prefix="REGIME_DESK_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        frozen=True,
    )

    llm_provider: Literal["mock", "gemini"] = "mock"
    gemini_api_key: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("REGIME_DESK_GEMINI_API_KEY", "GEMINI_API_KEY"),
    )
    gemini_model_light: str = Field(
        default="gemini-3.5-flash-lite",
        validation_alias=AliasChoices("REGIME_DESK_GEMINI_MODEL_LIGHT", "GEMINI_MODEL_LIGHT"),
    )
    gemini_model_frontier: str = Field(
        default="gemini-4-hydrogen",
        validation_alias=AliasChoices(
            "REGIME_DESK_GEMINI_MODEL_FRONTIER",
            "GEMINI_MODEL_FRONTIER",
        ),
    )
    max_cost_usd: float = Field(default=0.05, gt=0.0)
    max_retries: int = Field(default=2, ge=0, le=5)
    db_path: Path = Path(".cache/regime_desk.sqlite")
    cache_dir: Path = Path(".cache/regimelab")
    fixtures_dir: Path = Path(".cache/fixtures")


def redact_secrets(text: str, settings: DeskSettings | None = None) -> str:
    """Redact API keys, Bearer tokens, and host home paths from logs and traces."""
    if not text:
        return text

    redacted = text
    if settings is not None and settings.gemini_api_key is not None:
        raw = settings.gemini_api_key.get_secret_value()
        if len(raw) >= 6:
            redacted = redacted.replace(raw, "[REDACTED]")

    for pattern in _API_KEY_PATTERNS:
        redacted = pattern.sub("[REDACTED]", redacted)

    home_str = str(Path.home())
    if home_str:
        redacted = redacted.replace(home_str, "~")
        redacted = redacted.replace(home_str.replace("\\", "/"), "~")

    return redacted


def build_regimelab_settings(
    *,
    provider: str = "synthetic",
    cache_dir: Path,
    artifacts_dir: Path,
    classifier: ClassifierName = "hmm",
    n_states: int = 3,
    seed: int = DEFAULT_SEED,
    start: dt.date = DEFAULT_SYNTHETIC_START,
    end: dt.date = DEFAULT_SYNTHETIC_END,
) -> Settings:
    """Build an explicit, environment-isolated ``regimelab.settings.Settings``.

    All five top-level fields are supplied explicitly via ``init_settings``,
    which takes highest precedence in ``regimelab.settings.Settings`` so host
    ``REGIMELAB_*`` variables or local TOML files cannot leak into runs.
    """
    if provider in ("yahoo", "yfinance"):
        provider_literal: Literal["parquet", "synthetic", "yfinance"] = "yfinance"
    elif provider == "parquet":
        provider_literal = "parquet"
    else:
        provider_literal = "synthetic"
    data_cfg = DataSettings(
        provider=provider_literal,
        start=start,
        end=end,
        cache_dir=cache_dir,
    )
    feature_cfg = FeatureSettings(
        absorption_window=120,
        absorption_delta_long=60,
        breadth_sma=60,
        breadth_momentum_window=20,
        correlation_window=20,
        volatility_window=10,
        trailing_return_window=10,
    )
    model_cfg = ModelSettings(
        classifier=classifier,
        n_states=n_states,
        seed=seed,
        n_init=2,
        max_iter=100,
        min_train_observations=252,
        covariance_type="diag",
        verbose=False,
    )
    backtest_cfg = BacktestSettings(
        refit_frequency_days=63,
        transaction_cost_bps=5.0,
        confidence_floor=0.55,
    )
    return Settings(
        data=data_cfg,
        features=feature_cfg,
        model=model_cfg,
        backtest=backtest_cfg,
        artifacts_dir=artifacts_dir,
    )


__all__ = [
    "DEFAULT_SEED",
    "DEFAULT_SYNTHETIC_END",
    "DEFAULT_SYNTHETIC_START",
    "MODEL_COST_TABLE",
    "DeskSettings",
    "ModelPricing",
    "build_regimelab_settings",
    "estimate_cost_usd",
    "redact_secrets",
]
