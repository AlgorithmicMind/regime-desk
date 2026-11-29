"""Read-only, cached adapter over ``regimelab`` and deterministic Parquet fixtures."""

from __future__ import annotations

import datetime as dt
import math
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd
from regimelab.backtest.engine import simulate_weights
from regimelab.backtest.walkforward import filter_frozen, oos_train_end
from regimelab.data.alignment import AlignedPanel, align_panel, truncate_asof
from regimelab.data.providers.base import OHLCV_FIELDS
from regimelab.data.providers.parquet import ParquetProvider, write_snapshot
from regimelab.data.providers.synthetic import SyntheticProvider
from regimelab.data.providers.yahoo import YahooProvider
from regimelab.features import build_feature_matrix, snapshot_at
from regimelab.features.correlation import pairwise_correlation
from regimelab.models.base import FittedRegime, InsufficientDataError, probabilities_from_row
from regimelab.models.labeling import OccupancyError
from regimelab.models.registry import build_classifier
from regimelab.models.types import (
    AllocationWeights,
    MarketRegime,
    TelemetryPayload,
)

from regime_desk.config import (
    DEFAULT_SEED,
    DEFAULT_SYNTHETIC_END,
    DEFAULT_SYNTHETIC_START,
    build_regimelab_settings,
    redact_secrets,
)
from regime_desk.schemas import (
    AllocationStressOutput,
    ClassifierName,
    ClassifierSnapshot,
    DatasetProfile,
    ModelComparisonOutput,
    PortfolioMetricsSummary,
    RegimeTelemetryOutput,
    coerce_asof_date,
)

if TYPE_CHECKING:
    from regimelab.backtest.metrics import PerformanceMetrics
    from regimelab.settings import Settings

# Default end date for the 40-session OOS SPY-TLT correlation break window.
# Aligned with the discovered ``crisis_risk_off`` date on SyntheticProvider(seed=20260831).
DEFAULT_CORR_BREAK_END = dt.date(2017, 8, 2)

_WEIGHT_SUM_TOL = 1e-6
_CASH_CONSISTENCY_TOL = 1e-4
_STALE_GAP_SESSIONS = 8
_CORR_BREAK_WINDOW_SESSIONS = 40


@dataclass(frozen=True, slots=True)
class _CachedDataset:
    settings: Settings
    panel: AlignedPanel
    features: pd.DataFrame
    benchmark_returns: pd.Series
    spy_tlt_corr_series: pd.Series | None


def _scalar_or_none(value: object) -> float | None:
    """Convert pandas/numpy scalars cleanly to ``float | None`` without NaN/Inf."""
    if value is None or bool(pd.isna(value)):  # type: ignore[call-overload]
        return None
    if isinstance(value, (int, float, np.number)):
        fval = float(value)
        return fval if math.isfinite(fval) else None
    return None


def _build_data_quality_warnings(
    *,
    asof: dt.date,
    session_date: dt.date,
    observation_date: dt.date,
    features: pd.DataFrame,
    feature_names: tuple[str, ...],
    panel: AlignedPanel,
) -> tuple[str, ...]:
    """Build deterministic data-quality warnings matching ``regimelab.pipeline``."""
    warnings: list[str] = []

    if session_date < asof:
        warnings.append(
            f"asof_not_in_panel: requested asof {asof.isoformat()} is not present "
            f"in the provided panel; last available session {session_date.isoformat()}; "
            "verify an exchange calendar to distinguish market closure from unavailable data"
        )

    if observation_date < session_date:
        warnings.append(
            f"stale_observation: regime computed on {observation_date.isoformat()}, "
            f"last session {session_date.isoformat()}"
        )

    session = features.loc[: pd.Timestamp(asof)]
    row = session.iloc[-1] if not session.empty else None
    warnings.extend(
        f"missing_feature: {name} unavailable at asof"
        for name in feature_names
        if name not in features.columns or row is None or bool(pd.isna(row[name]))
    )

    staleness = panel.staleness.loc[: pd.Timestamp(asof)]
    if not staleness.empty:
        latest = staleness.iloc[-1]
        for symbol in sorted(str(s) for s in latest.index):
            value = latest[symbol]
            if np.isfinite(value) and value > 0:
                warnings.append(
                    f"stale_input: {symbol} last observed {int(value)} sessions earlier"
                )

    warnings.extend(f"dropped_symbol: {symbol}" for symbol in panel.dropped_symbols)
    return tuple(warnings)


def _metrics_summary(metrics: PerformanceMetrics) -> PortfolioMetricsSummary:
    """Map ``regimelab`` performance metrics into our frozen DTO."""
    return PortfolioMetricsSummary(
        n_observations=metrics.n_observations,
        start=metrics.start,
        end=metrics.end,
        total_return=float(metrics.total_return),
        cagr=float(metrics.cagr),
        annual_volatility=float(metrics.annual_volatility),
        sharpe=float(metrics.sharpe),
        sortino=float(metrics.sortino),
        max_drawdown=float(metrics.max_drawdown),
        calmar=float(metrics.calmar),
        var_95=float(metrics.var_95),
        cvar_95=float(metrics.cvar_95),
        annual_turnover=_scalar_or_none(metrics.annual_turnover),
        total_cost=_scalar_or_none(metrics.total_cost),
    )


def _apply_tlt_correlation_break(
    raw: pd.DataFrame,
    *,
    corr_break_end: dt.date,
    window_sessions: int = _CORR_BREAK_WINDOW_SESSIONS,
    seed: int = DEFAULT_SEED + 7,
) -> pd.DataFrame:
    """Inject positive SPY-TLT co-movement over ``window_sessions`` ending at ``corr_break_end``."""
    mutated = raw.copy()
    eligible_idx = mutated.index[mutated.index <= pd.Timestamp(corr_break_end)]
    if len(eligible_idx) < window_sessions + 1:
        msg = (
            f"need at least {window_sessions + 1} sessions up to {corr_break_end} "
            "for correlation break fixture"
        )
        raise ValueError(msg)

    win_idx = eligible_idx[-window_sessions:]
    start_pos = int(mutated.index.get_loc(win_idx[0]))  # type: ignore[arg-type]
    end_pos = int(mutated.index.get_loc(win_idx[-1]))  # type: ignore[arg-type]

    spy_close = mutated[("SPY", "close")].to_numpy(dtype="float64")
    tlt_close = mutated[("TLT", "close")].to_numpy(dtype="float64")
    spy_log_ret = np.diff(np.log(spy_close[start_pos - 1 : end_pos + 1]))

    rng = np.random.default_rng(seed)
    synthetic_ret = 0.80 * spy_log_ret + 0.002 * rng.standard_normal(len(win_idx))

    old_tlt_close = tlt_close.copy()
    new_tlt_close = old_tlt_close.copy()
    anchor_close = float(old_tlt_close[start_pos - 1])
    new_tlt_close[start_pos : end_pos + 1] = anchor_close * np.exp(np.cumsum(synthetic_ret))

    # Preserve post-window TLT returns continuously if sessions follow corr_break_end.
    if end_pos + 1 < len(new_tlt_close):
        post_ratios = old_tlt_close[end_pos + 1 :] / old_tlt_close[end_pos:-1]
        new_tlt_close[end_pos + 1 :] = new_tlt_close[end_pos] * np.cumprod(post_ratios)

    scale = np.where(old_tlt_close > 0.0, new_tlt_close / old_tlt_close, 1.0)
    for field in ("open", "high", "low", "close"):
        col = ("TLT", field)
        mutated[col] = (mutated[col].astype("float64") * scale).clip(lower=0.01)

    return mutated


def ensure_parquet_fixtures(
    fixtures_dir: Path,
    *,
    corr_break_end: dt.date = DEFAULT_CORR_BREAK_END,
    force: bool = False,
) -> tuple[Path, Path]:
    """Create deterministic ``parquet_stale`` and ``parquet_corr_break`` snapshots."""
    stale_root = fixtures_dir / "parquet_stale"
    corr_root = fixtures_dir / "parquet_corr_break"
    stale_snap = stale_root / "snapshot"
    corr_snap = corr_root / "snapshot"
    marker_path = corr_root / ".corr_break_end"
    marker_value = f"{corr_break_end.isoformat()}:w{_CORR_BREAK_WINDOW_SESSIONS}"

    stale_ready = (stale_snap / "SPY.parquet").is_file() and (
        stale_snap / "_VIX3M.parquet"
    ).is_file()
    corr_ready = (
        (corr_snap / "SPY.parquet").is_file()
        and (corr_snap / "TLT.parquet").is_file()
        and marker_path.is_file()
        and marker_path.read_text(encoding="utf-8").strip() == marker_value
    )

    if not force and stale_ready and corr_ready:
        return stale_root, corr_root

    base_settings = build_regimelab_settings(
        provider="synthetic",
        cache_dir=fixtures_dir / "_bootstrap_cache",
        artifacts_dir=fixtures_dir / "_bootstrap_artifacts",
    )
    provider = SyntheticProvider(seed=DEFAULT_SEED)
    raw = provider.fetch(
        base_settings.data.all_symbols,
        DEFAULT_SYNTHETIC_START,
        DEFAULT_SYNTHETIC_END,
    )

    if force or not stale_ready:
        stale_raw = raw.copy()
        vix3m = base_settings.data.vix3m_symbol
        vix3m_cols = [(vix3m, field) for field in OHLCV_FIELDS]
        stale_raw.loc[stale_raw.index[-_STALE_GAP_SESSIONS:], vix3m_cols] = np.nan
        write_snapshot(stale_raw, stale_snap)

    if force or not corr_ready:
        corr_raw = _apply_tlt_correlation_break(raw, corr_break_end=corr_break_end)
        write_snapshot(corr_raw, corr_snap)
        corr_root.mkdir(parents=True, exist_ok=True)
        marker_path.write_text(marker_value, encoding="utf-8")

    return stale_root, corr_root


def _six_years_prior(asof_date: dt.date) -> dt.date:
    try:
        return asof_date.replace(year=asof_date.year - 6)
    except ValueError:
        return asof_date.replace(year=asof_date.year - 6, day=28)


class RegimeLabService:
    """Read-only, thread-safe, in-memory cached service wrapping ``regimelab``."""

    def __init__(
        self,
        *,
        cache_dir: Path | None = None,
        fixtures_dir: Path | None = None,
        corr_break_end: dt.date = DEFAULT_CORR_BREAK_END,
    ) -> None:
        base_cache = cache_dir or Path(".cache/regimelab")
        self._cache_dir = base_cache
        self._fixtures_dir = fixtures_dir or (base_cache.parent / "fixtures")
        self._corr_break_end = corr_break_end

        self._cache_lock = threading.Lock()
        self._hamilton_lock = threading.Lock()
        self._dataset_cache: dict[tuple[DatasetProfile, dt.date | None], _CachedDataset] = {}
        self._fit_cache: dict[
            tuple[DatasetProfile, ClassifierName, dt.date, dt.date],
            FittedRegime,
        ] = {}
        self._fit_locks: dict[
            tuple[DatasetProfile, ClassifierName, dt.date, dt.date],
            threading.Lock,
        ] = {}
        self._telemetry_cache: dict[
            tuple[DatasetProfile, ClassifierName, dt.date], RegimeTelemetryOutput
        ] = {}
        self._comparison_cache: dict[
            tuple[DatasetProfile, tuple[ClassifierName, ...], dt.date], ModelComparisonOutput
        ] = {}

    def _get_dataset(
        self,
        dataset_profile: DatasetProfile,
        *,
        asof_date: dt.date | None = None,
    ) -> _CachedDataset:
        ds_key: tuple[DatasetProfile, dt.date | None] = (
            ("yahoo", asof_date) if dataset_profile == "yahoo" else (dataset_profile, None)
        )
        with self._cache_lock:
            cached = self._dataset_cache.get(ds_key)
            if cached is not None:
                return cached

        if dataset_profile == "yahoo":
            if asof_date is None:
                msg = "asof_date is required when dataset_profile='yahoo'"
                raise ValueError(msg)
            settings = build_regimelab_settings(
                provider="yfinance",
                cache_dir=self._cache_dir / "yahoo",
                artifacts_dir=self._cache_dir / "artifacts_unused",
                start=_six_years_prior(asof_date),
                end=asof_date,
            )
            raw = YahooProvider().fetch(
                settings.data.all_symbols,
                settings.data.start,
                settings.data.end,
            )
        elif dataset_profile == "synthetic":
            settings = build_regimelab_settings(
                provider="synthetic",
                cache_dir=self._cache_dir,
                artifacts_dir=self._cache_dir / "artifacts_unused",
            )
            raw = SyntheticProvider(seed=settings.model.seed).fetch(
                settings.data.all_symbols,
                settings.data.start,
                settings.data.end,
            )
        else:
            stale_root, corr_root = ensure_parquet_fixtures(
                self._fixtures_dir,
                corr_break_end=self._corr_break_end,
            )
            profile_root = stale_root if dataset_profile == "parquet_stale" else corr_root
            settings = build_regimelab_settings(
                provider="parquet",
                cache_dir=profile_root,
                artifacts_dir=self._cache_dir / "artifacts_unused",
            )
            raw = ParquetProvider(profile_root / "snapshot").fetch(
                settings.data.all_symbols,
                settings.data.start,
                settings.data.end,
            )

        panel = align_panel(
            raw,
            anchor=settings.data.calendar_anchor,
            start=settings.data.start,
            end=settings.data.end,
        )
        features = build_feature_matrix(panel, settings)
        benchmark_returns = panel.log_returns([settings.data.benchmark])[settings.data.benchmark]
        spy_tlt_corr_series: pd.Series | None = None
        if "SPY" in panel.symbols and "TLT" in panel.symbols:
            pair_returns = panel.log_returns(["SPY", "TLT"])
            if len(pair_returns) >= settings.features.correlation_window:
                spy_tlt_corr_series = pairwise_correlation(
                    pair_returns["SPY"],
                    pair_returns["TLT"],
                    window=settings.features.correlation_window,
                )
        dataset = _CachedDataset(
            settings=settings,
            panel=panel,
            features=features,
            benchmark_returns=benchmark_returns,
            spy_tlt_corr_series=spy_tlt_corr_series,
        )
        with self._cache_lock:
            self._dataset_cache.setdefault(ds_key, dataset)
            return self._dataset_cache[ds_key]

    def _get_or_fit_model(
        self,
        *,
        dataset_profile: DatasetProfile,
        dataset: _CachedDataset,
        classifier: ClassifierName,
        train_end: pd.Timestamp,
    ) -> tuple[FittedRegime, bool]:
        cache_key = (
            dataset_profile,
            classifier,
            dataset.settings.data.start,
            train_end.date(),
        )
        with self._cache_lock:
            cached = self._fit_cache.get(cache_key)
            if cached is not None:
                return cached, True
            key_lock = self._fit_locks.setdefault(cache_key, threading.Lock())

        with key_lock:
            with self._cache_lock:
                cached = self._fit_cache.get(cache_key)
                if cached is not None:
                    return cached, True

            model_updates: dict[str, Any] = {"classifier": classifier, "ranking_method": None}
            if classifier == "hamilton":
                model_updates.update({"n_init": 1, "max_iter": 30})
            model_settings = dataset.settings.model.model_copy(update=model_updates)
            estimator = build_classifier(model_settings, name=classifier)

            if classifier == "hamilton":
                # statsmodels.MarkovRegression calls global np.random.seed internally.
                with self._hamilton_lock:
                    fitted = estimator.fit(
                        dataset.features,
                        dataset.benchmark_returns,
                        train_end=train_end,
                    )
            else:
                fitted = estimator.fit(
                    dataset.features,
                    dataset.benchmark_returns,
                    train_end=train_end,
                )

            with self._cache_lock:
                self._fit_cache[cache_key] = fitted
            return fitted, False

    def _resolve_walkforward_fit(
        self,
        *,
        dataset_profile: DatasetProfile,
        dataset: _CachedDataset,
        classifier: ClassifierName,
        asof_date: dt.date,
    ) -> tuple[FittedRegime, pd.Timestamp, bool]:
        asof_ts = pd.Timestamp(asof_date)
        usable = dataset.features.loc[:asof_ts, list(dataset.settings.model.features)].dropna(
            how="any"
        )
        if usable.empty:
            msg = f"no complete feature row at or before {asof_date.isoformat()}"
            raise InsufficientDataError(msg)

        observed = usable.index[-1]
        train_end = oos_train_end(dataset.features.loc[:asof_ts], dataset.settings, observed)
        fit, cache_hit = self._get_or_fit_model(
            dataset_profile=dataset_profile,
            dataset=dataset,
            classifier=classifier,
            train_end=train_end,
        )
        return fit, observed, cache_hit

    def get_regime_telemetry(
        self,
        asof: dt.date | dt.datetime | str,
        *,
        dataset_profile: DatasetProfile = "synthetic",
        classifier: ClassifierName = "hmm",
    ) -> RegimeTelemetryOutput:
        """Compute strictly causal walk-forward regime telemetry as of ``asof``."""
        asof_date = coerce_asof_date(asof)
        t_key = (dataset_profile, classifier, asof_date)
        with self._cache_lock:
            cached_tel = self._telemetry_cache.get(t_key)
            if cached_tel is not None:
                return cached_tel.model_copy(update={"cache_hit": True})

        dataset = self._get_dataset(dataset_profile, asof_date=asof_date)
        fit, observed, cache_hit = self._resolve_walkforward_fit(
            dataset_profile=dataset_profile,
            dataset=dataset,
            classifier=classifier,
            asof_date=asof_date,
        )

        hist = filter_frozen(fit, dataset.features, pd.Timestamp(asof_date))
        if hist.empty:
            msg = f"no filterable observation at or before {asof_date.isoformat()}"
            raise InsufficientDataError(msg)
        if hist.index[-1] != observed:
            msg = (
                f"walk-forward filter observed {hist.index[-1].date()} for asof "
                f"{asof_date.isoformat()}, expected {observed.date()}"
            )
            raise RuntimeError(msg)

        probabilities = probabilities_from_row(hist.iloc[-1])
        regime = probabilities.argmax
        snapshot = snapshot_at(dataset.features, asof_date)
        session_ts = dataset.features.index[dataset.features.index <= pd.Timestamp(asof_date)][-1]
        session_date = session_ts.date()

        target_weights_obj: AllocationWeights | None = None
        if regime in dataset.settings.backtest.regime_weights:
            target_weights_obj = AllocationWeights(
                weights=dataset.settings.backtest.regime_weights[regime],
            )

        warnings = _build_data_quality_warnings(
            asof=asof_date,
            session_date=session_date,
            observation_date=observed.date(),
            features=dataset.features,
            feature_names=fit.standardiser.columns,
            panel=dataset.panel,
        )

        # Validate full PIT invariants via regimelab's TelemetryPayload schema.
        payload = TelemetryPayload(
            asof=asof_date,
            session_date=session_date,
            observation_date=observed.date(),
            regime=regime,
            probabilities=probabilities,
            features=snapshot,
            model=fit.metadata,
            state_statistics=fit.assignment.to_statistics(),
            target_weights=target_weights_obj,
            warnings=warnings,
        )

        feature_dict: dict[str, float | None] = {
            name: _scalar_or_none(val) for name, val in payload.features.model_dump().items()
        }
        feat_slice = dataset.features.loc[: pd.Timestamp(asof_date)]
        defensive_val = (
            feat_slice["defensive_correlation"].iloc[-1]
            if "defensive_correlation" in feat_slice.columns and not feat_slice.empty
            else None
        )
        feature_dict["defensive_correlation"] = _scalar_or_none(defensive_val)
        feature_dict["spy_tlt_corr"] = self._compute_spy_tlt_corr(dataset, asof_date)

        weights_dict = dict(payload.target_weights.weights) if payload.target_weights else {}
        cash_weight = payload.target_weights.cash if payload.target_weights else 1.0
        fresh = dataset.panel.fresh_symbols(asof=asof_date, tolerance=0)

        out = RegimeTelemetryOutput(
            asof_date=payload.asof,
            session_date=payload.session_date,
            observation_date=payload.observation_date,
            is_stale=payload.is_stale,
            regime=payload.regime,
            probabilities={
                k.value: float(v) for k, v in payload.probabilities.probabilities.items()
            },
            confidence=float(payload.probabilities.confidence),
            entropy=float(payload.probabilities.entropy),
            normalised_entropy=float(payload.probabilities.normalised_entropy),
            risk_off_mass=float(payload.probabilities.risk_off_mass),
            features=feature_dict,
            target_weights=weights_dict,
            cash_weight=float(cash_weight),
            model_name=classifier,
            n_states=payload.model.n_states,
            train_start=payload.model.train_start,
            train_end=payload.model.train_end,
            converged=payload.model.converged,
            warnings=payload.warnings,
            fresh_symbols=fresh,
            cache_hit=cache_hit,
        )
        with self._cache_lock:
            self._telemetry_cache[t_key] = out
        return out

    def _compute_spy_tlt_corr(
        self,
        dataset: _CachedDataset,
        asof_date: dt.date,
    ) -> float | None:
        if dataset.spy_tlt_corr_series is None or dataset.spy_tlt_corr_series.empty:
            return None
        sliced = dataset.spy_tlt_corr_series.loc[: pd.Timestamp(asof_date)]
        if sliced.empty:
            return None
        return _scalar_or_none(sliced.iloc[-1])

    def compare_regime_models(
        self,
        asof: dt.date | dt.datetime | str,
        *,
        dataset_profile: DatasetProfile = "synthetic",
        classifiers: tuple[ClassifierName, ...] = ("hmm", "hamilton", "gmm"),
    ) -> ModelComparisonOutput:
        """Compare HMM, Hamilton Markov-Switching, and GMM classifiers at ``asof``."""
        asof_date = coerce_asof_date(asof)
        c_key = (dataset_profile, classifiers, asof_date)
        with self._cache_lock:
            cached_cmp = self._comparison_cache.get(c_key)
            if cached_cmp is not None:
                return cached_cmp.model_copy(update={"cache_hit": True})

        dataset = self._get_dataset(dataset_profile, asof_date=asof_date)

        snapshots: list[ClassifierSnapshot] = []
        active_regimes: list[tuple[ClassifierName, MarketRegime]] = []

        for clf in classifiers:
            try:
                fit, _observed, cache_hit = self._resolve_walkforward_fit(
                    dataset_profile=dataset_profile,
                    dataset=dataset,
                    classifier=clf,
                    asof_date=asof_date,
                )
                hist = filter_frozen(fit, dataset.features, pd.Timestamp(asof_date))
                probs = probabilities_from_row(hist.iloc[-1])
                regime = probs.argmax

                expected_dur: float | None = None
                durations = fit.expected_durations()
                if not durations.empty and regime.value in durations.index:
                    expected_dur = _scalar_or_none(durations.loc[regime.value])

                snapshots.append(
                    ClassifierSnapshot(
                        classifier=clf,
                        status="ok",
                        regime=regime,
                        confidence=float(probs.confidence),
                        normalised_entropy=float(probs.normalised_entropy),
                        risk_off_mass=float(probs.risk_off_mass),
                        train_end=fit.metadata.train_end,
                        converged=fit.metadata.converged,
                        expected_duration_days=expected_dur,
                        cache_hit=cache_hit,
                    )
                )
                active_regimes.append((clf, regime))
            except (InsufficientDataError, OccupancyError, ValueError, RuntimeError) as exc:
                snapshots.append(
                    ClassifierSnapshot(
                        classifier=clf,
                        status="unavailable",
                        error_message=redact_secrets(str(exc)),
                        cache_hit=False,
                    )
                )

        consensus: MarketRegime | None = None
        if active_regimes:
            counts: dict[MarketRegime, int] = {}
            for _, reg in active_regimes:
                counts[reg] = counts.get(reg, 0) + 1
            # Tie-break conservatively toward higher risk_rank (more risk-off).
            consensus = max(counts, key=lambda r: (counts[r], r.risk_rank))

        disagreement_pairs: list[str] = []
        for idx, (clf_a, reg_a) in enumerate(active_regimes):
            for clf_b, reg_b in active_regimes[idx + 1 :]:
                if reg_a != reg_b:
                    disagreement_pairs.append(f"{clf_a}:{reg_a.value}!={clf_b}:{reg_b.value}")

        ok_snaps = [s for s in snapshots if s.status == "ok"]
        all_cached = bool(ok_snaps) and all(s.cache_hit for s in ok_snaps)

        out = ModelComparisonOutput(
            asof_date=asof_date,
            snapshots=tuple(snapshots),
            consensus_regime=consensus,
            disagreement_detected=bool(disagreement_pairs),
            disagreement_pairs=tuple(disagreement_pairs),
            cache_hit=all_cached,
        )
        with self._cache_lock:
            self._comparison_cache[c_key] = out
        return out

    def simulate_allocation_stress(
        self,
        asof: dt.date | dt.datetime | str,
        proposed_weights: dict[str, float],
        *,
        lookback_days: int = 126,
        dataset_profile: DatasetProfile = "synthetic",
    ) -> AllocationStressOutput:
        """Run a causal ``simulate_weights`` backtest up to ``asof`` comparing vs default."""
        asof_date = coerce_asof_date(asof)
        if lookback_days < 2:
            msg = f"lookback_days must be >= 2, got {lookback_days}"
            raise ValueError(msg)

        dataset = self._get_dataset(dataset_profile, asof_date=asof_date)
        settings = dataset.settings
        risk_assets = tuple(settings.data.risk_assets)
        allowed_keys = set(risk_assets) | {"CASH"}

        unknown = set(proposed_weights) - allowed_keys
        if unknown:
            msg = f"unsupported asset symbol(s) {sorted(unknown)}; allowed: {sorted(allowed_keys)}"
            raise ValueError(msg)

        clean_risk: dict[str, float] = {}
        for asset in risk_assets:
            raw_w = proposed_weights.get(asset, 0.0)
            val = float(raw_w)
            if not math.isfinite(val) or val < 0.0 or val > 1.0:
                msg = f"weight for {asset} must be finite in [0, 1], got {raw_w!r}"
                raise ValueError(msg)
            clean_risk[asset] = val

        risk_sum = math.fsum(clean_risk.values())
        if risk_sum > 1.0 + _WEIGHT_SUM_TOL:
            msg = f"risk weights sum to {risk_sum:.6f}, exceeding 1.0"
            raise ValueError(msg)

        implied_cash = max(0.0, 1.0 - risk_sum)
        if "CASH" in proposed_weights:
            explicit_cash = float(proposed_weights["CASH"])
            if not math.isfinite(explicit_cash) or explicit_cash < 0.0:
                msg = f"CASH weight must be finite and >= 0, got {explicit_cash!r}"
                raise ValueError(msg)
            if abs(explicit_cash - implied_cash) > _CASH_CONSISTENCY_TOL:
                msg = (
                    f"CASH weight {explicit_cash:.4f} inconsistent with 1 - risk_sum "
                    f"({implied_cash:.4f})"
                )
                raise ValueError(msg)

        telemetry = self.get_regime_telemetry(
            asof_date,
            dataset_profile=dataset_profile,
            classifier="hmm",
        )
        default_risk = {
            asset: float(telemetry.target_weights.get(asset, 0.0)) for asset in risk_assets
        }

        prices = cast(pd.DataFrame, truncate_asof(dataset.panel.close(), asof_date))
        window_prices = prices.iloc[-lookback_days:]
        if len(window_prices) < 2:
            msg = f"at least 2 price sessions required up to {asof_date.isoformat()}"
            raise ValueError(msg)

        decision_index = window_prices.index[:1]
        proposed_frame = pd.DataFrame([clean_risk], index=decision_index)
        default_frame = pd.DataFrame([default_risk], index=decision_index)

        proposed_bt = simulate_weights(window_prices, proposed_frame, settings)
        default_bt = simulate_weights(window_prices, default_frame, settings)

        proposed_full = {**clean_risk, "CASH": implied_cash}
        default_cash = max(0.0, 1.0 - math.fsum(default_risk.values()))
        default_full = {**default_risk, "CASH": default_cash}

        return AllocationStressOutput(
            asof_date=asof_date,
            lookback_days=len(window_prices),
            proposed_weights=proposed_full,
            default_weights=default_full,
            proposed_metrics=_metrics_summary(proposed_bt.metrics),
            default_metrics=_metrics_summary(default_bt.metrics),
            benchmark_metrics=_metrics_summary(proposed_bt.benchmark_metrics),
            sharpe_delta_vs_default=float(proposed_bt.metrics.sharpe - default_bt.metrics.sharpe),
            max_drawdown_delta_vs_default=float(
                proposed_bt.metrics.max_drawdown - default_bt.metrics.max_drawdown
            ),
        )


__all__ = [
    "DEFAULT_CORR_BREAK_END",
    "RegimeLabService",
    "ensure_parquet_fixtures",
]
