"""Offline verification tests for the regimelab adapter, scenarios, and config."""

from __future__ import annotations

import datetime as dt
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from pydantic import SecretStr
from regimelab.models.types import MarketRegime
from regimelab.pipeline import run_single_asof

from regime_desk.config import (
    DeskSettings,
    build_regimelab_settings,
    estimate_cost_usd,
    redact_secrets,
)
from regime_desk.quant import SCENARIOS, RegimeLabService


def test_parity_with_regimelab_run_single_asof(
    quant_service: RegimeLabService,
    session_dirs: tuple[Path, Path, Path],
) -> None:
    """Service telemetry matches ``regimelab.pipeline.run_single_asof`` bit-for-bit."""
    cache_dir, _, artifacts_dir = session_dirs
    settings = build_regimelab_settings(
        provider="synthetic",
        cache_dir=cache_dir,
        artifacts_dir=artifacts_dir,
    )

    asof = SCENARIOS["bull_clear"].asof_date
    expected = run_single_asof(
        settings,
        asof,
        refit_policy="walkforward",
        persist_manifest=False,
    )
    actual = quant_service.get_regime_telemetry(asof, dataset_profile="synthetic")

    assert actual.regime == expected.regime
    assert actual.observation_date == expected.observation_date
    assert actual.session_date == expected.session_date
    assert actual.is_stale == expected.is_stale
    assert actual.warnings == expected.warnings
    assert actual.train_end == expected.model.train_end
    for regime_key, prob_val in expected.probabilities.probabilities.items():
        assert actual.probabilities[regime_key.value] == pytest.approx(prob_val, abs=1e-12)

    assert list(artifacts_dir.iterdir()) == []


def test_asof_date_coercion_and_invalid_input(quant_service: RegimeLabService) -> None:
    """ISO strings and datetimes coerce cleanly; malformed dates raise ValueError."""
    date_res = quant_service.get_regime_telemetry(dt.date(2018, 2, 8))
    str_res = quant_service.get_regime_telemetry("2018-02-08")
    dt_res = quant_service.get_regime_telemetry(dt.datetime(2018, 2, 8, 15, 30, tzinfo=dt.UTC))

    assert str_res.regime == date_res.regime
    assert str_res.probabilities == date_res.probabilities
    assert dt_res.asof_date == date_res.asof_date

    with pytest.raises(ValueError, match="invalid ISO asof date"):
        quant_service.get_regime_telemetry("not-a-date")


def test_fit_cache_hit_within_same_fold(tmp_path: Path) -> None:
    """Second query within the same walk-forward fold reuses the cached FittedRegime."""
    fresh = RegimeLabService(
        cache_dir=tmp_path / "cache",
        fixtures_dir=tmp_path / "fixtures",
    )
    first = fresh.get_regime_telemetry(dt.date(2018, 2, 8))
    second = fresh.get_regime_telemetry(dt.date(2018, 2, 9))

    assert first.cache_hit is False
    assert second.cache_hit is True
    assert first.train_end == second.train_end


def test_compare_regime_models_thread_safety(quant_service: RegimeLabService) -> None:
    """Concurrent compare_regime_models calls (including Hamilton) are thread-safe."""
    asof = SCENARIOS["model_disagreement"].asof_date

    with ThreadPoolExecutor(max_workers=2) as pool:
        fut_a = pool.submit(quant_service.compare_regime_models, asof)
        fut_b = pool.submit(quant_service.compare_regime_models, asof)
        res_a = fut_a.result()
        res_b = fut_b.result()

    assert res_a.consensus_regime == res_b.consensus_regime
    assert res_a.disagreement_pairs == res_b.disagreement_pairs
    for snap_a, snap_b in zip(res_a.snapshots, res_b.snapshots, strict=True):
        assert snap_a.classifier == snap_b.classifier
        assert snap_a.status == snap_b.status
        assert snap_a.regime == snap_b.regime
        assert snap_a.train_end == snap_b.train_end
        if snap_a.confidence is not None and snap_b.confidence is not None:
            assert snap_a.confidence == pytest.approx(snap_b.confidence, abs=1e-9)

    cached = quant_service.compare_regime_models(asof)
    assert cached.cache_hit is True


def test_canonical_scenarios_invariants(quant_service: RegimeLabService) -> None:
    """All 7 deterministic scenarios satisfy their expected domain invariants."""
    bull = SCENARIOS["bull_clear"]
    bull_tel = quant_service.get_regime_telemetry(
        bull.asof_date, dataset_profile=bull.dataset_profile
    )
    assert bull_tel.regime == MarketRegime.BULL_TREND
    assert bull_tel.confidence >= 0.90
    assert bull_tel.normalised_entropy <= 0.10
    assert (bull_tel.features["vix_term_spread"] or 0.0) > 0.0
    assert bull_tel.is_stale is False

    ambig = SCENARIOS["ambiguous_transition"]
    ambig_tel = quant_service.get_regime_telemetry(
        ambig.asof_date, dataset_profile=ambig.dataset_profile
    )
    assert ambig_tel.regime == MarketRegime.NEUTRAL_TRANSITION
    assert ambig_tel.confidence < 0.55
    assert ambig_tel.normalised_entropy >= 0.55

    crisis = SCENARIOS["crisis_risk_off"]
    crisis_tel = quant_service.get_regime_telemetry(
        crisis.asof_date, dataset_profile=crisis.dataset_profile
    )
    assert crisis_tel.regime == MarketRegime.RISK_OFF
    assert crisis_tel.risk_off_mass >= 0.75
    assert (crisis_tel.features["vix_term_spread"] or 0.0) < 0.0
    assert (crisis_tel.features["absorption_delta"] or 0.0) > 0.5

    dis = SCENARIOS["model_disagreement"]
    dis_cmp = quant_service.compare_regime_models(
        dis.asof_date, dataset_profile=dis.dataset_profile
    )
    assert dis_cmp.disagreement_detected is True
    ok_snaps = {s.classifier: s for s in dis_cmp.snapshots if s.status == "ok"}
    assert len(ok_snaps) >= 2
    assert ok_snaps["hmm"].regime != ok_snaps["gmm"].regime

    wknd = SCENARIOS["absent_weekend"]
    wknd_tel = quant_service.get_regime_telemetry(
        wknd.asof_date, dataset_profile=wknd.dataset_profile
    )
    assert wknd_tel.session_date == dt.date(2020, 12, 25)
    assert wknd_tel.is_stale is False
    assert wknd_tel.warnings[0].startswith("asof_not_in_panel:")

    stale = SCENARIOS["stale_feed"]
    stale_tel = quant_service.get_regime_telemetry(
        stale.asof_date, dataset_profile=stale.dataset_profile
    )
    assert stale_tel.is_stale is True
    assert stale_tel.features["vix_term_spread"] is None
    assert len(stale_tel.warnings) == 3
    for warning, prefix in zip(stale_tel.warnings, stale.expect_warnings_prefix, strict=True):
        assert warning.startswith(prefix)

    corr = SCENARIOS["corr_break_stress"]
    corr_tel = quant_service.get_regime_telemetry(
        corr.asof_date, dataset_profile=corr.dataset_profile
    )
    assert corr_tel.regime == MarketRegime.RISK_OFF
    def_corr = corr_tel.features["defensive_correlation"]
    spy_tlt = corr_tel.features["spy_tlt_corr"]
    assert def_corr is not None
    assert def_corr > 0.25
    assert spy_tlt is not None
    assert spy_tlt > 0.35


def test_strict_pit_causality_across_scenarios(quant_service: RegimeLabService) -> None:
    """No scenario ever leaks observations or training windows past ``asof_date``."""
    for spec in SCENARIOS.values():
        tel = quant_service.get_regime_telemetry(
            spec.asof_date,
            dataset_profile=spec.dataset_profile,
        )
        assert tel.train_end <= spec.asof_date
        assert tel.observation_date <= tel.session_date <= spec.asof_date


def test_compare_regime_models_structure_and_gmm_null_duration(
    quant_service: RegimeLabService,
) -> None:
    """All 3 classifiers execute cleanly and GMM maps empty duration to None."""
    asof = SCENARIOS["model_disagreement"].asof_date
    cmp = quant_service.compare_regime_models(asof, dataset_profile="synthetic")

    by_clf = {s.classifier: s for s in cmp.snapshots}
    assert set(by_clf) == {"hmm", "hamilton", "gmm"}
    for snap in by_clf.values():
        assert snap.status == "ok"
        assert snap.train_end is not None
        assert snap.train_end <= asof

    hmm_dur = by_clf["hmm"].expected_duration_days
    assert hmm_dur is not None
    assert hmm_dur > 0.0
    assert by_clf["gmm"].expected_duration_days is None


def test_simulate_allocation_stress_and_validation(quant_service: RegimeLabService) -> None:
    """Causal counterfactual backtest validates inputs and never reads past asof."""
    asof = SCENARIOS["crisis_risk_off"].asof_date
    stress = quant_service.simulate_allocation_stress(
        asof,
        {"SPY": 0.40, "TLT": 0.30, "GLD": 0.15},
        lookback_days=126,
        dataset_profile="synthetic",
    )
    assert stress.proposed_weights["CASH"] == pytest.approx(0.15)
    assert stress.proposed_metrics.end == asof.isoformat()
    assert stress.sharpe_delta_vs_default == pytest.approx(
        stress.proposed_metrics.sharpe - stress.default_metrics.sharpe
    )
    assert stress.max_drawdown_delta_vs_default == pytest.approx(
        stress.proposed_metrics.max_drawdown - stress.default_metrics.max_drawdown
    )

    with pytest.raises(ValueError, match="unsupported asset"):
        quant_service.simulate_allocation_stress(asof, {"BTC": 0.5})

    with pytest.raises(ValueError, match=r"exceeding 1\.0"):
        quant_service.simulate_allocation_stress(asof, {"SPY": 0.7, "TLT": 0.5})

    with pytest.raises(ValueError, match="must be finite"):
        quant_service.simulate_allocation_stress(asof, {"SPY": -0.1})

    with pytest.raises(ValueError, match="inconsistent"):
        quant_service.simulate_allocation_stress(asof, {"SPY": 0.5, "CASH": 0.1})

    with pytest.raises(ValueError, match="lookback_days"):
        quant_service.simulate_allocation_stress(asof, {"SPY": 0.5}, lookback_days=1)


def test_secret_protection_pricing_and_env_aliases(monkeypatch: pytest.MonkeyPatch) -> None:
    """SecretStr masks keys, env aliases work, and pricing matches Gemini cost table."""
    dummy_gemini = "AIza" + "SyDummyKey1234567890abcd"
    monkeypatch.setenv("GEMINI_API_KEY", dummy_gemini)
    monkeypatch.setenv("GEMINI_MODEL_LIGHT", "gemini-3.5-flash-lite")
    monkeypatch.setenv("GEMINI_MODEL_FRONTIER", "gemini-4-hydrogen")

    settings = DeskSettings()
    assert settings.gemini_api_key is not None
    assert settings.gemini_model_light == "gemini-3.5-flash-lite"
    assert settings.gemini_model_frontier == "gemini-4-hydrogen"
    assert dummy_gemini not in str(settings)
    assert dummy_gemini not in repr(settings)

    explicit = DeskSettings(gemini_api_key=SecretStr(dummy_gemini))
    raw_msg = f"auth failed key={dummy_gemini} Bearer tokensecret123 path={Path.home() / 'secret'}"
    scrubbed = redact_secrets(raw_msg, explicit)
    assert dummy_gemini not in scrubbed
    assert "tokensecret123" not in scrubbed
    assert str(Path.home()) not in scrubbed
    assert "[REDACTED]" in scrubbed

    assert estimate_cost_usd("gemini-3.5-flash-lite", 1_000_000, 1_000_000) == pytest.approx(2.80)
    assert estimate_cost_usd("gemini-4-hydrogen", 1_000_000, 1_000_000) == pytest.approx(9.00)
