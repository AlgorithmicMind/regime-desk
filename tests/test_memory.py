"""Offline tests for SQLite PIT episodic committee memory."""

from __future__ import annotations

import datetime as dt
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from regimelab.models.types import MarketRegime

from regime_desk.memory import EpisodicMemoryStore
from regime_desk.schemas import EpisodicDecision


def _decision(asof: dt.date, regime: MarketRegime, rom: float, action: str) -> EpisodicDecision:
    return EpisodicDecision(
        asof_date=asof,
        regime=regime,
        risk_off_mass=rom,
        recommended_weights={"SPY": 0.5, "TLT": 0.3, "GLD": 0.1},
        action=action,
    )


def test_episodic_memory_strict_pit_ordering(tmp_path: Path) -> None:
    """Queries strictly enforce ``asof_date < current_asof`` ordered newest-first."""
    db_path = tmp_path / "memory.sqlite"
    with EpisodicMemoryStore(db_path) as store:
        store.record_decision(
            _decision(dt.date(2017, 8, 2), MarketRegime.RISK_OFF, 0.99, "rebalance")
        )
        store.record_decision(
            _decision(dt.date(2018, 2, 8), MarketRegime.BULL_TREND, 0.01, "rebalance")
        )
        store.record_decision(
            _decision(dt.date(2019, 7, 12), MarketRegime.NEUTRAL_TRANSITION, 0.15, "hold_previous")
        )

        assert store.get_prior_decisions(dt.date(2017, 8, 2)) == []
        mid = store.get_prior_decisions(dt.date(2018, 2, 8))
        assert [d.asof_date for d in mid] == [dt.date(2017, 8, 2)]

        all_prior = store.get_prior_decisions(dt.date(2020, 1, 1), limit=5)
        assert [d.asof_date for d in all_prior] == [
            dt.date(2019, 7, 12),
            dt.date(2018, 2, 8),
            dt.date(2017, 8, 2),
        ]


def test_thread_filtering_limit_and_persistence(tmp_path: Path) -> None:
    """Thread isolation, limits, and SQLite persistence survive reopening."""
    db_path = tmp_path / "nested" / "episodic.sqlite"
    with EpisodicMemoryStore(db_path) as store:
        store.record_decision(
            _decision(dt.date(2017, 8, 2), MarketRegime.RISK_OFF, 0.95, "defensive_freeze"),
            thread_id="thread-a",
        )
        store.record_decision(
            _decision(dt.date(2018, 2, 8), MarketRegime.BULL_TREND, 0.02, "rebalance"),
            thread_id="thread-b",
        )
        store.record_decision(
            _decision(dt.date(2019, 7, 12), MarketRegime.NEUTRAL_TRANSITION, 0.25, "hold_previous"),
            thread_id="thread-a",
        )

    with EpisodicMemoryStore(db_path) as reopened:
        assert reopened.count() == 3
        only_a = reopened.get_prior_decisions(dt.date(2020, 1, 1), thread_id="thread-a", limit=5)
        assert [d.asof_date for d in only_a] == [dt.date(2019, 7, 12), dt.date(2017, 8, 2)]
        capped = reopened.get_prior_decisions(dt.date(2020, 1, 1), limit=2)
        assert len(capped) == 2


def test_episodic_memory_thread_safety(tmp_path: Path) -> None:
    """Concurrent writes and PIT reads across threads complete safely."""
    db_path = tmp_path / "concurrent.sqlite"
    with EpisodicMemoryStore(db_path) as store:

        def _worker(idx: int) -> list[EpisodicDecision]:
            day = dt.date(2018, 1, 1) + dt.timedelta(days=idx)
            store.record_decision(
                _decision(day, MarketRegime.BULL_TREND, 0.05, "rebalance"),
                thread_id=f"t-{idx % 2}",
            )
            return store.get_prior_decisions(dt.date(2020, 1, 1), limit=10)

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(_worker, range(12)))

        assert store.count() == 12
        assert all(isinstance(r, list) for r in results)
