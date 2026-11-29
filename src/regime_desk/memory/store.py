"""SQLite episodic memory store enforcing strict ``asof_date < current_asof`` PIT queries."""

from __future__ import annotations

import datetime as dt
import json
import sqlite3
import threading
from pathlib import Path
from typing import Self

from regimelab.models.types import MarketRegime

from regime_desk.schemas import EpisodicDecision, coerce_asof_date


class EpisodicMemoryStore:
    """Thread-safe SQLite store for historical committee decisions."""

    def __init__(self, db_path: Path | str) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS episodic_decisions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    thread_id TEXT NOT NULL,
                    asof_date TEXT NOT NULL,
                    regime TEXT NOT NULL,
                    risk_off_mass REAL NOT NULL,
                    recommended_weights_json TEXT NOT NULL,
                    action TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_episodic_asof
                ON episodic_decisions (asof_date DESC, id DESC)
                """
            )
            self._conn.commit()

    def record_decision(
        self,
        decision: EpisodicDecision,
        *,
        thread_id: str = "default",
    ) -> None:
        """Persist an audited committee decision."""
        now_iso = dt.datetime.now(dt.UTC).isoformat()
        weights_json = json.dumps(decision.recommended_weights, sort_keys=True)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO episodic_decisions (
                    thread_id,
                    asof_date,
                    regime,
                    risk_off_mass,
                    recommended_weights_json,
                    action,
                    created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    thread_id,
                    decision.asof_date.isoformat(),
                    decision.regime.value,
                    float(decision.risk_off_mass),
                    weights_json,
                    decision.action,
                    now_iso,
                ),
            )
            self._conn.commit()

    def get_prior_decisions(
        self,
        asof_date: dt.date | dt.datetime | str,
        *,
        limit: int = 3,
        thread_id: str | None = None,
    ) -> list[EpisodicDecision]:
        """Return up to ``limit`` prior decisions strictly earlier than ``asof_date``."""
        if limit <= 0:
            return []

        cutoff = coerce_asof_date(asof_date).isoformat()
        with self._lock:
            if thread_id is not None:
                cursor = self._conn.execute(
                    """
                    SELECT asof_date, regime, risk_off_mass, recommended_weights_json, action
                    FROM episodic_decisions
                    WHERE asof_date < ? AND thread_id = ?
                    ORDER BY asof_date DESC, id DESC
                    LIMIT ?
                    """,
                    (cutoff, thread_id, limit),
                )
            else:
                cursor = self._conn.execute(
                    """
                    SELECT asof_date, regime, risk_off_mass, recommended_weights_json, action
                    FROM episodic_decisions
                    WHERE asof_date < ?
                    ORDER BY asof_date DESC, id DESC
                    LIMIT ?
                    """,
                    (cutoff, limit),
                )
            rows = cursor.fetchall()

        decisions: list[EpisodicDecision] = []
        for row in rows:
            weights_raw = json.loads(str(row["recommended_weights_json"]))
            weights = {str(k): float(v) for k, v in weights_raw.items()}
            decisions.append(
                EpisodicDecision(
                    asof_date=dt.date.fromisoformat(str(row["asof_date"])),
                    regime=MarketRegime(str(row["regime"])),
                    risk_off_mass=float(row["risk_off_mass"]),
                    recommended_weights=weights,
                    action=str(row["action"]),
                )
            )
        return decisions

    def count(self) -> int:
        """Return total number of recorded committee decisions."""
        with self._lock:
            row = self._conn.execute("SELECT COUNT(*) FROM episodic_decisions").fetchone()
        return int(row[0]) if row is not None else 0

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        with self._lock:
            self._conn.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


__all__ = ["EpisodicMemoryStore"]
