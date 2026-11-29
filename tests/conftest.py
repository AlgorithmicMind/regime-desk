"""Shared session-scoped pytest fixtures for offline execution."""

from __future__ import annotations

from pathlib import Path

import pytest

from regime_desk.quant import RegimeLabService


@pytest.fixture(scope="session")
def session_dirs(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path, Path]:
    """Create isolated cache, fixture, and artifact directories for the entire test session."""
    root = tmp_path_factory.mktemp("regime_desk_session")
    cache_dir = root / "cache"
    fixtures_dir = root / "fixtures"
    artifacts_dir = root / "artifacts"
    cache_dir.mkdir(parents=True, exist_ok=True)
    fixtures_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir, fixtures_dir, artifacts_dir


@pytest.fixture(scope="session")
def quant_service(session_dirs: tuple[Path, Path, Path]) -> RegimeLabService:
    """Shared ``RegimeLabService`` caching datasets, Parquet fixtures, and fitted models."""
    cache_dir, fixtures_dir, _ = session_dirs
    return RegimeLabService(cache_dir=cache_dir, fixtures_dir=fixtures_dir)


@pytest.fixture(scope="session")
def policy_corpus_dir() -> Path:
    """Path to the banking risk policy Markdown corpus."""
    return Path(__file__).resolve().parent.parent / "data" / "policies"
