"""FastAPI TestClient tests covering /health, /v1/analyze, /v1/threads, and validation."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from regime_desk.api import create_app
from regime_desk.config import DeskSettings
from regime_desk.llm import ScriptedMockLLM
from regime_desk.quant import SCENARIOS, RegimeLabService


def _test_api_app(
    tmp_path: Path,
    quant_service: RegimeLabService,
    policy_corpus_dir: Path,
) -> TestClient:
    settings = DeskSettings(
        llm_provider="mock",
        db_path=tmp_path / "api_desk.sqlite",
        cache_dir=quant_service._cache_dir,
        fixtures_dir=quant_service._fixtures_dir,
    )
    app = create_app(
        settings=settings,
        quant_service=quant_service,
        llm_client=ScriptedMockLLM(mode="clean"),
        corpus_dir=policy_corpus_dir,
    )
    return TestClient(app)


def test_api_health_and_committee_review(
    tmp_path: Path,
    quant_service: RegimeLabService,
    policy_corpus_dir: Path,
) -> None:
    bull = SCENARIOS["bull_clear"]
    with _test_api_app(tmp_path, quant_service, policy_corpus_dir) as client:
        h_resp = client.get("/health")
        assert h_resp.status_code == 200
        h_body = h_resp.json()
        assert h_body["status"] == "ok"
        assert h_body["llm_provider"] == "mock"
        assert "gemini_api_key" not in h_body

        r1 = client.post(
            "/v1/analyze",
            json={
                "asof_date": bull.asof_date.isoformat(),
                "query": "Committee review for SPY allocation.",
                "dataset_profile": bull.dataset_profile,
                "output_format": "committee_memo",
            },
        )
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["audit"]["passed"] is True
        assert d1["model_tier"] == "light"
        assert d1["editorial_brief"] is None

        r2 = client.post(
            "/v1/analyze",
            json={
                "asof_date": bull.asof_date.isoformat(),
                "query": "Prepare an Institutional Market Research Note.",
                "dataset_profile": bull.dataset_profile,
                "output_format": "research_brief",
            },
        )
        assert r2.status_code == 200
        d2 = r2.json()
        assert d2["audit"]["passed"] is True
        assert d2["editorial_brief"] is not None


def test_api_multiturn_thread_continuity_and_inspection(
    tmp_path: Path,
    quant_service: RegimeLabService,
    policy_corpus_dir: Path,
) -> None:
    crisis = SCENARIOS["crisis_risk_off"]
    with _test_api_app(tmp_path, quant_service, policy_corpus_dir) as client:
        missing = client.get("/v1/threads/nonexistent-thread")
        assert missing.status_code == 404

        t1 = client.post(
            "/v1/analyze",
            json={
                "asof_date": crisis.asof_date.isoformat(),
                "query": "Crisis committee review on SPY risk limits.",
                "thread_id": "api-thread-1",
            },
        )
        assert t1.status_code == 200
        assert t1.json()["model_tier"] == "frontier"

        t2 = client.post(
            "/v1/analyze",
            json={
                "asof_date": crisis.asof_date.isoformat(),
                "query": "Follow-up: why is SPY capped under POL-RISK-001?",
                "thread_id": "api-thread-1",
            },
        )
        assert t2.status_code == 200
        d2 = t2.json()
        assert d2["intent"] == "follow_up"
        assert d2["audit"]["passed"] is True
        assert "quant_analyst" not in [tr["node"] for tr in d2["traces"]]

        snap_resp = client.get("/v1/threads/api-thread-1")
        assert snap_resp.status_code == 200
        snap = snap_resp.json()
        assert snap["thread_id"] == "api-thread-1"
        assert snap["last_completed_asof"] == crisis.asof_date.isoformat()
        assert snap["intent"] == "follow_up"
        assert snap["final_response"]["memo"]["regime_assessment"] == "RISK_OFF"


def test_api_validation_errors_return_422(
    tmp_path: Path,
    quant_service: RegimeLabService,
    policy_corpus_dir: Path,
) -> None:
    with _test_api_app(tmp_path, quant_service, policy_corpus_dir) as client:
        bad_date = client.post(
            "/v1/analyze",
            json={"asof_date": "2018-99-99", "query": "Check regime."},
        )
        assert bad_date.status_code == 422

        bad_ticker = client.post(
            "/v1/analyze",
            json={
                "asof_date": "2018-02-08",
                "query": "Stress test BTC.",
                "proposed_weights": {"BTC": 0.5, "CASH": 0.5},
            },
        )
        assert bad_ticker.status_code == 422

        neg_weight = client.post(
            "/v1/analyze",
            json={
                "asof_date": "2018-02-08",
                "query": "Stress test negative SPY.",
                "proposed_weights": {"SPY": -0.1, "CASH": 1.1},
            },
        )
        assert neg_weight.status_code == 422

        over_one = client.post(
            "/v1/analyze",
            json={
                "asof_date": "2018-02-08",
                "query": "Stress test levered.",
                "proposed_weights": {"SPY": 0.8, "TLT": 0.5},
            },
        )
        assert over_one.status_code == 422
