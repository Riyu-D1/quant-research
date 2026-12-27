"""Autopilot independent runner, decision audit trail, broker telemetry, and LLM retries."""
from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from chart_agent_lab.backend.app import app
from chart_agent_lab.backend.autopilot import AutopilotDesk
from chart_agent_lab.backend.autopilot_runner import AutopilotRunner, apply_autopilot_decision
from chart_agent_lab.backend.engine import Candle, synthetic_candles
from chart_agent_lab.backend.llm import LLMSettings, OpenAICompatibleClient
from chart_agent_lab.backend.paper_broker import ProPaperBroker
from chart_agent_lab.backend.risk_guard import GlobalRiskGuard


def _promo(**overrides: object) -> dict:
    base = {
        "id": "promo-test",
        "status": "active",
        "symbol": "BTCUSDT",
        "interval": "5m",
        "preset_id": "scalping_6",
    }
    base.update(overrides)
    return base


def test_notes_persist_and_snapshot_telemetry(tmp_path: Path) -> None:
    broker = ProPaperBroker(tmp_path / "broker.db", initial_equity=10_000.0)
    broker.place_order(
        symbol="BTCUSDT",
        side="long",
        order_type="market",
        qty=0.01,
        price=50_000.0,
        notes="autopilot:promo-test",
    )
    pos = broker.list_positions()[0]
    assert pos["notes"] == "autopilot:promo-test"
    broker.close_position("BTCUSDT", price=49_000.0, reason="test_close")
    snap = broker.snapshot()
    assert snap["closed_trade_count"] == 1
    assert snap["win_rate"] == 0.0
    assert snap["drawdown_pct"] >= 0.0
    assert snap["max_drawdown_pct"] >= snap["drawdown_pct"]
    assert "daily_realized_pnl" in snap
    assert snap["peak_equity"] >= snap["equity"]


def test_autopilot_skip_reasons_and_bar_claim_survive_reload(tmp_path: Path) -> None:
    desk = AutopilotDesk(tmp_path / "autopilot.db")
    broker = ProPaperBroker(tmp_path / "broker.db")
    risk = GlobalRiskGuard(tmp_path / "risk.db")
    candles = [
        Candle(open_time=1_700_000_000_000 + i * 300_000, open=100 + i, high=101.4 + i, low=99.7 + i, close=100.8 + i, volume=20)
        for i in range(50)
    ]
    decision = apply_autopilot_decision(
        desk=desk,
        broker=broker,
        risk_guard=risk,
        promo=_promo(),
        paused=False,
        symbol="BTCUSDT",
        interval="5m",
        history=candles,
        consensus={"direction": "neutral", "conviction_pct": 12.0, "participating": 0, "total_active": 6},
        source="binance",
        bar_duration_ms=300_000,
    )
    assert decision["action"] == "skip"
    assert "neutral" in decision["skip_reason"]
    assert "directional votes" in decision["skip_reason"]
    dup = apply_autopilot_decision(
        desk=desk,
        broker=broker,
        risk_guard=risk,
        promo=_promo(),
        paused=False,
        symbol="BTCUSDT",
        interval="5m",
        history=candles,
        consensus={"direction": "bullish", "conviction_pct": 90.0},
        source="binance",
        bar_duration_ms=300_000,
    )
    assert dup["action"] == "duplicate"
    desk.close_db()
    reloaded = AutopilotDesk(tmp_path / "autopilot.db")
    assert reloaded.last_claimed_bar()[0] == "BTCUSDT"
    assert reloaded.list_decisions(5)[0]["action"] == "skip"
    reloaded.close_db()


def test_autopilot_refuses_synthetic_and_low_conviction(tmp_path: Path) -> None:
    desk = AutopilotDesk(tmp_path / "autopilot.db")
    broker = ProPaperBroker(tmp_path / "broker.db")
    risk = GlobalRiskGuard(tmp_path / "risk.db")
    candles = [
        Candle(open_time=1_700_000_000_000 + i * 300_000, open=100 + i, high=101 + i, low=99 + i, close=100.5 + i, volume=10)
        for i in range(30)
    ]
    synth = apply_autopilot_decision(
        desk=desk,
        broker=broker,
        risk_guard=risk,
        promo=_promo(),
        paused=False,
        symbol="BTCUSDT",
        interval="5m",
        history=candles,
        consensus={"direction": "bullish", "conviction_pct": 88.0},
        source="synthetic_demo",
        bar_duration_ms=300_000,
    )
    assert synth["action"] == "skip"
    assert "synthetic" in synth["skip_reason"].lower()

    later = candles + [
        Candle(open_time=candles[-1].open_time + 300_000, open=130, high=131, low=129, close=130.5, volume=10)
    ]
    low = apply_autopilot_decision(
        desk=desk,
        broker=broker,
        risk_guard=risk,
        promo=_promo(),
        paused=False,
        symbol="BTCUSDT",
        interval="5m",
        history=later,
        consensus={"direction": "bullish", "conviction_pct": 41.0},
        source="binance",
        bar_duration_ms=300_000,
    )
    assert low["action"] == "skip"
    assert "Conviction" in low["skip_reason"]
    assert broker.list_positions() == []


def test_autopilot_runner_evaluates_without_websocket(tmp_path: Path) -> None:
    desk = AutopilotDesk(tmp_path / "autopilot.db")
    broker = ProPaperBroker(tmp_path / "broker.db")
    risk = GlobalRiskGuard(tmp_path / "risk.db")
    desk.promote(
        {
            "name": "scalping_6",
            "preset_id": "scalping_6",
            "verdict": "PASS",
            "sharpe_1x": 1.2,
            "sharpe_2x": 0.4,
            "max_drawdown_pct": 4.0,
            "win_rate": 0.55,
        },
        symbol="BTCUSDT",
        interval="5m",
    )
    candles = [
        Candle(open_time=1_700_000_000_000 + i * 300_000, open=100 + i * 0.2, high=101 + i * 0.2, low=99 + i * 0.2, close=100.4 + i * 0.2, volume=12)
        for i in range(80)
    ]

    def fake_load(symbol: str, interval: str, limit: int, source: str) -> tuple[list[Candle], str]:
        return candles[-limit:], "binance"

    runner = AutopilotRunner(
        desk,
        broker,
        risk,
        load_candles=fake_load,
        interval_ms=lambda _iv: 300_000,
        poll_sec=2.0,
    )
    result = asyncio.run(runner.tick_once())
    assert result is not None
    assert result["action"] in {"skip", "trade", "hold"}
    decisions = desk.list_decisions(5)
    assert decisions
    assert decisions[0]["symbol"] == "BTCUSDT"
    # Second tick on the same closed bar must not open a second evaluation trade path.
    again = asyncio.run(runner.tick_once())
    assert again is not None
    assert again["action"] == "duplicate"
    desk.close_db()


def test_swarm_llm_latest_bar_only_skips_historical_llm_calls(monkeypatch) -> None:
    calls = {"n": 0}

    class BoomClient:
        def __init__(self, settings=None, client=None) -> None:
            calls["n"] += 1

        async def run_tool_loop(self, *args, **kwargs):
            raise TimeoutError("should only be attempted on the latest bar")

        async def close(self) -> None:
            return None

    monkeypatch.setattr("chart_agent_lab.backend.swarm.OpenAICompatibleClient", BoomClient)
    monkeypatch.setattr(
        "chart_agent_lab.backend.swarm.LLMSettings.validate",
        lambda self: None,
    )

    from chart_agent_lab.backend.swarm import SwarmManager

    mgr = SwarmManager(concurrency=2, llm_timeout_s=1.0, llm_rate_limit_s=0.0)
    mgr.load_preset("hybrid_llm_algo_8")
    candles = synthetic_candles(40)
    result = asyncio.run(
        mgr.run_swarm_async(
            candles,
            enable_committee=False,
            liquidate_open=False,
            llm_latest_bar_only=True,
        )
    )
    assert result["consensus"]["direction"] in {"bullish", "bearish", "neutral"}
    # 3 LLM agents, latest bar only.
    assert calls["n"] == 3


def test_llm_retries_rate_limit_then_succeeds() -> None:
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, headers={"Retry-After": "0"}, json={"error": "rate"})
        return httpx.Response(200, json={"choices": [{"message": {"content": "structure only"}}]})

    transport = httpx.MockTransport(handler)
    client = OpenAICompatibleClient(
        LLMSettings(base_url="http://llm.test/v1", api_key="k", model="demo", timeout_seconds=5),
        client=httpx.AsyncClient(transport=transport, timeout=5),
    )

    async def _run() -> str:
        try:
            return await client.chat([{"role": "user", "content": "hi"}])
        finally:
            await client.close()

    text = asyncio.run(_run())
    assert text == "structure only"
    assert calls["n"] == 2


def test_autopilot_status_includes_runner_and_decisions() -> None:
    client = TestClient(app)
    st = client.get("/api/autopilot/status")
    assert st.status_code == 200
    body = st.json()
    assert "runner" in body
    assert "decisions" in body
    broker = client.get("/api/broker/state")
    assert broker.status_code == 200
    snap = broker.json()
    assert "drawdown_pct" in snap
    assert "daily_realized_pnl" in snap
    health = client.get("/api/health")
    assert health.json()["paper_only"] is True
