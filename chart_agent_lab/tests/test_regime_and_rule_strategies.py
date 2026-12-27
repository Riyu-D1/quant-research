"""Regime gate, derivatives fallback, and honest rule-strategy tournament scoring."""
from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from chart_agent_lab.backend.app import app
from chart_agent_lab.backend.autopilot import AutopilotDesk
from chart_agent_lab.backend.autopilot_runner import apply_autopilot_decision
from chart_agent_lab.backend.engine import Candle, synthetic_candles
from chart_agent_lab.backend.paper_broker import ProPaperBroker
from chart_agent_lab.backend.regime_context import (
    compute_regime_features,
    derivatives_asof,
    fetch_live_derivatives,
    no_trade_gate,
)
from chart_agent_lab.backend.risk_guard import GlobalRiskGuard
from chart_agent_lab.backend.rule_strategies import RULE_STRATEGIES, evaluate_rule_strategy
from chart_agent_lab.backend.tournament import assign_honesty_badge, run_walk_forward_tournament


def _trend_candles(n: int = 80, start: float = 100.0) -> list[Candle]:
    out: list[Candle] = []
    px = start
    t0 = 1_700_000_000_000
    for i in range(n):
        o = px
        px = px * 1.004
        out.append(Candle(t0 + i * 3_600_000, o, px * 1.002, o * 0.999, px, 20 + i))
    return out


def test_regime_features_are_causal_and_detect_chop() -> None:
    chop = [
        Candle(1_700_000_000_000 + i * 300_000, 100, 100.2, 99.8, 100.0 + (0.05 if i % 2 == 0 else -0.05), 10)
        for i in range(60)
    ]
    feat = compute_regime_features(chop, 59, interval="5m")
    assert feat["chop"] is True
    gate = no_trade_gate(feat, fee_bps=10.0, slippage_bps=5.0)
    assert gate["blocked"] is True
    assert "NO TRADE" in gate["reason"]

    trend = _trend_candles()
    tfeat = compute_regime_features(trend, 40, interval="1h")
    later = compute_regime_features(trend, 79, interval="1h")
    assert tfeat["htf_alignment"] == compute_regime_features(trend[:41], 40, interval="1h")["htf_alignment"]
    assert later["realized_vol"] >= 0.0


def test_derivatives_fallback_for_non_crypto_and_offline() -> None:
    eq = fetch_live_derivatives("AAPL")
    assert eq["available"] is False
    btc = fetch_live_derivatives("BTCUSDT")
    assert btc["available"] is False
    aligned = derivatives_asof(
        {
            "available": True,
            "funding_rate": 0.009,
            "open_interest": 99.0,
            "funding_history": [{"ts": 100, "funding_rate": 0.0001}, {"ts": 300, "funding_rate": 0.0009}],
            "oi_history": [{"ts": 100, "open_interest": 10.0}, {"ts": 250, "open_interest": 12.0}],
        },
        200,
    )
    assert aligned["funding_rate"] == 0.0001
    assert aligned["open_interest"] == 10.0
    early = derivatives_asof(
        {
            "available": True,
            "funding_rate": 0.009,
            "funding_history": [{"ts": 300, "funding_rate": 0.0009}],
            "oi_history": [{"ts": 250, "open_interest": 12.0}],
        },
        200,
    )
    assert early["funding_rate"] is None
    assert early["open_interest"] is None


def test_rule_strategies_abstain_in_chop_and_can_signal_trend() -> None:
    chop = [
        Candle(1_700_000_000_000 + i * 300_000, 100, 100.2, 99.8, 100.0 + (0.05 if i % 2 == 0 else -0.05), 10)
        for i in range(80)
    ]
    for sid in RULE_STRATEGIES:
        sig = evaluate_rule_strategy(sid, chop, 79, interval="5m")
        assert sig["action"] == "abstain"
        assert "NO TRADE" in str(sig.get("reason") or "")
    trend = _trend_candles(90)
    signaled = [
        evaluate_rule_strategy(sid, trend, 89, interval="1h")
        for sid in RULE_STRATEGIES
    ]
    assert any(s["action"] in {"long", "short"} for s in signaled)


def test_tournament_scores_rule_strategies_with_same_honesty_gates() -> None:
    candles = synthetic_candles(240)
    result = run_walk_forward_tournament(
        candles,
        symbol="BTCUSDT",
        interval="1h",
        source="synthetic_demo",
        n_splits=2,
        purge_bars=8,
        preset_ids=["smc_orderflow_5"],
    )
    rule_rows = [r for r in result["leaderboard"] if r["kind"] == "rule_strategy"]
    assert {r["id"] for r in rule_rows} == set(RULE_STRATEGIES)
    for row in rule_rows:
        assert row["badge"] in {"PASS", "BORDERLINE", "KILL"}
        badge, _reason = assign_honesty_badge(
            row["net_sharpe_1x"],
            row["stress_sharpe_2x"],
            row["oos_net_return"],
            row["deflated_sharpe"],
            row["trade_count"],
        )
        assert badge == row["badge"]


def test_autopilot_logs_regime_no_trade_reason(tmp_path: Path) -> None:
    desk = AutopilotDesk(tmp_path / "autopilot.db")
    broker = ProPaperBroker(tmp_path / "broker.db")
    risk = GlobalRiskGuard(tmp_path / "risk.db")
    chop = [
        Candle(1_700_000_000_000 + i * 300_000, 100, 100.15, 99.85, 100.0, 10)
        for i in range(50)
    ]
    decision = apply_autopilot_decision(
        desk=desk,
        broker=broker,
        risk_guard=risk,
        promo={"id": "promo-test", "status": "active", "symbol": "BTCUSDT", "interval": "5m"},
        paused=False,
        symbol="BTCUSDT",
        interval="5m",
        history=chop,
        consensus={"direction": "bullish", "conviction_pct": 88.0, "participating": 5, "total_active": 6},
        source="binance",
        bar_duration_ms=300_000,
    )
    assert decision["action"] == "skip"
    assert "NO TRADE" in decision["skip_reason"]
    assert broker.list_positions() == []
    desk.close_db()


def test_regime_context_endpoint() -> None:
    client = TestClient(app)
    res = client.get("/api/regime/context?symbol=BTCUSDT&interval=1h&limit=80")
    assert res.status_code == 200
    body = res.json()
    assert body["paper_only"] is True
    assert "features" in body and "gate" in body
    assert len(body.get("rule_strategies") or []) == 3
