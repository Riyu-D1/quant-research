from __future__ import annotations

import json

from fastapi.testclient import TestClient

from chart_agent_lab.backend.app import app
from chart_agent_lab.backend.engine import (
    Candle,
    PaperBroker,
    RiskVetoCommittee,
    run_replay,
    synthetic_candles,
)
from chart_agent_lab.backend.learner import PatternRegimeLearner
from chart_agent_lab.backend.memory import SelfHealingGuard
from chart_agent_lab.backend.patterns import (
    analyze_bar,
    detect_candlestick_patterns,
    detect_htf_context,
    detect_market_structure,
)


def _c(idx: int, o: float, h: float, low: float, c: float, v: float = 100.0) -> Candle:
    return Candle(
        open_time=1_700_000_000 + idx * 300,
        open=o,
        high=h,
        low=low,
        close=c,
        volume=v,
    )


def test_candlestick_patterns_detected_causally():
    # Bullish engulfing
    bars = [
        _c(0, 102.0, 103.0, 99.5, 100.0),
        _c(1, 99.5, 104.0, 99.0, 103.5),
    ]
    names = {p["name"] for p in detect_candlestick_patterns(bars, 1)}
    assert "bullish_engulfing" in names

    # Hammer / pin bar
    hammer_bars = [_c(0, 100.0, 100.4, 95.0, 100.2)]
    h_names = {p["name"] for p in detect_candlestick_patterns(hammer_bars, 0)}
    assert "hammer_pin_bar" in h_names

    # Shooting star
    star_bars = [_c(0, 100.2, 105.5, 99.9, 100.0)]
    s_names = {p["name"] for p in detect_candlestick_patterns(star_bars, 0)}
    assert "shooting_star_pin_bar" in s_names

    # Doji
    doji_bars = [_c(0, 100.0, 102.0, 98.0, 100.05)]
    d_names = {p["name"] for p in detect_candlestick_patterns(doji_bars, 0)}
    assert "doji" in d_names

    # Inside bar bullish breakout
    ib_bars = [
        _c(0, 100.0, 110.0, 90.0, 105.0),
        _c(1, 101.0, 106.0, 95.0, 102.0),
        _c(2, 103.0, 112.0, 102.0, 111.0),
    ]
    ib_names = {p["name"] for p in detect_candlestick_patterns(ib_bars, 2)}
    assert "inside_bar_breakout_bull" in ib_names


def test_strict_no_lookahead_patterns_structure_and_htf():
    candles = synthetic_candles(180, start=60_000.0)
    t = 120
    baseline = analyze_bar(candles, t, htf_factor=12)

    mutated = list(candles)
    for i in range(t + 1, len(mutated)):
        c = mutated[i]
        mutated[i] = Candle(
            open_time=c.open_time,
            open=c.open * 3.5,
            high=c.high * 4.0,
            low=c.low * 0.2,
            close=c.close * 3.8,
            volume=c.volume * 50.0,
        )

    after_mutation = analyze_bar(mutated, t, htf_factor=12)
    assert baseline == after_mutation

    # HTF must only aggregate completed groups (120 bars -> 10 groups; 125 bars -> still 10 groups)
    htf_at_119 = detect_htf_context(candles, 119, factor=12)
    htf_at_125 = detect_htf_context(candles, 125, factor=12)
    assert htf_at_119["bars"] == 10
    assert htf_at_125["bars"] == 10
    assert htf_at_119["high"] == htf_at_125["high"]
    assert htf_at_119["low"] == htf_at_125["low"]


def test_market_structure_features_present():
    candles = synthetic_candles(150, start=50_000.0)
    ms = detect_market_structure(candles, 140)
    assert "trend" in ms
    assert "vwap" in ms and ms["vwap"] > 0
    assert "sr_clusters" in ms
    assert "fair_value_gaps" in ms
    assert "order_blocks" in ms
    assert "volatility_squeeze" in ms
    assert "volume_ratio" in ms


def test_online_learner_adapts_sizing_and_self_healing_guard():
    learner = PatternRegimeLearner()
    # Before any closed trade, neutral prior
    before = learner.score_setup("agent_a", ["bos_bull"], "uptrend_bull")
    assert before["samples"] == 0

    # Record winning trades for bos_bull and losing trades for fvg_bear
    for i in range(6):
        learner.record_closed_trade(
            agent="agent_a",
            patterns=["bos_bull"],
            regime="uptrend_bull",
            net_pnl_pct=0.015,
            r_multiple=1.6,
            fee_drag=1.5,
            bar_index=i * 5,
        )
        learner.record_closed_trade(
            agent="agent_a",
            patterns=["fvg_bear"],
            regime="uptrend_bull",
            net_pnl_pct=-0.012,
            r_multiple=-1.1,
            fee_drag=1.5,
            bar_index=i * 5 + 1,
        )

    good = learner.score_setup("agent_a", ["bos_bull"], "uptrend_bull")
    bad = learner.score_setup("agent_a", ["fvg_bear"], "uptrend_bull")
    assert good["expectancy_pct"] > 0
    assert bad["expectancy_pct"] < 0
    assert good["kelly_size_multiplier"] > bad["kelly_size_multiplier"]
    assert good["confidence"] > bad["confidence"]

    curve = learner.learning_curve("agent_a")
    assert curve["total_closed"] == 12
    assert len(curve["pattern_table"]) >= 2

    # Self-healing guard halves size on warning, pauses on severe drawdown / losing streak
    guard = SelfHealingGuard(max_drawdown=0.05, losing_streak=3)
    s_warn = guard.status([-0.01, -0.02], bar_index=10)
    assert s_warn["state"] == "size_halved"
    assert s_warn["size_multiplier"] == 0.5
    s_pause = guard.status([-0.02, -0.02, -0.02], bar_index=20)
    assert s_pause["paused"] is True
    assert s_pause["size_multiplier"] == 0.0
    assert len(guard.events) >= 2


def test_real_committee_approves_trades_and_vetoes_conflicts():
    candles = synthetic_candles(200, start=62_000.0)
    out = run_replay(candles, enable_committee=True, fee_bps=10.0, slippage_bps=5.0)
    assert "committee" in out["agents"]
    committee = out["agents"]["committee"]
    assert len(committee["equity_curve"]) == len(candles)
    assert len(out["committee_decisions"]) > 0
    assert committee["metrics"]["trade_count"] > 0
    assert committee["metrics"]["net_return"] != 0.0

    # Direct unit test of conflict veto
    rv = RiskVetoCommittee()
    broker = PaperBroker()
    learner = PatternRegimeLearner()
    conflict = rv.evaluate(
        proposals=[
            {"agent": "structure_smc", "side": "long", "stop": 95.0, "target": 110.0, "size": 0.25, "patterns": ["bos_bull"], "regime": "uptrend_bull", "confidence": 0.7},
            {"agent": "mean_reversion_vol", "side": "short", "stop": 105.0, "target": 90.0, "size": 0.25, "patterns": ["vwap_stretch"], "regime": "uptrend_bull", "confidence": 0.7},
        ],
        bar_index=50,
        bar_time=1_700_000_000,
        committee_broker=broker,
        committee_guard_state={"paused": False, "size_multiplier": 1.0, "state": "active"},
        learner=learner,
        agent_guard_states={},
    )
    assert conflict is not None
    assert conflict["verdict"] == "veto"
    assert "conflicting" in conflict["reason"].lower()


def test_external_headless_api_and_dataset_export():
    client = TestClient(app)

    # Trigger replay so active candles are populated
    r_rep = client.get("/api/replay/sample?symbol=BTCUSDT&interval=5m&limit=120&source=synthetic")
    assert r_rep.status_code == 200
    body = r_rep.json()
    assert body["source"] == "synthetic_demo"
    assert "committee" in body["agents"]
    assert len(body["patterns_feed"]) > 0

    # Register external agent
    reg = client.post("/api/agents/register", json={"name": "ext-bot", "persona": "smc"}).json()
    aid = reg["agent_id"]

    # Query causal patterns
    pat = client.get("/api/agents/patterns").json()
    assert "pattern_tags" in pat and "structure" in pat and "htf" in pat

    # Push cursor, drawing, and paper trade
    assert client.post(f"/api/agents/{aid}/cursor", json={"price": 65000.0, "action": "scan", "pattern": "bos_bull"}).status_code == 200
    assert client.post(f"/api/agents/{aid}/drawings", json={"kind": "level", "price": 65000.0, "label": "ext support"}).status_code == 200
    assert client.post(f"/api/agents/{aid}/paper-trades", json={"symbol": "BTCUSDT", "side": "long", "size": 0.1}).status_code == 200

    state = client.get("/api/agents/state").json()
    assert any(a["id"] == aid for a in state["agents"])
    assert any(d["agent_id"] == aid for d in state["drawings"])
    assert any(t["agent_id"] == aid for t in state["trades"])

    # Clear drawings
    assert client.delete(f"/api/agents/{aid}/drawings").status_code == 200

    # Dataset SFT & DPO formatting
    events = body["dataset_events"][:10]
    sft_resp = client.post("/api/dataset/format", json={"events": events, "format": "sft"})
    assert sft_resp.status_code == 200
    sft_lines = [json.loads(line) for line in sft_resp.text.strip().splitlines() if line.strip()]
    assert len(sft_lines) == len(events)
    assert "messages" in sft_lines[0]

    dpo_resp = client.post("/api/dataset/format", json={"events": events, "format": "dpo"})
    assert dpo_resp.status_code == 200


def test_live_websocket_connects_and_streams_snapshot(monkeypatch):
    from chart_agent_lab.backend import app as app_mod

    sample = synthetic_candles(90, start=60_000.0)
    monkeypatch.setattr(
        app_mod,
        "_load_candles",
        lambda symbol, interval, limit, source="auto": (sample, "synthetic_demo"),
    )

    client = TestClient(app)
    with client.websocket_connect("/ws/live?symbol=BTCUSDT&interval=5m") as ws:
        msg = ws.receive_json()
        assert msg["event"] == "connected"
        assert msg["symbol"] == "BTCUSDT"
        assert len(msg["candles"]) == 90
        assert "snapshot" in msg
        assert "committee" in msg["snapshot"]["agents"]
