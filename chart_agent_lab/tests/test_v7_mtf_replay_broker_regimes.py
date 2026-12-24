"""Comprehensive v7 unit and integration tests for Chart Agent Lab.

Covers:
1. Multi-Timeframe (MTF) Causal Confluence Engine (strict zero-lookahead).
2. Bar-by-Bar Chart Replay Mode (step causality & speed controls).
3. Pro Paper Broker (Market, Limit, Stop-Limit, Bracket TP/SL, Trailing Stops,
   Partial Scale-Outs, maker/taker fees, orderbook slippage, SQLite reload persistence).
4. Session & Volatility Regime-Aware Online Learning (causal tagging & per-regime weights).
5. FastAPI v7 endpoints & MCP get_higher_timeframe_context integration.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from chart_agent_lab.backend.app import app, mcp_server
from chart_agent_lab.backend.engine import Candle, synthetic_candles
from chart_agent_lab.backend.learner import PatternRegimeLearner
from chart_agent_lab.mtf import (
    aggregate_closed_htf_candles,
    get_higher_timeframe_context,
    interval_to_ms,
)
from chart_agent_lab.paper_broker import ProPaperBroker, estimate_execution_price
from chart_agent_lab.regimes import (
    compute_session_regime_breakdown,
    tag_bar_regime,
    utc_market_session,
)
from chart_agent_lab.replay import (
    ALLOWED_REPLAY_SPEEDS,
    ReplaySession,
    normalize_replay_speed,
    speed_to_delay_sec,
)


def _make_aligned_5m_candles(count: int = 360, start_ms: int = 1_700_000_000_000) -> list[Candle]:
    """Generate deterministic 5m candles aligned to clean 1h boundaries."""
    step = interval_to_ms("5m")
    # Align start_ms to exact 4h boundary
    aligned_start = (start_ms // interval_to_ms("4h")) * interval_to_ms("4h")
    raw = synthetic_candles(count)
    out: list[Candle] = []
    for i, c in enumerate(raw):
        out.append(
            Candle(
                open_time=aligned_start + i * step,
                open=c.open,
                high=c.high,
                low=c.low,
                close=c.close,
                volume=c.volume,
            )
        )
    return out


def _mutate_future(candles: list[Candle], after_index: int, mult: float = 4.0) -> list[Candle]:
    out = list(candles)
    for j in range(after_index + 1, len(out)):
        c = out[j]
        out[j] = Candle(
            open_time=c.open_time,
            open=c.open * mult,
            high=c.high * (mult + 0.5),
            low=c.low * 0.2,
            close=c.close * (mult + 0.2),
            volume=c.volume * 20.0,
        )
    return out


# ── 1. MTF Zero-Lookahead Tests ──────────────────────────────────────────────


def test_mtf_zero_lookahead_future_bars_never_alter_context():
    """Mutating ANY bar after time t must NOT change MTF context at bar t."""
    candles = _make_aligned_5m_candles(count=320)
    t = 185  # mid-hour bar: the current 1h/4h bucket is still open!

    ctx_original = get_higher_timeframe_context(candles, t, exec_interval="5m", htf_intervals=["1h", "4h"])
    mutated = _mutate_future(candles, t, mult=3.5)
    ctx_mutated = get_higher_timeframe_context(mutated, t, exec_interval="5m", htf_intervals=["1h", "4h"])

    assert ctx_original == ctx_mutated
    assert -1.0 <= ctx_original["alignment_score"] <= 1.0
    assert "1h" in ctx_original["timeframes"]
    assert "4h" in ctx_original["timeframes"]


def test_mtf_never_leaks_incomplete_htf_bar():
    """At 5m index 10 (55 min into a 1h bar), the current 1h bar is NOT closed yet."""
    candles = _make_aligned_5m_candles(count=48)
    # 0..11 is first 1h bar (12 x 5m = 60m); at index 10, 0 closed 1h bars exist
    closed_before = aggregate_closed_htf_candles(candles, "5m", "1h", up_to_index=10)
    assert len(closed_before) == 0

    # At index 11, the first 1h bar closes -> exactly 1 closed 1h bar
    closed_at_11 = aggregate_closed_htf_candles(candles, "5m", "1h", up_to_index=11)
    assert len(closed_at_11) == 1
    assert closed_at_11[0].open == candles[0].open
    assert closed_at_11[0].close == candles[11].close
    assert closed_at_11[0].high == max(c.high for c in candles[:12])
    assert closed_at_11[0].low == min(c.low for c in candles[:12])


# ── 2. Bar-by-Bar Chart Replay Causality & Speed Controls ────────────────────


def test_replay_step_causality_and_speed_controls():
    """Replay must feed only bars <= cursor and honor allowed speeds 1x..50x."""
    candles = _make_aligned_5m_candles(count=150)
    session = ReplaySession(
        session_id="test_r1",
        symbol="BTCUSDT",
        interval="5m",
        candles=candles,
        warmup_bars=80,
        speed=5,
    )
    snap_80 = session.evaluate_at_cursor()

    # Mutate all future candles after bar 80
    mutated = _mutate_future(candles, 80, mult=5.0)

    session_mut = ReplaySession(
        session_id="test_r2",
        symbol="BTCUSDT",
        interval="5m",
        candles=mutated,
        warmup_bars=80,
        speed=5,
    )
    snap_80_mut = session_mut.evaluate_at_cursor()

    assert snap_80["cursor"] == 80
    assert len(snap_80["candles"]) == 81
    assert snap_80["summary"] == snap_80_mut["summary"]
    assert snap_80["mtf"] == snap_80_mut["mtf"]
    assert snap_80["regime"] == snap_80_mut["regime"]

    # Step +1, Reset, Play/Pause, Speed normalization
    stepped = session.step(1)
    assert stepped["cursor"] == 81
    session.play()
    assert session.playing is True
    session.pause()
    assert session.playing is False
    reset = session.reset()
    assert reset["cursor"] == session.warmup_bars

    for s in ALLOWED_REPLAY_SPEEDS:
        assert normalize_replay_speed(s) == s
        assert speed_to_delay_sec(s) > 0
    assert normalize_replay_speed(100) == 50
    assert normalize_replay_speed(0) == 1
    assert speed_to_delay_sec(50) < speed_to_delay_sec(1)


# ── 3. Pro Paper Broker (Orders, Brackets, Trailing, Slippage, SQLite) ───────


def test_pro_broker_market_limit_stop_limit_bracket_trailing_and_sqlite(tmp_path: Path):
    """Verify every order type, fees/slippage, scale-out, and SQLite reload persistence."""
    db_path = tmp_path / "pro_broker_test.db"
    broker = ProPaperBroker(db_path, initial_equity=10_000.0, maker_fee_bps=2.0, taker_fee_bps=5.0, slippage_bps=4.0)

    # 3a. Orderbook depth slippage vs bps fallback
    book = {"asks": [[100.0, 1.0], [100.5, 2.0]], "bids": [[99.8, 1.0], [99.4, 2.0]]}
    ob_exec = estimate_execution_price("long", 100.0, 200.5, orderbook=book)
    assert ob_exec.used_orderbook is True
    assert ob_exec.fill_price > 100.0
    fb_exec = estimate_execution_price("long", 100.0, 200.5, fallback_slippage_bps=10.0)
    assert fb_exec.used_orderbook is False
    assert fb_exec.fill_price == pytest.approx(100.10, rel=1e-5)

    # 3b. Bracket market order on BTCUSDT with TP + SL + trailing stop
    res = broker.place_order(
        symbol="BTCUSDT",
        side="long",
        order_type="bracket",
        qty=1.0,
        price=100.0,
        take_profit=110.0,
        stop_loss=95.0,
        trailing_stop_pct=2.0,
        session="New York",
        regime="Trending Up",
        ts_ms=1_699_999_000_000,
    )
    assert res["status"] == "filled"
    assert len(broker.list_positions()) == 1

    # 3c. Working Limit order on ETHUSDT + Stop-Limit order on SOLUSDT
    lim = broker.place_order(
        symbol="ETHUSDT", side="long", order_type="limit", qty=2.0, limit_price=50.0, ts_ms=1_699_999_000_000
    )
    assert lim["status"] == "working"
    stp = broker.place_order(
        symbol="SOLUSDT",
        side="long",
        order_type="stop_limit",
        qty=3.0,
        stop_price=22.0,
        limit_price=22.5,
        ts_ms=1_699_999_000_000,
    )
    assert stp["status"] == "working"
    assert len(broker.list_orders("open")) == 2

    # 3d. SQLite reload persistence: open a brand-new ProPaperBroker on the same DB
    reloaded = ProPaperBroker(db_path)
    assert len(reloaded.list_positions()) == 1
    assert reloaded.list_positions()[0]["symbol"] == "BTCUSDT"
    assert len(reloaded.list_orders("open")) == 2

    # 3e. Process bar that fills ETHUSDT limit (maker fee, zero slippage)
    ev_eth = reloaded.process_bar(
        "ETHUSDT",
        Candle(open_time=1_700_000_000_000, open=51.0, high=51.5, low=49.5, close=50.5, volume=1000.0),
    )
    assert any(e["event"] == "order_filled" and e["symbol"] == "ETHUSDT" for e in ev_eth)
    assert len(reloaded.list_positions()) == 2

    # 3f. Process bar that triggers & fills SOLUSDT stop-limit
    ev_sol = reloaded.process_bar(
        "SOLUSDT",
        Candle(open_time=1_700_000_300_000, open=21.5, high=22.4, low=21.4, close=22.2, volume=1000.0),
    )
    assert any(e["event"] == "order_filled" and e["symbol"] == "SOLUSDT" for e in ev_sol)
    assert len(reloaded.list_positions()) == 3

    # 3g. Partial scale-out (50% of ETHUSDT)
    partial = reloaded.close_position("ETHUSDT", price=55.0, fraction=0.5, reason="scale_out_50")
    assert partial is not None
    assert partial["closed_qty"] == pytest.approx(1.0)
    assert partial["net_pnl"] > 0
    eth_pos = next(p for p in reloaded.list_positions() if p["symbol"] == "ETHUSDT")
    assert eth_pos["qty"] == pytest.approx(1.0)

    # 3h. Trailing stop ratchet on BTCUSDT: bar rallies to 108 -> SL ratchets to 108*(1-0.02)=105.84
    reloaded.process_bar(
        "BTCUSDT",
        Candle(open_time=1_700_000_600_000, open=101.0, high=108.0, low=100.5, close=107.5, volume=1000.0),
    )
    btc_pos = next(p for p in reloaded.list_positions() if p["symbol"] == "BTCUSDT")
    assert btc_pos["stop_loss"] == pytest.approx(108.0 * 0.98, rel=1e-4)

    # Next bar drops to 105.0 -> triggers ratcheted trailing stop-loss!
    ev_btc = reloaded.process_bar(
        "BTCUSDT",
        Candle(open_time=1_700_000_900_000, open=107.0, high=107.2, low=105.0, close=105.2, volume=1000.0),
    )
    assert any(e["event"] == "position_closed" and e["reason"] == "trailing_stop" for e in ev_btc)

    # 3i. Flatten All closes remaining positions & persists
    flat = reloaded.flatten_all({"ETHUSDT": 54.0, "SOLUSDT": 23.0})
    assert len(flat["closed_positions"]) == 2
    assert len(reloaded.list_positions()) == 0
    assert len(ProPaperBroker(db_path).list_closed_trades()) >= 4


# ── 4. Causal Regime Tagging & Regime-Aware Online Learner ───────────────────


def test_regime_tagging_causality_and_utc_sessions():
    """Regime tag at bar t must never depend on bars > t; UTC sessions cover all 4 buckets."""
    # Exact UTC hours: 03:00 Asia, 10:00 London, 15:00 New York, 22:00 Off-hours
    day_ms = 86_400_000
    hour_ms = 3_600_000
    base = 1_700_000_000_000 - (1_700_000_000_000 % day_ms)
    assert utc_market_session(base + 3 * hour_ms) == "Asia"
    assert utc_market_session(base + 10 * hour_ms) == "London"
    assert utc_market_session(base + 15 * hour_ms) == "New York"
    assert utc_market_session(base + 22 * hour_ms) == "Off-hours"

    candles = _make_aligned_5m_candles(count=120)
    t = 65
    tag_orig = tag_bar_regime(candles, t)

    mutated = _mutate_future(candles, t, mult=10.0)
    tag_mut = tag_bar_regime(mutated, t)
    assert tag_orig == tag_mut
    assert tag_orig["session"] in ("Asia", "London", "New York", "Off-hours")
    assert tag_orig["regime"] in ("Low-Vol Range", "High-Vol Range", "Trending Up", "Trending Down")

    # Session x Regime breakdown table
    rows = compute_session_regime_breakdown(
        [
            {"pnl": 120.0, "session": "New York", "regime": "Trending Up"},
            {"pnl": -40.0, "session": "New York", "regime": "Trending Up"},
            {"pnl": -30.0, "session": "Asia", "regime": "Low-Vol Range"},
        ]
    )
    assert len(rows) == 2
    ny = next(r for r in rows if r["session"] == "New York")
    assert ny["trades"] == 2
    assert ny["total_pnl"] == pytest.approx(80.0)


def test_regime_aware_learner_shrinkage_and_sqlite_persistence(tmp_path: Path):
    """Per-(session, regime) weights shrink toward 1.0 on small samples and persist to SQLite."""
    db_path = tmp_path / "learner_broker.db"
    broker = ProPaperBroker(db_path)
    learner = PatternRegimeLearner()

    # Neutral prior before any trades
    assert learner.get_regime_weight("smc_alpha", "New York", "Trending Up") == pytest.approx(1.0)

    # Record strong winning streak in (New York, Trending Up)
    for _ in range(8):
        w_win = learner.record_session_regime_trade(
            "smc_alpha", "New York", "Trending Up", net_pnl_pct=0.015, r_multiple=1.8, persist_broker=broker
        )
    assert w_win > 1.05

    # Record losing streak in (Asia, Low-Vol Range)
    for _ in range(8):
        w_loss = learner.record_session_regime_trade(
            "smc_alpha", "Asia", "Low-Vol Range", net_pnl_pct=-0.012, r_multiple=-1.1, persist_broker=broker
        )
    assert w_loss < 0.95

    # Reload into a fresh learner from SQLite
    reloaded_learner = PatternRegimeLearner()
    loaded_count = reloaded_learner.load_from_broker(ProPaperBroker(db_path))
    assert loaded_count == 2
    assert reloaded_learner.get_regime_weight("smc_alpha", "New York", "Trending Up") == pytest.approx(w_win, rel=1e-3)
    assert reloaded_learner.get_regime_weight("smc_alpha", "Asia", "Low-Vol Range") == pytest.approx(w_loss, rel=1e-3)


# ── 5. FastAPI v7 & MCP Integration Tests ────────────────────────────────────


def test_v7_fastapi_endpoints_and_mcp_mtf_tool():
    """Verify v7 REST endpoints and MCP get_higher_timeframe_context tool."""
    client = TestClient(app)

    h = client.get("/api/health")
    assert h.status_code == 200
    assert h.json()["version"] == "10.0.0"

    mtf = client.get("/api/mtf/context", params={"symbol": "BTCUSDT", "interval": "5m", "source": "synthetic"})
    assert mtf.status_code == 200
    mdata = mtf.json()
    assert -1.0 <= mdata["alignment_score"] <= 1.0
    assert "timeframes" in mdata

    reg = client.get("/api/regimes/current", params={"symbol": "BTCUSDT", "interval": "5m", "source": "synthetic"})
    assert reg.status_code == 200
    assert reg.json()["session"] in ("Asia", "London", "New York", "Off-hours")

    # Replay session create -> step -> control -> reset
    rs = client.post("/api/replay/sessions", json={"symbol": "BTCUSDT", "interval": "5m", "source": "synthetic", "limit": 120, "speed": 10})
    assert rs.status_code == 200
    sid = rs.json()["session_id"]
    c0 = rs.json()["cursor"]
    st = client.post(f"/api/replay/sessions/{sid}/step", json={"steps": 2})
    assert st.status_code == 200
    assert st.json()["cursor"] == c0 + 2
    ctrl = client.post(f"/api/replay/sessions/{sid}/control", json={"action": "speed", "speed": 25})
    assert ctrl.status_code == 200
    assert ctrl.json()["speed"] == 25

    # Broker endpoints
    bs = client.get("/api/broker/state")
    assert bs.status_code == 200
    assert bs.json()["paper_only"] is True

    # MCP get_higher_timeframe_context tool via mounted mcp_server
    tool_names = [t["name"] for t in mcp_server.list_tools()]
    assert "get_higher_timeframe_context" in tool_names
    resp = mcp_server.handle_jsonrpc(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "get_higher_timeframe_context", "arguments": {"exec_interval": "5m"}},
        }
    )
    assert "result" in resp
    assert resp["result"]["isError"] is False
