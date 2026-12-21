"""Tests for Chart Agent Lab v4: Causal Orderflow Engine, Agent Tools, and Purged Walk-Forward Tournament."""
from __future__ import annotations

import itertools
import json
from pathlib import Path

from fastapi.testclient import TestClient

from chart_agent_lab.backend.api import set_active_candles, set_active_orderflow
from chart_agent_lab.backend.app import app
from chart_agent_lab.backend.engine import AgentTools, AuditLog, Candle, PaperBroker, synthetic_candles
from chart_agent_lab.backend.orderflow import (
    ORDERFLOW_SOURCE_ESTIMATED,
    ORDERFLOW_SOURCE_REAL,
    AggTrade,
    LiveOrderflowCollector,
    compute_candle_footprint,
    compute_orderflow_at,
    compute_orderflow_series,
    detect_orderbook_walls,
    estimate_orderbook_walls_from_candles,
)
from chart_agent_lab.backend.tournament import (
    assign_honesty_badge,
    build_purged_splits,
    compute_deflated_sharpe,
    export_winning_trajectories,
    run_walk_forward_tournament,
)


def test_orderflow_real_vs_estimated_labeling_and_footprint() -> None:
    bar = Candle(open_time=1_700_000_000_000, open=100.0, high=108.0, low=99.0, close=107.0, volume=500.0)

    # 1) Replay / OHLCV mode MUST be labeled Estimated OHLCV Delta
    est = compute_candle_footprint(bar, trades=None, num_buckets=8)
    assert est["source"] == ORDERFLOW_SOURCE_ESTIMATED
    assert est["delta"] > 0  # bullish close near high => positive estimated delta
    assert len(est["buckets"]) == 8
    assert bar.low <= est["poc_price"] <= bar.high

    # 2) Live executed trades MUST be labeled Real Trade Orderflow with exact delta & stacked buy imbalances
    real_trades = [
        AggTrade(price=101.0, qty=50.0, is_buyer_maker=False, trade_time_ms=bar.open_time + 100),
        AggTrade(price=102.2, qty=60.0, is_buyer_maker=False, trade_time_ms=bar.open_time + 200),
        AggTrade(price=103.5, qty=70.0, is_buyer_maker=False, trade_time_ms=bar.open_time + 300),
        AggTrade(price=100.2, qty=10.0, is_buyer_maker=True, trade_time_ms=bar.open_time + 400),
    ]
    real = compute_candle_footprint(bar, trades=real_trades, num_buckets=8)
    assert real["source"] == ORDERFLOW_SOURCE_REAL
    assert real["buy_vol"] == 180.0
    assert real["sell_vol"] == 10.0
    assert real["delta"] == 170.0
    assert real["stacked_buy_imbalances"] >= 1
    assert real["stacked_sell_imbalances"] == 0


def test_orderflow_strict_causal_no_lookahead() -> None:
    candles = synthetic_candles(90)
    t = 55
    before_of = compute_orderflow_at(candles, t)
    before_walls = estimate_orderbook_walls_from_candles(candles, t)

    # Mutate all future candles (> t) drastically
    mutated = list(candles)
    for i in range(t + 1, len(mutated)):
        c = mutated[i]
        mutated[i] = Candle(
            open_time=c.open_time,
            open=c.open * 3.0,
            high=c.high * 4.0,
            low=c.low * 0.2,
            close=c.close * 3.5,
            volume=c.volume * 50.0,
        )

    after_of = compute_orderflow_at(mutated, t)
    after_walls = estimate_orderbook_walls_from_candles(mutated, t)
    assert before_of == after_of
    assert before_walls == after_walls


def test_orderbook_walls_detector_and_live_collector() -> None:
    bids = [(100.0 - i * 0.1, 2.0) for i in range(20)]
    asks = [(100.1 + i * 0.1, 2.0) for i in range(20)]
    bids[3] = (99.7, 30.0)  # large resting bid wall
    asks[5] = (100.6, 25.0)  # large resting ask wall

    walls = detect_orderbook_walls(bids, asks, wall_multiplier=2.5, source=ORDERFLOW_SOURCE_REAL)
    assert walls["is_real"] is True
    assert walls["source"] == ORDERFLOW_SOURCE_REAL
    assert walls["imbalance_ratio"] > 0
    assert walls["nearest_bid_wall"]["price"] == 99.7
    assert walls["nearest_ask_wall"]["price"] == 100.6

    # Live collector ingests aggTrade + depth20 and labels snapshot as Real Trade Orderflow
    candles = synthetic_candles(30)
    collector = LiveOrderflowCollector(symbol="BTCUSDT", interval_ms=300_000)
    last_bar = candles[-1]
    collector.ingest_agg_trade({"p": str(last_bar.close), "q": "12.5", "m": False, "T": last_bar.open_time + 1000})
    collector.ingest_depth20({"bids": [[str(p), str(q)] for p, q in bids], "asks": [[str(p), str(q)] for p, q in asks]})
    snap = collector.orderflow_snapshot(candles)
    assert snap["source"] == ORDERFLOW_SOURCE_REAL
    assert snap["is_real"] is True
    assert snap["orderbook"]["source"] == ORDERFLOW_SOURCE_REAL
    assert snap["orderbook"]["nearest_bid_wall"]["price"] == 99.7


def test_orderflow_agent_tools_in_replay_and_live_modes() -> None:
    candles = synthetic_candles(60)
    set_active_candles(candles)
    set_active_orderflow(None)

    client = TestClient(app)
    # 1) Replay mode via HTTP headless agent API -> Estimated OHLCV Delta
    r_of = client.get("/api/agents/orderflow")
    assert r_of.status_code == 200
    of_est = r_of.json()
    assert of_est["source"] == ORDERFLOW_SOURCE_ESTIMATED
    assert of_est["is_real"] is False
    assert "session_poc" in of_est and "session_vah" in of_est and "session_val" in of_est

    r_w = client.get("/api/agents/orderbook-walls")
    assert r_w.status_code == 200
    assert r_w.json()["source"] == ORDERFLOW_SOURCE_ESTIMATED

    # 2) Live mode via collector -> Real Trade Orderflow
    collector = LiveOrderflowCollector(symbol="BTCUSDT", interval_ms=300_000)
    collector.ingest_agg_trade({"p": str(candles[-1].close), "q": "15.0", "m": False, "T": candles[-1].open_time + 500})
    collector.ingest_depth20({
        "bids": [[str(candles[-1].close - 1), "40.0"], [str(candles[-1].close - 2), "2.0"]],
        "asks": [[str(candles[-1].close + 1), "2.0"], [str(candles[-1].close + 2), "2.0"]],
    })
    set_active_orderflow(collector)
    try:
        r_of_live = client.get("/api/agents/orderflow")
        assert r_of_live.status_code == 200
        assert r_of_live.json()["source"] == ORDERFLOW_SOURCE_REAL

        r_w_live = client.get("/api/agents/orderbook-walls")
        assert r_w_live.status_code == 200
        assert r_w_live.json()["source"] == ORDERFLOW_SOURCE_REAL

        # Direct AgentTools methods
        tools = AgentTools("test_agent", candles, len(candles) - 1, PaperBroker(), [], AuditLog(":memory:"))
        tools._orderflow_collector = collector
        st = tools.get_orderflow_state()
        wl = tools.get_orderbook_walls()
        assert st["source"] == ORDERFLOW_SOURCE_REAL
        assert wl["source"] == ORDERFLOW_SOURCE_REAL
    finally:
        set_active_orderflow(None)


def test_purged_walk_forward_splits_and_dsr_and_badges() -> None:
    splits = build_purged_splits(360, n_splits=3, purge_bars=12)
    assert len(splits) == 3
    for sp in splits:
        # Strict purge gap between train and test => zero overlap/lookahead
        assert sp.test_start - sp.train_end >= 12
        assert sp.train_end > sp.train_start
        assert sp.test_end > sp.test_start
    # Chronological non-overlapping OOS test windows
    for a, b in itertools.pairwise(splits):
        assert b.test_start >= a.test_end

    # Deflated Sharpe decreases as more configs are tested
    rets = [0.004 if i % 3 != 0 else -0.001 for i in range(80)]
    dsr_1 = compute_deflated_sharpe(2.2, rets, n_trials=1)
    dsr_20 = compute_deflated_sharpe(2.2, rets, n_trials=20)
    assert 0.0 <= dsr_20 <= dsr_1 <= 1.0

    # Honesty badges
    assert assign_honesty_badge(1.2, 0.8, 0.05, 0.75, 12)[0] == "PASS"
    assert assign_honesty_badge(0.9, 0.3, 0.03, 0.60, 12)[0] == "BORDERLINE"
    assert assign_honesty_badge(0.5, 0.2, 0.02, 0.60, 12)[0] == "KILL"
    assert assign_honesty_badge(1.5, -0.1, 0.02, 0.80, 12)[0] == "KILL"
    assert assign_honesty_badge(1.5, 1.0, -0.01, 0.80, 12)[0] == "KILL"


def test_walk_forward_tournament_and_jsonl_export(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("CHART_LAB_DATA_DIR", str(tmp_path))
    candles = synthetic_candles(240)
    result = run_walk_forward_tournament(
        candles,
        symbol="BTCUSDT",
        interval="5m",
        source="synthetic_demo",
        fee_bps=10.0,
        slippage_bps=5.0,
        n_splits=2,
        purge_bars=8,
        preset_ids=["smc_orderflow_5"],
    )
    assert result["total_bars"] == 240
    assert len(result["splits"]) == 2
    assert result["n_configs_tested"] >= 7
    assert any(r["kind"] == "swarm_preset" for r in result["leaderboard"])
    assert any(r["kind"] == "baseline" for r in result["leaderboard"])
    for row in result["leaderboard"]:
        assert row["badge"] in {"PASS", "BORDERLINE", "KILL"}
        assert 0.0 <= row["deflated_sharpe"] <= 1.0

    # Export winning OOS trajectories (both SFT and DPO) to CHART_LAB_DATA_DIR/datasets/
    sample_events = [
        {"agent": "smc_alpha", "observation": {"close": 100.0}, "action": {"side": "long"}, "outcome": 12.5},
        {"agent": "smc_alpha", "observation": {"close": 101.0}, "action": {"side": "short"}, "outcome": -4.0},
    ]
    exp = export_winning_trajectories(sample_events, prefix="btc_test", data_dir=tmp_path)
    sft_file = Path(exp["sft_path"])
    dpo_file = Path(exp["dpo_path"])
    assert sft_file.parent == tmp_path / "datasets"
    assert sft_file.exists() and dpo_file.exists()
    assert exp["sft_rows"] == 1 and exp["dpo_rows"] == 1
    sft_line = json.loads(sft_file.read_text(encoding="utf-8").strip())
    assert len(sft_line["messages"]) == 2 and sft_line["outcome"] == 12.5

    # HTTP Tournament endpoints (export requires LAB_API_TOKEN via require_sensitive_auth)
    monkeypatch.delenv("LAB_API_TOKEN", raising=False)
    client = TestClient(app)
    r_run = client.post(
        "/api/tournament/run",
        json={"symbol": "BTCUSDT", "interval": "5m", "bars": 220, "source": "synthetic", "n_splits": 2, "purge_bars": 8, "preset_ids": ["smc_orderflow_5"]},
    )
    assert r_run.status_code == 200
    assert "leaderboard" in r_run.json()

    r_unauth = client.post("/api/tournament/export", json={"prefix": "http_test"})
    assert r_unauth.status_code == 503

    monkeypatch.setenv("LAB_API_TOKEN", "test-secret-token")
    r_bad = client.post("/api/tournament/export", json={"prefix": "http_test"})
    assert r_bad.status_code == 401

    r_exp = client.post(
        "/api/tournament/export",
        json={"prefix": "http_test"},
        headers={"Authorization": "Bearer test-secret-token"},
    )
    assert r_exp.status_code == 200
    assert Path(r_exp.json()["datasets_dir"]) == tmp_path / "datasets"


def test_orderflow_series_volume_profile_bounds() -> None:
    candles = synthetic_candles(80)
    series = compute_orderflow_series(candles)
    vp = series["volume_profile"]
    assert series["source"] == ORDERFLOW_SOURCE_ESTIMATED
    assert len(series["bars"]) == 80
    assert vp["val"] <= vp["poc"] <= vp["vah"]
    assert vp["total_volume"] > 0
