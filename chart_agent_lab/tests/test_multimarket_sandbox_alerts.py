"""Offline-safe v6 tests: Multi-market routing, AST Strategy Sandbox, Edge Analytics & Alerts."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from chart_agent_lab.backend.alerts import (
    AlertEngine,
    compute_edge_analytics,
    compute_underwater_drawdown,
    utc_session_bucket,
)
from chart_agent_lab.backend.app import app
from chart_agent_lab.backend.engine import synthetic_candles
from chart_agent_lab.backend.markets import classify_symbol, load_market_candles, search_symbols
from chart_agent_lab.backend.strategy_sandbox import (
    BUILTIN_TEMPLATES,
    SandboxSecurityError,
    backtest_custom_strategy,
    execute_sandbox_script,
    validate_sandbox_ast,
)

# --- 1. Multi-Market Symbol Routing & Cost Profiles (Mocked HTTP, Offline-Safe) ---


def test_multimarket_classify_and_cost_profiles() -> None:
    btc = classify_symbol("BTCUSDT")
    assert btc.asset_class == "crypto"
    assert btc.fee_bps == 10.0
    assert btc.slippage_bps == 5.0
    assert btc.supports_live_ws is True

    spy = classify_symbol("spy")
    assert spy.symbol == "SPY"
    assert spy.asset_class == "equity"
    assert spy.fee_bps == 2.0
    assert spy.slippage_bps == 3.0
    assert spy.feed_provider == "yahoo_finance"

    fx = classify_symbol("EURUSD=X")
    assert fx.asset_class == "fx_metals"
    assert fx.fee_bps == 0.0
    assert fx.slippage_bps == 1.5

    gold = classify_symbol("GC=F")
    assert gold.asset_class == "fx_metals"

    # Custom user-typed stock ticker
    custom = classify_symbol("PLTR")
    assert custom.symbol == "PLTR"
    assert custom.asset_class == "equity"
    assert custom.fee_bps == 2.0


def test_multimarket_search_groups_and_custom_ticker() -> None:
    res = search_symbols("")
    assert "Crypto" in res["groups"]
    assert "US Stocks & ETFs" in res["groups"]
    assert "FX & Metals" in res["groups"]

    custom_res = search_symbols("BRK-B")
    symbols = [r["symbol"] for r in custom_res["results"]]
    assert "BRK-B" in symbols


def test_multimarket_yahoo_and_binance_mocked_http() -> None:
    fake_yahoo_payload = {
        "chart": {
            "result": [
                {
                    "timestamp": [1700000000 + i * 300 for i in range(15)],
                    "indicators": {
                        "quote": [
                            {
                                "open": [450.0 + i for i in range(15)],
                                "high": [451.0 + i for i in range(15)],
                                "low": [449.0 + i for i in range(15)],
                                "close": [450.5 + i for i in range(15)],
                                "volume": [10000.0 + i * 100 for i in range(15)],
                            }
                        ]
                    },
                }
            ]
        }
    }
    import requests

    mock_resp = MagicMock()
    mock_resp.raise_for_status.return_value = None
    mock_resp.json.return_value = fake_yahoo_payload

    with patch("chart_agent_lab.backend.markets.requests.get", return_value=mock_resp):
        candles, source, meta = load_market_candles("SPY", "5m", limit=10, source_pref="auto")
    assert source == "yahoo_finance"
    assert meta["is_synthetic"] is False
    assert meta["asset_class"] == "equity"
    assert len(candles) == 10

    # Explicit synthetic fallback when Yahoo fails — never silently labeled real
    with patch("chart_agent_lab.backend.markets.requests.get", side_effect=requests.RequestException("offline")):
        candles_fb, source_fb, meta_fb = load_market_candles("NVDA", "5m", limit=20, source_pref="auto")
    assert source_fb == "synthetic_demo"
    assert meta_fb["is_synthetic"] is True
    assert "synthetic" in (meta_fb["warning"] or "").lower()
    assert len(candles_fb) == 20


# --- 2. Safe Strategy Sandbox Security & Causal Walk-Forward Backtest ---


@pytest.mark.parametrize(
    "bad_code",
    [
        "import os\nx = close",
        "from pathlib import Path\nx = close",
        "x = __import__('os')",
        "x = open('/etc/passwd')",
        "x = eval('1+1')",
        "x = exec('pass')",
        "x = close.__class__",
        "x = close.values",
        "x = close[0]",
        "x = shift(close, -1)",
        "x = shift(close, -5)",
        "_secret = close",
        "def f(): return 1",
        "for i in close: pass",
    ],
)
def test_sandbox_blocks_security_escapes_and_lookahead(bad_code: str) -> None:
    with pytest.raises(SandboxSecurityError):
        validate_sandbox_ast(bad_code)


def test_sandbox_causal_indicators_and_all_builtin_templates() -> None:
    candles = synthetic_candles(260)
    for tmpl in BUILTIN_TEMPLATES:
        res = execute_sandbox_script(tmpl["code"], candles)
        assert len(res["plots"]) >= 1
        assert len(res["long_entry"]) == len(candles)
        assert len(res["short_entry"]) == len(candles)

    # Causality check: modifying future bars must not change earlier indicator values
    code = "e = ema(close, 10)\nr = rsi(close, 14)\nplot('E', e, 'overlay')\nplot('R', r, 'subpane')\n"
    res1 = execute_sandbox_script(code, candles)
    candles2 = list(candles)
    c_last = candles2[-1]
    candles2[-1] = type(c_last)(
        open_time=c_last.open_time,
        open=c_last.open * 5.0,
        high=c_last.high * 5.0,
        low=c_last.low * 5.0,
        close=c_last.close * 5.0,
        volume=c_last.volume * 10.0,
    )
    res2 = execute_sandbox_script(code, candles2)
    # All bars prior to the last bar must be bit-for-bit identical
    assert res1["plots"][0]["data"][:-1] == res2["plots"][0]["data"][:-1]
    assert res1["plots"][1]["data"][:-1] == res2["plots"][1]["data"][:-1]


def test_sandbox_walk_forward_backtest_and_mcp_tools() -> None:
    candles = synthetic_candles(260)
    bt = backtest_custom_strategy(
        candles,
        BUILTIN_TEMPLATES[0]["code"],
        name="VWAP+RSI Test",
        fee_bps=2.0,
        slippage_bps=3.0,
        n_splits=3,
    )
    assert bt["paper_only"] is True
    assert bt["badge"] in {"PASS", "BORDERLINE", "KILL"}
    assert "net_sharpe_1x" in bt
    assert "net_sharpe_2x" in bt
    assert "deflated_sharpe" in bt
    assert "buy_and_hold_return" in bt
    assert len(bt["equity_curve"]) > 0


# --- 3. Edge Analytics: Underwater Drawdown, UTC Session Heatmap & Attribution ---


def test_edge_analytics_session_heatmap_and_attribution() -> None:
    ts_asia = int(datetime(2026, 6, 1, 3, 0, tzinfo=UTC).timestamp() * 1000)
    ts_london = int(datetime(2026, 6, 1, 9, 30, tzinfo=UTC).timestamp() * 1000)
    ts_ny = int(datetime(2026, 6, 1, 15, 0, tzinfo=UTC).timestamp() * 1000)
    ts_roll = int(datetime(2026, 6, 1, 22, 15, tzinfo=UTC).timestamp() * 1000)

    assert utc_session_bucket(ts_asia).startswith("Asia")
    assert utc_session_bucket(ts_london).startswith("London")
    assert utc_session_bucket(ts_ny).startswith("New York")
    assert utc_session_bucket(ts_roll).startswith("Rollover")

    trades: list[dict[str, Any]] = [
        {"opened_at": ts_asia, "pnl": 120.0, "fee": 5.0, "patterns": ["liquidity_sweep"], "regime_label": "trend_up"},
        {"opened_at": ts_asia, "pnl": -40.0, "fee": 5.0, "patterns": ["liquidity_sweep"], "regime_label": "trend_up"},
        {"opened_at": ts_london, "pnl": 200.0, "fee": 6.0, "patterns": ["bullish_cvd_divergence"], "regime_label": "mean_revert"},
        {"opened_at": ts_ny, "pnl": -100.0, "fee": 4.0, "patterns": ["fvg_fill"], "regime_label": "chop"},
    ]
    eq = [
        {"time": ts_asia, "equity": 10000.0},
        {"time": ts_london, "equity": 10200.0},
        {"time": ts_ny, "equity": 9690.0},
    ]
    uw = compute_underwater_drawdown(eq)
    assert uw[0]["drawdown_pct"] == 0.0
    assert uw[1]["drawdown_pct"] == 0.0
    assert uw[2]["drawdown_pct"] == pytest.approx(-5.0, abs=0.01)

    analytics = compute_edge_analytics(trades, equity_curve=eq)
    assert analytics["overall"]["trades"] == 4
    assert analytics["overall"]["wins"] == 2
    assert analytics["overall"]["net_pnl"] == pytest.approx(180.0, abs=1e-6)
    by_session = {s["label"]: s for s in analytics["session_heatmap"]}
    assert by_session["Asia (00-08 UTC)"]["trades"] == 2
    assert by_session["Asia (00-08 UTC)"]["win_rate"] == 0.5
    assert by_session["London (08-13 UTC)"]["net_pnl"] == 200.0
    assert by_session["New York (13-21 UTC)"]["net_pnl"] == -100.0
    pat_map = {p["label"]: p for p in analytics["pattern_attribution"]}
    assert pat_map["liquidity_sweep"]["net_pnl"] == 80.0
    assert pat_map["bullish_cvd_divergence"]["trades"] == 1


# --- 4. Real-Time Alerts Trigger & Per-Bar Deduplication ---


def test_alert_engine_triggers_and_deduplicates(tmp_path: Path) -> None:
    eng = AlertEngine(tmp_path / "alerts.db")
    r_price = eng.create_rule(kind="price_cross", symbol="SPY", config={"level": 500.0, "direction": "above"}, cooldown_sec=60)
    eng.create_rule(kind="pattern", symbol="SPY", config={"pattern_name": "bullish_cvd_divergence"}, cooldown_sec=60)
    eng.create_rule(kind="consensus", symbol="SPY", config={"min_conviction": 0.70, "side": "long"}, cooldown_sec=60)

    assert len(eng.list_rules()) == 3

    # Bar 1: below level -> no price cross
    fired1 = eng.evaluate(symbol="SPY", price=498.0, bar_time=1000, patterns=[], consensus={"side": "flat", "conviction": 0.2})
    assert fired1 == []

    # Bar 2: crosses above 500 + pattern + high conviction consensus -> all 3 fire
    fired2 = eng.evaluate(
        symbol="SPY",
        price=502.5,
        bar_time=2000,
        patterns=["liquidity_sweep", "bullish_cvd_divergence"],
        consensus={"side": "long", "conviction": 0.82},
    )
    assert len(fired2) == 3
    kinds = {f["kind"] for f in fired2}
    assert kinds == {"price_cross", "pattern", "consensus"}

    # Re-evaluating same bar_time=2000 must deduplicate (0 new alerts)
    fired_dup = eng.evaluate(
        symbol="SPY",
        price=503.0,
        bar_time=2000,
        patterns=["bullish_cvd_divergence"],
        consensus={"side": "long", "conviction": 0.90},
    )
    assert fired_dup == []

    # Delete rule works
    assert eng.delete_rule(r_price["id"]) is True
    assert len(eng.list_rules()) == 2


# --- 5. FastAPI v6 Endpoints Smoke Test ---


def test_v6_api_endpoints_health_markets_sandbox_alerts() -> None:
    client = TestClient(app)

    h = client.get("/api/health")
    assert h.status_code == 200
    assert h.json()["version"] == "10.0.0"

    m = client.get("/api/markets/search?q=NVDA")
    assert m.status_code == 200
    assert any(x["symbol"] == "NVDA" for x in m.json()["results"])

    t = client.get("/api/sandbox/templates")
    assert t.status_code == 200
    assert len(t.json()["templates"]) == 4

    # Sandbox security rejection via HTTP returns 400
    bad = client.post("/api/sandbox/run", json={"code": "import os\nx = close", "source": "synthetic"})
    assert bad.status_code == 400

    # Valid sandbox run via HTTP
    ok = client.post(
        "/api/sandbox/run",
        json={"code": "e = ema(close, 9)\nplot('EMA9', e, 'overlay')\n", "source": "synthetic"},
    )
    assert ok.status_code == 200
    assert len(ok.json()["plots"]) == 1

    # Edge analytics endpoint
    ea = client.post("/api/analytics/edge", json={"trades": [], "equity_curve": []})
    assert ea.status_code == 200
    assert len(ea.json()["session_heatmap"]) == 4
