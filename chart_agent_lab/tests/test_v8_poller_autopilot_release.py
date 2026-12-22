"""Unit and integration tests for Chart Agent Lab v8.

Covers:
1. Background Price & Stop Poller triggers stops/TPs/limits when NO chart pane views that symbol,
   deduplicates active chart feeds so watched symbols are never double-polled, and deduplicates bars.
2. Autopilot Promotion Gates (PASS + 2x Sharpe > 0 + DD limit, plus paper-only manual override warning).
3. Autopilot Live Drift Monitor auto-pauses on drawdown/drift breach, fires alert, and persists in SQLite.
4. v8 FastAPI endpoints (/api/health v8.0.0, /api/onboarding/status, /api/diagnostics, /api/autopilot/*).
5. Cold-start backend verification via desktop/verify_bundle.py (--python mode).
"""
from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from chart_agent_lab.backend.alerts import AlertEngine
from chart_agent_lab.backend.app import app
from chart_agent_lab.backend.autopilot import AutopilotDesk, evaluate_promotion_gate
from chart_agent_lab.backend.engine import Candle
from chart_agent_lab.backend.learner import PatternRegimeLearner
from chart_agent_lab.backend.paper_broker import ProPaperBroker
from chart_agent_lab.backend.price_poller import BackgroundPricePoller
from chart_agent_lab.backend.risk_guard import GlobalRiskGuard
from chart_agent_lab.desktop.verify_bundle import verify_bundle


def _bar(open_time: int, o: float, h: float, low: float, c: float) -> Candle:
    return Candle(open_time=open_time, open=o, high=h, low=low, close=c, volume=100.0)


def test_background_poller_triggers_stop_without_open_chart_and_deduplicates(tmp_path: Path):
    """Stop-loss on ETHUSDT triggers via background poller with zero charts open on ETHUSDT,
    while BTCUSDT (watched by an active chart feed) is never double-polled."""
    broker = ProPaperBroker(tmp_path / "broker.db", initial_equity=10_000.0)
    learner = PatternRegimeLearner()

    # Open bracket position on ETHUSDT (unwatched) and BTCUSDT (watched by an active chart)
    broker.place_order(
        symbol="ETHUSDT",
        side="long",
        order_type="bracket",
        qty=1.0,
        price=2000.0,
        stop_loss=1950.0,
        take_profit=2150.0,
        session="London",
        regime="Trending Up",
        ts_ms=1_000_000,
    )
    broker.place_order(
        symbol="BTCUSDT",
        side="long",
        order_type="bracket",
        qty=0.1,
        price=50_000.0,
        stop_loss=49_000.0,
        take_profit=52_000.0,
        ts_ms=1_000_000,
    )

    polled_calls: list[str] = []

    def fake_fetch(sym: str) -> Candle | None:
        polled_calls.append(sym)
        if sym == "ETHUSDT":
            # Price drops through 1950 stop-loss while no chart views ETHUSDT
            return _bar(1_060_000, 1990.0, 1995.0, 1940.0, 1945.0)
        if sym == "BTCUSDT":
            return _bar(1_060_000, 49_500.0, 49_600.0, 48_500.0, 48_800.0)
        return None

    poller = BackgroundPricePoller(broker, regime_learner=learner, fetch_bar=fake_fetch, interval_sec=1.0)
    # Only BTCUSDT has an open live chart pane; ETHUSDT has NO chart open
    poller.register_active_feed("BTCUSDT")

    events = poller.poll_once()

    # BTCUSDT must NOT have been polled by the background poller (deduplicated)
    assert polled_calls == ["ETHUSDT"]
    # ETHUSDT stop-loss must have fired and closed the position
    assert any(ev.get("event") == "position_closed" and ev.get("symbol") == "ETHUSDT" for ev in events)
    remaining_syms = [p["symbol"] for p in broker.list_positions()]
    assert "ETHUSDT" not in remaining_syms
    assert "BTCUSDT" in remaining_syms

    # Learner must have recorded the automatic exit under ETHUSDT's entry (London, Trending Up) bucket
    weights = learner.regime_weights_table("pro_broker")
    assert any(w["session"] == "London" and w["regime"] == "Trending Up" and w["trades"] == 1 for w in weights)

    # Second poll on same bar timestamp does not re-process already-closed/processed bar
    poller.unregister_active_feed("BTCUSDT")
    poller.mark_bar_processed("BTCUSDT", 1_060_000)
    events_2 = poller.poll_once()
    assert events_2 == []


def test_autopilot_honesty_gates_drift_autopause_and_sqlite_reload(tmp_path: Path):
    """Verify strict promotion gates, paper-only override warning, drift auto-pause, alert, and SQLite reload."""
    db_path = tmp_path / "autopilot.db"
    desk = AutopilotDesk(db_path, max_drawdown_limit_pct=15.0, min_drift_trades=4)
    alerts = AlertEngine(tmp_path / "alerts.db")
    risk = GlobalRiskGuard(tmp_path / "risk.db")

    bad_cand = {
        "name": "overfit_bot",
        "preset_id": "overfit_bot",
        "verdict": "KILL",
        "sharpe_1x": 0.4,
        "sharpe_2x": -0.3,
        "max_drawdown_pct": 22.0,
        "win_rate": 0.45,
        "dsr": 0.1,
        "trades": 12,
    }
    gate = evaluate_promotion_gate(bad_cand, max_drawdown_limit_pct=15.0)
    assert not gate.eligible
    assert len(gate.reasons) == 3

    # Blocked without manual override
    with pytest.raises(ValueError, match="honesty gate"):
        desk.promote(bad_cand, symbol="BTCUSDT", interval="5m", manual_override=False)

    # Paper-only manual override succeeds with explicit warning badge
    overridden = desk.promote(bad_cand, symbol="BTCUSDT", interval="5m", manual_override=True)
    assert overridden["manual_override"] is True
    assert "PAPER-ONLY MANUAL OVERRIDE" in overridden["override_warning"]

    # Eligible PASS candidate promotes cleanly without warning
    good_cand = {
        "name": "smc_orderflow_5",
        "preset_id": "smc_orderflow_5",
        "verdict": "PASS",
        "sharpe_1x": 1.65,
        "sharpe_2x": 0.92,
        "max_drawdown_pct": 6.4,
        "win_rate": 0.62,
        "dsr": 0.88,
        "trades": 45,
        "oos_expected_slippage_bps": 5.0,
    }
    promo = desk.promote(good_cand, symbol="BTCUSDT", interval="5m")
    assert promo["manual_override"] is False
    assert promo["override_warning"] == ""
    assert promo["status"] == "active"

    # Simulate live paper losses & drawdown breach -> must auto-pause + fire alert + pause Risk Guard
    losing_trades = [
        {"entry_price": 100.0, "qty": 1.0, "roundtrip_net_pnl": -2.5},
        {"entry_price": 100.0, "qty": 1.0, "roundtrip_net_pnl": -2.0},
        {"entry_price": 100.0, "qty": 1.0, "roundtrip_net_pnl": -1.8},
        {"entry_price": 100.0, "qty": 1.0, "roundtrip_net_pnl": -2.2},
    ]
    drift = desk.evaluate_drift(
        live_trades=losing_trades,
        current_drawdown_pct=6.5,
        risk_drawdown_limit_pct=5.0,
        live_avg_slippage_bps=18.0,
        risk_guard=risk,
        alert_engine=alerts,
    )
    assert drift["breached"] is True
    assert drift["auto_paused"] is True
    assert len(drift["reasons"]) >= 2
    assert risk.emergency_paused is True
    assert any(ev["kind"] == "autopilot" for ev in alerts.recent_events(20))

    # Reload from SQLite and confirm paused state, promoted swarm, drift history, and events survived
    desk.close_db()
    reloaded = AutopilotDesk(db_path)
    st = reloaded.status()
    assert st["enabled"] is True
    assert st["paused"] is True
    assert "drift auto-pause" in st["pause_reason"].lower()
    assert st["active_promotion"]["name"] == "smc_orderflow_5"
    assert st["active_promotion"]["status"] == "paused"
    assert len(st["drift_history"]) == 1
    assert len(st["events"]) >= 3
    reloaded.close_db()


def test_v8_fastapi_endpoints():
    """Verify v8 REST endpoints: health 8.0.0, onboarding, diagnostics, and autopilot lifecycle."""
    client = TestClient(app)

    h = client.get("/api/health")
    assert h.status_code == 200
    assert h.json()["version"] == "8.0.0"
    assert h.json()["paper_only"] is True

    ob = client.get("/api/onboarding/status")
    assert ob.status_code == 200
    assert ob.json()["zero_config_ready"] is True
    assert len(ob.json()["free_feeds"]) == 3

    diag = client.get("/api/diagnostics")
    assert diag.status_code == 200
    d = diag.json()
    assert d["version"] == "8.0.0"
    assert d["sqlite"]["pro_broker_db"]["exists"] is True
    assert d["sqlite"]["autopilot_db"]["exists"] is True
    assert d["mcp_server"]["tools_count"] >= 23

    ap_st = client.get("/api/autopilot/status")
    assert ap_st.status_code == 200
    assert "poller" in ap_st.json()

    # Forged unverified PASS candidate without a completed tournament_id must be rejected
    forged = client.post(
        "/api/autopilot/promote",
        json={
            "symbol": "BTCUSDT",
            "interval": "5m",
            "candidate": {
                "name": "forged_pass_swarm",
                "verdict": "PASS",
                "sharpe_1x": 1.4,
                "sharpe_2x": 0.7,
                "max_drawdown_pct": 5.0,
                "win_rate": 0.58,
            },
        },
    )
    assert forged.status_code == 400

    # Unverified manual override must always carry the PAPER-ONLY MANUAL OVERRIDE warning badge
    p = client.post(
        "/api/autopilot/promote",
        json={
            "symbol": "BTCUSDT",
            "interval": "5m",
            "manual_override": True,
            "candidate": {
                "name": "test_override_swarm",
                "verdict": "PASS",
                "sharpe_1x": 1.4,
                "sharpe_2x": 0.7,
                "max_drawdown_pct": 5.0,
                "win_rate": 0.58,
            },
        },
    )
    assert p.status_code == 200
    assert p.json()["promotion"]["status"] == "active"
    assert p.json()["promotion"]["manual_override"] is True
    assert "PAPER-ONLY MANUAL OVERRIDE" in p.json()["promotion"]["override_warning"]

    paused = client.post("/api/autopilot/pause", json={"reason": "test pause"})
    assert paused.status_code == 200
    assert paused.json()["paused"] is True

    resumed = client.post("/api/autopilot/resume")
    assert resumed.status_code == 200
    assert resumed.json()["paused"] is False


def test_v8_cold_start_verify_bundle_python_mode():
    """Run the automated cold-start & zero-orphan shutdown smoke test against an empty data dir."""
    summary = verify_bundle(use_python=True, timeout_sec=20.0)
    assert summary["ok"] is True
    assert summary["version"] == "8.0.0"
    assert summary["paper_only"] is True
    assert summary["price_poller_running"] is True
    assert summary["mcp_tools"] >= 23
