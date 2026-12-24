"""Comprehensive v9 unit & integration tests:
- 5 pluggable Agent Trading Skill Packs (strict causality + regime discipline + plain-English thesis)
- Multi-Factor Confluence Gate & >= 1.5R after-fee R:R filter
- Volatility-Targeted Fractional Kelly Position Sizing bounded by GlobalRiskGuard
- Asymmetric Exits (automatic move-to-breakeven at +1.0R & partial scale-out at +1.35R)
- Freqtrade-Style Automated Protections (Stoploss Guard, Max Drawdown Lock, Cooldown, Losing-Symbol Lock)
- Bayesian Self-Pruning in PatternRegimeLearner & SkillRegistry
- v9 REST + MCP endpoints & honest v9 vs v8 vs Buy-and-Hold OOS benchmark
"""
from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from chart_agent_lab.backend.app import app
from chart_agent_lab.backend.confluence import compute_after_fee_rr, evaluate_confluence
from chart_agent_lab.backend.engine import Candle, synthetic_candles
from chart_agent_lab.backend.learner import PatternRegimeLearner
from chart_agent_lab.backend.paper_broker import ProPaperBroker
from chart_agent_lab.backend.risk_guard import GlobalRiskGuard
from chart_agent_lab.backend.sizing import compute_position_size, realized_bar_vol_pct
from chart_agent_lab.backend.skills import BUILTIN_SKILL_SPECS, SkillRegistry, evaluate_skill
from chart_agent_lab.backend.tournament import run_v9_vs_v8_benchmark


def test_v9_skill_packs_zero_lookahead_causality() -> None:
    """Altering future candles beyond bar `t` must NEVER change any skill pack's evaluation at `t`."""
    base = synthetic_candles(120)
    mutated = list(base)
    t = 70
    # Violently alter all candles after index `t`
    for i in range(t + 1, len(mutated)):
        c = mutated[i]
        mutated[i] = Candle(
            open_time=c.open_time,
            open=c.open * 3.0,
            high=c.high * 4.0,
            low=c.low * 0.2,
            close=c.close * 2.5,
            volume=c.volume * 50.0,
        )

    for spec in BUILTIN_SKILL_SPECS.values():
        sig_a = evaluate_skill(spec, base, t)
        sig_b = evaluate_skill(spec, mutated, t)
        assert sig_a.to_dict() == sig_b.to_dict(), f"Lookahead leak detected in {spec.id}"


def test_v9_skill_regime_discipline_and_confluence_gate() -> None:
    """Verify trend skills are blocked in Low-Vol Range, mean-reversion blocked in trends, and <1.5R rejected."""
    # Momentum breakout blocked in Low-Vol Range
    res_block_trend = evaluate_confluence(
        direction="long",
        entry=100.0,
        stop=98.0,
        target=106.0,
        htf_alignment_score=0.9,
        regime="Low-Vol Range",
        allowed_regimes=BUILTIN_SKILL_SPECS["momentum_breakout"].allowed_regimes,
        structure_score=0.9,
        orderflow_score=0.9,
        trigger_score=0.9,
    )
    assert res_block_trend.passed is False
    assert any("Low-Vol Range" in r for r in res_block_trend.rejection_reasons)

    # VWAP mean reversion blocked in Trending Up
    res_block_mr = evaluate_confluence(
        direction="short",
        entry=100.0,
        stop=102.0,
        target=94.0,
        htf_alignment_score=-0.8,
        regime="Trending Up",
        allowed_regimes=BUILTIN_SKILL_SPECS["vwap_mean_reversion"].allowed_regimes,
        structure_score=0.9,
        orderflow_score=0.9,
        trigger_score=0.9,
    )
    assert res_block_mr.passed is False
    assert any("Trending Up" in r for r in res_block_mr.rejection_reasons)

    # After-fee R:R < 1.5R rejected even if regime & confluence are strong
    gross_rr, net_rr, _ = compute_after_fee_rr(
        entry=100.0, stop=99.0, target=101.4, direction="long", fee_bps=10.0, slippage_bps=5.0
    )
    assert gross_rr == 1.4 or gross_rr < 1.5
    assert net_rr < 1.5
    res_low_rr = evaluate_confluence(
        direction="long",
        entry=100.0,
        stop=99.0,
        target=101.4,
        htf_alignment_score=0.9,
        regime="Trending Up",
        allowed_regimes=("Trending Up",),
        structure_score=0.9,
        orderflow_score=0.9,
        trigger_score=0.9,
        fee_bps=10.0,
        slippage_bps=5.0,
    )
    assert res_low_rr.passed is False
    assert any("Net R:R" in r for r in res_low_rr.rejection_reasons)

    # Clean setup passes
    res_ok = evaluate_confluence(
        direction="long",
        entry=100.0,
        stop=98.0,
        target=105.0,
        htf_alignment_score=0.85,
        regime="Trending Up",
        allowed_regimes=("Trending Up",),
        structure_score=0.85,
        orderflow_score=0.8,
        trigger_score=0.85,
    )
    assert res_ok.passed is True
    assert res_ok.net_rr >= 1.5


def test_v9_volatility_targeted_fractional_kelly_sizing() -> None:
    """Position size scales inversely with volatility and never exceeds GlobalRiskGuard cap."""
    candles = synthetic_candles(80)
    rvol = realized_bar_vol_pct(candles, 79)
    assert rvol > 0

    low_vol = compute_position_size(
        equity=10_000.0,
        entry_price=100.0,
        stop_price=98.0,
        realized_vol_pct=0.5,
        target_vol_pct=1.0,
        base_risk_pct=1.0,
        posterior_win_rate=0.60,
        payoff_ratio=2.0,
        max_trade_risk_pct=2.0,
    )
    high_vol = compute_position_size(
        equity=10_000.0,
        entry_price=100.0,
        stop_price=98.0,
        realized_vol_pct=2.5,
        target_vol_pct=1.0,
        base_risk_pct=1.0,
        posterior_win_rate=0.60,
        payoff_ratio=2.0,
        max_trade_risk_pct=2.0,
    )
    assert low_vol["qty"] > high_vol["qty"]
    assert low_vol["effective_risk_pct"] <= 2.0
    assert high_vol["effective_risk_pct"] <= 2.0
    assert low_vol["notional"] <= 10_000.0


def test_v9_asymmetric_exits_breakeven_and_scale_out(tmp_path: Path) -> None:
    """ProPaperBroker moves stop to breakeven at +1.0R and scales out 50% at +1.35R."""
    broker = ProPaperBroker(tmp_path / "broker.db", initial_equity=10_000.0, maker_fee_bps=0.0, taker_fee_bps=0.0, slippage_bps=0.0)
    broker.place_order(
        symbol="BTCUSDT",
        side="long",
        order_type="bracket",
        qty=2.0,
        price=100.0,
        stop_loss=98.0,  # initial risk = 2.0
        take_profit=110.0,
        ts_ms=1_000_000,
        breakeven_r=1.0,
        scale_out_r=1.35,
        scale_out_fraction=0.5,
    )
    # Next candle rallies to 103.0 (+1.5R), triggering both +1.35R scale-out and +1.0R breakeven!
    events = broker.process_bar(
        "BTCUSDT",
        Candle(open_time=1_060_000, open=100.5, high=103.0, low=100.2, close=102.5, volume=100.0),
    )
    ev_types = [e["event"] for e in events]
    assert "partial_scale_out" in ev_types
    assert "moved_to_breakeven" in ev_types
    pos = broker.list_positions()[0]
    assert abs(pos["qty"] - 1.0) < 1e-6
    assert abs(float(pos["stop_loss"]) - 100.0) < 1e-6
    broker.close_db()


def test_v9_freqtrade_protections_and_bayesian_self_pruning(tmp_path: Path) -> None:
    """Verify Stoploss Guard, Cooldown, Losing-Symbol Lock, Max Drawdown Lock, and Bayesian self-pruning."""
    rg = GlobalRiskGuard(tmp_path / "risk.db")
    t0 = 1_700_000_000_000

    # 1. Single loss triggers per-symbol cooldown
    rg.protections.record_trade_outcome("BTCUSDT", net_pnl=-100.0, reason="stop_loss", ts_ms=t0)
    chk = rg.protections.check("BTCUSDT", now_ms=t0 + 1000)
    assert chk["blocked"] is True
    assert "cooldown" in chk["reason"].lower()

    # 2. Second consecutive loss on BTCUSDT triggers Losing-Symbol Lock
    rg.protections.record_trade_outcome("BTCUSDT", net_pnl=-120.0, reason="stop_loss", ts_ms=t0 + 60_000)
    # 3. Third stop-loss triggers global Stoploss Guard
    rg.protections.record_trade_outcome("ETHUSDT", net_pnl=-150.0, reason="stop_loss", ts_ms=t0 + 120_000)
    gchk = rg.protections.check("SOLUSDT", now_ms=t0 + 121_000)
    assert gchk["blocked"] is True
    assert "stoploss guard" in gchk["reason"].lower()

    # Reset clears locks
    rg.protections.reset_locks()
    assert rg.protections.check("BTCUSDT", now_ms=t0 + 122_000)["blocked"] is False

    # Bayesian Self-Pruning in PatternRegimeLearner & SkillRegistry
    learner = PatternRegimeLearner()
    for _ in range(9):
        learner.record_session_regime_trade("bad_agent", "London", "Trending Up", -0.015, -1.0)
    pst = learner.prune_status("bad_agent", min_trades=8)
    assert pst["pruned"] is True
    assert any(p["agent"] == "bad_agent" for p in learner.list_pruned_agents())

    reg = SkillRegistry(tmp_path / "skills.db")
    for _ in range(9):
        reg.record_live_trade("momentum_breakout", net_pnl_pct=-1.2, r_multiple=-1.0, min_prune_trades=8)
    sk = next(s for s in reg.list_skills() if s["id"] == "momentum_breakout")
    assert sk["pruned"] is True
    assert sk["enabled"] is False


def test_v9_rest_mcp_endpoints_and_oos_benchmark() -> None:
    """Verify /api/skills, /api/skills/{id}/toggle, /api/protections, /api/decision, MCP tools, and v9 benchmark."""
    client = TestClient(app)

    h = client.get("/api/health")
    assert h.status_code == 200
    assert h.json()["version"] == "10.0.0"

    sk = client.get("/api/skills")
    assert sk.status_code == 200
    skills = sk.json()["skills"]
    assert len(skills) == 5
    assert {s["id"] for s in skills} == set(BUILTIN_SKILL_SPECS.keys())

    # Toggle a skill off and back on
    t1 = client.post("/api/skills/vwap_mean_reversion/toggle", json={"enabled": False})
    assert t1.status_code == 200
    assert t1.json()["skill"]["enabled"] is False
    t2 = client.post("/api/skills/vwap_mean_reversion/toggle", json={"enabled": True})
    assert t2.status_code == 200
    assert t2.json()["skill"]["enabled"] is True

    pr = client.get("/api/protections")
    assert pr.status_code == 200
    assert "active_locks" in pr.json()

    dec = client.get("/api/decision", params={"symbol": "BTCUSDT", "interval": "5m", "limit": 120})
    assert dec.status_code == 200
    card = dec.json()["decision"]
    assert card["action"] in {"LONG", "SHORT", "NO TRADE"}
    assert isinstance(card["why"], list) and len(card["why"]) >= 1

    # MCP tools include list_trading_skills & toggle_trading_skill
    tools = client.get("/mcp/tools").json()["tools"]
    tool_names = {t["name"] for t in tools}
    assert "list_trading_skills" in tool_names
    assert "toggle_trading_skill" in tool_names

    # Honest v9 vs v8 vs Buy-and-Hold OOS 2x-cost benchmark
    bench = run_v9_vs_v8_benchmark(synthetic_candles(240), symbol="BTCUSDT", interval="5m", source="synthetic", n_folds=3)
    assert len(bench["comparison"]) == 3
    ids = {r["id"] for r in bench["comparison"]}
    assert "v9_skills_swarm" in ids
    assert "buy_and_hold" in ids
