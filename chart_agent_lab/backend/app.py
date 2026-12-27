"""FastAPI server for Chart Agent Lab v2: replay, real-time WS feed, headless API, and static UI."""
from __future__ import annotations

import asyncio
import hmac
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

import requests
import websockets
from fastapi import FastAPI, Header, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from .alerts import AlertEngine, compute_edge_analytics
from .api import _auth as require_token
from .api import clear_active_orderflow, set_active_candles, set_active_orderflow
from .api import router as agent_router
from .autopilot import AutopilotDesk, evaluate_promotion_gate
from .autopilot_runner import AutopilotRunner, apply_autopilot_decision
from .config_store import ConfigStore, get_data_dir, get_db_path
from .engine import Candle, run_replay, synthetic_candles
from .export_dataset import export_jsonl
from .learner import PatternRegimeLearner
from .llm import LLMConfigurationError
from .markets import classify_symbol, load_market_candles, market_session_status, search_symbols
from .mcp_server import MCPChartServer, create_mcp_router
from .memory import Episode, SelfHealingGuard, TradeMemory
from .mtf import get_higher_timeframe_context
from .orderflow import (
    LiveOrderflowCollector,
    compute_orderflow_series,
    estimate_orderbook_walls_from_candles,
)
from .paper_broker import ProPaperBroker
from .price_poller import BackgroundPricePoller
from .regime_context import build_live_regime_snapshot, fetch_live_derivatives
from .regimes import tag_bar_regime
from .replay import ReplayManager, speed_to_delay_sec
from .risk_guard import GlobalRiskGuard, build_trade_autopsy_snapshot
from .rule_strategies import RULE_STRATEGIES, evaluate_rule_strategy, rule_signal_to_consensus
from .skills import SkillRegistry
from .strategy_sandbox import (
    BUILTIN_TEMPLATES,
    SandboxRuntimeError,
    SandboxSecurityError,
    backtest_custom_strategy,
    execute_sandbox_script,
)
from .swarm import SWARM_PRESETS, SwarmManager
from .tournament import (
    export_winning_trajectories,
    fetch_historical_candles,
    run_v9_vs_v8_benchmark,
    run_walk_forward_tournament,
)

app = FastAPI(title="Chart Agent Lab", version="10.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.include_router(agent_router)
config_store = ConfigStore()
_initial_cfg = config_store.sync_from_disk()
swarm_manager = SwarmManager(concurrency=int(_initial_cfg.get("swarm_concurrency", 4)))
memory = TradeMemory(get_db_path())
guard = SelfHealingGuard()
risk_guard = GlobalRiskGuard(get_db_path())
alert_engine = AlertEngine(get_data_dir() / "alerts.db")
pro_broker = ProPaperBroker(get_data_dir() / "pro_broker.db")
autopilot_desk = AutopilotDesk(get_data_dir() / "autopilot.db")
skill_registry = SkillRegistry(get_data_dir() / "skills.db")
replay_manager = ReplayManager()
regime_learner = PatternRegimeLearner()
regime_learner.load_from_broker(pro_broker)
price_poller = BackgroundPricePoller(
    pro_broker,
    risk_guard=risk_guard,
    regime_learner=regime_learner,
    on_position_closed=lambda: _run_autopilot_drift_check(),
    interval_sec=5.0,
)


def _autopilot_process_closed_bar(symbol: str, interval: str, bar: Candle) -> None:
    """Advance paper stops for the promoted symbol even when no chart pane is open."""
    bar_dur = interval_milliseconds(interval) if interval else 60_000
    if not price_poller.mark_bar_processed(symbol, int(bar.open_time), bar_duration_ms=bar_dur):
        return
    cfg = config_store.load_raw()
    risk_guard.process_candle(
        symbol,
        high=bar.high,
        low=bar.low,
        close=bar.close,
        candle_open_ms=int(bar.open_time),
        fee_bps=float(cfg.get("default_fee_bps", 10.0)),
        slippage_bps=float(cfg.get("default_slippage_bps", 5.0)),
    )
    allow_new = not risk_guard.protections.check(symbol)["blocked"]
    for ev in pro_broker.process_bar(symbol, bar, bar_duration_ms=bar_dur, allow_new_entries=allow_new):
        if ev.get("event") == "position_closed":
            _run_autopilot_drift_check()


autopilot_runner = AutopilotRunner(
    autopilot_desk,
    pro_broker,
    risk_guard,
    load_candles=lambda symbol, interval, limit, source: _load_candles(symbol, interval, limit, source),
    interval_ms=lambda interval: interval_milliseconds(interval),
    process_closed_bar=_autopilot_process_closed_bar,
    on_trade=lambda: _run_autopilot_drift_check(),
)


@app.on_event("startup")
async def _start_background_services() -> None:
    price_poller.start()
    autopilot_runner.start()


@app.on_event("shutdown")
async def _stop_background_services() -> None:
    await autopilot_runner.stop()
    await price_poller.stop()
mcp_server = MCPChartServer(
    get_risk_guard=lambda: risk_guard,
    get_memory=lambda: memory,
    get_swarm_state=lambda: swarm_manager.state(),
    get_skill_registry=lambda: skill_registry,
    get_fees=lambda: (
        float(config_store.load_raw().get("default_fee_bps", 10.0)),
        float(config_store.load_raw().get("default_slippage_bps", 5.0)),
    ),
)
app.include_router(create_mcp_router(mcp_server))
_last_tournament: dict[str, Any] | None = None
_tournament_runs: dict[str, dict[str, Any]] = {}
_tournament_candles: dict[str, list[Candle]] = {}
_last_replay_cache: dict[str, Any] = {}
EXPORT_DIR = Path(os.getenv("LAB_EXPORT_DIR", f"/tmp/chart_agent_lab_exports-{os.getuid()}"))


def _resolve_frontend_dist() -> Path:
    env_dist = os.getenv("CHART_LAB_FRONTEND_DIST", "").strip()
    if env_dist:
        p = Path(env_dist).expanduser().resolve()
        if p.exists():
            return p
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        bundled = Path(meipass) / "frontend_dist"
        if bundled.exists():
            return bundled
    return Path(__file__).resolve().parent.parent / "frontend" / "dist"


FRONTEND_DIST = _resolve_frontend_dist()


def secure_export_dir() -> Path:
    EXPORT_DIR.mkdir(parents=True, mode=0o700, exist_ok=True)
    stat = EXPORT_DIR.lstat()
    if not EXPORT_DIR.is_dir() or stat.st_uid != os.getuid() or stat.st_mode & 0o077:
        raise HTTPException(status_code=500, detail="export directory is not private")
    return EXPORT_DIR


def require_sensitive_auth(authorization: str | None) -> None:
    expected = os.getenv("LAB_API_TOKEN")
    if not expected:
        raise HTTPException(status_code=503, detail="LAB_API_TOKEN is required for sensitive endpoints")
    if authorization != f"Bearer {expected}":
        raise HTTPException(status_code=401, detail="invalid LAB_API_TOKEN")


def interval_milliseconds(interval: str) -> int:
    units = {"m": 60_000, "h": 3_600_000, "d": 86_400_000}
    if not interval or interval[-1] not in units or not interval[:-1].isdigit():
        raise ValueError(f"unsupported interval: {interval}")
    return int(interval[:-1]) * units[interval[-1]]


def closed_candles(candles: list[Candle], interval: str, now_ms: int | None = None) -> list[Candle]:
    cutoff = int(time.time() * 1000) if now_ms is None else now_ms
    duration = interval_milliseconds(interval)
    return [candle for candle in candles if candle.open_time + duration <= cutoff]


def fetch_binance(symbol: str, interval: str, limit: int) -> list[Candle]:
    url = "https://data-api.binance.vision/api/v3/klines"
    response = requests.get(url, params={"symbol": symbol, "interval": interval, "limit": min(limit, 1000)}, timeout=10)
    response.raise_for_status()
    return [Candle(int(row[0]), float(row[1]), float(row[2]), float(row[3]), float(row[4]), float(row[5])) for row in response.json()]


def fetch_coinbase(symbol: str, interval: str, limit: int) -> list[Candle]:
    granularity = {"1m": 60, "5m": 300, "15m": 900}.get(interval, 300)
    product = symbol.replace("USDT", "-USD")
    response = requests.get(f"https://api.exchange.coinbase.com/products/{product}/candles", params={"granularity": granularity}, timeout=10)
    response.raise_for_status()
    rows = sorted(response.json(), key=lambda row: row[0])[-limit:]
    return [Candle(int(row[0]) * 1000, float(row[3]), float(row[2]), float(row[1]), float(row[4]), float(row[5])) for row in rows]


def _load_candles(symbol: str, interval: str, limit: int, source_pref: str = "auto") -> tuple[list[Candle], str]:
    profile = classify_symbol(symbol)
    if profile.asset_class != "crypto":
        candles, resolved, _meta = load_market_candles(symbol, interval, limit, source_pref)
        return candles, resolved
    requested_limit = max(1, min(limit, 1000))
    fetch_limit = min(requested_limit + 1, 1000)
    if source_pref == "synthetic":
        return synthetic_candles(requested_limit), "synthetic_demo"
    try:
        raw = fetch_binance(symbol, interval, fetch_limit)
        closed = closed_candles(raw, interval)[-requested_limit:]
        if closed:
            return closed, "binance"
    except requests.RequestException:
        pass
    try:
        raw = fetch_coinbase(symbol, interval, fetch_limit)
        closed = closed_candles(raw, interval)[-requested_limit:]
        if closed:
            return closed, "coinbase_fallback"
    except requests.RequestException:
        pass
    return synthetic_candles(requested_limit), "synthetic_demo"


@app.get("/api/replay/sample")
def sample_replay(
    symbol: str = "BTCUSDT",
    interval: str = "5m",
    limit: int = 240,
    source: str = "auto",
    fee_bps: float = 10.0,
    slippage_bps: float = 5.0,
    committee: bool = True,
    mode: str = "mock",
) -> dict[str, Any]:
    candles, resolved_source = _load_candles(symbol, interval, limit, source)
    if not candles:
        raise HTTPException(status_code=503, detail="no closed candles available")
    set_active_candles(candles)
    clear_active_orderflow()
    try:
        result = run_replay(
            candles,
            fee_bps=max(0.0, fee_bps),
            slippage_bps=max(0.0, slippage_bps),
            enable_committee=committee,
            mode=mode,
        )
    except LLMConfigurationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    result["source"] = resolved_source
    result["symbol"] = symbol
    result["interval"] = interval
    _last_replay_cache.clear()
    _last_replay_cache["agents"] = result.get("agents", {})
    _last_replay_cache["committee_decisions"] = result.get("committee_decisions", [])
    return result


@app.post("/api/replay/run")
def replay_run(payload: dict[str, Any]) -> dict[str, Any]:
    candles = [Candle(**row) for row in payload.get("candles", [])] or synthetic_candles(int(payload.get("limit", 240)))
    try:
        return run_replay(
            candles,
            payload.get("agents"),
            fee_bps=float(payload.get("fee_bps", 10.0)),
            slippage_bps=float(payload.get("slippage_bps", 5.0)),
            enable_committee=bool(payload.get("committee", True)),
            mode=str(payload.get("mode", "mock")),
        )
    except LLMConfigurationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/memory")
def memory_state(agent: str | None = None, authorization: str | None = Header(default=None)) -> dict[str, Any]:
    require_sensitive_auth(authorization)
    return {"episodes": memory.episodes(agent), "guard": guard.status([])}


@app.post("/api/memory/episodes")
def memory_episode(payload: dict[str, Any], authorization: str | None = Header(default=None)) -> dict[str, str]:
    require_sensitive_auth(authorization)
    memory.add(
        Episode(
            agent=str(payload.get("agent", "external")),
            regime=payload.get("regime", {}),
            setup=str(payload.get("setup", "")),
            lesson=str(payload.get("lesson", "")),
            pnl_pct=float(payload.get("pnl_pct", 0)),
            r_multiple=float(payload.get("r_multiple", 0)),
            fee_drag=float(payload.get("fee_drag", 0)),
            created_at=time.time(),
            patterns=list(payload.get("patterns", [])),
            drawings_summary=str(payload.get("drawings_summary", "")),
            reasoning=str(payload.get("reasoning", "")),
            regime_label=str(payload.get("regime_label", "unknown")),
        )
    )
    return {"status": "stored"}


@app.post("/api/dataset/export")
def dataset_export(payload: dict[str, Any], authorization: str | None = Header(default=None)) -> dict[str, Any]:
    require_sensitive_auth(authorization)
    events = payload.get("events", [])
    filename = Path(str(payload.get("output", "chart_agent_lab.jsonl"))).name
    if filename != str(payload.get("output", "chart_agent_lab.jsonl")) or filename in {"", ".", ".."}:
        raise HTTPException(status_code=400, detail="output must be a filename, not a path")
    output = secure_export_dir() / filename
    count = export_jsonl(events, output, payload.get("format", "sft"), bool(payload.get("profitable_only", False)))
    return {"output": str(output), "rows": count}


@app.post("/api/dataset/format", response_class=PlainTextResponse)
def dataset_format(payload: dict[str, Any]) -> str:
    """Format replay decision events to SFT or DPO JSONL text without writing to disk."""
    events = payload.get("events", [])
    fmt = str(payload.get("format", "sft"))
    profitable_only = bool(payload.get("profitable_only", False))
    rows = []
    for event in events:
        if profitable_only and float(event.get("outcome", 0)) <= 0:
            continue
        if fmt == "sft":
            rows.append({
                "messages": [
                    {"role": "user", "content": json.dumps(event.get("observation", {}), sort_keys=True)},
                    {"role": "assistant", "content": json.dumps(event.get("action", {}), sort_keys=True)},
                ],
                "outcome": event.get("outcome"),
            })
        elif fmt == "dpo" and event.get("chosen") and event.get("rejected"):
            rows.append({
                "prompt": json.dumps(event.get("observation", {}), sort_keys=True),
                "chosen": event["chosen"],
                "rejected": event["rejected"],
                "outcome": event.get("outcome"),
            })
    return "\n".join(json.dumps(row, sort_keys=True) for row in rows) + ("\n" if rows else "")


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "version": "10.0.0",
        "paper_only": True,
        "data_dir": str(get_data_dir()),
        "swarm_agents": len(swarm_manager.agents),
        "mcp_tools": len(mcp_server.list_tools()),
        "emergency_paused": risk_guard.emergency_paused,
        "alert_rules": len(alert_engine.list_rules()),
        "price_poller_running": price_poller._running,
        "autopilot_enabled": autopilot_desk.status()["enabled"],
        "autopilot_runner_running": autopilot_runner.status()["running"],
        "server_ts_ms": int(time.time() * 1000),
    }


# --- v6 Multi-Market Search & Profiles ---

@app.get("/api/markets/search")
def markets_search(q: str = "") -> dict[str, Any]:
    return search_symbols(q)


@app.get("/api/markets/profile")
def markets_profile(symbol: str = "BTCUSDT") -> dict[str, Any]:
    prof = classify_symbol(symbol)
    return {
        **prof.to_dict(),
        "session_status": market_session_status(prof.asset_class),
    }


# --- v6 Safe Custom Indicator & Strategy Sandbox ---

@app.get("/api/sandbox/templates")
def sandbox_templates() -> dict[str, Any]:
    return {"templates": BUILTIN_TEMPLATES}


@app.post("/api/sandbox/run")
def sandbox_run(payload: dict[str, Any], authorization: str | None = Header(default=None)) -> dict[str, Any]:
    require_token(authorization)
    from . import api as external_api

    code = str(payload.get("code") or "")
    raw_candles = payload.get("candles")
    req_symbol = str(payload.get("symbol") or "").strip().upper()
    active_sym = (external_api.get_active_symbol() or "").strip().upper()
    if isinstance(raw_candles, list) and raw_candles:
        candles = [Candle(**row) for row in raw_candles]
    elif external_api._active_candles and (not req_symbol or req_symbol == active_sym) and payload.get("source") != "synthetic":
        candles = list(external_api._active_candles)
    else:
        symbol = req_symbol or active_sym or "BTCUSDT"
        interval = str(payload.get("interval") or "5m")
        source_pref = str(payload.get("source") or "auto")
        candles, _ = _load_candles(symbol, interval, int(payload.get("limit", 240)), source_pref)
    try:
        res = execute_sandbox_script(code, candles)
    except (SandboxSecurityError, SandboxRuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {
        "plots": res["plots"],
        "long_signals": sum(1 for x in res["long_entry"] if x),
        "short_signals": sum(1 for x in res["short_entry"] if x),
        "candles_count": len(candles),
    }


@app.post("/api/sandbox/backtest")
def sandbox_backtest(payload: dict[str, Any], authorization: str | None = Header(default=None)) -> dict[str, Any]:
    require_token(authorization)
    from . import api as external_api

    code = str(payload.get("code") or "")
    name = str(payload.get("name") or "Custom Strategy")
    symbol = str(payload.get("symbol") or external_api.get_active_symbol() or "BTCUSDT")
    prof = classify_symbol(symbol)
    fee_bps = float(payload.get("fee_bps", prof.fee_bps))
    slippage_bps = float(payload.get("slippage_bps", prof.slippage_bps))
    n_splits = max(1, min(5, int(payload.get("n_splits", 3))))
    purge_bars = max(2, min(40, int(payload.get("purge_bars", 10))))

    raw_candles = payload.get("candles")
    req_symbol = str(payload.get("symbol") or "").strip().upper()
    active_sym = (external_api.get_active_symbol() or "").strip().upper()
    if isinstance(raw_candles, list) and raw_candles:
        candles = [Candle(**row) for row in raw_candles]
    elif external_api._active_candles and len(external_api._active_candles) >= 60 and (not req_symbol or req_symbol == active_sym) and payload.get("source") != "synthetic":
        candles = list(external_api._active_candles)
    else:
        interval = str(payload.get("interval") or "5m")
        source_pref = str(payload.get("source") or "auto")
        candles, _ = _load_candles(symbol, interval, int(payload.get("limit", 360)), source_pref)
    try:
        return backtest_custom_strategy(
            candles,
            code,
            name=name,
            fee_bps=max(0.0, fee_bps),
            slippage_bps=max(0.0, slippage_bps),
            n_splits=n_splits,
            purge_bars=purge_bars,
        )
    except (SandboxSecurityError, SandboxRuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# --- v6 Edge Analytics & Real-Time Alerts ---

@app.post("/api/analytics/edge")
def analytics_edge(payload: dict[str, Any], authorization: str | None = Header(default=None)) -> dict[str, Any]:
    require_token(authorization)
    trades = payload.get("trades")
    if not isinstance(trades, list):
        trades = []
        for agent_data in (_last_replay_cache.get("agents") or {}).values():
            trades.extend(agent_data.get("trades") or [])
    candles = payload.get("candles") if isinstance(payload.get("candles"), list) else None
    equity_curve = payload.get("equity_curve") if isinstance(payload.get("equity_curve"), list) else None
    return compute_edge_analytics(trades, candles=candles, equity_curve=equity_curve)


@app.get("/api/alerts")
def alerts_list(authorization: str | None = Header(default=None)) -> dict[str, Any]:
    require_token(authorization)
    return {
        "rules": alert_engine.list_rules(),
        "events": alert_engine.recent_events(30),
    }


@app.post("/api/alerts")
def alerts_create(payload: dict[str, Any], authorization: str | None = Header(default=None)) -> dict[str, Any]:
    require_token(authorization)
    try:
        rule = alert_engine.create_rule(
            kind=str(payload.get("kind", "price_cross")),
            symbol=str(payload.get("symbol", "BTCUSDT")),
            config=payload.get("config") if isinstance(payload.get("config"), dict) else payload,
            cooldown_sec=float(payload.get("cooldown_sec", 60.0)),
        )
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"rule": rule, "rules": alert_engine.list_rules()}


@app.delete("/api/alerts/{rule_id}")
def alerts_delete(rule_id: str, authorization: str | None = Header(default=None)) -> dict[str, Any]:
    require_token(authorization)
    deleted = alert_engine.delete_rule(rule_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"alert rule '{rule_id}' not found")
    return {"deleted": True, "rules": alert_engine.list_rules()}


@app.post("/api/alerts/evaluate")
def alerts_evaluate(payload: dict[str, Any], authorization: str | None = Header(default=None)) -> dict[str, Any]:
    require_token(authorization)
    symbol = str(payload.get("symbol", "BTCUSDT"))
    price = float(payload.get("price", 0.0))
    bar_time = int(payload.get("bar_time", 0))
    patterns = payload.get("patterns") if isinstance(payload.get("patterns"), list) else []
    consensus = payload.get("consensus") if isinstance(payload.get("consensus"), dict) else None
    fired = alert_engine.evaluate(
        symbol=symbol,
        price=price,
        bar_time=bar_time,
        patterns=patterns,
        consensus=consensus,
    )
    return {"triggered": fired, "events": alert_engine.recent_events(30)}


@app.get("/api/swarm/presets")
def swarm_presets() -> dict[str, Any]:
    return {
        "presets": [
            {
                "id": p["id"],
                "name": p["name"],
                "description": p["description"],
                "agent_count": len(p["agents"]),
            }
            for p in SWARM_PRESETS.values()
        ]
    }


@app.get("/api/tournament/presets")
def tournament_presets() -> dict[str, Any]:
    return swarm_presets()


@app.get("/api/settings/ollama-models")
def ollama_models(
    url: str = "http://localhost:11434",
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    require_token(authorization)
    return config_store.discover_ollama_models(url)


@app.get("/api/risk/status")
def risk_status(authorization: str | None = Header(default=None)) -> dict[str, Any]:
    require_token(authorization)
    return risk_guard.status()


@app.post("/api/risk/limits")
def risk_limits(payload: dict[str, Any], authorization: str | None = Header(default=None)) -> dict[str, Any]:
    require_token(authorization)
    return risk_guard.update_limits(
        max_daily_drawdown_pct=payload.get("max_daily_drawdown_pct"),
        max_concurrent_positions=payload.get("max_concurrent_positions"),
        max_trade_risk_pct=payload.get("max_trade_risk_pct"),
    )


@app.post("/api/risk/kill-switch")
def risk_kill_switch(payload: dict[str, Any] | None = None, authorization: str | None = Header(default=None)) -> dict[str, Any]:
    require_token(authorization)
    body = payload or {}
    from . import api as external_api

    candles = external_api._active_candles
    active_sym = external_api.get_active_symbol()
    default_px = candles[-1].close if candles else 100.0
    market_price = float(body.get("market_price") or default_px)
    cfg = config_store.load_raw()
    fee_bps = float(body.get("fee_bps", cfg.get("default_fee_bps", 10.0)))
    slippage_bps = float(body.get("slippage_bps", cfg.get("default_slippage_bps", 5.0)))
    reason = str(body.get("reason") or "Emergency kill-switch: flatten all & pause")
    swarm_manager.set_swarm_paused(True)
    result = risk_guard.kill_switch(
        market_price,
        symbol=str(body.get("symbol") or active_sym),
        prices_by_symbol=external_api.get_last_prices_by_symbol(),
        fee_bps=fee_bps,
        slippage_bps=slippage_bps,
        reason=reason,
    )
    pro_flatten = pro_broker.flatten_all(
        mark_prices={**external_api.get_last_prices_by_symbol(), active_sym: market_price},
        reason=reason,
    )
    result["pro_broker_flattened"] = pro_flatten
    # Also liquidate any tracked open paper positions across live swarm brokers
    swarm_flattened: list[dict[str, Any]] = []
    for agent_name, agent_data in (_last_replay_cache.get("agents") or {}).items():
        for tr in agent_data.get("trades") or []:
            if tr.get("closed_index") is None and tr.get("exit") is None:
                swarm_flattened.append({
                    "agent": agent_name,
                    "symbol": active_sym,
                    "side": tr.get("side", "long"),
                    "exit_price": market_price,
                    "close_reason": "kill_switch_swarm_flatten",
                })
    if swarm_flattened:
        result["swarm_flattened_count"] = len(swarm_flattened)
        result["swarm_flattened_positions"] = swarm_flattened
    result["swarm"] = swarm_manager.state()
    return result


@app.post("/api/risk/resume")
def risk_resume(authorization: str | None = Header(default=None)) -> dict[str, Any]:
    require_token(authorization)
    swarm_manager.set_swarm_paused(False)
    st = risk_guard.resume()
    return {"status": st, "swarm": swarm_manager.state()}


@app.post("/api/autopsy/snapshot")
def autopsy_snapshot(payload: dict[str, Any], authorization: str | None = Header(default=None)) -> dict[str, Any]:
    require_token(authorization)
    from . import api as external_api

    tournament_run_id = str(payload.get("tournament_run_id") or "").strip()
    raw_candles = payload.get("candles")
    if isinstance(raw_candles, list) and raw_candles:
        candles = [Candle(**row) for row in raw_candles]
    elif tournament_run_id and tournament_run_id in _tournament_candles:
        candles = list(_tournament_candles[tournament_run_id])
    elif external_api._active_candles:
        candles = list(external_api._active_candles)
    else:
        candles = synthetic_candles(120)

    agent = str(payload.get("agent") or "committee")
    opened_index = int(payload.get("opened_index", 0))
    closed_index = payload.get("closed_index")
    trade = payload.get("trade") if isinstance(payload.get("trade"), dict) else None
    fold_offset = 0
    if (
        tournament_run_id
        and isinstance(trade, dict)
        and trade.get("fold_start") is not None
        and trade.get("fold_end") is not None
    ):
        f_start = max(0, int(trade["fold_start"]))
        f_end = min(len(candles), int(trade["fold_end"]))
        if f_end > f_start:
            fold_offset = f_start
            candles = candles[f_start:f_end]
            opened_index = max(0, opened_index - f_start)
            if closed_index is not None:
                closed_index = max(0, int(closed_index) - f_start)

    drawings = payload.get("drawings")
    if not isinstance(drawings, list):
        cached_agent = (_last_replay_cache.get("agents") or {}).get(agent) or {}
        drawings = list(cached_agent.get("drawings") or [])

    committee_decisions = payload.get("committee_decisions")
    if not isinstance(committee_decisions, list):
        committee_decisions = list(_last_replay_cache.get("committee_decisions") or [])

    # Only include private episodic memory when LAB_API_TOKEN is explicitly configured and verified
    expected_tok = os.getenv("LAB_API_TOKEN")
    autopsy_memory = memory if (expected_tok and authorization == f"Bearer {expected_tok}") else None
    real_trades = (
        external_api._active_orderflow.trades_by_bar
        if (external_api._active_orderflow and not tournament_run_id)
        else None
    )
    snap = build_trade_autopsy_snapshot(
        candles,
        agent=agent,
        opened_index=opened_index,
        closed_index=int(closed_index) if closed_index is not None else None,
        trade=trade,
        drawings=drawings,
        committee_decisions=committee_decisions,
        memory=autopsy_memory,
        real_trades_by_bar=real_trades,
    )
    if fold_offset:
        snap["decision_index"] = int(snap["decision_index"]) + fold_offset
        snap["opened_index"] = int(snap["opened_index"]) + fold_offset
        if snap.get("closed_index") is not None:
            snap["closed_index"] = int(snap["closed_index"]) + fold_offset
        if snap.get("window_start") is not None:
            snap["window_start"] = int(snap["window_start"]) + fold_offset
        if snap.get("window_end") is not None:
            snap["window_end"] = int(snap["window_end"]) + fold_offset
    return snap


@app.get("/api/orderflow")
def orderflow_snapshot(
    symbol: str = "BTCUSDT",
    interval: str = "5m",
    limit: int = 180,
    source: str = "auto",
) -> dict[str, Any]:
    candles, resolved_source = _load_candles(symbol, interval, limit, source)
    set_active_candles(candles, symbol=symbol)
    clear_active_orderflow()
    series = compute_orderflow_series(candles)
    series["orderbook"] = estimate_orderbook_walls_from_candles(candles, len(candles) - 1)
    series["market_source"] = resolved_source
    series["symbol"] = symbol
    series["interval"] = interval
    return series


@app.post("/api/tournament/run")
async def tournament_run(payload: dict[str, Any], authorization: str | None = Header(default=None)) -> dict[str, Any]:
    global _last_tournament
    require_token(authorization)
    symbol = str(payload.get("symbol", "BTCUSDT")).upper()
    interval = str(payload.get("interval", "5m"))
    bars = max(120, min(3000, int(payload.get("bars", 600))))
    source = str(payload.get("source", "auto"))
    fee_bps = max(0.0, float(payload.get("fee_bps", 10.0)))
    slippage_bps = max(0.0, float(payload.get("slippage_bps", 5.0)))
    n_splits = max(1, min(5, int(payload.get("n_splits", 3))))
    purge_bars = max(2, min(50, int(payload.get("purge_bars", 12))))
    preset_ids = payload.get("preset_ids")
    compare_models = payload.get("compare_models")

    candles, resolved_source = await asyncio.to_thread(fetch_historical_candles, symbol, interval, bars, source)
    result = await asyncio.to_thread(
        run_walk_forward_tournament,
        candles,
        symbol=symbol,
        interval=interval,
        source=resolved_source,
        fee_bps=fee_bps,
        slippage_bps=slippage_bps,
        n_splits=n_splits,
        purge_bars=purge_bars,
        preset_ids=preset_ids if isinstance(preset_ids, list) else None,
        compare_models=compare_models if isinstance(compare_models, list) else None,
    )
    _last_tournament = result
    run_id = str(result.get("run_id", ""))
    if run_id:
        _tournament_runs[run_id] = result
        _tournament_candles[run_id] = list(candles)
        if len(_tournament_runs) > 12:
            oldest_key = next(iter(_tournament_runs))
            _tournament_runs.pop(oldest_key, None)
            _tournament_candles.pop(oldest_key, None)
    # Return public payload without duplicating giant raw events list in UI state
    return {k: v for k, v in result.items() if k != "profitable_oos_events"}


@app.get("/api/tournament/latest")
def tournament_latest() -> dict[str, Any]:
    if _last_tournament is None:
        return {"has_result": False}
    return {"has_result": True, **{k: v for k, v in _last_tournament.items() if k != "profitable_oos_events"}}


@app.post("/api/tournament/export")
def tournament_export(payload: dict[str, Any], authorization: str | None = Header(default=None)) -> dict[str, Any]:
    require_sensitive_auth(authorization)
    requested_run_id = str(payload.get("run_id", "")).strip()
    if requested_run_id:
        target = _tournament_runs.get(requested_run_id)
        if target is None:
            raise HTTPException(status_code=404, detail=f"tournament run_id '{requested_run_id}' not found; re-run tournament")
    else:
        target = _last_tournament
        if target is None:
            raise HTTPException(status_code=400, detail="run a tournament first before exporting trajectories")
    prefix = str(payload.get("prefix", f"{target.get('symbol', 'BTCUSDT')}_{target.get('interval', '5m')}_winners"))
    return export_winning_trajectories(target.get("profitable_oos_events", []), prefix=prefix)


@app.get("/api/settings")
def get_settings() -> dict[str, Any]:
    return config_store.load_public()


@app.post("/api/settings")
def update_settings(payload: dict[str, Any], authorization: str | None = Header(default=None)) -> dict[str, Any]:
    require_token(authorization)
    saved = config_store.save(payload)
    swarm_manager.set_concurrency(int(saved.get("swarm_concurrency", 4)))
    return saved


@app.post("/api/settings/test-llm")
def test_llm(payload: dict[str, Any], authorization: str | None = Header(default=None)) -> dict[str, Any]:
    require_token(authorization)
    return config_store.test_llm_connection(payload)


@app.get("/api/swarm/state")
def swarm_state() -> dict[str, Any]:
    return swarm_manager.state()


@app.post("/api/swarm/preset")
def swarm_preset(payload: dict[str, Any], authorization: str | None = Header(default=None)) -> dict[str, Any]:
    require_token(authorization)
    preset_id = str(payload.get("preset_id", "smc_orderflow_5"))
    try:
        return swarm_manager.load_preset(preset_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/swarm/custom")
def swarm_custom(payload: dict[str, Any], authorization: str | None = Header(default=None)) -> dict[str, Any]:
    require_token(authorization)
    return swarm_manager.launch_custom(
        count=int(payload.get("count", 6)),
        llm_count=int(payload.get("llm_count", 0)),
        personas=payload.get("personas"),
        model_override=str(payload.get("model_override", "")),
    )


@app.post("/api/swarm/agents")
def swarm_add_agent(payload: dict[str, Any], authorization: str | None = Header(default=None)) -> dict[str, Any]:
    require_token(authorization)
    try:
        agent = swarm_manager.add_agent(
            name=payload.get("name"),
            persona=str(payload.get("persona", "structure_smc")),
            engine=str(payload.get("engine", "algo")),
            model_override=str(payload.get("model_override", "")),
            risk_scale=float(payload.get("risk_scale", 1.0)),
        )
        return {"agent": agent.to_dict(), "swarm": swarm_manager.state()}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/swarm/agents/{agent_id}/clone")
def swarm_clone_agent(agent_id: str, authorization: str | None = Header(default=None)) -> dict[str, Any]:
    require_token(authorization)
    try:
        agent = swarm_manager.clone_agent(agent_id)
        return {"agent": agent.to_dict(), "swarm": swarm_manager.state()}
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=404 if isinstance(exc, KeyError) else 400, detail=str(exc)) from exc


@app.post("/api/swarm/agents/{agent_id}/status")
def swarm_agent_status(
    agent_id: str,
    payload: dict[str, Any],
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    require_token(authorization)
    try:
        agent = swarm_manager.set_agent_status(agent_id, str(payload.get("status", "running")))
        return {"agent": agent.to_dict(), "swarm": swarm_manager.state()}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.delete("/api/swarm/agents/{agent_id}")
def swarm_remove_agent(agent_id: str, authorization: str | None = Header(default=None)) -> dict[str, Any]:
    require_token(authorization)
    if not swarm_manager.remove_agent(agent_id):
        raise HTTPException(status_code=404, detail="agent not found")
    return {"removed": agent_id, "swarm": swarm_manager.state()}


@app.post("/api/swarm/pause")
def swarm_pause(payload: dict[str, Any], authorization: str | None = Header(default=None)) -> dict[str, Any]:
    require_token(authorization)
    return swarm_manager.set_swarm_paused(bool(payload.get("paused", False)))


def _resolve_swarm_runner(preset_id: str | None, *, symbol: str | None = None) -> SwarmManager:
    if preset_id and preset_id in SWARM_PRESETS:
        runner = SwarmManager(concurrency=swarm_manager.concurrency)
        runner.load_preset(preset_id)
        return runner
    if symbol:
        ap_st = autopilot_desk.status()
        promo = ap_st.get("active_promotion")
        if (
            promo
            and promo.get("status") == "active"
            and not ap_st.get("paused")
            and str(promo.get("symbol") or "").upper() == symbol.strip().upper()
            and str(promo.get("preset_id") or "") in SWARM_PRESETS
        ):
            runner = SwarmManager(concurrency=swarm_manager.concurrency)
            runner.load_preset(str(promo["preset_id"]))
            return runner
    return swarm_manager


@app.get("/api/swarm/replay")
async def swarm_replay(
    symbol: str = "BTCUSDT",
    interval: str = "5m",
    limit: int = 240,
    source: str = "auto",
    fee_bps: float = 10.0,
    slippage_bps: float = 5.0,
    committee: bool = True,
    preset_id: str | None = None,
) -> dict[str, Any]:
    candles, resolved_source = await asyncio.to_thread(_load_candles, symbol, interval, limit, source)
    set_active_candles(candles, symbol=symbol)
    clear_active_orderflow()
    runner = _resolve_swarm_runner(preset_id)
    if risk_guard.emergency_paused:
        runner.set_swarm_paused(True)
    result = await runner.run_swarm_async(
        candles,
        fee_bps=max(0.0, fee_bps),
        slippage_bps=max(0.0, slippage_bps),
        enable_committee=committee,
    )
    result["source"] = resolved_source
    result["symbol"] = symbol
    result["interval"] = interval
    _last_replay_cache.clear()
    _last_replay_cache["agents"] = result.get("agents", {})
    _last_replay_cache["committee_decisions"] = result.get("committee_decisions", [])
    return result


async def _build_live_agent_update(
    history: list[Candle],
    fee_bps: float,
    slippage_bps: float,
    committee: bool,
    use_swarm: bool = True,
    collector: LiveOrderflowCollector | None = None,
    runner: SwarmManager | None = None,
    symbol: str = "BTCUSDT",
    process_stops: bool = False,
    interval: str = "1m",
    expose_alerts: bool = True,
) -> dict[str, Any]:
    active_runner = runner or swarm_manager
    if active_runner is not swarm_manager:
        active_runner.set_swarm_paused(risk_guard.emergency_paused)
    elif risk_guard.emergency_paused:
        active_runner.set_swarm_paused(True)
    if process_stops and history:
        latest = history[-1]
        cfg = config_store.load_raw()
        server_fee = float(cfg.get("default_fee_bps", 10.0))
        server_slip = float(cfg.get("default_slippage_bps", 5.0))
        risk_guard.process_candle(
            symbol,
            high=latest.high,
            low=latest.low,
            close=latest.close,
            candle_open_ms=int(latest.open_time),
            fee_bps=server_fee,
            slippage_bps=server_slip,
        )
        bar_dur = interval_milliseconds(interval) if interval else 60_000
        bar_claimed = bool(expose_alerts and price_poller.mark_bar_processed(symbol, int(latest.open_time), bar_duration_ms=bar_dur))
        if bar_claimed:
            allow_new = not risk_guard.protections.check(symbol)["blocked"]
            for ev in pro_broker.process_bar(symbol, latest, bar_duration_ms=bar_dur, allow_new_entries=allow_new):
                if ev.get("event") == "position_closed":
                    notional = max(float(ev.get("entry_price", 0.0)) * float(ev.get("closed_qty", 0.0)), 1e-9)
                    rt_pnl = float(ev.get("roundtrip_net_pnl", ev.get("net_pnl", 0.0)))
                    total_pnl = float(ev.get("total_position_pnl", rt_pnl))
                    pnl_pct = rt_pnl / notional
                    regime_learner.record_session_regime_trade(
                        "pro_broker",
                        str(ev.get("session") or "Off-hours"),
                        str(ev.get("regime") or "Low-Vol Range"),
                        pnl_pct,
                        pnl_pct / 0.01,
                        persist_broker=pro_broker,
                    )
                    risk_guard.protections.record_trade_outcome(
                        symbol,
                        net_pnl=total_pnl,
                        reason=str(ev.get("reason") or "close"),
                        ts_ms=int(ev.get("closed_at") or time.time() * 1000),
                    )
                    _run_autopilot_drift_check()
    if use_swarm and active_runner.agents:
        replay = await active_runner.run_swarm_async(
            history,
            fee_bps=fee_bps,
            slippage_bps=slippage_bps,
            enable_committee=committee,
            liquidate_open=False,
            orderflow_collector=collector,
            llm_latest_bar_only=True,
        )
    else:
        replay = await asyncio.to_thread(
            run_replay,
            history,
            fee_bps=fee_bps,
            slippage_bps=slippage_bps,
            enable_committee=committee,
            liquidate_open=False,
        )
    set_active_candles(history, symbol=symbol)
    set_active_orderflow(collector)
    cursors = {
        name: (agent["cursors"][-1] if agent.get("cursors") else None)
        for name, agent in replay["agents"].items()
    }
    triggered_alerts: list[dict[str, Any]] = []
    if process_stops and history:
        latest = history[-1]
        latest_idx = len(history) - 1
        latest_time = int(latest.open_time)
        pat_names: list[str] = []
        for p in replay.get("patterns_feed") or []:
            p_time = p.get("time")
            p_idx = p.get("bar_index")
            if p_time != latest_time and p_idx != latest_idx:
                continue
            tags = p.get("tags")
            if isinstance(tags, list):
                pat_names.extend(str(t) for t in tags if t)
            elif p.get("name"):
                pat_names.append(str(p["name"]))
        consensus_dict = replay.get("consensus") or active_runner.last_consensus.to_dict()
        triggered_alerts = alert_engine.evaluate(
            symbol=symbol,
            price=latest.close,
            bar_time=latest_time,
            patterns=pat_names,
            consensus=consensus_dict,
        )
        # Paper-only Autopilot execution: claim this closed bar and persist the accept/skip reason.
        if expose_alerts:
            ap_st = autopilot_desk.status()
            promo = ap_st.get("active_promotion")
            live_consensus = consensus_dict
            preset_id = str((promo or {}).get("preset_id") or "")
            if preset_id in RULE_STRATEGIES and history:
                live_consensus = rule_signal_to_consensus(
                    evaluate_rule_strategy(
                        preset_id,
                        history,
                        len(history) - 1,
                        interval=interval,
                        fee_bps=fee_bps,
                        slippage_bps=slippage_bps,
                        derivatives=fetch_live_derivatives(symbol),
                    )
                )
            apply_autopilot_decision(
                desk=autopilot_desk,
                broker=pro_broker,
                risk_guard=risk_guard,
                promo=promo,
                paused=bool(ap_st.get("paused")),
                symbol=symbol,
                interval=interval,
                history=history,
                consensus=live_consensus,
                source="live_ws",
                bar_duration_ms=bar_dur,
                on_trade=_run_autopilot_drift_check,
                fee_bps=fee_bps,
                slippage_bps=slippage_bps,
                derivatives=fetch_live_derivatives(symbol),
            )
    return {
        "agents": replay["agents"],
        "cursors": cursors,
        "patterns_feed": replay["patterns_feed"][-10:],
        "tool_calls": replay["tool_calls"][-15:],
        "committee_decisions": replay["committee_decisions"][-10:],
        "guard_events": replay["guard_events"][-10:],
        "orderflow": replay.get("orderflow"),
        "swarm": replay.get("swarm") or active_runner.state(),
        "consensus": replay.get("consensus") or active_runner.last_consensus.to_dict(),
        "triggered_alerts": triggered_alerts if expose_alerts else [],
    }


def _ws_alerts_authorized(websocket: WebSocket) -> bool:
    """Allow live WS alert events when no API token is configured or the WS sent a valid token."""
    expected = str(os.environ.get("LAB_API_TOKEN") or config_store.load_raw().get("lab_api_token") or "").strip()
    if not expected:
        return True
    auth_hdr = (websocket.headers.get("authorization") or "").strip()
    header_tok = auth_hdr[7:].strip() if auth_hdr.lower().startswith("bearer ") else ""
    query_tok = str(websocket.query_params.get("token") or "").strip()
    candidate = header_tok or query_tok
    return bool(candidate) and hmac.compare_digest(candidate.encode("utf-8"), expected.encode("utf-8"))


@app.websocket("/ws/live")
async def live_socket(
    websocket: WebSocket,
    symbol: str = "BTCUSDT",
    interval: str = "5m",
    fee_bps: float = 10.0,
    slippage_bps: float = 5.0,
    committee: bool = True,
    swarm: bool = True,
    preset_id: str | None = None,
) -> None:
    await websocket.accept()
    ws_authed = _ws_alerts_authorized(websocket)
    profile = classify_symbol(symbol)
    claimed_feed = bool(ws_authed and profile.supports_live_ws)
    if claimed_feed:
        price_poller.register_active_feed(symbol)
    history, seed_source = await asyncio.to_thread(_load_candles, symbol, interval, 180, "auto")
    iv_ms = interval_milliseconds(interval)
    collector = LiveOrderflowCollector(symbol=symbol, interval_ms=iv_ms)
    set_active_orderflow(collector)
    sym_l = symbol.lower()
    stream_url = (
        f"wss://data-stream.binance.vision/stream?streams="
        f"{sym_l}@kline_{interval}/{sym_l}@aggTrade/{sym_l}@depth20@100ms"
    )
    await websocket.send_json({
        "event": "connected",
        "source": seed_source,
        "stream_url": stream_url,
        "symbol": symbol,
        "interval": interval,
        "paper_only": True,
        "server_ts_ms": int(time.time() * 1000),
        "latency_ms": 0.0,
        "candles": [c.__dict__ for c in history],
        "snapshot": await _build_live_agent_update(
            history, fee_bps, slippage_bps, committee, use_swarm=swarm, collector=collector, runner=_resolve_swarm_runner(preset_id, symbol=symbol), symbol=symbol, process_stops=True, interval=interval, expose_alerts=ws_authed
        ),
    })

    last_of_push = 0.0
    try:
        if not profile.supports_live_ws:
            last_closed_time = history[-1].open_time if history else 0
            while True:
                candles, poll_source = await asyncio.to_thread(_load_candles, symbol, interval, 8, "auto")
                closed_bars = closed_candles(candles, interval) if candles else []
                if closed_bars and closed_bars[-1].open_time > last_closed_time:
                    new_closed = closed_bars[-1]
                    last_closed_time = new_closed.open_time
                    if not history or new_closed.open_time > history[-1].open_time:
                        history.append(new_closed)
                    elif history[-1].open_time == new_closed.open_time:
                        history[-1] = new_closed
                    snapshot = await _build_live_agent_update(
                        history, fee_bps, slippage_bps, committee, use_swarm=swarm, collector=collector, runner=_resolve_swarm_runner(preset_id, symbol=symbol), symbol=symbol, process_stops=True, interval=interval, expose_alerts=_ws_alerts_authorized(websocket)
                    )
                    await websocket.send_json({
                        "event": "closed_candle",
                        "source": poll_source,
                        "is_closed": True,
                        "candle": new_closed.__dict__,
                        "snapshot": snapshot,
                    })
                elif candles:
                    latest_bar = candles[-1]
                    await websocket.send_json({
                        "event": "candle_tick",
                        "source": poll_source,
                        "is_closed": False,
                        "candle": latest_bar.__dict__,
                    })
                await asyncio.sleep(5)
        try:
            async with websockets.connect(stream_url, open_timeout=6, ping_interval=20) as upstream:
                # Backfill any candle that closed between initial seed and WS subscription
                try:
                    recent_raw = await asyncio.to_thread(fetch_binance, symbol, interval, 3)
                    recent_closed = closed_candles(recent_raw, interval)
                    for bar in recent_closed:
                        if not history or bar.open_time > history[-1].open_time:
                            history.append(bar)
                            snapshot = await _build_live_agent_update(
                                history, fee_bps, slippage_bps, committee, use_swarm=swarm, collector=collector, runner=_resolve_swarm_runner(preset_id, symbol=symbol), symbol=symbol, process_stops=True, interval=interval, expose_alerts=_ws_alerts_authorized(websocket)
                            )
                            await websocket.send_json({
                                "event": "closed_candle",
                                "source": "binance_ws_backfill",
                                "is_closed": True,
                                "server_ts_ms": int(time.time() * 1000),
                                "latency_ms": round(collector.last_latency_ms, 1),
                                "candle": bar.__dict__,
                                "snapshot": snapshot,
                            })
                except requests.RequestException:
                    pass

                while True:
                    raw = await asyncio.wait_for(upstream.recv(), timeout=30)
                    envelope = json.loads(raw)
                    stream_name = str(envelope.get("stream", ""))
                    msg = envelope.get("data") if "data" in envelope else envelope
                    if not isinstance(msg, dict):
                        continue

                    if "@aggTrade" in stream_name or msg.get("e") == "aggTrade":
                        collector.ingest_agg_trade(msg)
                        now_m = time.monotonic()
                        if now_m - last_of_push >= 0.75:
                            last_of_push = now_m
                            await websocket.send_json({
                                "event": "orderflow_tick",
                                "source": "binance_ws",
                                "server_ts_ms": int(time.time() * 1000),
                                "latency_ms": round(collector.last_latency_ms, 1),
                                "orderflow": collector.orderflow_snapshot(history),
                            })
                        continue

                    if "@depth20" in stream_name or ("bids" in msg and "asks" in msg):
                        collector.ingest_depth20(msg)
                        now_m = time.monotonic()
                        if now_m - last_of_push >= 0.75:
                            last_of_push = now_m
                            await websocket.send_json({
                                "event": "orderflow_tick",
                                "source": "binance_ws",
                                "server_ts_ms": int(time.time() * 1000),
                                "latency_ms": round(collector.last_latency_ms, 1),
                                "orderflow": collector.orderflow_snapshot(history),
                            })
                        continue

                    k = msg.get("k")
                    if not k:
                        continue
                    candle = Candle(
                        int(k["t"]),
                        float(k["o"]),
                        float(k["h"]),
                        float(k["l"]),
                        float(k["c"]),
                        float(k["v"]),
                    )
                    ev_ms = int(msg.get("E") or int(time.time() * 1000))
                    now_ms = int(time.time() * 1000)
                    lat_ms = max(0.0, float(now_ms - ev_ms))
                    is_closed = bool(k.get("x"))
                    if not is_closed:
                        await websocket.send_json({
                            "event": "candle_tick",
                            "source": "binance_ws",
                            "is_closed": False,
                            "server_ts_ms": now_ms,
                            "latency_ms": round(lat_ms, 1),
                            "candle": candle.__dict__,
                        })
                    else:
                        if not history or history[-1].open_time != candle.open_time:
                            history.append(candle)
                        else:
                            history[-1] = candle
                        snapshot = await _build_live_agent_update(
                            history, fee_bps, slippage_bps, committee, use_swarm=swarm, collector=collector, runner=_resolve_swarm_runner(preset_id, symbol=symbol), symbol=symbol, process_stops=True, interval=interval, expose_alerts=_ws_alerts_authorized(websocket)
                        )
                        await websocket.send_json({
                            "event": "closed_candle",
                            "source": "binance_ws",
                            "is_closed": True,
                            "server_ts_ms": now_ms,
                            "latency_ms": round(lat_ms, 1),
                            "candle": candle.__dict__,
                            "snapshot": snapshot,
                        })
        except (OSError, TimeoutError, websockets.WebSocketException):
            # Fallback to Binance Vision REST / Coinbase REST polling if upstream WS is blocked.
            # Clear the disconnected orderbook snapshot and drop any partial trade buckets for
            # unclosed bars (> last_closed_time) while preserving complete historical closed bars.
            collector.latest_book = None
            last_closed_time = history[-1].open_time if history else 0
            for k in [bar_t for bar_t in collector.trades_by_bar if bar_t > last_closed_time]:
                collector.trades_by_bar.pop(k, None)
            while True:
                try:
                    raw_bars = await asyncio.to_thread(fetch_binance, symbol, interval, 3)
                    poll_source = "binance_rest_fallback"
                except requests.RequestException:
                    try:
                        raw_bars = await asyncio.to_thread(fetch_coinbase, symbol, interval, 3)
                        poll_source = "coinbase_rest_fallback"
                    except requests.RequestException:
                        raw_bars = []
                        poll_source = "offline_fallback"
                if raw_bars:
                    closed_bars = closed_candles(raw_bars, interval)
                    if closed_bars and closed_bars[-1].open_time > last_closed_time:
                        new_closed = closed_bars[-1]
                        last_closed_time = new_closed.open_time
                        history.append(new_closed)
                        snapshot = await _build_live_agent_update(
                            history, fee_bps, slippage_bps, committee, use_swarm=swarm, collector=collector, runner=_resolve_swarm_runner(preset_id, symbol=symbol), symbol=symbol, process_stops=True, interval=interval, expose_alerts=_ws_alerts_authorized(websocket)
                        )
                        await websocket.send_json({
                            "event": "closed_candle",
                            "source": poll_source,
                            "is_closed": True,
                            "candle": new_closed.__dict__,
                            "snapshot": snapshot,
                        })
                    latest_bar = raw_bars[-1]
                    if latest_bar.open_time > last_closed_time:
                        await websocket.send_json({
                            "event": "candle_tick",
                            "source": poll_source,
                            "is_closed": False,
                            "candle": latest_bar.__dict__,
                        })
                await asyncio.sleep(5)
    except WebSocketDisconnect:
        return
    finally:
        if claimed_feed:
            price_poller.unregister_active_feed(symbol)
        clear_active_orderflow(collector)


# --- v7 Multi-Timeframe Confluence, Bar-by-Bar Replay, Pro Paper Broker & Regimes ---


@app.get("/api/mtf/context")
def mtf_context_endpoint(
    symbol: str = "BTCUSDT",
    interval: str = "5m",
    index: int | None = None,
    bar_index: int | None = None,
    limit: int = 240,
    source: str = "auto",
) -> dict[str, Any]:
    from . import api as external_api

    req_sym = symbol.strip().upper()
    active_sym = (external_api.get_active_symbol() or "").strip().upper()
    if external_api._active_candles and req_sym == active_sym and source != "synthetic":
        candles = list(external_api._active_candles)
    else:
        candles, _ = _load_candles(req_sym, interval, max(60, min(limit, 500)), source)
    raw_idx = bar_index if bar_index is not None else index
    idx = len(candles) - 1 if raw_idx is None else max(0, min(raw_idx, len(candles) - 1))
    return get_higher_timeframe_context(candles, idx, exec_interval=interval)


@app.get("/api/regimes/current")
def current_regime_endpoint(
    symbol: str = "BTCUSDT",
    interval: str = "5m",
    bar_index: int | None = None,
    source: str = "auto",
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    from . import api as external_api

    req_sym = symbol.strip().upper()
    active_sym = (external_api.get_active_symbol() or "").strip().upper()
    if external_api._active_candles and req_sym == active_sym and source != "synthetic":
        candles = list(external_api._active_candles)
    else:
        candles, _ = _load_candles(req_sym, interval, 180, source)
    idx = (len(candles) - 1) if bar_index is None else max(0, min(bar_index, max(0, len(candles) - 1)))
    tag = tag_bar_regime(candles, idx) if candles else tag_bar_regime([], 0)
    try:
        require_token(authorization)
        include_weights = True
    except HTTPException:
        include_weights = False
    resp: dict[str, Any] = {
        **tag,
        "symbol": req_sym,
        "interval": interval,
        "current": tag,
    }
    if include_weights:
        resp["learner_weights"] = regime_learner.regime_weights_table()
    return resp


@app.post("/api/replay/sessions")
def replay_create_session(payload: dict[str, Any], authorization: str | None = Header(default=None)) -> dict[str, Any]:
    require_token(authorization)
    symbol = str(payload.get("symbol") or "BTCUSDT").strip().upper()
    interval = str(payload.get("interval") or "5m").strip()
    source_pref = str(payload.get("source") or "auto")
    limit = max(60, min(int(payload.get("limit", 240)), 500))
    prof = classify_symbol(symbol)
    fee_bps = float(payload.get("fee_bps", prof.fee_bps))
    slippage_bps = float(payload.get("slippage_bps", prof.slippage_bps))
    warmup_bars = max(10, min(int(payload.get("warmup_bars", 30)), limit - 5))
    speed = int(payload.get("speed", 1))
    start_date = payload.get("start_date")
    end_date = payload.get("end_date")
    candles, used_source = _load_candles(symbol, interval, limit, source_pref)
    try:
        sess = replay_manager.create(
            symbol=symbol,
            interval=interval,
            candles=candles,
            source=used_source,
            fee_bps=fee_bps,
            slippage_bps=slippage_bps,
            enable_committee=bool(payload.get("enable_committee", True)),
            warmup_bars=warmup_bars,
            start_date=str(start_date) if start_date else None,
            end_date=str(end_date) if end_date else None,
            speed=speed,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return sess.evaluate_at_cursor()


@app.post("/api/replay/sessions/{session_id}/step")
def replay_step_session(
    session_id: str,
    payload: dict[str, Any] | None = None,
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    require_token(authorization)
    sess = replay_manager.get(session_id)
    if sess is None:
        raise HTTPException(status_code=404, detail="Replay session not found")
    steps = max(1, min(int((payload or {}).get("steps", 1)), 50))
    return sess.step(steps)


@app.post("/api/replay/sessions/{session_id}/reset")
def replay_reset_session(session_id: str, authorization: str | None = Header(default=None)) -> dict[str, Any]:
    require_token(authorization)
    sess = replay_manager.get(session_id)
    if sess is None:
        raise HTTPException(status_code=404, detail="Replay session not found")
    return sess.reset()


@app.post("/api/replay/sessions/{session_id}/control")
def replay_control_session(
    session_id: str,
    payload: dict[str, Any],
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    require_token(authorization)
    sess = replay_manager.get(session_id)
    if sess is None:
        raise HTTPException(status_code=404, detail="Replay session not found")
    action = str(payload.get("action") or "").lower()
    if "speed" in payload:
        sess.set_speed(float(payload["speed"]))
    if action == "play":
        sess.play()
    elif action == "pause":
        sess.pause()
    elif action == "reset":
        return sess.reset()
    elif action == "step":
        return sess.step(int(payload.get("steps", 1)))
    return sess.evaluate_at_cursor()


@app.websocket("/ws/replay/{session_id}")
async def replay_socket(websocket: WebSocket, session_id: str) -> None:
    if not _ws_alerts_authorized(websocket):
        await websocket.close(code=1008)
        return
    await websocket.accept()
    sess = replay_manager.get(session_id)
    if sess is None:
        await websocket.send_json({"event": "error", "detail": "Replay session not found"})
        await websocket.close(code=1008)
        return
    await websocket.send_json({"event": "replay_state", **sess.evaluate_at_cursor()})
    try:
        while True:
            delay = speed_to_delay_sec(sess.speed) if sess.playing else 0.5
            try:
                raw = await asyncio.wait_for(websocket.receive_text(), timeout=delay)
                cmd_msg = json.loads(raw)
                cmd = str(cmd_msg.get("cmd") or "").lower()
                if "speed" in cmd_msg:
                    sess.set_speed(float(cmd_msg["speed"]))
                if cmd == "play":
                    sess.play()
                elif cmd == "pause":
                    sess.pause()
                elif cmd == "reset":
                    await websocket.send_json({"event": "replay_state", **sess.reset()})
                    continue
                elif cmd == "step":
                    await websocket.send_json({"event": "replay_state", **sess.step(int(cmd_msg.get("steps", 1)))})
                    continue
                await websocket.send_json({"event": "replay_state", **sess.evaluate_at_cursor()})
            except TimeoutError:
                if sess.playing and not sess.is_finished:
                    state = await asyncio.to_thread(sess.step, 1)
                    await websocket.send_json({"event": "replay_bar", **state})
    except WebSocketDisconnect:
        return


@app.get("/api/broker/state")
def broker_state(authorization: str | None = Header(default=None)) -> dict[str, Any]:
    require_token(authorization)
    return pro_broker.snapshot()


@app.post("/api/broker/orders")
def broker_place_order(payload: dict[str, Any], authorization: str | None = Header(default=None)) -> dict[str, Any]:
    require_token(authorization)
    if risk_guard.emergency_paused and not bool(payload.get("reduce_only", False)):
        raise HTTPException(
            status_code=409,
            detail="Global Risk Guard emergency pause is active. Resume before placing new paper orders.",
        )
    from . import api as external_api

    symbol = str(payload.get("symbol") or external_api.get_active_symbol() or "BTCUSDT").strip().upper()
    reduce_only = bool(payload.get("reduce_only", False))
    if not reduce_only:
        prot = risk_guard.protections.check(symbol)
        if prot["blocked"]:
            raise HTTPException(status_code=409, detail=str(prot["reason"]))
    side = str(payload.get("side") or "long")
    order_type = str(payload.get("order_type") or "market")
    qty = float(payload.get("qty") or 0.0)
    price = payload.get("price")
    if price is None and external_api._active_candles and symbol == external_api.get_active_symbol().upper():
        price = external_api._active_candles[-1].close
    reg_tag = (
        tag_bar_regime(external_api._active_candles, len(external_api._active_candles) - 1)
        if external_api._active_candles
        else {"session": "Off-hours", "regime": "Low-Vol Range"}
    )
    strategy_tag = str(payload.get("strategy") or payload.get("notes") or "")
    order_notes = str(payload.get("notes") or strategy_tag or "")
    if strategy_tag.startswith("quant_confirm:") and not reduce_only:
        if payload.get("stop_loss") is None or payload.get("take_profit") is None:
            raise HTTPException(status_code=400, detail="Quant Confirm orders require stop_loss and take_profit.")
        try:
            sl_f = float(payload["stop_loss"])
            tp_f = float(payload["take_profit"])
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail="Invalid stop_loss/take_profit values.") from exc
        entry_f = float(price) if price is not None else 0.0
        if entry_f <= 0:
            raise HTTPException(status_code=400, detail="Quant Confirm order requires a positive entry price.")
        side_l = side.strip().lower()
        if side_l in {"buy", "long"} and not (sl_f < entry_f < tp_f):
            raise HTTPException(status_code=400, detail="Long Quant orders require stop_loss < entry < take_profit.")
        if side_l not in {"buy", "long"} and not (tp_f < entry_f < sl_f):
            raise HTTPException(status_code=400, detail="Short Quant orders require take_profit < entry < stop_loss.")
        risk_dist = abs(entry_f - sl_f)
        reward_dist = abs(tp_f - entry_f)
        cfg_fees = config_store.load_raw()
        cost_bps = (float(cfg_fees.get("default_fee_bps", 10.0)) + float(cfg_fees.get("default_slippage_bps", 5.0))) * 2.0
        cost_pct = cost_bps / 10_000.0
        net_rr = (reward_dist - cost_pct * entry_f) / max(risk_dist, 1e-9)
        if net_rr < 1.5:
            raise HTTPException(
                status_code=400,
                detail=f"Quant Confirm order rejected: net after-fee R:R {net_rr:.2f} is below the 1.50R gate.",
            )
    try:
        return pro_broker.place_order(
            symbol=symbol,
            side=side,
            order_type=order_type,
            qty=qty,
            price=float(price) if price is not None else None,
            limit_price=float(payload["limit_price"]) if payload.get("limit_price") is not None else None,
            stop_price=float(payload["stop_price"]) if payload.get("stop_price") is not None else None,
            take_profit=float(payload["take_profit"]) if payload.get("take_profit") is not None else None,
            stop_loss=float(payload["stop_loss"]) if payload.get("stop_loss") is not None else None,
            trailing_stop_pct=(
                float(payload["trailing_stop_pct"]) if payload.get("trailing_stop_pct") is not None else None
            ),
            session=reg_tag["session"],
            regime=reg_tag["regime"],
            reduce_only=reduce_only,
            breakeven_r=(
                float(payload["breakeven_r"])
                if payload.get("breakeven_r") is not None
                else (1.0 if order_type == "bracket" and payload.get("stop_loss") is not None else None)
            ),
            scale_out_r=(
                float(payload["scale_out_r"])
                if payload.get("scale_out_r") is not None
                else (1.35 if order_type == "bracket" and payload.get("stop_loss") is not None else None)
            ),
            scale_out_fraction=(
                float(payload["scale_out_fraction"])
                if payload.get("scale_out_fraction") is not None
                else (0.45 if order_type == "bracket" and payload.get("stop_loss") is not None else None)
            ),
            notes=order_notes,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.delete("/api/broker/orders/{order_id}")
def broker_cancel_order(order_id: str, authorization: str | None = Header(default=None)) -> dict[str, Any]:
    require_token(authorization)
    ok = pro_broker.cancel_order(order_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Working order not found")
    return {"cancelled": True, "order_id": order_id, "snapshot": pro_broker.snapshot()}


@app.post("/api/broker/positions/{symbol}/close")
def broker_close_position(
    symbol: str,
    payload: dict[str, Any] | None = None,
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    require_token(authorization)
    from . import api as external_api

    body = payload or {}
    sym = symbol.strip().upper()
    fraction = float(body.get("fraction", 1.0))
    price = float(body["price"]) if body.get("price") is not None else None
    if price is None:
        if external_api._active_candles and sym == (external_api.get_active_symbol() or "").strip().upper():
            price = external_api._active_candles[-1].close
        else:
            last_prices = external_api.get_last_prices_by_symbol()
            if sym in last_prices:
                price = float(last_prices[sym])
            else:
                try:
                    fetched, _ = _load_candles(sym, "5m", 10, "auto")
                    if fetched:
                        price = float(fetched[-1].close)
                except (OSError, ValueError, RuntimeError):
                    price = None
    try:
        res = pro_broker.close_position(sym, price=price, fraction=fraction, reason=str(body.get("reason") or "manual_close"))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if res is None:
        raise HTTPException(status_code=404, detail="Open position not found")
    # Update regime-aware learner using the closed position's own entry (session, regime)
    pos_notional = max(res["entry_price"] * res["closed_qty"], 1e-9)
    rt_pnl = float(res.get("roundtrip_net_pnl", res["net_pnl"]))
    pnl_pct = rt_pnl / pos_notional
    r_mult = pnl_pct / 0.01
    entry_session = str(res.get("session") or "Off-hours")
    entry_regime = str(res.get("regime") or "Low-Vol Range")
    regime_learner.record_session_regime_trade(
        "pro_broker",
        entry_session,
        entry_regime,
        pnl_pct,
        r_mult,
        persist_broker=pro_broker,
    )
    if float(res.get("remaining_qty", 0.0)) <= 1e-9:
        total_pnl = float(res.get("total_position_pnl", rt_pnl))
        risk_guard.protections.record_trade_outcome(
            sym,
            net_pnl=total_pnl,
            reason=str(res.get("reason") or "manual_close"),
            ts_ms=int(res.get("closed_at") or time.time() * 1000),
        )
    return {"closed": res, "snapshot": pro_broker.snapshot()}


@app.post("/api/broker/flatten")
def broker_flatten_all(authorization: str | None = Header(default=None)) -> dict[str, Any]:
    require_token(authorization)
    from . import api as external_api

    return pro_broker.flatten_all(mark_prices=external_api.get_last_prices_by_symbol(), reason="flatten_all")


# --- v8 Autonomous Paper-Trading Desk, System Diagnostics & Zero-Config Onboarding ---


@app.get("/api/autopilot/status")
def autopilot_status_endpoint(authorization: str | None = Header(default=None)) -> dict[str, Any]:
    require_token(authorization)
    return {
        **autopilot_desk.status(),
        "poller": price_poller.status(),
        "runner": autopilot_runner.status(),
        "emergency_paused": risk_guard.emergency_paused,
    }


@app.get("/api/regime/context")
def regime_context_endpoint(
    symbol: str = "BTCUSDT",
    interval: str = "5m",
    limit: int = 180,
) -> dict[str, Any]:
    profile = classify_symbol(symbol)
    source_pref = "synthetic" if os.getenv("CHART_LAB_OFFLINE_REGIME", "").strip().lower() in {"1", "true", "yes"} else "auto"
    candles, source = _load_candles(symbol, interval, max(40, min(limit, 500)), source_pref)
    snap = build_live_regime_snapshot(
        candles,
        symbol=symbol,
        interval=interval,
        fee_bps=float(profile.fee_bps),
        slippage_bps=float(profile.slippage_bps),
    )
    snap["source"] = source
    snap["rule_strategies"] = list(RULE_STRATEGIES.values())
    return snap


@app.post("/api/autopilot/run-tournament")
def autopilot_run_tournament_endpoint(
    payload: dict[str, Any] | None = None,
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    require_token(authorization)
    body = payload or {}
    symbol = str(body.get("symbol") or "BTCUSDT").strip().upper()
    interval = str(body.get("interval") or "5m").strip()
    source_pref = str(body.get("source") or "auto").strip()
    limit = max(120, min(int(body.get("limit", 240)), 500))
    n_splits = max(1, min(int(body.get("n_splits", 3)), 5))
    prof = classify_symbol(symbol)
    fee_bps = float(body.get("fee_bps", prof.fee_bps))
    slippage_bps = float(body.get("slippage_bps", prof.slippage_bps))
    dd_limit = float(body.get("max_drawdown_limit_pct", autopilot_desk.max_drawdown_limit_pct))

    candles, used_source = _load_candles(symbol, interval, limit, source_pref)
    result = run_walk_forward_tournament(
        candles,
        symbol=symbol,
        interval=interval,
        source=used_source,
        fee_bps=fee_bps,
        slippage_bps=slippage_bps,
        n_splits=n_splits,
    )
    ranked: list[dict[str, Any]] = []
    for entry in result.get("leaderboard", []):
        preset_key = str(entry.get("preset_id") or "")
        preset_spec = SWARM_PRESETS.get(preset_key)
        is_rule = entry.get("kind") == "rule_strategy" and preset_key in RULE_STRATEGIES
        if not is_rule and (
            entry.get("kind") not in {"swarm", "swarm_preset"}
            or preset_spec is None
            or any(str(a.get("engine") or "algo") != "algo" for a in preset_spec.get("agents", []))
        ):
            continue
        raw_mdd_pct = entry.get("max_drawdown_pct")
        if raw_mdd_pct is not None:
            mdd_pct = abs(float(raw_mdd_pct or 0.0))
        else:
            mdd_pct = abs(float(entry.get("max_drawdown", 0.0) or 0.0)) * 100.0
        cand = {
            "name": entry.get("name"),
            "preset_id": entry.get("preset_id") or entry.get("name"),
            "kind": entry.get("kind"),
            "symbol": symbol,
            "interval": interval,
            "verdict": entry.get("badge") or entry.get("verdict") or "KILL",
            "sharpe_1x": float(entry.get("net_sharpe_1x", entry.get("net_sharpe", 0.0)) or 0.0),
            "sharpe_2x": float(entry.get("stress_sharpe_2x", entry.get("stress_2x_sharpe", 0.0)) or 0.0),
            "max_drawdown_pct": round(mdd_pct, 4),
            "win_rate": float(entry.get("win_rate", 0.0) or 0.0),
            "dsr": float(entry.get("deflated_sharpe", entry.get("dsr", 0.0)) or 0.0),
            "trades": int(entry.get("trade_count", entry.get("oos_trades", 0)) or 0),
            "oos_expected_slippage_bps": slippage_bps,
        }
        gate = evaluate_promotion_gate(cand, max_drawdown_limit_pct=dd_limit)
        cand["gate"] = gate.to_dict()
        ranked.append(cand)
    ranked.sort(key=lambda c: (1 if c["gate"]["eligible"] else 0, c["sharpe_2x"], c["sharpe_1x"]), reverse=True)
    return {
        "symbol": symbol,
        "interval": interval,
        "source": used_source,
        "ranked_candidates": ranked,
        "tournament_id": result.get("run_id"),
    }


@app.post("/api/autopilot/promote")
def autopilot_promote_endpoint(
    payload: dict[str, Any],
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    require_token(authorization)
    candidate = payload.get("candidate") if isinstance(payload.get("candidate"), dict) else payload
    symbol = str(payload.get("symbol") or candidate.get("symbol") or "BTCUSDT").strip().upper()
    interval = str(payload.get("interval") or candidate.get("interval") or "5m").strip()
    manual_override = bool(payload.get("manual_override", False))
    dd_limit = float(payload.get("max_drawdown_limit_pct", autopilot_desk.max_drawdown_limit_pct))
    try:
        promo = autopilot_desk.promote(
            candidate,
            symbol=symbol,
            interval=interval,
            manual_override=manual_override,
            max_drawdown_limit_pct=dd_limit,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"promotion": promo, "status": autopilot_desk.status()}


def _run_autopilot_drift_check(
    *,
    current_drawdown_pct: float | None = None,
    risk_drawdown_limit_pct: float | None = None,
    live_avg_slippage_bps: float | None = None,
) -> dict[str, Any]:
    st = autopilot_desk.status()
    promo = st.get("active_promotion")
    if not promo or promo.get("status") != "active" or st.get("paused"):
        return {"status": "no_active_promotion", "breached": False, "auto_paused": False}

    promo_sym = str(promo.get("symbol") or "").strip().upper()
    promo_ts_ms = int(float(promo.get("promoted_at") or 0.0) * 1000)
    all_closed = pro_broker.list_closed_trades(200)
    scoped_trades = [
        t
        for t in all_closed
        if str(t.get("symbol") or "").strip().upper() == promo_sym
        and int(t.get("closed_at", 0) or 0) >= promo_ts_ms
    ]

    if current_drawdown_pct is not None:
        dd_pct = abs(float(current_drawdown_pct))
    else:
        snap = pro_broker.snapshot()
        base_eq = max(float(snap.get("initial_equity", 10_000.0)), 1.0)
        # Compute peak-to-trough drawdown strictly from this promotion's post-promotion trades + open position on promo_sym
        running = base_eq
        peak = base_eq
        for tr in reversed(scoped_trades):
            running += float(tr.get("net_pnl", 0.0) or 0.0)
            peak = max(peak, running)
        open_unreal = sum(
            float(p.get("unrealized_pnl", 0.0) or 0.0)
            for p in snap.get("positions", [])
            if str(p.get("symbol") or "").strip().upper() == promo_sym
            and int(p.get("opened_at", 0) or 0) >= promo_ts_ms
        )
        cur_eq = running + open_unreal
        peak = max(peak, cur_eq)
        dd_pct = max(0.0, (peak - cur_eq) / max(peak, 1.0) * 100.0)

    risk_limit = (
        float(risk_drawdown_limit_pct)
        if risk_drawdown_limit_pct is not None
        else float(risk_guard.max_daily_drawdown_pct)
    )
    drift = autopilot_desk.evaluate_drift(
        live_trades=scoped_trades,
        current_drawdown_pct=dd_pct,
        risk_drawdown_limit_pct=risk_limit,
        live_avg_slippage_bps=live_avg_slippage_bps,
        risk_guard=risk_guard,
        alert_engine=alert_engine,
    )
    return drift


@app.post("/api/autopilot/check-drift")
def autopilot_check_drift_endpoint(
    payload: dict[str, Any] | None = None,
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    require_token(authorization)
    body = payload or {}
    dd_override = abs(float(body["current_drawdown_pct"])) if "current_drawdown_pct" in body else None
    risk_limit = float(body["risk_drawdown_limit_pct"]) if "risk_drawdown_limit_pct" in body else None
    live_slip = float(body["live_avg_slippage_bps"]) if "live_avg_slippage_bps" in body else None
    drift = _run_autopilot_drift_check(
        current_drawdown_pct=dd_override,
        risk_drawdown_limit_pct=risk_limit,
        live_avg_slippage_bps=live_slip,
    )
    return {"drift": drift, "status": autopilot_desk.status()}


@app.post("/api/autopilot/pause")
def autopilot_pause_endpoint(
    payload: dict[str, Any] | None = None,
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    require_token(authorization)
    reason = str((payload or {}).get("reason") or "Manual pause from Autopilot UI")
    return autopilot_desk.pause(reason)


@app.post("/api/autopilot/resume")
def autopilot_resume_endpoint(authorization: str | None = Header(default=None)) -> dict[str, Any]:
    require_token(authorization)
    return autopilot_desk.resume()


@app.get("/api/autopilot/decisions")
def autopilot_decisions_endpoint(
    limit: int = 40,
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    require_token(authorization)
    return {
        "paper_only": True,
        "decisions": autopilot_desk.list_decisions(limit),
        "runner": autopilot_runner.status(),
    }


@app.get("/api/diagnostics")
def system_diagnostics_endpoint(authorization: str | None = Header(default=None)) -> dict[str, Any]:
    require_token(authorization)
    data_dir = get_data_dir()
    db_files = {
        "memory_db": (get_db_path().exists(), get_db_path().stat().st_size if get_db_path().exists() else 0),
        "pro_broker_db": (pro_broker.db_path.exists(), pro_broker.db_path.stat().st_size if pro_broker.db_path.exists() else 0),
        "autopilot_db": (autopilot_desk.db_path.exists(), autopilot_desk.db_path.stat().st_size if autopilot_desk.db_path.exists() else 0),
        "alerts_db": ((data_dir / "alerts.db").exists(), (data_dir / "alerts.db").stat().st_size if (data_dir / "alerts.db").exists() else 0),
    }
    from . import api as external_api

    of_collector = getattr(external_api, "_active_orderflow", None)
    ollama_models = config_store.discover_ollama_models()
    return {
        "version": "10.0.0",
        "paper_only": True,
        "backend": {
            "status": "ok",
            "data_dir": str(data_dir),
            "server_ts_ms": int(time.time() * 1000),
            "swarm_agents": len(swarm_manager.agents),
        },
        "sqlite": {
            name: {"exists": exists, "size_bytes": size}
            for name, (exists, size) in db_files.items()
        },
        "price_poller": price_poller.status(),
        "live_feed": {
            "active_symbols": price_poller.active_feed_symbols(),
            "latency_ms": round(float(of_collector.last_latency_ms), 1) if of_collector else None,
            "orderbook_depth_ready": bool(of_collector and of_collector.latest_book),
        },
        "mcp_server": {
            "status": "ready",
            "tools_count": len(mcp_server.list_tools()),
            "sse_endpoint": "/mcp/sse",
        },
        "ollama": {
            "available": bool(ollama_models.get("available")),
            "models": ollama_models.get("models", []),
            "base_url": ollama_models.get("base_url", "http://127.0.0.1:11434/v1"),
        },
        "risk_guard": {
            "emergency_paused": risk_guard.emergency_paused,
            "max_daily_drawdown_pct": risk_guard.max_daily_drawdown_pct,
            "max_concurrent_positions": risk_guard.max_concurrent_positions,
        },
        "autopilot": {
            "enabled": autopilot_desk.status()["enabled"],
            "paused": autopilot_desk.status()["paused"],
            "runner": autopilot_runner.status(),
            "latest_decision": autopilot_desk.status().get("latest_decision"),
        },
    }


@app.get("/api/onboarding/status")
def onboarding_status_endpoint() -> dict[str, Any]:
    """Zero-config onboarding probe: reports free feeds & local Ollama without exposing any secrets."""
    raw_cfg = config_store.load_raw()
    ollama_info = config_store.discover_ollama_models()
    has_byok = bool(raw_cfg.get("llm_api_key") or os.getenv("OPENAI_API_KEY") or os.getenv("ANTHROPIC_API_KEY") or os.getenv("OPENROUTER_API_KEY"))
    return {
        "version": "10.0.0",
        "zero_config_ready": True,
        "paper_only": True,
        "free_feeds": [
            {"id": "binance", "label": "Crypto (Binance Vision + Coinbase)", "requires_key": False, "status": "ready"},
            {"id": "yahoo", "label": "US Stocks & ETFs (Yahoo Finance)", "requires_key": False, "status": "ready"},
            {"id": "fx", "label": "FX & Metals (Yahoo Finance)", "requires_key": False, "status": "ready"},
        ],
        "ollama": {
            "available": bool(ollama_info.get("available")),
            "models": ollama_info.get("models", []),
        },
        "has_byok_key": has_byok,
        "algo_swarm_ready": True,
    }


# ---------------------------------------------------------------------------
# v9 Agent Trading Skill Packs, Protections, Decision Card & v9 Benchmark
# ---------------------------------------------------------------------------


@app.get("/api/skills")
def list_skills_endpoint() -> dict[str, Any]:
    """Return all 5 pluggable Agent Trading Skill Packs with live/OOS stats and pruning status."""
    return {
        "skills": skill_registry.list_skills(),
        "pruned_agents": regime_learner.list_pruned_agents(),
        "paper_only": True,
    }


@app.post("/api/skills/{skill_id}/toggle")
def toggle_skill_endpoint(
    skill_id: str,
    payload: dict[str, Any] | None = None,
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    require_token(authorization)
    body = payload or {}
    enabled = body.get("enabled") if "enabled" in body else None
    try:
        updated = skill_registry.toggle_skill(skill_id, enabled=enabled)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"skill": updated, "skills": skill_registry.list_skills()}


@app.get("/api/protections")
def protections_status_endpoint() -> dict[str, Any]:
    """Return current Freqtrade-style automated trading protections & active locks."""
    return risk_guard.protections.status()


@app.post("/api/protections/reset")
def protections_reset_endpoint(authorization: str | None = Header(default=None)) -> dict[str, Any]:
    require_token(authorization)
    return risk_guard.protections.reset_locks()


@app.get("/api/candles")
def candles_endpoint(
    symbol: str = "BTCUSDT",
    interval: str = "5m",
    limit: int = 200,
) -> dict[str, Any]:
    """Return latest OHLCV candles for `(symbol, interval)` for the chart canvas."""
    candles, source, _ = load_market_candles(symbol=symbol, interval=interval, limit=max(40, min(limit, 500)))
    if not candles:
        candles = synthetic_candles(200)
        source = "synthetic"
    return {
        "symbol": symbol,
        "interval": interval,
        "source": source,
        "candles": [c.__dict__ for c in candles],
    }


@app.get("/api/decision")
def decision_card_endpoint(
    symbol: str = "BTCUSDT",
    interval: str = "5m",
    limit: int = 200,
) -> dict[str, Any]:
    """Build the strictly causal Plain-English Decision Card for `(symbol, interval)`."""
    candles, source, _ = load_market_candles(symbol=symbol, interval=interval, limit=max(60, min(limit, 500)))
    if not candles:
        candles = synthetic_candles(200)
        source = "synthetic"
    snap = pro_broker.snapshot()
    cfg = config_store.load_raw()
    fee_bps = float(cfg.get("default_fee_bps", 4.0))
    slip_bps = float(cfg.get("default_slippage_bps", 3.0))
    prot = risk_guard.protections.check(symbol)
    card = skill_registry.build_decision_card(
        candles,
        len(candles) - 1,
        exec_interval=interval,
        equity=float(snap.get("equity", 10_000.0)),
        max_trade_risk_pct=float(risk_guard.max_trade_risk_pct),
        fee_bps=fee_bps,
        slippage_bps=slip_bps,
        protections_status=prot,
    )
    return {
        "symbol": symbol.upper(),
        "interval": interval,
        "source": source,
        "paper_only": True,
        "decision": card,
    }


@app.post("/api/tournament/v9-benchmark")
def tournament_v9_benchmark_endpoint(
    payload: dict[str, Any] | None = None,
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    """Run honest purged walk-forward + 2x-cost + DSR comparison: v9 vs v8 vs Buy-and-Hold."""
    require_token(authorization)
    body = payload or {}
    symbol = str(body.get("symbol") or "BTCUSDT").strip().upper()
    interval = str(body.get("interval") or "5m").strip()
    limit = max(160, min(int(body.get("limit") or 360), 1000))
    fee_bps = float(body.get("fee_bps", 4.0))
    slippage_bps = float(body.get("slippage_bps", 3.0))
    n_folds = max(2, min(int(body.get("n_folds") or 3), 5))
    candles, source, _ = load_market_candles(symbol=symbol, interval=interval, limit=limit)
    if len(candles) < 120:
        candles = synthetic_candles(max(limit, 300))
        source = "synthetic"
    res = run_v9_vs_v8_benchmark(
        candles,
        symbol=symbol,
        interval=interval,
        source=source,
        fee_bps=fee_bps,
        slippage_bps=slippage_bps,
        n_folds=n_folds,
    )
    for sid, st in res.get("per_skill_oos", {}).items():
        skill_registry.update_oos_stats(
            sid,
            expectancy_pct=st["expectancy_pct"],
            sharpe_2x=st["sharpe_2x"],
            win_rate=st["win_rate"],
            trades=st["trades"],
        )
    return res


# --- v10 Vela-style Quant Live Markup, LuxAlgo PAC Engine, Position Controls & LAN Info ---


@app.get("/api/pac/structure")
def pac_structure_endpoint(
    symbol: str = "BTCUSDT",
    interval: str = "5m",
    limit: int = 200,
    source: str = "auto",
) -> dict[str, Any]:
    """Return deterministic LuxAlgo-grade PAC structure + chart drawing primitives."""
    from .patterns import build_pac_drawings, detect_market_structure

    candles, used_source = _load_candles(symbol, interval, max(40, min(limit, 500)), source)
    if not candles:
        return {"symbol": symbol, "interval": interval, "source": used_source, "structure": {}, "drawings": []}
    idx = len(candles) - 1
    structure = detect_market_structure(candles, idx, lookback=min(120, len(candles)))
    last_time = int(candles[idx].open_time)
    drawings = build_pac_drawings(structure, last_time, atr=float(structure.get("atr14", 0.0)))
    return {
        "symbol": symbol.strip().upper(),
        "interval": interval,
        "source": used_source,
        "bar_time": last_time,
        "price": round(float(candles[idx].close), 6),
        "structure": structure,
        "drawings": drawings,
    }


_QUANT_AUTO_LOCK = threading.Lock()
_QUANT_AUTO_LAST_MS: dict[str, int] = {}
_QUANT_AUTO_MIN_INTERVAL_MS = 10_000


def _detect_quant_focus(prompt: str) -> str:
    """Map a natural-language prompt to a concrete analysis focus."""
    p = (prompt or "").lower()
    if any(k in p for k in ("breakout", "momentum", "expansion", "trend continuation")):
        return "breakout"
    if any(k in p for k in ("support", "resistance", "s/r", "s&r", "key level", "levels")):
        return "sr"
    if any(k in p for k in ("regime", "why flat", "explain", "market condition", "volatility")):
        return "regime"
    return "smc"


def _quant_llm_commentary(
    cfg: dict[str, Any],
    model_id: str,
    prompt: str,
    focus: str,
    symbol: str,
    interval: str,
    structure: dict[str, Any],
    proposal: dict[str, Any] | None,
) -> tuple[str | None, str]:
    """Run a selected OpenAI-compatible / Ollama model over already-computed PAC structure.

    The LLM only narrates structure that the backend computed; it never invents prices.
    Returns (commentary, notice), falling back cleanly to (None, notice) on any failure.
    """
    from .llm import LLMSettings, OpenAICompatibleClient

    model_name = model_id
    saved_url = str(cfg.get("llm_base_url") or "").strip()
    api_key = str(cfg.get("llm_api_key") or os.getenv("LLM_API_KEY") or "")
    if model_id.startswith("ollama:"):
        model_name = model_id[len("ollama:"):] or "llama3.2"
        base_url = saved_url if saved_url.startswith(("http://localhost", "http://127.0.0.1")) else "http://localhost:11434/v1"
        api_key = ""
    else:
        base_url = saved_url or "http://localhost:11434/v1"
        if not cfg.get("llm_model"):
            model_name = model_name or "llama3.2"

    compact = {
        "symbol": symbol,
        "interval": interval,
        "focus": focus,
        "trend": structure.get("trend"),
        "bos": structure.get("bos"),
        "choch": structure.get("choch"),
        "choch_plus": structure.get("choch_plus"),
        "structure_events": structure.get("structure_events", [])[-3:],
        "key_levels": structure.get("key_levels"),
        "premium_discount": structure.get("premium_discount"),
        "ote_fib": structure.get("ote_fib"),
        "sr_clusters": structure.get("sr_clusters", [])[:4],
        "order_blocks": len(structure.get("order_blocks", [])),
        "fair_value_gaps": len(structure.get("fair_value_gaps", [])),
        "liquidity_sweeps": structure.get("liquidity_sweeps", [])[-2:],
        "breakout": structure.get("volatility_squeeze"),
        "volume_ratio": structure.get("volume_ratio"),
        "classical_patterns": structure.get("classical_patterns", []),
        "proposal": (
            {
                "side": proposal.get("side"),
                "entry": proposal.get("entry"),
                "stop_loss": proposal.get("stop_loss"),
                "take_profit": proposal.get("take_profit"),
                "rr_ratio": proposal.get("rr_ratio"),
                "passed_gate": proposal.get("passed_gate"),
            }
            if proposal
            else None
        ),
    }
    messages = [
        {
            "role": "system",
            "content": (
                "You are Quant, a paper-trading chart analyst. Narrate ONLY the provided PAC/SMC structure "
                "and proposal in <= 80 words. Never invent, alter, or estimate prices or levels that are not in "
                "the JSON. State whether the setup is gated, and never promise profits."
            ),
        },
        {"role": "user", "content": f"User prompt: {prompt}\nFocus: {focus}\nStructure JSON: {json.dumps(compact, default=str)}"},
    ]
    try:
        from .llm import default_timeout_seconds

        settings = LLMSettings(
            base_url=base_url,
            api_key=api_key,
            model=model_name,
            timeout_seconds=default_timeout_seconds(base_url),
        )

        async def _run() -> str:
            client = OpenAICompatibleClient(settings=settings)
            try:
                return await client.chat(messages, model=model_name, max_tokens=220)
            finally:
                await client.close()

        text = asyncio.run(_run())
        if not text:
            return None, f"LLM '{model_name}' returned an empty response; fell back to Algo PAC engine."
        return text[:600], f"LLM '{model_name}' used."
    except LLMConfigurationError as exc:
        return None, f"LLM '{model_name}' unavailable ({exc}); fell back to Algo PAC engine."
    except Exception as exc:  # noqa: BLE001 - any network/provider failure must degrade gracefully
        return None, f"LLM '{model_name}' unreachable or errored ({type(exc).__name__}); fell back to Algo PAC engine."


@app.post("/api/quant/analyze")
def quant_analyze_endpoint(
    payload: dict[str, Any],
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    """Analyze the active chart using PAC structure + v9 skill swarm and optionally execute paper trade."""
    from .patterns import build_pac_drawings, detect_market_structure
    from .sizing import compute_position_size, realized_bar_vol_pct
    from .skills import evaluate_skill, load_skill_specs

    body = payload or {}
    symbol = str(body.get("symbol") or "BTCUSDT").strip().upper()
    interval = str(body.get("interval") or "5m")
    prompt = str(body.get("prompt") or "Analyze my chart using ICT concepts and draw me a trade idea").strip()
    model = str(body.get("model") or "auto").strip()
    reasoning_level = str(body.get("reasoning_level") or "medium").lower()
    if reasoning_level not in ("low", "medium", "high"):
        reasoning_level = "medium"
    fast = bool(body.get("fast", False))
    auto_execute = bool(body.get("auto_execute", False))
    limit = max(40, min(int(body.get("limit", 200)), 500))
    source = str(body.get("source") or "auto").strip().lower() or "auto"
    focus = _detect_quant_focus(prompt)

    candles, used_source = _load_candles(symbol, interval, limit, source)
    if len(candles) < 25:
        raise HTTPException(status_code=400, detail="Insufficient candle history for Quant analysis (need >= 25).")

    idx = len(candles) - 1
    last_bar = candles[idx]
    entry_price = float(last_bar.close)
    structure = detect_market_structure(candles, idx, lookback=min(120, len(candles)))
    atr = max(float(structure.get("atr14", 0.0)), entry_price * 0.002)
    drawings = build_pac_drawings(structure, int(last_bar.open_time), atr=atr)

    # Evaluate enabled skill packs strictly causally (v9 5-factor confluence + >= 1.5R net RR)
    cfg = config_store.load_raw()
    fee_bps = float(cfg.get("default_fee_bps", 10.0))
    slippage_bps = float(cfg.get("default_slippage_bps", 5.0))
    enabled_ids = set(skill_registry.enabled_ids())
    specs = load_skill_specs()
    signals = []
    for sid, spec in specs.items():
        if sid not in enabled_ids:
            continue
        sig = evaluate_skill(
            spec,
            candles,
            idx,
            exec_interval=interval,
            fee_bps=fee_bps,
            slippage_bps=slippage_bps,
        )
        signals.append(sig)

    active_signals = [s for s in signals if s.direction in ("long", "short")]
    best_sig = None
    if active_signals:
        active_signals.sort(
            key=lambda s: (
                1 if (s.confluence and s.confluence.passed) else 0,
                float(s.confluence.score if s.confluence else 0.0),
                float(s.confluence.net_rr if s.confluence else 0.0),
            ),
            reverse=True,
        )
        best_sig = active_signals[0]

    pd_info = structure.get("premium_discount") or {}
    trend = str(structure.get("trend") or "neutral")
    pd_zone = str(pd_info.get("zone") or "equilibrium")
    kl = structure.get("key_levels") or {}
    sr_clusters = structure.get("sr_clusters") or []
    squeeze_info = structure.get("volatility_squeeze") or {}
    volume_ratio = float(structure.get("volume_ratio") or 1.0)
    cost_pct = (fee_bps + slippage_bps) * 2.0 / 10_000.0

    # Focus-specific markup so prompt chips visibly change what gets analyzed/drawn.
    if focus == "sr":
        for lv in sr_clusters[:4]:
            lv_price = float(lv.get("price", 0.0))
            if lv_price <= 0:
                continue
            is_res = lv.get("kind") == "resistance"
            drawings.append({
                "layer": "key_levels",
                "type": "level",
                "label": f"{'R' if is_res else 'S'} {lv_price:.2f}",
                "price": lv_price,
                "color": "#f59e0b" if is_res else "#38bdf8",
                "dashed": False,
            })
    elif focus == "breakout":
        prior = candles[max(0, idx - 20):idx]
        if prior:
            prior_high = max(c.high for c in prior)
            prior_low = min(c.low for c in prior)
            drawings.append({
                "layer": "key_levels", "type": "level", "label": "20-bar High", "price": round(prior_high, 6), "color": "#f59e0b",
            })
            drawings.append({
                "layer": "key_levels", "type": "level", "label": "20-bar Low", "price": round(prior_low, 6), "color": "#38bdf8",
            })

    # Build deterministic trade idea (either from best active skill, or PAC-derived idea marked gated if < threshold)
    if best_sig is not None:
        side = best_sig.direction
        stop_loss = float(best_sig.stop)
        take_profit = float(best_sig.target)
        conf_score = float(best_sig.confluence.score if best_sig.confluence else 0.0)
        net_rr = float(best_sig.confluence.net_rr if best_sig.confluence else 0.0)
        passed_gate = bool(best_sig.confluence and best_sig.confluence.passed and net_rr >= 1.5)
        gate_reasons = list(best_sig.confluence.rejection_reasons) if best_sig.confluence else []
        thesis = " ".join(best_sig.thesis_bullets[:2]) or f"{best_sig.skill_name} {side} setup on {symbol}."
        skill_id = best_sig.skill_id
    else:
        # Derive an illustrative PAC idea anchored to real structure, shaped by the requested focus.
        if focus == "breakout":
            prior = candles[max(0, idx - 20):idx]
            prior_high = max((c.high for c in prior), default=entry_price + atr)
            prior_low = min((c.low for c in prior), default=entry_price - atr)
            if entry_price > prior_high and volume_ratio >= 1.2:
                side = "long"
            elif entry_price < prior_low and volume_ratio >= 1.2:
                side = "short"
            else:
                side = "long" if (trend == "bullish" or pd_zone == "discount") else "short"
            thesis_extra = (
                f"Breakout focus: 20-bar range {prior_low:.2f}–{prior_high:.2f}, "
                f"volume ratio {volume_ratio:.2f} "
                f"({'expansion confirmed' if volume_ratio >= 1.2 else 'no volume expansion — waiting for confirmation'})."
            )
        elif focus == "sr":
            nearest_res = next((c for c in sr_clusters if c.get("kind") == "resistance"), None)
            nearest_sup = next((c for c in sr_clusters if c.get("kind") == "support"), None)
            side = "long" if (nearest_sup and (entry_price - float(nearest_sup["price"])) <= (float(nearest_res["price"]) - entry_price if nearest_res else 10**18)) else "short"
            thesis_extra = (
                f"S/R focus: nearest support {nearest_sup['price'] if nearest_sup else 'n/a'}, "
                f"nearest resistance {nearest_res['price'] if nearest_res else 'n/a'}."
            )
        elif focus == "regime":
            side = "long" if trend == "bullish" else "short"
            thesis_extra = (
                f"Regime focus: trend {trend}, {pd_zone} zone, squeeze "
                f"{'active' if squeeze_info.get('in_squeeze') else 'inactive'} (ratio {squeeze_info.get('ratio')}), "
                f"VWAP z-score {structure.get('vwap_zscore')} — explaining context, not forcing a trade."
            )
        else:
            side = "long" if (trend == "bullish" or pd_zone == "discount") else "short"
            sweeps_l = structure.get("liquidity_sweeps") or []
            thesis_extra = (
                f"SMC focus: {len(structure.get('order_blocks', []))} OB(s), "
                f"{len(structure.get('fair_value_gaps', []))} FVG(s), "
                f"{len(sweeps_l)} recent sweep(s), OTE {structure.get('ote_fib', {}).get('fib_62')}–"
                f"{structure.get('ote_fib', {}).get('fib_79')}."
            )

        if side == "long":
            stop_loss = round(entry_price - 1.3 * atr, 6)
            take_profit = round(entry_price + 2.8 * atr, 6)
        else:
            stop_loss = round(entry_price + 1.3 * atr, 6)
            take_profit = round(entry_price - 2.8 * atr, 6)
        risk_dist = max(abs(entry_price - stop_loss), 1e-9)
        gross_rr = abs(take_profit - entry_price) / risk_dist
        net_rr = round(max(0.0, gross_rr - (cost_pct * entry_price) / risk_dist), 2)
        conf_score = 48.0
        passed_gate = False
        gate_reasons = ["No active skill pack fired with >= 1.5R net confluence — staying flat / proposal only."]
        thesis = (
            f"PAC structure is {trend} in {pd_zone} zone "
            f"(PDH {kl.get('pdh')}, PDL {kl.get('pdl')}). {thesis_extra} "
            f"Illustrative {side.upper()} idea only — not gated for execution."
        )
        skill_id = "pac_structure"

    # Fractional Kelly position sizing preview (v9 sizing API)
    snap = pro_broker.snapshot()
    equity = max(float(snap.get("equity", 10_000.0)), 100.0)
    bar_vol = realized_bar_vol_pct(candles, idx)
    stop_dist_pct = abs(entry_price - stop_loss) / max(entry_price, 1e-9)
    size_res = compute_position_size(
        equity=equity,
        entry_price=entry_price,
        stop_price=stop_loss,
        realized_vol_pct=bar_vol,
        posterior_win_rate=0.52,
        payoff_ratio=max(net_rr, 1.5),
        max_trade_risk_pct=2.0,
    )
    qty = round(max(float(size_res.get("qty", 0.0)), 0.0), 6)
    notional = round(qty * entry_price, 2)
    risk_usd = round(qty * abs(entry_price - stop_loss), 2)
    reward_usd = round(qty * abs(take_profit - entry_price), 2)
    rr_ratio = round(abs(take_profit - entry_price) / max(abs(entry_price - stop_loss), 1e-9), 2)
    move_pct = round(((take_profit - entry_price) / max(entry_price, 1e-9)) * 100.0, 2)

    # Append R:R trade box drawing primitive
    drawings.append({
        "layer": "trade_box",
        "type": "trade_box",
        "label": f"{side.upper()} · R:R {rr_ratio:.2f}",
        "side": side,
        "entry": round(entry_price, 6),
        "stop": round(stop_loss, 6),
        "target": round(take_profit, 6),
        "rr": rr_ratio,
        "move_pct": move_pct,
        "t1": int(candles[max(0, idx - 14)].open_time),
        "t2": int(last_bar.open_time),
    })

    # Automated Risk Protections + emergency kill switch (v9 API)
    now_ms = int(time.time() * 1000)
    prot_status = risk_guard.protections.check(symbol, now_ms=now_ms)
    if risk_guard.emergency_paused:
        passed_gate = False
        gate_reasons.append("Emergency kill switch is active.")
    if prot_status.get("blocked"):
        passed_gate = False
        gate_reasons.append(str(prot_status.get("reason") or "Automated risk protection active."))

    proposal = {
        "id": f"prop-{symbol}-{now_ms}",
        "symbol": symbol,
        "interval": interval,
        "side": side,
        "qty": qty,
        "notional_usd": notional,
        "entry": round(entry_price, 6),
        "stop_loss": round(stop_loss, 6),
        "take_profit": round(take_profit, 6),
        "rr_ratio": rr_ratio,
        "net_rr": round(net_rr, 2),
        "risk_usd": risk_usd,
        "reward_usd": reward_usd,
        "move_pct": move_pct,
        "confluence_score": round(conf_score, 1),
        "stop_dist_pct": round(stop_dist_pct * 100.0, 2),
        "passed_gate": passed_gate,
        "gate_reasons": gate_reasons,
        "thesis": thesis,
        "skill_id": skill_id,
        "created_at_ms": now_ms,
        "expires_at_ms": now_ms + 180_000,  # 3-minute confirm card expiry
    }

    # Optional LLM narration over the computed PAC structure (model picker wiring)
    is_llm_model = model not in ("", "auto", "algo-swarm-pac")
    llm_commentary: str | None = None
    llm_notice = "Algo PAC engine (deterministic, no external LLM)."
    llm_used = False
    if is_llm_model:
        llm_commentary, llm_notice = _quant_llm_commentary(
            cfg, model, prompt, focus, symbol, interval, structure, proposal
        )
        llm_used = llm_commentary is not None
        if llm_used:
            proposal["thesis"] = f"{llm_commentary} | {proposal['thesis']}"

    auto_trade_result: dict[str, Any] | None = None
    if auto_execute:
        require_token(authorization)
        if risk_guard.emergency_paused:
            auto_trade_result = {"executed": False, "reason": "Emergency kill switch is active."}
        elif prot_status.get("blocked"):
            auto_trade_result = {"executed": False, "reason": str(prot_status.get("reason") or "Automated risk protection active.")}
        else:
            cur_ms = int(time.time() * 1000)
            with _QUANT_AUTO_LOCK:
                last_ms = _QUANT_AUTO_LAST_MS.get(symbol, 0)
                throttled = (cur_ms - last_ms) < _QUANT_AUTO_MIN_INTERVAL_MS
            existing = next((p for p in pro_broker.list_positions() if p["symbol"] == symbol), None)
            if throttled:
                auto_trade_result = {"executed": False, "reason": "Throttled: last auto paper trade was under 10s ago."}
            elif existing is not None:
                auto_trade_result = {"executed": False, "reason": f"Existing open paper position on {symbol}."}
            elif passed_gate and qty > 0:
                try:
                    res = pro_broker.place_order(
                        symbol=symbol,
                        side=side,
                        order_type="market",
                        qty=qty,
                        price=entry_price,
                        stop_loss=stop_loss,
                        take_profit=take_profit,
                        breakeven_r=1.0,
                        scale_out_r=1.35,
                        scale_out_fraction=0.45,
                        notes=f"quant_v10:{skill_id}",
                    )
                    with _QUANT_AUTO_LOCK:
                        _QUANT_AUTO_LAST_MS[symbol] = int(time.time() * 1000)
                    auto_trade_result = {"executed": True, "order": res}
                except (ValueError, RuntimeError) as exc:
                    auto_trade_result = {"executed": False, "reason": str(exc)}
            else:
                auto_trade_result = {
                    "executed": False,
                    "reason": gate_reasons[0] if gate_reasons else "Gated by v9/v10 confluence & risk checks.",
                }

    resolved_model = model if model and model != "auto" else "Algo Swarm (PAC + v9 Skills)"
    summary = (
        f"[{resolved_model} · {reasoning_level.title()}{' · Fast' if fast else ''}] "
        f"{symbol} {interval} is {trend} in {pd_zone} zone ({pd_info.get('position_pct', 50)}% of range). "
        f"Focus: {focus}. Marked {len(drawings)} real structure primitives (no guessed prices). "
        + (f"Proposing {side.upper()} {symbol} at {entry_price:.2f} (R:R {rr_ratio:.2f})." if passed_gate else "Staying flat — confirm card shown for review.")
        + ("" if not is_llm_model or llm_used else f" Notice: {llm_notice}")
    )

    return {
        "symbol": symbol,
        "interval": interval,
        "source": used_source,
        "prompt": prompt,
        "focus": focus,
        "model": resolved_model,
        "reasoning_level": reasoning_level,
        "fast": fast,
        "summary": summary,
        "drawings": drawings,
        "structure": structure,
        "proposal": proposal,
        "llm_used": llm_used,
        "llm_notice": llm_notice,
        "llm_commentary": llm_commentary,
        "auto_trade": auto_trade_result,
        "paper_only": True,
    }


@app.patch("/api/broker/positions/{symbol}")
def broker_update_position(
    symbol: str,
    payload: dict[str, Any],
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    """Update Entry/SL/TP on an active paper position (used by draggable chart lines)."""
    require_token(authorization)
    body = payload or {}
    sl = float(body["stop_loss"]) if body.get("stop_loss") is not None else None
    tp = float(body["take_profit"]) if body.get("take_profit") is not None else None
    entry = float(body["entry_price"]) if body.get("entry_price") is not None else None
    updated = pro_broker.update_position_levels(symbol, stop_loss=sl, take_profit=tp, entry_price=entry)
    if updated is None:
        raise HTTPException(status_code=404, detail="Open position not found")
    return {"position": updated, "snapshot": pro_broker.snapshot()}


@app.post("/api/broker/positions/{symbol}/reverse")
def broker_reverse_position(
    symbol: str,
    payload: dict[str, Any] | None = None,
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    """Close the active paper position and open the opposite side at current mark price."""
    require_token(authorization)
    if risk_guard.emergency_paused:
        raise HTTPException(status_code=423, detail="Emergency kill switch is active.")
    sym = symbol.strip().upper()
    existing = next((p for p in pro_broker.list_positions() if p["symbol"] == sym), None)
    if existing is None:
        raise HTTPException(status_code=404, detail="Open position not found")
    body = payload or {}
    mark = float(body["price"]) if body.get("price") is not None else float(existing.get("mark_price") or existing["entry_price"])
    qty = float(existing["qty"])
    new_side = "short" if existing["side"] == "long" else "long"
    closed = pro_broker.close_position(sym, price=mark, fraction=1.0, reason="reverse_close")
    opened = pro_broker.place_order(
        symbol=sym,
        side=new_side,
        order_type="market",
        qty=qty,
        price=mark,
        notes="manual_reverse",
    )
    return {"closed": closed, "opened": opened, "snapshot": pro_broker.snapshot()}


@app.get("/api/system/lan-info")
def system_lan_info() -> dict[str, Any]:
    """Detect local IPv4 LAN addresses for opt-in Mac LAN / iPhone Wi-Fi testing."""
    import socket

    ips: list[str] = []
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.connect(("8.8.8.8", 80))
            primary = s.getsockname()[0]
            if primary and not primary.startswith("127."):
                ips.append(primary)
        finally:
            s.close()
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = str(info[4][0])
            if ip and not ip.startswith("127.") and ip not in ips:
                ips.append(ip)
    except OSError:
        pass
    port = int(os.getenv("CHART_LAB_PORT", "8765"))
    host = os.getenv("CHART_LAB_HOST", "127.0.0.1")
    lan_enabled = host == "0.0.0.0"
    urls = [f"http://{ip}:{port}" for ip in ips]
    return {
        "host": host,
        "port": port,
        "lan_enabled": lan_enabled,
        "lan_ips": ips,
        "lan_urls": urls,
        "primary_url": urls[0] if urls else f"http://127.0.0.1:{port}",
    }


# Serve built frontend dist on the same port when present
if FRONTEND_DIST.exists() and (FRONTEND_DIST / "assets").exists():
    app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIST / "assets")), name="frontend-assets")


@app.get("/", include_in_schema=False)
def serve_frontend() -> Any:
    index_file = FRONTEND_DIST / "index.html"
    if index_file.exists():
        return FileResponse(str(index_file))
    return {"status": "ok", "message": "Frontend not built yet. Run: cd chart_agent_lab/frontend && npm run build"}
