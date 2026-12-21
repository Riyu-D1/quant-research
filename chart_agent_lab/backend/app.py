"""FastAPI server for Chart Agent Lab v2: replay, real-time WS feed, headless API, and static UI."""
from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import requests
import websockets
from fastapi import FastAPI, Header, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from .api import _auth as require_token
from .api import router as agent_router
from .api import set_active_candles
from .config_store import ConfigStore, get_data_dir, get_db_path
from .engine import Candle, run_replay, synthetic_candles
from .export_dataset import export_jsonl
from .llm import LLMConfigurationError
from .memory import Episode, SelfHealingGuard, TradeMemory
from .swarm import SwarmManager

app = FastAPI(title="Chart Agent Lab", version="3.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.include_router(agent_router)
config_store = ConfigStore()
_initial_cfg = config_store.sync_from_disk()
swarm_manager = SwarmManager(concurrency=int(_initial_cfg.get("swarm_concurrency", 4)))
memory = TradeMemory(get_db_path())
guard = SelfHealingGuard()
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
        "version": "3.0.0",
        "paper_only": True,
        "data_dir": str(get_data_dir()),
        "swarm_agents": len(swarm_manager.agents),
    }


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


@app.get("/api/swarm/replay")
async def swarm_replay(
    symbol: str = "BTCUSDT",
    interval: str = "5m",
    limit: int = 240,
    source: str = "auto",
    fee_bps: float = 10.0,
    slippage_bps: float = 5.0,
    committee: bool = True,
) -> dict[str, Any]:
    candles, resolved_source = await asyncio.to_thread(_load_candles, symbol, interval, limit, source)
    set_active_candles(candles)
    result = await swarm_manager.run_swarm_async(
        candles,
        fee_bps=max(0.0, fee_bps),
        slippage_bps=max(0.0, slippage_bps),
        enable_committee=committee,
    )
    result["source"] = resolved_source
    result["symbol"] = symbol
    result["interval"] = interval
    return result


async def _build_live_agent_update(
    history: list[Candle],
    fee_bps: float,
    slippage_bps: float,
    committee: bool,
    use_swarm: bool = True,
) -> dict[str, Any]:
    if use_swarm and swarm_manager.agents:
        replay = await swarm_manager.run_swarm_async(
            history,
            fee_bps=fee_bps,
            slippage_bps=slippage_bps,
            enable_committee=committee,
            liquidate_open=False,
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
    set_active_candles(history)
    cursors = {
        name: (agent["cursors"][-1] if agent.get("cursors") else None)
        for name, agent in replay["agents"].items()
    }
    return {
        "agents": replay["agents"],
        "cursors": cursors,
        "patterns_feed": replay["patterns_feed"][-10:],
        "tool_calls": replay["tool_calls"][-15:],
        "committee_decisions": replay["committee_decisions"][-10:],
        "guard_events": replay["guard_events"][-10:],
        "swarm": replay.get("swarm") or swarm_manager.state(),
        "consensus": replay.get("consensus") or swarm_manager.last_consensus.to_dict(),
    }


@app.websocket("/ws/live")
async def live_socket(
    websocket: WebSocket,
    symbol: str = "BTCUSDT",
    interval: str = "5m",
    fee_bps: float = 10.0,
    slippage_bps: float = 5.0,
    committee: bool = True,
    swarm: bool = True,
) -> None:
    await websocket.accept()
    history, seed_source = await asyncio.to_thread(_load_candles, symbol, interval, 180, "auto")
    stream_url = f"wss://data-stream.binance.vision/ws/{symbol.lower()}@kline_{interval}"
    await websocket.send_json({
        "event": "connected",
        "source": seed_source,
        "stream_url": stream_url,
        "symbol": symbol,
        "interval": interval,
        "paper_only": True,
        "candles": [c.__dict__ for c in history],
        "snapshot": await _build_live_agent_update(history, fee_bps, slippage_bps, committee, use_swarm=swarm),
    })

    try:
        try:
            async with websockets.connect(stream_url, open_timeout=6, ping_interval=20) as upstream:
                while True:
                    raw = await asyncio.wait_for(upstream.recv(), timeout=30)
                    msg = json.loads(raw)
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
                    is_closed = bool(k.get("x"))
                    if not is_closed:
                        await websocket.send_json({
                            "event": "candle_tick",
                            "source": "binance_ws",
                            "is_closed": False,
                            "candle": candle.__dict__,
                        })
                    else:
                        if not history or history[-1].open_time != candle.open_time:
                            history.append(candle)
                        else:
                            history[-1] = candle
                        snapshot = await _build_live_agent_update(history, fee_bps, slippage_bps, committee, use_swarm=swarm)
                        await websocket.send_json({
                            "event": "closed_candle",
                            "source": "binance_ws",
                            "is_closed": True,
                            "candle": candle.__dict__,
                            "snapshot": snapshot,
                        })
        except (OSError, TimeoutError, websockets.WebSocketException):
            # Fallback to Binance Vision REST / Coinbase REST polling if upstream WS is blocked
            last_closed_time = history[-1].open_time if history else 0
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
                        snapshot = await _build_live_agent_update(history, fee_bps, slippage_bps, committee, use_swarm=swarm)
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


# Serve built frontend dist on the same port when present
if FRONTEND_DIST.exists() and (FRONTEND_DIST / "assets").exists():
    app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIST / "assets")), name="frontend-assets")


@app.get("/", include_in_schema=False)
def serve_frontend() -> Any:
    index_file = FRONTEND_DIST / "index.html"
    if index_file.exists():
        return FileResponse(str(index_file))
    return {"status": "ok", "message": "Frontend not built yet. Run: cd chart_agent_lab/frontend && npm run build"}
