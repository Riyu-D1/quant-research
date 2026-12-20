from __future__ import annotations

import asyncio
import os
import time
from pathlib import Path
from typing import Any

import requests
from fastapi import FastAPI, Header, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from .api import router as agent_router
from .engine import Candle, run_replay, synthetic_candles
from .export_dataset import export_jsonl
from .memory import Episode, SelfHealingGuard, TradeMemory

app = FastAPI(title="Chart Agent Lab", version="0.1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.include_router(agent_router)
memory = TradeMemory()
guard = SelfHealingGuard()
EXPORT_DIR = Path(os.getenv("LAB_EXPORT_DIR", f"/tmp/chart_agent_lab_exports-{os.getuid()}"))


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
    granularity = {"1m": 60, "5m": 300, "15m": 900}[interval]
    product = symbol.replace("USDT", "-USD")
    response = requests.get(f"https://api.exchange.coinbase.com/products/{product}/candles", params={"granularity": granularity}, timeout=10)
    response.raise_for_status()
    rows = sorted(response.json(), key=lambda row: row[0])[-limit:]
    return [Candle(int(row[0]) * 1000, float(row[3]), float(row[2]), float(row[1]), float(row[4]), float(row[5])) for row in rows]


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "mode": "paper_only"}


@app.get("/api/replay/sample")
def sample_replay(symbol: str = "BTCUSDT", interval: str = "5m", limit: int = 240) -> dict[str, Any]:
    requested_limit = max(1, min(limit, 1000))
    fetch_limit = min(requested_limit + 1, 1000)
    try:
        candles = fetch_binance(symbol, interval, fetch_limit)
        source = "binance"
    except requests.RequestException:
        try:
            candles = fetch_coinbase(symbol, interval, fetch_limit)
            source = "coinbase_fallback"
        except requests.RequestException:
            candles = synthetic_candles(limit)
            source = "synthetic_demo"
    candles = closed_candles(candles, interval)[-requested_limit:]
    if not candles:
        raise HTTPException(status_code=503, detail="no closed candles available")
    result = run_replay(candles)
    result["source"] = source
    result["symbol"] = symbol
    result["interval"] = interval
    return result


@app.post("/api/replay/run")
def replay_run(payload: dict[str, Any]) -> dict[str, Any]:
    candles = [Candle(**row) for row in payload.get("candles", [])] or synthetic_candles(int(payload.get("limit", 240)))
    return run_replay(candles, payload.get("agents"))


@app.get("/api/memory")
def memory_state(agent: str | None = None, authorization: str | None = Header(default=None)) -> dict[str, Any]:
    require_sensitive_auth(authorization)
    return {"episodes": memory.episodes(agent), "guard": guard.status([])}


@app.post("/api/memory/episodes")
def memory_episode(payload: dict[str, Any], authorization: str | None = Header(default=None)) -> dict[str, str]:
    require_sensitive_auth(authorization)
    memory.add(Episode(agent=str(payload.get("agent", "external")), regime=payload.get("regime", {}), setup=str(payload.get("setup", "")), lesson=str(payload.get("lesson", "")), pnl_pct=float(payload.get("pnl_pct", 0)), r_multiple=float(payload.get("r_multiple", 0)), fee_drag=float(payload.get("fee_drag", 0)), created_at=time.time()))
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


@app.websocket("/ws/live")
async def live_socket(websocket: WebSocket, symbol: str = "BTCUSDT", interval: str = "5m") -> None:
    await websocket.accept()
    await websocket.send_json({"event": "connected", "source": "binance_vision", "paper_only": True})
    try:
        while True:
            try:
                candles = await asyncio.to_thread(fetch_binance, symbol, interval, 2)
                source = "binance_vision"
            except requests.RequestException:
                candles = await asyncio.to_thread(fetch_coinbase, symbol, interval, 2)
                source = "coinbase_fallback"
            candles = closed_candles(candles, interval)
            if candles:
                await websocket.send_json({"event": "closed_candle", "source": source, "candle": candles[-1].__dict__})
            await asyncio.sleep(5)
    except (WebSocketDisconnect, requests.RequestException):
        return
