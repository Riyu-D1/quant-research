from __future__ import annotations

import asyncio
from typing import Any

import requests
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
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
    try:
        candles = fetch_binance(symbol, interval, limit)
        source = "binance"
    except requests.RequestException:
        try:
            candles = fetch_coinbase(symbol, interval, limit)
            source = "coinbase_fallback"
        except requests.RequestException:
            candles = synthetic_candles(limit)
            source = "synthetic_demo"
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
def memory_state(agent: str | None = None) -> dict[str, Any]:
    return {"episodes": memory.episodes(agent), "guard": guard.status([])}


@app.post("/api/memory/episodes")
def memory_episode(payload: dict[str, Any]) -> dict[str, str]:
    memory.add(Episode(agent=str(payload.get("agent", "external")), regime=payload.get("regime", {}), setup=str(payload.get("setup", "")), lesson=str(payload.get("lesson", "")), pnl_pct=float(payload.get("pnl_pct", 0)), r_multiple=float(payload.get("r_multiple", 0)), fee_drag=float(payload.get("fee_drag", 0)), created_at=__import__("time").time()))
    return {"status": "stored"}


@app.post("/api/dataset/export")
def dataset_export(payload: dict[str, Any]) -> dict[str, Any]:
    events = payload.get("events", [])
    output = payload.get("output", "/tmp/chart_agent_lab.jsonl")
    count = export_jsonl(events, output, payload.get("format", "sft"), bool(payload.get("profitable_only", False)))
    return {"output": output, "rows": count}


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
            if candles:
                await websocket.send_json({"event": "closed_candle", "source": source, "candle": candles[-1].__dict__})
            await asyncio.sleep(5)
    except (WebSocketDisconnect, requests.RequestException):
        return
