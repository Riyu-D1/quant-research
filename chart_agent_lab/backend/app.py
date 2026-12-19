from __future__ import annotations

from typing import Any

import requests
from fastapi import FastAPI, WebSocket
from fastapi.middleware.cors import CORSMiddleware

from .engine import Candle, run_replay, synthetic_candles

app = FastAPI(title="Chart Agent Lab", version="0.1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def fetch_binance(symbol: str, interval: str, limit: int) -> list[Candle]:
    url = "https://api.binance.com/api/v3/klines"
    response = requests.get(url, params={"symbol": symbol, "interval": interval, "limit": min(limit, 1000)}, timeout=10)
    response.raise_for_status()
    return [Candle(int(row[0]), float(row[1]), float(row[2]), float(row[3]), float(row[4]), float(row[5])) for row in response.json()]


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "mode": "paper_only"}


@app.get("/api/replay/sample")
def sample_replay(symbol: str = "BTCUSDT", interval: str = "5m", limit: int = 240) -> dict[str, Any]:
    try:
        candles = fetch_binance(symbol, interval, limit)
        source = "binance"
    except requests.RequestException as exc:
        candles = synthetic_candles(limit)
        source = f"synthetic_fallback:{type(exc).__name__}"
    result = run_replay(candles)
    result["source"] = source
    result["symbol"] = symbol
    result["interval"] = interval
    return result


@app.post("/api/replay/run")
def replay_run(payload: dict[str, Any]) -> dict[str, Any]:
    candles = [Candle(**row) for row in payload.get("candles", [])] or synthetic_candles(int(payload.get("limit", 240)))
    return run_replay(candles, payload.get("agents"))


@app.websocket("/ws/live")
async def live_socket(websocket: WebSocket) -> None:
    await websocket.accept()
    await websocket.send_json({"event": "disabled_by_default", "message": "Live streaming is opt-in; replay mode is the default paper-safe demo."})
    await websocket.close()
