"""Headless external-agent API for the chart lab."""
from __future__ import annotations

import math
import os
import secrets
import time
from typing import Any

from fastapi import APIRouter, Header, HTTPException

from .engine import Candle, synthetic_candles
from .orderflow import (
    LiveOrderflowCollector,
    compute_orderflow_at,
    estimate_orderbook_walls_from_candles,
)
from .patterns import analyze_bar

router = APIRouter(prefix="/api/agents", tags=["external-agents"])
_agents: dict[str, dict[str, Any]] = {}
_drawings: list[dict[str, Any]] = []
_trades: list[dict[str, Any]] = []
_active_candles: list[Candle] = []
_active_symbol: str = "BTCUSDT"
_last_prices_by_symbol: dict[str, float] = {}
_active_orderflow: LiveOrderflowCollector | None = None


def set_active_candles(candles: list[Candle], symbol: str | None = None) -> None:
    global _active_symbol
    _active_candles[:] = list(candles)
    if symbol:
        _active_symbol = str(symbol).upper()
    if _active_candles:
        _last_prices_by_symbol[_active_symbol] = float(_active_candles[-1].close)


def get_active_symbol() -> str:
    return _active_symbol


def get_last_prices_by_symbol() -> dict[str, float]:
    return dict(_last_prices_by_symbol)


def set_active_orderflow(collector: LiveOrderflowCollector | None) -> None:
    global _active_orderflow
    _active_orderflow = collector


def clear_active_orderflow(collector: LiveOrderflowCollector | None = None) -> None:
    global _active_orderflow
    if collector is None or _active_orderflow is collector:
        _active_orderflow = None


def _auth(authorization: str | None) -> None:
    expected = os.getenv("LAB_API_TOKEN")
    if expected and authorization != f"Bearer {expected}":
        raise HTTPException(status_code=401, detail="invalid LAB_API_TOKEN")


@router.post("/register")
def register(payload: dict[str, Any], authorization: str | None = Header(default=None)) -> dict[str, str]:
    _auth(authorization)
    name = str(payload.get("name", "agent")).strip() or "agent"
    agent_id = secrets.token_urlsafe(12)
    _agents[agent_id] = {
        "id": agent_id,
        "name": name,
        "persona": str(payload.get("persona", "external")),
        "color": str(payload.get("color", "#38bdf8")),
        "cursor": None,
        "connected_at": time.time(),
    }
    return {"agent_id": agent_id, "name": name}


@router.get("/state")
def state(authorization: str | None = Header(default=None)) -> dict[str, Any]:
    _auth(authorization)
    return {"agents": list(_agents.values()), "drawings": _drawings, "trades": _trades}


@router.get("/patterns")
def latest_patterns(htf_factor: int = 12, authorization: str | None = Header(default=None)) -> dict[str, Any]:
    _auth(authorization)
    candles = _active_candles if _active_candles else synthetic_candles(120)
    return analyze_bar(candles, len(candles) - 1, htf_factor=max(2, htf_factor))


@router.post("/patterns")
def query_patterns(payload: dict[str, Any], authorization: str | None = Header(default=None)) -> dict[str, Any]:
    _auth(authorization)
    raw = payload.get("candles")
    candles = [Candle(**row) for row in raw] if raw else (_active_candles or synthetic_candles(120))
    index = int(payload.get("index", len(candles) - 1))
    index = max(0, min(index, len(candles) - 1))
    htf_factor = max(2, int(payload.get("htf_factor", 12)))
    return analyze_bar(candles, index, htf_factor=htf_factor)


@router.get("/orderflow")
def get_orderflow_state(index: int | None = None, authorization: str | None = Header(default=None)) -> dict[str, Any]:
    """Headless agent tool: causal delta, CVD, divergence, imbalances, session POC/VAH/VAL."""
    _auth(authorization)
    candles = _active_candles if _active_candles else synthetic_candles(120)
    idx = len(candles) - 1 if index is None else max(0, min(index, len(candles) - 1))
    real_trades = _active_orderflow.trades_by_bar if _active_orderflow else None
    return compute_orderflow_at(candles, idx, real_trades_by_bar=real_trades)


@router.get("/orderbook-walls")
def get_orderbook_walls(index: int | None = None, authorization: str | None = Header(default=None)) -> dict[str, Any]:
    """Headless agent tool: top-20 bid/ask liquidity imbalance and nearest resting walls."""
    _auth(authorization)
    candles = _active_candles if _active_candles else synthetic_candles(120)
    if _active_orderflow and _active_orderflow.latest_book is not None and index is None:
        return _active_orderflow.orderbook_walls(candles)
    idx = len(candles) - 1 if index is None else max(0, min(index, len(candles) - 1))
    return estimate_orderbook_walls_from_candles(candles, idx)


def _agent(agent_id: str) -> dict[str, Any]:
    if agent_id not in _agents:
        raise HTTPException(status_code=404, detail="agent not registered")
    return _agents[agent_id]


@router.post("/{agent_id}/cursor")
def cursor(agent_id: str, payload: dict[str, Any], authorization: str | None = Header(default=None)) -> dict[str, Any]:
    _auth(authorization)
    agent = _agent(agent_id)
    raw_price = payload.get("price")
    try:
        price = float(raw_price)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail="cursor price must be a finite number") from exc
    if not math.isfinite(price):
        raise HTTPException(status_code=422, detail="cursor price must be finite")
    raw_action = payload.get("action", "active")
    raw_pattern = payload.get("pattern", "")
    action = raw_action[:40] if isinstance(raw_action, str) else "active"
    pattern = raw_pattern[:60] if isinstance(raw_pattern, str) else ""
    agent["cursor"] = {"price": price, "action": action, "pattern": pattern, "updated_at": time.time()}
    return agent


@router.post("/{agent_id}/drawings")
def drawing(agent_id: str, payload: dict[str, Any], authorization: str | None = Header(default=None)) -> dict[str, Any]:
    _auth(authorization)
    agent = _agent(agent_id)
    item = {**payload, "agent_id": agent_id, "agent": agent["name"]}
    _drawings.append(item)
    return item


@router.delete("/{agent_id}/drawings")
def clear_drawings(agent_id: str, authorization: str | None = Header(default=None)) -> dict[str, int]:
    _auth(authorization)
    _agent(agent_id)
    before = len(_drawings)
    _drawings[:] = [x for x in _drawings if x["agent_id"] != agent_id]
    return {"cleared": before - len(_drawings)}


@router.post("/{agent_id}/paper-trades")
def paper_trade(agent_id: str, payload: dict[str, Any], authorization: str | None = Header(default=None)) -> dict[str, Any]:
    _auth(authorization)
    agent = _agent(agent_id)
    item = {**payload, "agent_id": agent_id, "agent": agent["name"], "paper_only": True, "created_at": time.time()}
    _trades.append(item)
    return item
