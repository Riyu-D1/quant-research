"""Headless external-agent API for the chart lab."""
from __future__ import annotations

import os
import secrets
from typing import Any

from fastapi import APIRouter, Header, HTTPException

router = APIRouter(prefix="/api/agents", tags=["external-agents"])
_agents: dict[str, dict[str, Any]] = {}
_drawings: list[dict[str, Any]] = []
_trades: list[dict[str, Any]] = []


def _auth(authorization: str | None) -> None:
    expected = os.getenv("LAB_API_TOKEN")
    if expected and authorization != f"Bearer {expected}":
        raise HTTPException(status_code=401, detail="invalid LAB_API_TOKEN")


@router.post("/register")
def register(payload: dict[str, Any], authorization: str | None = Header(default=None)) -> dict[str, str]:
    _auth(authorization)
    name = str(payload.get("name", "agent")).strip() or "agent"
    agent_id = secrets.token_urlsafe(12)
    _agents[agent_id] = {"id": agent_id, "name": name, "persona": payload.get("persona", "external"), "cursor": None}
    return {"agent_id": agent_id, "name": name}


@router.get("/state")
def state(authorization: str | None = Header(default=None)) -> dict[str, Any]:
    _auth(authorization)
    return {"agents": list(_agents.values()), "drawings": _drawings, "trades": _trades}


def _agent(agent_id: str) -> dict[str, Any]:
    if agent_id not in _agents:
        raise HTTPException(status_code=404, detail="agent not registered")
    return _agents[agent_id]


@router.post("/{agent_id}/cursor")
def cursor(agent_id: str, payload: dict[str, Any], authorization: str | None = Header(default=None)) -> dict[str, Any]:
    _auth(authorization); agent = _agent(agent_id); agent["cursor"] = payload; return agent


@router.post("/{agent_id}/drawings")
def drawing(agent_id: str, payload: dict[str, Any], authorization: str | None = Header(default=None)) -> dict[str, Any]:
    _auth(authorization); _agent(agent_id); item = {**payload, "agent_id": agent_id}; _drawings.append(item); return item


@router.delete("/{agent_id}/drawings")
def clear_drawings(agent_id: str, authorization: str | None = Header(default=None)) -> dict[str, int]:
    _auth(authorization); _agent(agent_id); before = len(_drawings); _drawings[:] = [x for x in _drawings if x["agent_id"] != agent_id]; return {"cleared": before - len(_drawings)}


@router.post("/{agent_id}/paper-trades")
def paper_trade(agent_id: str, payload: dict[str, Any], authorization: str | None = Header(default=None)) -> dict[str, Any]:
    _auth(authorization); _agent(agent_id); item = {**payload, "agent_id": agent_id, "paper_only": True}; _trades.append(item); return item
