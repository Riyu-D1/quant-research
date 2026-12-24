"""Native local MCP server (JSON-RPC 2.0 over SSE + thin stdio bridge) for Chart Agent Lab v5."""
from __future__ import annotations

import asyncio
import json
import math
import os
import secrets
import sys
import time
from collections.abc import Callable
from typing import Any

import requests
from fastapi import APIRouter, Header, HTTPException, Query, Request
from fastapi.responses import StreamingResponse

from . import api as external_api
from .engine import Candle, synthetic_candles
from .memory import TradeMemory
from .mtf import get_higher_timeframe_context
from .orderflow import (
    compute_orderflow_at,
    estimate_orderbook_walls_from_candles,
)
from .patterns import analyze_bar, detect_htf_context
from .risk_guard import GlobalRiskGuard

MCP_PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "chart-agent-lab-mcp", "version": "10.0.0"}


def _tool_spec(name: str, description: str, properties: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    return {
        "name": name,
        "description": description,
        "inputSchema": {
            "type": "object",
            "properties": properties,
            "required": required or [],
        },
    }


MCP_TOOLS: list[dict[str, Any]] = [
    # Read tools
    _tool_spec(
        "get_candles",
        "Get recent causal OHLCV candles from the active chart (bars <= index).",
        {
            "limit": {"type": "integer", "default": 60, "description": "Number of recent candles to return (1..500)."},
            "index": {"type": "integer", "description": "Optional causal bar cutoff index."},
        },
    ),
    _tool_spec(
        "get_htf_context",
        "Get higher-timeframe trend, range position, and bias at the current bar.",
        {
            "htf_factor": {"type": "integer", "default": 12},
            "index": {"type": "integer"},
        },
    ),
    _tool_spec(
        "get_higher_timeframe_context",
        "Get strictly causal multi-timeframe confluence (closed HTF bars only: trend, swing S/R, HTF FVGs/order blocks, alignment score -1..+1).",
        {
            "exec_interval": {"type": "string", "default": "5m", "description": "Execution timeframe (e.g. 1m, 5m, 15m)."},
            "htf_intervals": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional list of higher timeframes (e.g. ['1h', '4h']).",
            },
            "index": {"type": "integer", "description": "Optional causal bar cutoff index."},
        },
    ),
    _tool_spec(
        "get_indicators",
        "Get causal technical indicators (EMA20/50, RSI14, ATR14, Bollinger Bands, VWAP) at current bar.",
        {"index": {"type": "integer"}},
    ),
    _tool_spec(
        "get_patterns",
        "Get causal SMC/price-action patterns, market structure, sweeps, FVGs, and regime at current bar.",
        {
            "htf_factor": {"type": "integer", "default": 12},
            "index": {"type": "integer"},
        },
    ),
    _tool_spec(
        "get_orderflow_state",
        "Get strictly causal delta, CVD, CVD divergence, footprint imbalances, and session POC/VAH/VAL.",
        {"index": {"type": "integer"}},
    ),
    _tool_spec(
        "get_orderbook_walls",
        "Get top-20 bid/ask liquidity imbalance ratio and nearest large resting bid/ask walls.",
        {"index": {"type": "integer"}},
    ),
    _tool_spec(
        "recall_memory",
        "Retrieve top-k similar past trade episodes and lessons from local SQLite memory.",
        {
            "agent": {"type": "string", "description": "Optional agent name filter."},
            "top_k": {"type": "integer", "default": 3},
        },
    ),
    _tool_spec(
        "get_swarm_status",
        "Get active swarm agents, consensus direction/conviction, and pause state.",
        {},
    ),
    _tool_spec(
        "get_account_state",
        "Get paper-only portfolio risk guard status, open paper positions, daily drawdown, and limits.",
        {},
    ),
    # Draw tools
    _tool_spec(
        "draw_level",
        "Draw a horizontal support/resistance/invalidation price level on the live chart.",
        {
            "price": {"type": "number"},
            "label": {"type": "string", "default": "level"},
            "agent": {"type": "string", "default": "mcp_agent"},
        },
        required=["price"],
    ),
    _tool_spec(
        "draw_zone",
        "Draw a shaded supply/demand/FVG/order-block zone between low and high prices.",
        {
            "low": {"type": "number"},
            "high": {"type": "number"},
            "label": {"type": "string", "default": "zone"},
            "agent": {"type": "string", "default": "mcp_agent"},
        },
        required=["low", "high"],
    ),
    _tool_spec(
        "draw_trendline",
        "Draw a trendline connecting two (time, price) anchor points.",
        {
            "t1": {"type": "integer"},
            "p1": {"type": "number"},
            "t2": {"type": "integer"},
            "p2": {"type": "number"},
            "label": {"type": "string", "default": "trend"},
            "agent": {"type": "string", "default": "mcp_agent"},
        },
        required=["p1", "p2"],
    ),
    _tool_spec(
        "draw_fib",
        "Draw a Fibonacci retracement overlay between p1 and p2.",
        {
            "p1": {"type": "number"},
            "p2": {"type": "number"},
            "t1": {"type": "integer"},
            "t2": {"type": "integer"},
            "agent": {"type": "string", "default": "mcp_agent"},
        },
        required=["p1", "p2"],
    ),
    _tool_spec(
        "draw_measure",
        "Draw a risk/reward measurement box between two points.",
        {
            "p1": {"type": "number"},
            "p2": {"type": "number"},
            "t1": {"type": "integer"},
            "t2": {"type": "integer"},
            "label": {"type": "string", "default": "RR"},
            "agent": {"type": "string", "default": "mcp_agent"},
        },
        required=["p1", "p2"],
    ),
    _tool_spec(
        "draw_note",
        "Place a short text annotation at a chart price/time coordinate.",
        {
            "price": {"type": "number"},
            "text": {"type": "string"},
            "time": {"type": "integer"},
            "agent": {"type": "string", "default": "mcp_agent"},
        },
        required=["price", "text"],
    ),
    _tool_spec(
        "move_cursor",
        "Move this MCP agent's live multiplayer cursor on the chart.",
        {
            "price": {"type": "number"},
            "action": {"type": "string", "default": "scanning"},
            "pattern": {"type": "string", "default": ""},
            "agent": {"type": "string", "default": "mcp_agent"},
        },
        required=["price"],
    ),
    _tool_spec(
        "clear_my_drawings",
        "Clear all chart drawings owned by the specified MCP agent.",
        {"agent": {"type": "string", "default": "mcp_agent"}},
    ),
    # Paper trade tools
    _tool_spec(
        "open_paper_trade",
        "Open a paper-only trade routed through the honest paper broker and global portfolio risk guard.",
        {
            "side": {"type": "string", "enum": ["long", "short"]},
            "size_pct": {"type": "number", "default": 0.2},
            "stop_loss": {"type": "number"},
            "take_profit": {"type": "number"},
            "reason": {"type": "string", "default": "mcp_signal"},
            "symbol": {
                "type": "string",
                "description": "Market symbol (defaults to the active chart symbol)",
            },
            "agent": {"type": "string", "default": "mcp_agent"},
        },
        required=["side"],
    ),
    _tool_spec(
        "close_paper_trade",
        "Close an open paper trade at current chart price with realistic fees and slippage.",
        {
            "position_id": {"type": "string", "description": "Position ID or agent name."},
            "reason": {"type": "string", "default": "mcp_close"},
            "agent": {"type": "string", "default": "mcp_agent"},
        },
    ),
    _tool_spec(
        "hold",
        "Explicitly record a HOLD decision with concise reasoning.",
        {
            "reason": {"type": "string", "default": "no_edge"},
            "agent": {"type": "string", "default": "mcp_agent"},
        },
    ),
    # v6 Custom indicator & strategy sandbox tools
    _tool_spec(
        "create_custom_indicator",
        "Validate and compute a custom causal indicator in the AST-validated Python DSL sandbox (returns plottable overlay/subpane series).",
        {
            "code": {"type": "string", "description": "Safe sandbox DSL script using whitelisted helpers (ema, sma, rsi, atr, vwap, bbands, crossover, crossunder, shift, rolling_max, rolling_min, plot)."},
            "agent": {"type": "string", "default": "mcp_agent"},
        },
        required=["code"],
    ),
    _tool_spec(
        "backtest_custom_strategy",
        "Run a 1-click purged walk-forward paper backtest for a custom AST-validated strategy script (1x & 2x cost stress, Buy-and-Hold, DSR, PASS/BORDERLINE/KILL badge).",
        {
            "code": {"type": "string", "description": "Safe sandbox DSL script defining long_entry / short_entry signals."},
            "name": {"type": "string", "default": "MCP Custom Strategy"},
            "n_splits": {"type": "integer", "default": 3},
            "agent": {"type": "string", "default": "mcp_agent"},
        },
        required=["code"],
    ),
    _tool_spec(
        "list_trading_skills",
        "List all pluggable Agent Trading Skill Packs with allowed regimes, exit templates, live/OOS expectancy, and Bayesian pruning status.",
        {},
    ),
    _tool_spec(
        "toggle_trading_skill",
        "Enable or disable a pluggable Agent Trading Skill Pack by id.",
        {
            "skill_id": {"type": "string", "description": "Skill pack id (e.g. liquidity_sweep_smc, vwap_mean_reversion)."},
            "enabled": {"type": "boolean", "description": "Optional explicit enabled flag; omit to toggle."},
        },
        required=["skill_id"],
    ),
]


class MCPChartServer:
    """Stateful MCP JSON-RPC 2.0 dispatcher bound to Chart Agent Lab's live chart & risk guard."""

    def __init__(
        self,
        *,
        get_risk_guard: Callable[[], GlobalRiskGuard],
        get_memory: Callable[[], TradeMemory],
        get_swarm_state: Callable[[], dict[str, Any]],
        get_fees: Callable[[], tuple[float, float]] | None = None,
        get_skill_registry: Callable[[], Any] | None = None,
    ) -> None:
        self._get_risk_guard = get_risk_guard
        self._get_memory = get_memory
        self._get_swarm_state = get_swarm_state
        self._get_fees = get_fees or (lambda: (10.0, 5.0))
        self._get_skill_registry = get_skill_registry
        self.sessions: dict[str, dict[str, Any]] = {}
        self.queues: dict[str, asyncio.Queue[str]] = {}
        self.recent_calls: list[dict[str, Any]] = []

    def _candles(self) -> list[Candle]:
        return external_api._active_candles if external_api._active_candles else synthetic_candles(120)

    def _ensure_external_agent(self, agent_name: str) -> str:
        clean = (agent_name or "mcp_agent").strip() or "mcp_agent"
        for aid, meta in external_api._agents.items():
            if meta.get("name") == clean:
                return aid
        aid = f"mcp-{clean}"
        external_api._agents[aid] = {
            "id": aid,
            "name": clean,
            "persona": "mcp_client",
            "color": "#a78bfa",
            "cursor": None,
            "connected_at": time.time(),
        }
        return aid

    def list_tools(self) -> list[dict[str, Any]]:
        return list(MCP_TOOLS)

    def status(self) -> dict[str, Any]:
        return {
            "protocol_version": MCP_PROTOCOL_VERSION,
            "server": SERVER_INFO,
            "tool_count": len(MCP_TOOLS),
            "active_sessions": [
                {
                    "session_id": sid,
                    "client_name": meta.get("client_name", "mcp-client"),
                    "connected_at": meta.get("connected_at"),
                    "calls": meta.get("calls", 0),
                }
                for sid, meta in self.sessions.items()
            ],
            "recent_calls": self.recent_calls[-15:],
        }

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None, session_id: str | None = None) -> dict[str, Any]:
        args = dict(arguments or {})
        candles = self._candles()
        raw_idx = args.get("index")
        idx = len(candles) - 1 if raw_idx is None else max(0, min(int(raw_idx), len(candles) - 1))
        last_c = candles[idx]
        fee_bps, slip_bps = self._get_fees()

        result: Any
        if name == "get_candles":
            limit = max(1, min(500, int(args.get("limit", 60))))
            window = candles[max(0, idx - limit + 1) : idx + 1]
            result = {
                "count": len(window),
                "latest_index": idx,
                "candles": [c.__dict__ for c in window],
            }
        elif name == "get_htf_context":
            htf_factor = max(2, int(args.get("htf_factor", 12)))
            result = detect_htf_context(candles[: idx + 1], factor=htf_factor)
        elif name == "get_higher_timeframe_context":
            exec_iv = str(args.get("exec_interval") or "5m")
            raw_tfs = args.get("htf_intervals")
            htf_tfs = [str(t) for t in raw_tfs] if isinstance(raw_tfs, list) and raw_tfs else None
            result = get_higher_timeframe_context(candles, idx, exec_interval=exec_iv, htf_intervals=htf_tfs)
        elif name == "get_indicators":
            result = analyze_bar(candles, idx).get("indicators", {})
        elif name == "get_patterns":
            htf_factor = max(2, int(args.get("htf_factor", 12)))
            result = analyze_bar(candles, idx, htf_factor=htf_factor)
        elif name == "get_orderflow_state":
            real_trades = external_api._active_orderflow.trades_by_bar if external_api._active_orderflow else None
            result = compute_orderflow_at(candles, idx, real_trades_by_bar=real_trades)
        elif name == "get_orderbook_walls":
            if external_api._active_orderflow and external_api._active_orderflow.latest_book is not None and raw_idx is None:
                result = external_api._active_orderflow.orderbook_walls(candles)
            else:
                result = estimate_orderbook_walls_from_candles(candles, idx)
        elif name == "recall_memory":
            mem = self._get_memory()
            agent_filter = args.get("agent")
            top_k = max(1, min(10, int(args.get("top_k", 3))))
            analysis = analyze_bar(candles, idx)
            regime = {
                "trend": 1.0 if analysis["structure"].get("trend") == "bullish" else -1.0,
                "rsi": float(analysis["indicators"].get("rsi14") or 50.0) / 100.0,
            }
            episodes = mem.retrieve(regime, agent=agent_filter, top_k=top_k)
            if not episodes:
                episodes = mem.episodes(agent=agent_filter, limit=top_k)
            result = {"count": len(episodes), "episodes": episodes}
        elif name == "get_swarm_status":
            result = self._get_swarm_state()
        elif name == "get_account_state":
            result = self._get_risk_guard().status()
        elif name in {"draw_level", "draw_zone", "draw_trendline", "draw_fib", "draw_measure", "draw_note"}:
            agent_name = str(args.get("agent") or "mcp_agent")
            aid = self._ensure_external_agent(agent_name)
            kind = name.removeprefix("draw_")
            payload = {k: v for k, v in args.items() if k != "agent"}
            payload.setdefault("time", last_c.open_time)
            if kind in {"trendline", "fib", "measure"}:
                payload.setdefault("t1", candles[max(0, idx - 10)].open_time)
                payload.setdefault("t2", last_c.open_time)
            item = {"kind": kind, **payload, "agent_id": aid, "agent": agent_name, "index": idx}
            external_api._drawings.append(item)
            result = {"drawn": True, "drawing": item}
        elif name == "move_cursor":
            agent_name = str(args.get("agent") or "mcp_agent")
            aid = self._ensure_external_agent(agent_name)
            price = float(args["price"])
            if not math.isfinite(price):
                raise ValueError("cursor price must be finite")
            external_api._agents[aid]["cursor"] = {
                "price": price,
                "time": last_c.open_time,
                "action": str(args.get("action", "scanning"))[:40],
                "pattern": str(args.get("pattern", ""))[:60],
                "updated_at": time.time(),
            }
            result = {"moved": True, "agent_id": aid, "cursor": external_api._agents[aid]["cursor"]}
        elif name == "clear_my_drawings":
            agent_name = str(args.get("agent") or "mcp_agent")
            aid = self._ensure_external_agent(agent_name)
            before = len(external_api._drawings)
            external_api._drawings[:] = [
                d for d in external_api._drawings if d.get("agent_id") != aid and d.get("agent") != agent_name
            ]
            result = {"cleared": before - len(external_api._drawings), "agent": agent_name}
        elif name == "open_paper_trade":
            agent_name = str(args.get("agent") or "mcp_agent")
            aid = self._ensure_external_agent(agent_name)
            rg = self._get_risk_guard()
            active_sym = external_api.get_active_symbol()
            req_sym = str(args.get("symbol") or active_sym).upper()
            prices = external_api.get_last_prices_by_symbol()
            fill_price = last_c.close if req_sym == active_sym else prices.get(req_sym)
            if fill_price is None or fill_price <= 0:
                raise ValueError(f"No active market price for {req_sym} (active chart is {active_sym})")
            pos = rg.open_position(
                agent=agent_name,
                side=str(args["side"]),
                market_price=fill_price,
                size_pct=float(args.get("size_pct", 0.2)),
                stop_loss=float(args["stop_loss"]) if args.get("stop_loss") is not None else None,
                take_profit=float(args["take_profit"]) if args.get("take_profit") is not None else None,
                reason=str(args.get("reason", "mcp_signal")),
                symbol=req_sym,
                fee_bps=fee_bps,
                slippage_bps=slip_bps,
            )
            external_api._trades.append({**pos, "agent_id": aid})
            result = {"opened": True, "position": pos}
        elif name == "close_paper_trade":
            agent_name = str(args.get("agent") or "mcp_agent")
            identifier = str(args.get("position_id") or agent_name)
            rg = self._get_risk_guard()
            target_pos = rg.open_positions.get(identifier) or next(
                (p for p in rg.open_positions.values() if p["agent"] == identifier),
                None,
            )
            if target_pos is None:
                result = {"closed": False, "detail": f"No open paper position found for '{identifier}'"}
            else:
                active_sym = external_api.get_active_symbol()
                pos_sym = str(target_pos.get("symbol", active_sym)).upper()
                prices = external_api.get_last_prices_by_symbol()
                exit_market_price = last_c.close if pos_sym == active_sym else prices.get(pos_sym)
                if exit_market_price is None or exit_market_price <= 0:
                    raise ValueError(
                        f"Cannot close {pos_sym} position using {active_sym} chart price; switch chart to {pos_sym}"
                    )
                closed = rg.close_position(
                    target_pos["position_id"],
                    exit_market_price,
                    reason=str(args.get("reason", "mcp_close")),
                    fee_bps=fee_bps,
                    slippage_bps=slip_bps,
                )
                result = {"closed": True, "position": closed}
        elif name == "hold":
            agent_name = str(args.get("agent") or "mcp_agent")
            self._ensure_external_agent(agent_name)
            result = {
                "action": "hold",
                "agent": agent_name,
                "reason": str(args.get("reason", "no_edge")),
                "price": last_c.close,
                "paper_only": True,
            }
        elif name == "create_custom_indicator":
            from .strategy_sandbox import execute_sandbox_script

            code = str(args.get("code") or "")
            out = execute_sandbox_script(code, candles)
            result = {
                "plots": out["plots"],
                "long_signals": sum(1 for x in out["long_entry"] if x),
                "short_signals": sum(1 for x in out["short_entry"] if x),
            }
        elif name == "backtest_custom_strategy":
            from .strategy_sandbox import backtest_custom_strategy as run_sandbox_bt

            code = str(args.get("code") or "")
            fee_bps, slippage_bps = self._get_fees()
            result = run_sandbox_bt(
                candles,
                code,
                name=str(args.get("name") or "MCP Custom Strategy"),
                fee_bps=fee_bps,
                slippage_bps=slippage_bps,
                n_splits=max(1, min(5, int(args.get("n_splits", 3)))),
            )
        elif name == "list_trading_skills":
            reg = self._get_skill_registry() if self._get_skill_registry else None
            result = {"skills": reg.list_skills() if reg else [], "paper_only": True}
        elif name == "toggle_trading_skill":
            reg = self._get_skill_registry() if self._get_skill_registry else None
            if reg is None:
                raise ValueError("Skill registry is not configured")
            sid = str(args.get("skill_id", "")).strip()
            en = args.get("enabled") if "enabled" in args else None
            result = {"skill": reg.toggle_skill(sid, enabled=en), "paper_only": True}
        else:
            raise KeyError(f"Unknown MCP tool: {name}")

        self.recent_calls.append({
            "ts": time.time(),
            "tool": name,
            "agent": str(args.get("agent", "mcp")),
            "session_id": session_id or "direct",
        })
        if len(self.recent_calls) > 60:
            self.recent_calls[:] = self.recent_calls[-60:]
        if session_id and session_id in self.sessions:
            self.sessions[session_id]["calls"] = int(self.sessions[session_id].get("calls", 0)) + 1

        return result

    def handle_jsonrpc(self, message: dict[str, Any], session_id: str | None = None) -> dict[str, Any] | None:
        req_id = message.get("id")
        method = str(message.get("method", ""))
        params = message.get("params") if isinstance(message.get("params"), dict) else {}

        if method == "notifications/initialized":
            return None

        if method == "initialize":
            client_info = params.get("clientInfo") if isinstance(params.get("clientInfo"), dict) else {}
            if session_id and session_id in self.sessions and client_info.get("name"):
                self.sessions[session_id]["client_name"] = str(client_info["name"])
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": SERVER_INFO,
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": self.list_tools()}}

        if method == "tools/call":
            tool_name = str(params.get("name", ""))
            tool_args = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
            try:
                out = self.call_tool(tool_name, tool_args, session_id=session_id)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(out, sort_keys=True)}],
                        "structuredContent": out,
                        "isError": False,
                    },
                }
            except KeyError as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": str(exc)},
                }
            except (PermissionError, ValueError) as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps({"error": str(exc)})}],
                        "isError": True,
                    },
                }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }


def _check_mcp_auth(authorization: str | None, query_token: str | None = None) -> None:
    expected = os.getenv("LAB_API_TOKEN", "").strip()
    if not expected:
        return
    if authorization == f"Bearer {expected}" or (query_token and query_token == expected):
        return
    raise HTTPException(status_code=401, detail="invalid LAB_API_TOKEN")


def create_mcp_router(server: MCPChartServer) -> APIRouter:
    router = APIRouter(prefix="/mcp", tags=["mcp"])

    @router.get("/tools")
    def mcp_tools(
        authorization: str | None = Header(default=None),
        token: str | None = Query(default=None),
    ) -> dict[str, Any]:
        _check_mcp_auth(authorization, token)
        tools = server.list_tools()
        return {
            "protocol_version": MCP_PROTOCOL_VERSION,
            "server": SERVER_INFO,
            "tool_count": len(tools),
            "tools": tools,
        }

    @router.get("/status")
    def mcp_status(
        authorization: str | None = Header(default=None),
        token: str | None = Query(default=None),
    ) -> dict[str, Any]:
        _check_mcp_auth(authorization, token)
        return server.status()

    @router.get("/sse")
    async def mcp_sse(
        request: Request,
        authorization: str | None = Header(default=None),
        token: str | None = Query(default=None),
    ) -> StreamingResponse:
        _check_mcp_auth(authorization, token)
        session_id = secrets.token_hex(8)
        queue: asyncio.Queue[str] = asyncio.Queue()
        server.sessions[session_id] = {
            "client_name": request.headers.get("user-agent", "mcp-sse-client")[:48],
            "connected_at": time.time(),
            "calls": 0,
        }
        server.queues[session_id] = queue
        msg_endpoint = f"/mcp/messages?session_id={session_id}"
        if token:
            msg_endpoint += f"&token={token}"

        async def event_stream():
            try:
                yield f"event: endpoint\ndata: {msg_endpoint}\n\n"
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        payload = await asyncio.wait_for(queue.get(), timeout=15.0)
                        yield f"event: message\ndata: {payload}\n\n"
                    except TimeoutError:
                        yield ": keepalive\n\n"
            finally:
                server.sessions.pop(session_id, None)
                server.queues.pop(session_id, None)

        return StreamingResponse(
            event_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
        )

    @router.post("/messages")
    async def mcp_messages(
        payload: dict[str, Any],
        session_id: str | None = Query(default=None),
        authorization: str | None = Header(default=None),
        token: str | None = Query(default=None),
    ) -> dict[str, Any]:
        _check_mcp_auth(authorization, token)
        resp = server.handle_jsonrpc(payload, session_id=session_id)
        if resp is None:
            return {"accepted": True}
        if session_id and session_id in server.queues:
            await server.queues[session_id].put(json.dumps(resp))
        return resp

    return router


def run_stdio_bridge(backend_url: str | None = None) -> None:
    """Thin stdio JSON-RPC 2.0 bridge for Cursor / Claude Desktop / Codex."""
    target_url = (backend_url or os.getenv("CHART_LAB_URL", "http://127.0.0.1:8765")).rstrip("/")
    token = os.getenv("LAB_API_TOKEN", "").strip()
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    local_fallback: MCPChartServer | None = None

    def get_local() -> MCPChartServer:
        nonlocal local_fallback
        if local_fallback is None:
            rg = GlobalRiskGuard(":memory:")
            mem = TradeMemory(":memory:")
            local_fallback = MCPChartServer(
                get_risk_guard=lambda: rg,
                get_memory=lambda: mem,
                get_swarm_state=lambda: {"agents": [], "paused": rg.emergency_paused},
            )
        return local_fallback

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            err = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}
            sys.stdout.write(json.dumps(err) + "\n")
            sys.stdout.flush()
            continue

        resp: dict[str, Any] | None = None
        try:
            r = requests.post(f"{target_url}/mcp/messages", json=msg, headers=headers, timeout=10)
            if r.status_code == 200:
                body = r.json()
                resp = None if body == {"accepted": True} else body
            else:
                resp = {
                    "jsonrpc": "2.0",
                    "id": msg.get("id"),
                    "error": {"code": -32000, "message": f"Backend HTTP {r.status_code}: {r.text[:160]}"},
                }
        except requests.RequestException:
            resp = get_local().handle_jsonrpc(msg)

        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    run_stdio_bridge()
