"""Deterministic & online-learning multi-agent chart replay engine with paper-only execution."""
from __future__ import annotations

import itertools
import json
import math
import sqlite3
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .learner import PatternRegimeLearner
from .llm import LLMConfigurationError, LLMSettings
from .memory import Episode, SelfHealingGuard, TradeMemory, build_deterministic_lesson
from .patterns import analyze_bar, detect_htf_context, detect_market_structure, regime_bucket


@dataclass(frozen=True)
class Candle:
    open_time: int
    open: float
    high: float
    low: float
    close: float
    volume: float


@dataclass
class Drawing:
    kind: str
    values: dict[str, Any]
    agent: str
    index: int
    time: int = 0


@dataclass
class Trade:
    side: str
    size_pct: float
    entry: float
    exit: float | None = None
    stop_loss: float | None = None
    take_profit: float | None = None
    reason: str = ""
    fee: float = 0.0
    pnl: float | None = None
    pnl_pct: float | None = None
    r_multiple: float | None = None
    opened_index: int = 0
    signal_index: int | None = None
    closed_index: int | None = None
    opened_time: int = 0
    closed_time: int | None = None
    patterns: list[str] = field(default_factory=list)
    regime_label: str = "unknown"
    regime_vector: dict[str, float] = field(default_factory=dict)
    drawings_summary: str = ""


class AuditLog:
    def __init__(self, path: str | Path = ":memory:") -> None:
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.conn.execute("CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY, ts TEXT, agent TEXT, event TEXT, payload TEXT)")
        self.conn.commit()

    def add(self, agent: str, event: str, payload: dict[str, Any]) -> None:
        self.conn.execute(
            "INSERT INTO events(ts, agent, event, payload) VALUES (?, ?, ?, ?)",
            (datetime.now(UTC).isoformat(), agent, event, json.dumps(payload, sort_keys=True)),
        )
        self.conn.commit()


class PaperBroker:
    def __init__(self, fee_bps: float = 10.0, slippage_bps: float = 5.0, initial_cash: float = 10_000.0) -> None:
        self.fee_rate = fee_bps / 10_000
        self.slippage_rate = slippage_bps / 10_000
        self.initial_cash = initial_cash
        self.cash = initial_cash
        self.position: Trade | None = None
        self.pending: dict[str, Any] | None = None
        self.trades: list[Trade] = []
        self.equity: list[float] = []
        self.trade_returns: list[float] = []

    def queue_trade(
        self,
        side: str,
        size_pct: float,
        stop_loss: float | None,
        take_profit: float | None,
        reason: str,
        patterns: list[str] | None = None,
        regime_label: str = "unknown",
        regime_vector: dict[str, float] | None = None,
        drawings_summary: str = "",
        signal_index: int | None = None,
    ) -> None:
        if self.position is None and side in {"long", "short"} and size_pct > 0:
            self.pending = {
                "side": side,
                "size_pct": max(0.0, min(1.0, size_pct)),
                "stop_loss": stop_loss,
                "take_profit": take_profit,
                "reason": reason,
                "patterns": list(patterns or []),
                "regime_label": regime_label,
                "regime_vector": dict(regime_vector or {}),
                "drawings_summary": drawings_summary,
                "signal_index": signal_index,
            }

    def queue_close(self, reason: str) -> None:
        if self.position is not None:
            self.pending = {"side": "close", "reason": reason}

    def _fill_price(self, price: float, side: str) -> float:
        return price * (1 + self.slippage_rate if side == "long" else 1 - self.slippage_rate)

    def _check_stops(self, candle: Candle, index: int) -> Trade | None:
        if self.position is None:
            return None
        p = self.position
        stop_hit = p.stop_loss is not None and (
            (p.side == "long" and candle.low <= p.stop_loss)
            or (p.side == "short" and candle.high >= p.stop_loss)
        )
        take_hit = p.take_profit is not None and (
            (p.side == "long" and candle.high >= p.take_profit)
            or (p.side == "short" and candle.low <= p.take_profit)
        )
        if stop_hit or take_hit:
            # Conservative tie-breaking: stop-loss fills first if both touch in same bar.
            # Gap-through stops fill at candle.open so a gap past the stop never books phantom profit.
            if stop_hit:
                stop_px = p.stop_loss  # type: ignore[assignment]
                fill_px = min(candle.open, stop_px) if p.side == "long" else max(candle.open, stop_px)
                return self._close(fill_px, index, "stop_loss", candle.open_time)
            tp_px = p.take_profit  # type: ignore[assignment]
            fill_px = max(candle.open, tp_px) if p.side == "long" else min(candle.open, tp_px)
            return self._close(fill_px, index, "take_profit", candle.open_time)
        return None

    def process_bar(self, candle: Candle, index: int) -> Trade | None:
        closed_trade: Trade | None = None
        if self.position is not None:
            closed_trade = self._check_stops(candle, index)
        if self.pending is not None:
            order = self.pending
            self.pending = None
            if order["side"] == "close" and self.position is not None:
                closed_trade = self._close(candle.open, index, order["reason"], candle.open_time)
            elif self.position is None and order["side"] in {"long", "short"}:
                entry = self._fill_price(candle.open, order["side"])
                notional = self.cash * order["size_pct"]
                fee = notional * self.fee_rate
                self.cash -= fee
                self.position = Trade(
                    side=order["side"],
                    size_pct=order["size_pct"],
                    entry=entry,
                    stop_loss=order["stop_loss"],
                    take_profit=order["take_profit"],
                    reason=order["reason"],
                    fee=fee,
                    opened_index=index,
                    signal_index=order.get("signal_index"),
                    opened_time=candle.open_time,
                    patterns=order.get("patterns", []),
                    regime_label=order.get("regime_label", "unknown"),
                    regime_vector=order.get("regime_vector", {}),
                    drawings_summary=order.get("drawings_summary", ""),
                )
                entry_bar_exit = self._check_stops(candle, index)
                if entry_bar_exit is not None:
                    closed_trade = entry_bar_exit
        self.equity.append(self.mark_to_market(candle.close))
        return closed_trade

    def _close(self, price: float, index: int, reason: str, closed_time: int = 0) -> Trade | None:
        if self.position is None:
            return None
        p = self.position
        equity_before = max(self.cash, 1e-9)
        exit_price = self._fill_price(price, "short" if p.side == "long" else "long")
        move = (exit_price / p.entry - 1.0) * (1.0 if p.side == "long" else -1.0)
        notional = self.cash * p.size_pct
        gross = notional * move
        exit_fee = notional * self.fee_rate
        net_after_exit = gross - exit_fee
        total_pnl = net_after_exit - p.fee
        pnl_pct = total_pnl / equity_before
        risk_pct = abs(p.entry - p.stop_loss) / p.entry if p.stop_loss else 0.015
        risk_dollars = max(notional * max(risk_pct, 0.002), 1e-9)
        r_mult = total_pnl / risk_dollars

        p.exit = exit_price
        p.closed_index = index
        p.closed_time = closed_time
        p.pnl = total_pnl
        p.pnl_pct = pnl_pct
        p.r_multiple = r_mult
        p.fee = p.fee + exit_fee
        p.reason = f"{p.reason}; close={reason}"
        self.cash += net_after_exit
        self.trades.append(p)
        self.trade_returns.append(pnl_pct)
        self.position = None
        return p

    def mark_to_market(self, price: float) -> float:
        if self.position is None:
            return self.cash
        move = (price / self.position.entry - 1.0) * (1.0 if self.position.side == "long" else -1.0)
        return self.cash + self.cash * self.position.size_pct * move

    def finalize(self, price: float, index: int, closed_time: int = 0) -> Trade | None:
        if self.position is not None:
            closed = self._close(price, index, "end_of_run", closed_time)
            self.equity.append(self.cash)
            return closed
        return None

    def metrics(self, stress_multiplier: float = 1.0) -> dict[str, float | int | None]:
        values = self.equity or [self.initial_cash]
        raw_returns = [b / a - 1.0 for a, b in itertools.pairwise(values) if a]
        if stress_multiplier > 1.0 and self.trades:
            extra_cost = (stress_multiplier - 1.0) * (self.fee_rate + self.slippage_rate) * 2.0
            per_bar_drag = extra_cost * len(self.trades) / max(1, len(raw_returns))
            returns = [r - per_bar_drag for r in raw_returns]
        else:
            returns = raw_returns
        mean = sum(returns) / len(returns) if returns else 0.0
        variance = sum((x - mean) ** 2 for x in returns) / max(1, len(returns) - 1)
        sharpe = mean / math.sqrt(variance) * math.sqrt(252) if variance > 1e-18 else 0.0
        peak = values[0]
        mdd = 0.0
        for value in values:
            peak = max(peak, value)
            mdd = min(mdd, value / peak - 1.0)
        wins = [t.pnl for t in self.trades if t.pnl is not None and t.pnl > 0]
        losses = [-t.pnl for t in self.trades if t.pnl is not None and t.pnl < 0]
        pf: float | None = (sum(wins) / sum(losses)) if losses else (0.0 if not wins else None)
        return {
            "net_return": round(values[-1] / self.initial_cash - 1.0, 6),
            "net_sharpe": round(sharpe, 4),
            "max_drawdown": round(mdd, 6),
            "win_rate": round(len(wins) / len(self.trades), 4) if self.trades else 0.0,
            "profit_factor": round(pf, 4) if pf is not None else None,
            "trade_count": len(self.trades),
            "fee_drag": round(sum(t.fee for t in self.trades), 4),
        }


class AgentTools:
    def __init__(
        self,
        agent: str,
        candles: list[Candle],
        index: int,
        broker: PaperBroker,
        drawings: list[Drawing],
        audit: AuditLog,
        memory: TradeMemory | None = None,
    ) -> None:
        self.agent = agent
        self.candles = candles
        self.index = index
        self.broker = broker
        self.drawings = drawings
        self.audit = audit
        self.memory = memory
        self.tool_calls: list[dict[str, Any]] = []
        self._current_time = candles[index].open_time if 0 <= index < len(candles) else 0
        self._orderflow_collector: Any = None

    def get_orderflow_state(self) -> dict[str, Any]:
        """Causal orderflow state at current bar (delta, CVD, divergence, imbalances, session POC/VAH/VAL)."""
        from .orderflow import compute_orderflow_at

        self._log_tool("get_orderflow_state", {})
        real_trades = self._orderflow_collector.trades_by_bar if self._orderflow_collector else None
        return compute_orderflow_at(self.candles, self.index, real_trades_by_bar=real_trades)

    def get_orderbook_walls(self) -> dict[str, Any]:
        """Orderbook top-20 bid/ask liquidity imbalance and nearest resting walls."""
        from .orderflow import estimate_orderbook_walls_from_candles

        self._log_tool("get_orderbook_walls", {})
        if self._orderflow_collector is not None and getattr(self._orderflow_collector, "latest_book", None) is not None:
            return self._orderflow_collector.orderbook_walls(self.candles[: self.index + 1])
        return estimate_orderbook_walls_from_candles(self.candles, self.index)

    def _log_tool(self, name: str, args: dict[str, Any]) -> None:
        self.tool_calls.append({"bar_index": self.index, "time": self._current_time, "agent": self.agent, "tool": name, "args": args})

    def get_candles(self, limit: int = 100) -> list[Candle]:
        self._log_tool("get_candles", {"limit": limit})
        return self.candles[max(0, self.index - limit + 1) : self.index + 1]

    def get_htf_context(self, factor: int = 12) -> dict[str, Any]:
        self._log_tool("get_htf_context", {"factor": factor})
        return detect_htf_context(self.candles, self.index, factor=factor)

    def get_higher_timeframe_context(
        self,
        exec_interval: str = "5m",
        htf_intervals: list[str] | None = None,
    ) -> dict[str, Any]:
        from .mtf import get_higher_timeframe_context as _mtf_ctx

        self._log_tool(
            "get_higher_timeframe_context",
            {"exec_interval": exec_interval, "htf_intervals": htf_intervals},
        )
        return _mtf_ctx(self.candles, self.index, exec_interval=exec_interval, htf_intervals=htf_intervals)

    def get_patterns(self, htf_factor: int = 12) -> dict[str, Any]:
        self._log_tool("get_patterns", {"htf_factor": htf_factor})
        return analyze_bar(self.candles, self.index, htf_factor=htf_factor)

    def get_indicators(self) -> dict[str, float | None]:
        self._log_tool("get_indicators", {})
        window = self.candles[max(0, self.index - 219) : self.index + 1]
        closes = [c.close for c in window]
        if not closes:
            return {"ema20": None, "ema50": None, "ema200": None, "rsi14": None, "atr14": None, "vwap": None}

        def ema(period: int) -> float:
            alpha = 2.0 / (period + 1)
            value = closes[0]
            for close in closes[1:]:
                value = alpha * close + (1.0 - alpha) * value
            return value

        changes = [b - a for a, b in itertools.pairwise(closes)]
        gains = [max(0.0, x) for x in changes[-14:]]
        losses = [max(0.0, -x) for x in changes[-14:]]
        avg_loss = sum(losses) / 14.0 if losses else 0.0
        rsi = 100.0 - 100.0 / (1.0 + (sum(gains) / 14.0) / avg_loss) if avg_loss > 0 else 100.0
        recent_14 = window[-14:]
        true_ranges = [c.high - c.low for c in recent_14]
        recent = window[-30:]
        volume_total = sum(c.volume for c in recent)
        return {
            "ema20": ema(20),
            "ema50": ema(50),
            "ema200": ema(200),
            "rsi14": rsi,
            "atr14": sum(true_ranges) / len(true_ranges) if true_ranges else 0.0,
            "vwap": sum(c.close * c.volume for c in recent) / volume_total if volume_total else None,
            "volume_poc": max(recent, key=lambda c: c.volume).close if recent else None,
            "volume_vah": max(c.high for c in recent) if recent else None,
            "volume_val": min(c.low for c in recent) if recent else None,
        }

    def get_market_structure(self) -> dict[str, Any]:
        self._log_tool("get_market_structure", {})
        return detect_market_structure(self.candles, self.index)

    def recall_memory(self, query_regime: dict[str, float] | None = None) -> list[dict[str, Any]]:
        self._log_tool("recall_memory", {"regime": query_regime or {}})
        return self.memory.retrieve(query_regime or {"trend": 0.0, "volatility": 0.0, "rsi": 0.5}, self.agent) if self.memory else []

    def measure_range(self, start_idx: int, end_idx: int) -> dict[str, float | int]:
        self._log_tool("measure_range", {"start_idx": start_idx, "end_idx": end_idx})
        start_idx, end_idx = max(0, start_idx), min(self.index, end_idx)
        window = self.candles[start_idx : end_idx + 1]
        if not window:
            return {"pct_change": 0.0, "high": 0.0, "low": 0.0, "atr_multiple": 0.0, "bar_count": 0}
        start, end = window[0].close, window[-1].close
        atr = sum(c.high - c.low for c in window) / len(window)
        return {
            "pct_change": end / start - 1.0,
            "high": max(c.high for c in window),
            "low": min(c.low for c in window),
            "atr_multiple": (max(c.high for c in window) - min(c.low for c in window)) / atr if atr else 0.0,
            "bar_count": len(window),
        }

    def get_account_state(self) -> dict[str, Any]:
        return {"cash": self.broker.cash, "position": self.broker.position.side if self.broker.position else None}

    def draw_level(self, price: float, label: str) -> None:
        self._log_tool("draw_level", {"price": round(price, 4), "label": label})
        self.drawings.append(Drawing("level", {"price": round(price, 4), "label": label}, self.agent, self.index, self._current_time))

    def draw_zone(self, low: float, high: float, label: str, t1: int | None = None, t2: int | None = None) -> None:
        lo, hi = min(low, high), max(low, high)
        self._log_tool("draw_zone", {"low": round(lo, 4), "high": round(hi, 4), "label": label})
        self.drawings.append(
            Drawing(
                "zone",
                {"low": round(lo, 4), "high": round(hi, 4), "label": label, "t1": t1 or self._current_time, "t2": t2 or self._current_time},
                self.agent,
                self.index,
                self._current_time,
            )
        )

    def draw_measure(self, t1: int, p1: float, t2: int, p2: float, label: str) -> None:
        self._log_tool("draw_measure", {"t1": t1, "p1": round(p1, 4), "t2": t2, "p2": round(p2, 4), "label": label})
        self.drawings.append(Drawing("measure", {"t1": t1, "p1": round(p1, 4), "t2": t2, "p2": round(p2, 4), "label": label}, self.agent, self.index, self._current_time))

    def draw_trendline(self, t1: int, p1: float, t2: int, p2: float, label: str) -> None:
        self._log_tool("draw_trendline", {"t1": t1, "p1": round(p1, 4), "t2": t2, "p2": round(p2, 4), "label": label})
        self.drawings.append(Drawing("trendline", {"t1": t1, "p1": round(p1, 4), "t2": t2, "p2": round(p2, 4), "label": label}, self.agent, self.index, self._current_time))

    def draw_fib(self, t1: int, p1: float, t2: int, p2: float, label: str) -> None:
        self._log_tool("draw_fib", {"t1": t1, "p1": round(p1, 4), "t2": t2, "p2": round(p2, 4), "label": label})
        self.drawings.append(Drawing("fib", {"t1": t1, "p1": round(p1, 4), "t2": t2, "p2": round(p2, 4), "label": label}, self.agent, self.index, self._current_time))

    def draw_note(self, time_ms: int, price: float, text: str) -> None:
        self._log_tool("draw_note", {"time": time_ms, "price": round(price, 4), "text": text})
        self.drawings.append(Drawing("note", {"time": time_ms, "price": round(price, 4), "text": text}, self.agent, self.index, self._current_time))

    def clear_my_drawings(self) -> None:
        self.drawings[:] = [d for d in self.drawings if d.agent != self.agent]

    def open_paper_trade(
        self,
        side: str,
        size_pct: float,
        stop_loss: float | None,
        take_profit: float | None,
        reason: str,
        patterns: list[str] | None = None,
        regime_label: str = "unknown",
        regime_vector: dict[str, float] | None = None,
        drawings_summary: str = "",
    ) -> None:
        self._log_tool("open_paper_trade", {"side": side, "size_pct": round(size_pct, 3), "stop_loss": stop_loss, "take_profit": take_profit, "reason": reason})
        self.broker.queue_trade(
            side, size_pct, stop_loss, take_profit, reason, patterns, regime_label, regime_vector, drawings_summary, signal_index=self.index
        )
        self.audit.add(self.agent, "trade_intent", {"side": side, "size_pct": size_pct, "reason": reason, "patterns": patterns or []})

    def close_paper_trade(self, reason: str) -> None:
        self._log_tool("close_paper_trade", {"reason": reason})
        self.broker.queue_close(reason)

    def hold(self, reason: str) -> None:
        self.audit.add(self.agent, "hold", {"reason": reason})


def synthetic_candles(count: int = 240, start: float = 30_000.0) -> list[Candle]:
    candles = []
    for i in range(count):
        wave = 0.018 * math.sin(i / 8.5) + 0.008 * math.sin(i / 3.3) + 0.005 * math.cos(i / 17.0)
        close = start * (1.0 + 0.00055 * i + wave)
        previous = candles[-1].close if candles else start
        wick_up = 1.0035 if i % 7 == 0 else 1.0022
        wick_dn = 0.9965 if i % 11 == 0 else 0.9978
        vol = (100.0 + 18.0 * math.sin(i / 4.5)) * (2.2 if i % 13 == 0 else 1.0)
        candles.append(
            Candle(
                i * 300_000,
                round(previous, 2),
                round(max(previous, close) * wick_up, 2),
                round(min(previous, close) * wick_dn, 2),
                round(close, 2),
                round(max(10.0, vol), 2),
            )
        )
    return candles


def _record_post_trade(
    agent: str,
    closed: Trade,
    bar_index: int,
    learner: PatternRegimeLearner,
    memory: TradeMemory,
) -> dict[str, Any]:
    pnl_pct = float(closed.pnl_pct or 0.0)
    r_mult = float(closed.r_multiple or 0.0)
    close_reason = closed.reason.split("close=")[-1] if "close=" in closed.reason else ""
    lesson = build_deterministic_lesson(
        setup=closed.reason.split(";")[0],
        patterns=closed.patterns,
        pnl_pct=pnl_pct,
        r_multiple=r_mult,
        fee_drag=closed.fee,
        close_reason=close_reason,
    )
    learner.record_closed_trade(
        agent=agent,
        patterns=closed.patterns,
        regime=closed.regime_label,
        net_pnl_pct=pnl_pct,
        r_multiple=r_mult,
        fee_drag=closed.fee,
        bar_index=bar_index,
    )
    ep = Episode(
        agent=agent,
        regime=closed.regime_vector or {"trend": 0.0, "volatility": 0.0, "rsi": 0.5},
        setup=closed.reason.split(";")[0],
        lesson=lesson,
        pnl_pct=pnl_pct,
        r_multiple=r_mult,
        fee_drag=closed.fee,
        created_at=time.time(),
        patterns=closed.patterns,
        drawings_summary=closed.drawings_summary,
        reasoning=closed.reason,
        regime_label=closed.regime_label,
    )
    memory.add(ep)
    return {"agent": agent, "bar_index": bar_index, "lesson": lesson, "pnl_pct": round(pnl_pct, 5), "r_multiple": round(r_mult, 3)}


class RiskVetoCommittee:
    """Real 4th Risk/Veto Committee agent evaluating proposals with online expectancy & risk rules."""

    def __init__(self, max_exposure_pct: float = 0.65) -> None:
        self.max_exposure_pct = max_exposure_pct
        self.decisions: list[dict[str, Any]] = []

    def evaluate(
        self,
        proposals: list[dict[str, Any]],
        bar_index: int,
        bar_time: int,
        committee_broker: PaperBroker,
        committee_guard_state: dict[str, Any],
        learner: PatternRegimeLearner,
        agent_guard_states: dict[str, dict[str, Any]],
    ) -> dict[str, Any] | None:
        if not proposals:
            return None

        sides = {p["side"] for p in proposals}
        if len(sides) > 1:
            decision = {
                "bar_index": bar_index,
                "time": bar_time,
                "verdict": "veto",
                "reason": "conflicting directional proposals across agents on same bar",
                "proposals": [{"agent": p["agent"], "side": p["side"], "patterns": p["patterns"]} for p in proposals],
            }
            self.decisions.append(decision)
            return decision

        if committee_guard_state["paused"]:
            decision = {
                "bar_index": bar_index,
                "time": bar_time,
                "verdict": "veto",
                "reason": f"committee drift guard paused ({committee_guard_state['reason']})",
                "proposals": [{"agent": p["agent"], "side": p["side"]} for p in proposals],
            }
            self.decisions.append(decision)
            return decision

        if committee_broker.position is not None:
            decision = {
                "bar_index": bar_index,
                "time": bar_time,
                "verdict": "veto",
                "reason": f"max portfolio exposure reached (holding {committee_broker.position.side})",
                "proposals": [{"agent": p["agent"], "side": p["side"]} for p in proposals],
            }
            self.decisions.append(decision)
            return decision

        # Score each proposal against its proposing agent's online expectancy and drift guard
        viable: list[tuple[float, dict[str, Any], dict[str, Any]]] = []
        veto_reasons: list[str] = []
        for prop in proposals:
            proposer = prop["agent"]
            p_guard = agent_guard_states.get(proposer, {"paused": False, "size_multiplier": 1.0})
            if p_guard.get("paused"):
                veto_reasons.append(f"{proposer} paused by self-healing guard")
                continue
            score = learner.score_setup(proposer, prop["patterns"], prop["regime_label"])
            if score["samples"] >= 2 and score["expectancy_pct"] < -0.0025 and score["ewma_r"] < -0.35:
                veto_reasons.append(
                    f"{proposer} negative learned expectancy ({score['expectancy_pct'] * 100:.2f}%, {score['ewma_r']:.2f}R) on {prop['patterns'][:2]}"
                )
                continue
            viable.append((score["confidence"], prop, score))

        if not viable:
            decision = {
                "bar_index": bar_index,
                "time": bar_time,
                "verdict": "veto",
                "reason": "; ".join(veto_reasons) or "no proposal passed committee expectancy gate",
                "proposals": [{"agent": p["agent"], "side": p["side"]} for p in proposals],
            }
            self.decisions.append(decision)
            return decision

        viable.sort(key=lambda item: item[0], reverse=True)
        _, best, best_score = viable[0]
        consensus_boost = 1.2 if len(viable) >= 2 else 1.0
        guard_mult = float(committee_guard_state.get("size_multiplier", 1.0))
        sized = min(
            self.max_exposure_pct,
            max(0.15, best["size_pct"] * best_score["kelly_size_multiplier"] * consensus_boost * guard_mult),
        )
        all_patterns = list(dict.fromkeys([tag for _, p, _ in viable for tag in p["patterns"]]))
        decision = {
            "bar_index": bar_index,
            "time": bar_time,
            "verdict": "approve",
            "side": best["side"],
            "size_pct": round(sized, 4),
            "stop_loss": best["stop_loss"],
            "take_profit": best["take_profit"],
            "proposer": best["agent"],
            "consensus_count": len(viable),
            "patterns": all_patterns,
            "regime_label": best["regime_label"],
            "regime_vector": best["regime_vector"],
            "reason": (
                f"approved {best['agent']} {best['side']} (consensus={len(viable)}, "
                f"conf={best_score['confidence']:.2f}, size={sized * 100:.0f}%)"
            ),
        }
        self.decisions.append(decision)
        return decision


def _decide_persona_bar(
    name: str,
    candle: Candle,
    index: int,
    candles: list[Candle],
    tools: AgentTools,
    ind: dict[str, float | None],
    analysis: dict[str, Any],
    learner: PatternRegimeLearner,
    guard_state: dict[str, Any],
    recalled: list[dict[str, Any]],
    *,
    learner_agent: str | None = None,
    risk_scale: float = 1.0,
) -> tuple[dict[str, Any] | None, str, str]:
    """Run one causal decision step for a persona. Returns (proposal_or_none, action_label, reasoning_text)."""
    structure = analysis["structure"]
    htf = analysis["htf"]
    tags = analysis["pattern_tags"]
    reg_label = regime_bucket(structure, htf)
    atr = float(ind.get("atr14") or structure.get("atr14") or (candle.close * 0.008))
    atr = max(atr, candle.close * 0.002)
    ema20 = ind.get("ema20")
    ema50 = ind.get("ema50")
    rsi14 = ind.get("rsi14")
    vwap_z = float(structure.get("vwap_zscore", 0.0))
    regime_vec = {
        "trend": 1.0 if htf.get("trend") == "up" else (-1.0 if htf.get("trend") == "down" else 0.0),
        "volatility": round(atr / max(candle.close, 1e-9), 5),
        "rsi": round((rsi14 or 50.0) / 100.0, 4),
        "vwap_z": round(vwap_z, 3),
    }

    if index < 30:
        tools.hold("warming up causal history")
        return None, "warmup", "Warming up causal indicators and structure pivots."

    if guard_state["paused"]:
        tools.hold(f"paused by drift guard: {guard_state['reason']}")
        return None, "paused", f"Self-healing drift guard active: {guard_state['reason']}."

    setup_score = learner.score_setup(learner_agent or name, tags, reg_label)
    base_size = min(
        0.5,
        0.5 * setup_score["kelly_size_multiplier"] * float(guard_state["size_multiplier"]) * float(risk_scale),
    )
    mem_hint = f" Recalled {len(recalled)} episode(s)." if recalled else ""

    # Map fresh candlestick patterns to chart notes periodically
    if analysis["candlesticks"]:
        top_pat = analysis["candlesticks"][0]
        if index % 4 == 0 or top_pat["name"] in {"bullish_engulfing", "bearish_engulfing", "morning_star", "evening_star"}:
            tools.draw_note(candle.open_time, top_pat["price"], top_pat["name"].replace("_", " "))

    proposal: dict[str, Any] | None = None
    action = "scan"
    msg = f"Scanning {reg_label}; tags={tags[:3] or ['none']}.{mem_hint}"

    if name == "structure_smc":
        # Draw structure visuals: FVG, Order Blocks, Swing Trendlines, Fibs
        sw_h = structure.get("swing_highs", [])
        sw_l = structure.get("swing_lows", [])
        if index % 25 == 0 and len(sw_l) >= 2:
            tools.draw_trendline(sw_l[-2]["time"], sw_l[-2]["price"], sw_l[-1]["time"], sw_l[-1]["price"], "SMC swing support")
        if index % 30 == 0 and sw_l and sw_h:
            tools.draw_fib(sw_l[-1]["time"], sw_l[-1]["price"], sw_h[-1]["time"], sw_h[-1]["price"], "SMC fib leg")
        if structure.get("fair_value_gaps") and index % 15 == 0:
            fvg = structure["fair_value_gaps"][-1]
            tools.draw_zone(fvg["low"], fvg["high"], f"{fvg['direction']} FVG", fvg["time"], candle.open_time)
        if structure.get("order_blocks") and index % 20 == 0:
            ob = structure["order_blocks"][-1]
            tools.draw_zone(ob["low"], ob["high"], f"{ob['direction']} OB", ob["time"], candle.open_time)

        bull_struct = (
            structure.get("bos") == "bullish_bos"
            or structure.get("choch") == "bullish_choch"
            or any(sw["direction"] == "bullish" for sw in structure.get("liquidity_sweeps", []))
            or any(p["direction"] == "bullish" for p in analysis["candlesticks"])
        )
        bear_struct = (
            structure.get("bos") == "bearish_bos"
            or structure.get("choch") == "bearish_choch"
            or any(sw["direction"] == "bearish" for sw in structure.get("liquidity_sweeps", []))
            or any(p["direction"] == "bearish" for p in analysis["candlesticks"])
        )

        if tools.broker.position is None:
            if bull_struct and htf.get("trend") != "down":
                sl = round(candle.close - 1.8 * atr, 4)
                tp = round(candle.close + 3.0 * atr, 4)
                reason = f"SMC bullish structure ({', '.join(tags[:2]) or 'bos'})"
                tools.draw_level(sl, "SMC SL")
                tools.draw_level(tp, "SMC TP")
                tools.open_paper_trade("long", base_size, sl, tp, reason, tags, reg_label, regime_vec, f"SL={sl}, TP={tp}")
                proposal = {"agent": name, "side": "long", "size_pct": base_size, "stop_loss": sl, "take_profit": tp, "reason": reason, "patterns": tags, "regime_label": reg_label, "regime_vector": regime_vec}
                action = "long"
                msg = f"{reason}; conf={setup_score['confidence']:.2f}, size={base_size * 100:.0f}%.{mem_hint}"
            elif bear_struct and htf.get("trend") == "down":
                sl = round(candle.close + 1.8 * atr, 4)
                tp = round(candle.close - 3.0 * atr, 4)
                reason = f"SMC bearish structure ({', '.join(tags[:2]) or 'bos'})"
                tools.draw_level(sl, "SMC SL")
                tools.draw_level(tp, "SMC TP")
                tools.open_paper_trade("short", base_size, sl, tp, reason, tags, reg_label, regime_vec, f"SL={sl}, TP={tp}")
                proposal = {"agent": name, "side": "short", "size_pct": base_size, "stop_loss": sl, "take_profit": tp, "reason": reason, "patterns": tags, "regime_label": reg_label, "regime_vector": regime_vec}
                action = "short"
                msg = f"{reason}; conf={setup_score['confidence']:.2f}, size={base_size * 100:.0f}%.{mem_hint}"
            else:
                tools.hold("structure neutral")

    elif name == "orderflow_momentum":
        sq = structure.get("volatility_squeeze", {})
        vol_spike = structure.get("volume_spike")
        of_state = tools.get_orderflow_state() if index >= 10 else {}
        of_div = of_state.get("cvd_divergence")
        of_bull = of_div == "bullish_divergence" or int(of_state.get("stacked_buy_imbalances", 0)) >= 1
        of_bear = of_div == "bearish_divergence" or int(of_state.get("stacked_sell_imbalances", 0)) >= 1
        if index % 20 == 0 and index >= 20:
            prev_c = candles[index - 12]
            tools.draw_trendline(prev_c.open_time, prev_c.close, candle.open_time, candle.close, "Momentum slope")
        if tools.broker.position is None and ema20 is not None and ema50 is not None:
            bull_mom = (ema20 > ema50 and (vol_spike == "bullish_volume_spike" or sq.get("breakout") == "bullish" or "inside_bar_breakout_bull" in tags or of_bull or (rsi14 is not None and 52 <= rsi14 <= 68)))
            bear_mom = (ema20 < ema50 and (vol_spike == "bearish_volume_spike" or sq.get("breakout") == "bearish" or "inside_bar_breakout_bear" in tags or of_bear or (rsi14 is not None and 32 <= rsi14 <= 48)))
            if bull_mom:
                sl = round(candle.close - 1.6 * atr, 4)
                tp = round(candle.close + 2.8 * atr, 4)
                reason = f"Momentum breakout long (EMA20>EMA50, {', '.join(tags[:2]) or 'trend'})"
                tools.draw_level(candle.close, "Mom entry")
                if index >= 5:
                    tools.draw_measure(candles[index - 5].open_time, sl, candle.open_time, tp, "Mom RR 1.75")
                tools.open_paper_trade("long", base_size, sl, tp, reason, tags, reg_label, regime_vec, f"entry={candle.close}")
                proposal = {"agent": name, "side": "long", "size_pct": base_size, "stop_loss": sl, "take_profit": tp, "reason": reason, "patterns": tags, "regime_label": reg_label, "regime_vector": regime_vec}
                action = "long"
                msg = f"{reason}; conf={setup_score['confidence']:.2f}, size={base_size * 100:.0f}%.{mem_hint}"
            elif bear_mom:
                sl = round(candle.close + 1.6 * atr, 4)
                tp = round(candle.close - 2.8 * atr, 4)
                reason = f"Momentum breakdown short (EMA20<EMA50, {', '.join(tags[:2]) or 'trend'})"
                tools.draw_level(candle.close, "Mom short")
                if index >= 5:
                    tools.draw_measure(candles[index - 5].open_time, tp, candle.open_time, sl, "Mom Short RR")
                tools.open_paper_trade("short", base_size, sl, tp, reason, tags, reg_label, regime_vec, f"entry={candle.close}")
                proposal = {"agent": name, "side": "short", "size_pct": base_size, "stop_loss": sl, "take_profit": tp, "reason": reason, "patterns": tags, "regime_label": reg_label, "regime_vector": regime_vec}
                action = "short"
                msg = f"{reason}; conf={setup_score['confidence']:.2f}, size={base_size * 100:.0f}%.{mem_hint}"
            else:
                tools.hold("no momentum trigger")

    elif name == "mean_reversion_vol":
        vwap = float(structure.get("vwap") or candle.close)
        if index % 25 == 0:
            tools.draw_level(vwap, "MR VWAP")
        if tools.broker.position is None and rsi14 is not None:
            oversold = rsi14 < 38 or vwap_z <= -1.4 or any(p["name"] in {"hammer_pin_bar", "morning_star"} for p in analysis["candlesticks"])
            overbought = rsi14 > 66 or vwap_z >= 1.5 or any(p["name"] in {"shooting_star_pin_bar", "evening_star"} for p in analysis["candlesticks"])
            if oversold:
                sl = round(candle.close - 1.5 * atr, 4)
                tp = round(max(vwap, candle.close + 2.2 * atr), 4)
                reason = f"Mean-reversion long (RSI={rsi14:.1f}, VWAPz={vwap_z:.2f})"
                tools.draw_zone(candle.low, candle.close, "MR demand zone", candle.open_time, candle.open_time)
                tools.open_paper_trade("long", base_size, sl, tp, reason, tags, reg_label, regime_vec, f"VWAP={vwap:.2f}")
                proposal = {"agent": name, "side": "long", "size_pct": base_size, "stop_loss": sl, "take_profit": tp, "reason": reason, "patterns": tags, "regime_label": reg_label, "regime_vector": regime_vec}
                action = "long"
                msg = f"{reason}; conf={setup_score['confidence']:.2f}, size={base_size * 100:.0f}%.{mem_hint}"
            elif overbought:
                sl = round(candle.close + 1.5 * atr, 4)
                tp = round(min(vwap, candle.close - 2.2 * atr), 4)
                reason = f"Mean-reversion short (RSI={rsi14:.1f}, VWAPz={vwap_z:.2f})"
                tools.draw_zone(candle.close, candle.high, "MR supply zone", candle.open_time, candle.open_time)
                tools.open_paper_trade("short", base_size, sl, tp, reason, tags, reg_label, regime_vec, f"VWAP={vwap:.2f}")
                proposal = {"agent": name, "side": "short", "size_pct": base_size, "stop_loss": sl, "take_profit": tp, "reason": reason, "patterns": tags, "regime_label": reg_label, "regime_vector": regime_vec}
                action = "short"
                msg = f"{reason}; conf={setup_score['confidence']:.2f}, size={base_size * 100:.0f}%.{mem_hint}"
            else:
                tools.hold("within mean-reversion band")

    return proposal, action, msg


def _build_dataset_event(agent: str, closed: Trade) -> dict[str, Any]:
    obs_index = closed.signal_index if closed.signal_index is not None else closed.opened_index
    return {
        "observation": {
            "agent": agent,
            "bar_index": obs_index,
            "fill_index": closed.opened_index,
            "patterns": closed.patterns,
            "regime": closed.regime_label,
        },
        "action": {"side": closed.side, "size_pct": closed.size_pct, "reason": closed.reason.split(";")[0]},
        "outcome": round(float(closed.pnl_pct or 0.0), 6),
        "chosen": json.dumps({"side": closed.side, "reason": closed.reason.split(";")[0]}) if (closed.pnl_pct or 0) > 0 else json.dumps({"action": "hold", "reason": "avoid losing setup"}),
        "rejected": json.dumps({"action": "hold", "reason": "missed profitable setup"}) if (closed.pnl_pct or 0) > 0 else json.dumps({"side": closed.side, "reason": closed.reason.split(";")[0]}),
    }


def run_replay(
    candles: list[Candle],
    agent_names: list[str] | None = None,
    db_path: str | Path = ":memory:",
    fee_bps: float = 10.0,
    slippage_bps: float = 5.0,
    enable_committee: bool = True,
    mode: str = "mock",
    liquidate_open: bool = True,
) -> dict[str, Any]:
    if mode == "llm":
        LLMSettings().validate()
        raise LLMConfigurationError(
            "Batch replay does not run live LLM tool loops synchronously; use OpenAICompatibleClient.run_tool_loop or the headless external agent API (/api/agents/*) for LLM-driven trading."
        )

    agent_names = agent_names or ["structure_smc", "orderflow_momentum", "mean_reversion_vol"]
    memory = TradeMemory(db_path if str(db_path) != ":memory:" else ":memory:")
    learner = PatternRegimeLearner()
    guard = SelfHealingGuard()
    audit = AuditLog(db_path)

    brokers: dict[str, PaperBroker] = {name: PaperBroker(fee_bps=fee_bps, slippage_bps=slippage_bps) for name in agent_names}
    stress_brokers: dict[str, PaperBroker] = {name: PaperBroker(fee_bps=fee_bps * 2.0, slippage_bps=slippage_bps * 2.0) for name in agent_names}
    drawings_by_agent: dict[str, list[Drawing]] = {name: [] for name in agent_names}
    reasoning_by_agent: dict[str, list[dict[str, Any]]] = {name: [] for name in agent_names}
    cursors_by_agent: dict[str, list[dict[str, Any]]] = {name: [] for name in agent_names}
    tool_calls_feed: list[dict[str, Any]] = []
    reflections_feed: list[dict[str, Any]] = []
    pattern_events: list[dict[str, Any]] = []
    dataset_events: list[dict[str, Any]] = []

    committee = RiskVetoCommittee()
    committee_broker = PaperBroker(fee_bps=fee_bps, slippage_bps=slippage_bps)
    committee_stress = PaperBroker(fee_bps=fee_bps * 2.0, slippage_bps=slippage_bps * 2.0)
    committee_drawings: list[Drawing] = []
    committee_reasoning: list[dict[str, Any]] = []
    committee_cursors: list[dict[str, Any]] = []

    for index, candle in enumerate(candles):
        # 1. Process bar fills & stops for every agent and run online post-trade learning immediately
        for name in agent_names:
            closed = brokers[name].process_bar(candle, index)
            stress_brokers[name].process_bar(candle, index)
            if closed is not None:
                refl = _record_post_trade(name, closed, index, learner, memory)
                reflections_feed.append(refl)
                dataset_events.append(_build_dataset_event(name, closed))

        if enable_committee:
            c_closed = committee_broker.process_bar(candle, index)
            committee_stress.process_bar(candle, index)
            if c_closed is not None:
                refl = _record_post_trade("committee", c_closed, index, learner, memory)
                reflections_feed.append(refl)

        # 2. Causal bar analysis once per bar
        analysis = analyze_bar(candles, index)
        if analysis["pattern_tags"]:
            pattern_events.append({"bar_index": index, "time": candle.open_time, "price": candle.close, "tags": analysis["pattern_tags"]})

        # 3. Evaluate each persona strictly on history <= index
        bar_proposals: list[dict[str, Any]] = []
        agent_guard_states: dict[str, dict[str, Any]] = {}
        for name in agent_names:
            g_state = guard.status(brokers[name].trade_returns, agent=name, bar_index=index)
            agent_guard_states[name] = g_state
            tools = AgentTools(name, candles, index, brokers[name], drawings_by_agent[name], audit, memory)
            ind = tools.get_indicators()
            recalled = tools.recall_memory({
                "trend": 1.0 if candle.close >= candle.open else -1.0,
                "volatility": (candle.high - candle.low) / max(candle.close, 1e-9),
                "rsi": (ind.get("rsi14") or 50.0) / 100.0,
            })
            proposal, action, msg = _decide_persona_bar(
                name, candle, index, candles, tools, ind, analysis, learner, g_state, recalled
            )
            if proposal is not None:
                bar_proposals.append(proposal)
                stress_brokers[name].queue_trade(
                    proposal["side"],
                    proposal["size_pct"],
                    proposal["stop_loss"],
                    proposal["take_profit"],
                    proposal["reason"],
                )
            reasoning_by_agent[name].append({
                "index": index,
                "time": candle.open_time,
                "agent": name,
                "action": action,
                "patterns": analysis["pattern_tags"][:4],
                "recalled_count": len(recalled),
                "message": msg,
            })
            cursors_by_agent[name].append({
                "index": index,
                "time": candle.open_time,
                "price": round(candle.high if action == "short" else (candle.low if action == "long" else candle.close), 4),
                "action": action,
                "pattern": analysis["pattern_tags"][0] if analysis["pattern_tags"] else "",
            })
            tool_calls_feed.extend(tools.tool_calls[-4:])

        # 4. Evaluate real Risk/Veto Committee on bar proposals
        if enable_committee:
            c_guard = guard.status(committee_broker.trade_returns, agent="committee", bar_index=index)
            decision = committee.evaluate(bar_proposals, index, candle.open_time, committee_broker, c_guard, learner, agent_guard_states)
            c_action = "watch"
            c_msg = "Monitoring proposals; no trade triggered."
            if decision is not None:
                if decision["verdict"] == "approve":
                    committee_broker.queue_trade(
                        decision["side"],
                        decision["size_pct"],
                        decision["stop_loss"],
                        decision["take_profit"],
                        decision["reason"],
                        decision["patterns"],
                        decision["regime_label"],
                        decision["regime_vector"],
                        f"committee:{decision['proposer']}",
                    )
                    committee_stress.queue_trade(
                        decision["side"],
                        decision["size_pct"],
                        decision["stop_loss"],
                        decision["take_profit"],
                        decision["reason"],
                    )
                    committee_drawings.append(
                        Drawing("level", {"price": round(candle.close, 4), "label": f"Committee {decision['side']}"}, "committee", index, candle.open_time)
                    )
                    committee_drawings.append(
                        Drawing("note", {"time": candle.open_time, "price": round(candle.close, 4), "text": f"OK {decision['side']} ({decision['proposer']})"}, "committee", index, candle.open_time)
                    )
                    c_action = f"approve_{decision['side']}"
                    c_msg = decision["reason"]
                else:
                    committee_drawings.append(
                        Drawing("note", {"time": candle.open_time, "price": round(candle.high, 4), "text": "VETO"}, "committee", index, candle.open_time)
                    )
                    c_action = "veto"
                    c_msg = f"VETO: {decision['reason']}"
            committee_reasoning.append({
                "index": index,
                "time": candle.open_time,
                "agent": "committee",
                "action": c_action,
                "patterns": analysis["pattern_tags"][:3],
                "message": c_msg,
            })
            committee_cursors.append({
                "index": index,
                "time": candle.open_time,
                "price": round(candle.close, 4),
                "action": c_action,
                "pattern": "VETO" if c_action == "veto" else (decision["proposer"] if decision else ""),
            })

    # Finalize open positions on last closed bar when running a closed replay
    last_candle = candles[-1]
    last_idx = len(candles) - 1
    result_agents: dict[str, Any] = {}
    for name in agent_names:
        closed = brokers[name].finalize(last_candle.close, last_idx, last_candle.open_time) if liquidate_open else None
        if liquidate_open:
            stress_brokers[name].finalize(last_candle.close, last_idx, last_candle.open_time)
        if closed is not None:
            reflections_feed.append(_record_post_trade(name, closed, last_idx, learner, memory))
            dataset_events.append(_build_dataset_event(name, closed))
        final_guard = guard.status(brokers[name].trade_returns, agent=name, bar_index=last_idx)
        result_agents[name] = {
            "metrics": brokers[name].metrics(),
            "stress_2x": stress_brokers[name].metrics(),
            "equity_curve": [round(v, 2) for v in brokers[name].equity],
            "trades": [t.__dict__ for t in brokers[name].trades],
            "drawings": [d.__dict__ for d in drawings_by_agent[name]],
            "cursors": cursors_by_agent[name],
            "reasoning": reasoning_by_agent[name],
            "memory": memory.episodes(name, limit=25),
            "learning": learner.learning_curve(name),
            "guard": final_guard,
        }

    if enable_committee:
        c_closed = committee_broker.finalize(last_candle.close, last_idx, last_candle.open_time) if liquidate_open else None
        if liquidate_open:
            committee_stress.finalize(last_candle.close, last_idx, last_candle.open_time)
        if c_closed is not None:
            reflections_feed.append(_record_post_trade("committee", c_closed, last_idx, learner, memory))
        c_guard_final = guard.status(committee_broker.trade_returns, agent="committee", bar_index=last_idx)
        result_agents["committee"] = {
            "metrics": committee_broker.metrics(),
            "stress_2x": committee_stress.metrics(),
            "equity_curve": [round(v, 2) for v in committee_broker.equity],
            "trades": [t.__dict__ for t in committee_broker.trades],
            "drawings": [d.__dict__ for d in committee_drawings],
            "cursors": committee_cursors,
            "reasoning": committee_reasoning,
            "memory": memory.episodes("committee", limit=25),
            "learning": learner.learning_curve("committee"),
            "guard": c_guard_final,
            "decisions": committee.decisions[-50:],
        }

    # Passive Buy-and-Hold baseline on the exact replay window
    closes = [c.close for c in candles]
    bh_equity = [round(10_000.0 * (c / closes[0]), 2) for c in closes] if closes else [10_000.0]
    baseline_returns = [b / a - 1.0 for a, b in itertools.pairwise(closes) if a]
    baseline_mean = sum(baseline_returns) / len(baseline_returns) if baseline_returns else 0.0
    baseline_var = sum((x - baseline_mean) ** 2 for x in baseline_returns) / max(1, len(baseline_returns) - 1)
    baseline_sharpe = baseline_mean / math.sqrt(baseline_var) * math.sqrt(252) if baseline_var > 1e-18 else 0.0
    baseline_peak, baseline_mdd = closes[0], 0.0
    for value in closes:
        baseline_peak = max(baseline_peak, value)
        baseline_mdd = min(baseline_mdd, value / baseline_peak - 1.0)
    result_agents["buy_and_hold"] = {
        "metrics": {
            "net_return": round(closes[-1] / closes[0] - 1.0, 6),
            "net_sharpe": round(baseline_sharpe, 4),
            "max_drawdown": round(baseline_mdd, 6),
            "win_rate": round(sum(x > 0 for x in baseline_returns) / len(baseline_returns), 4) if baseline_returns else 0.0,
            "profit_factor": None,
            "trade_count": 1,
            "fee_drag": 0.0,
        },
        "stress_2x": {"net_sharpe": round(baseline_sharpe, 4), "max_drawdown": round(baseline_mdd, 6), "net_return": round(closes[-1] / closes[0] - 1.0, 6)},
        "equity_curve": bh_equity,
        "trades": [],
        "drawings": [],
        "cursors": [],
        "reasoning": [{"index": last_idx, "time": last_candle.open_time, "agent": "buy_and_hold", "action": "hold", "message": "Passive Buy-and-Hold baseline on exact replay window."}],
        "memory": [],
        "learning": {"total_closed": 0, "early_expectancy_pct": 0.0, "recent_expectancy_pct": 0.0, "improvement_pct": 0.0, "rolling_sharpe": [], "cumulative_expectancy": [], "pattern_table": []},
        "guard": {"state": "active", "paused": False, "size_multiplier": 1.0, "drawdown": round(baseline_mdd, 5), "losing_streak": 0, "reason": None, "events": []},
    }

    from .orderflow import compute_orderflow_series, estimate_orderbook_walls_from_candles

    orderflow_series = compute_orderflow_series(candles)
    orderflow_series["orderbook"] = estimate_orderbook_walls_from_candles(candles, last_idx)

    return {
        "candles": [c.__dict__ for c in candles],
        "agents": result_agents,
        "patterns_feed": pattern_events[-60:],
        "tool_calls": tool_calls_feed[-80:],
        "reflections": reflections_feed[-40:],
        "committee_decisions": committee.decisions[-50:] if enable_committee else [],
        "guard_events": guard.events,
        "dataset_events": dataset_events,
        "orderflow": orderflow_series,
        "config": {"fee_bps": fee_bps, "slippage_bps": slippage_bps, "enable_committee": enable_committee, "mode": mode},
    }
