"""Deterministic chart-agent replay engine with paper-only execution."""
from __future__ import annotations

import itertools
import json
import math
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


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
    opened_index: int = 0
    closed_index: int | None = None


class AuditLog:
    def __init__(self, path: str | Path = ":memory:") -> None:
        self.conn = sqlite3.connect(str(path))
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

    def queue_trade(self, side: str, size_pct: float, stop_loss: float | None, take_profit: float | None, reason: str) -> None:
        if self.position is None and side in {"long", "short"}:
            self.pending = {"side": side, "size_pct": max(0.0, min(1.0, size_pct)), "stop_loss": stop_loss, "take_profit": take_profit, "reason": reason}

    def queue_close(self, reason: str) -> None:
        if self.position is not None:
            self.pending = {"side": "close", "reason": reason}

    def _fill_price(self, price: float, side: str) -> float:
        return price * (1 + self.slippage_rate if side == "long" else 1 - self.slippage_rate)

    def process_bar(self, candle: Candle, index: int) -> None:
        if self.position is not None:
            p = self.position
            stop_hit = p.stop_loss is not None and ((p.side == "long" and candle.low <= p.stop_loss) or (p.side == "short" and candle.high >= p.stop_loss))
            take_hit = p.take_profit is not None and ((p.side == "long" and candle.high >= p.take_profit) or (p.side == "short" and candle.low <= p.take_profit))
            if stop_hit or take_hit:
                self._close(p.stop_loss if stop_hit else p.take_profit, index, "stop_loss" if stop_hit else "take_profit")
        if self.pending is not None:
            order = self.pending
            self.pending = None
            if order["side"] == "close" and self.position is not None:
                self._close(candle.open, index, order["reason"])
            elif self.position is None:
                entry = self._fill_price(candle.open, order["side"])
                notional = self.cash * order["size_pct"]
                fee = notional * self.fee_rate
                self.cash -= fee
                self.position = Trade(order["side"], order["size_pct"], entry, stop_loss=order["stop_loss"], take_profit=order["take_profit"], reason=order["reason"], fee=fee, opened_index=index)
        self.equity.append(self.mark_to_market(candle.close))

    def _close(self, price: float, index: int, reason: str) -> None:
        if self.position is None:
            return
        p = self.position
        exit_price = self._fill_price(price, "short" if p.side == "long" else "long")
        move = (exit_price / p.entry - 1) * (1 if p.side == "long" else -1)
        notional = self.cash * p.size_pct
        gross = notional * move
        fee = notional * self.fee_rate
        p.exit, p.closed_index, p.pnl, p.fee = exit_price, index, gross - fee, p.fee + fee
        p.reason = f"{p.reason}; close={reason}"
        self.cash += gross - fee
        self.trades.append(p)
        self.position = None

    def mark_to_market(self, price: float) -> float:
        if self.position is None:
            return self.cash
        move = (price / self.position.entry - 1) * (1 if self.position.side == "long" else -1)
        return self.cash + self.cash * self.position.size_pct * move

    def finalize(self, price: float, index: int) -> None:
        if self.position is not None:
            self._close(price, index, "end_of_run")
            self.equity.append(self.cash)

    def metrics(self, stress_multiplier: float = 1.0) -> dict[str, float]:
        values = self.equity or [self.initial_cash]
        returns = [(b / a - 1) * stress_multiplier for a, b in itertools.pairwise(values) if a]
        mean = sum(returns) / len(returns) if returns else 0.0
        variance = sum((x - mean) ** 2 for x in returns) / max(1, len(returns) - 1)
        sharpe = mean / math.sqrt(variance) * math.sqrt(252) if variance > 0 else 0.0
        peak = values[0]
        mdd = 0.0
        for value in values:
            peak = max(peak, value)
            mdd = min(mdd, value / peak - 1)
        wins = [t.pnl for t in self.trades if t.pnl is not None and t.pnl > 0]
        losses = [-t.pnl for t in self.trades if t.pnl is not None and t.pnl < 0]
        return {"net_return": values[-1] / self.initial_cash - 1, "net_sharpe": sharpe, "max_drawdown": mdd, "win_rate": len(wins) / len(self.trades) if self.trades else 0.0, "profit_factor": sum(wins) / sum(losses) if losses else float("inf"), "trade_count": len(self.trades), "fee_drag": sum(t.fee for t in self.trades)}


class AgentTools:
    def __init__(self, agent: str, candles: list[Candle], index: int, broker: PaperBroker, drawings: list[Drawing], audit: AuditLog) -> None:
        self.agent, self.candles, self.index, self.broker, self.drawings, self.audit = agent, candles, index, broker, drawings, audit

    def get_candles(self, limit: int = 100) -> list[Candle]:
        return self.candles[max(0, self.index - limit + 1): self.index + 1]

    def get_indicators(self) -> dict[str, float | None]:
        closes = [c.close for c in self.get_candles(60)]
        if not closes:
            return {"ema20": None, "ema50": None, "rsi14": None, "atr14": None, "vwap": None}
        def ema(period: int) -> float:
            alpha = 2 / (period + 1); value = closes[0]
            for close in closes[1:]: value = alpha * close + (1 - alpha) * value
            return value
        changes = [b - a for a, b in itertools.pairwise(closes)]
        gains = [max(0, x) for x in changes[-14:]]; losses = [max(0, -x) for x in changes[-14:]]
        avg_loss = sum(losses) / 14 if losses else 0
        rsi = 100 - 100 / (1 + (sum(gains) / 14) / avg_loss) if avg_loss else 100.0
        true_ranges = [c.high - c.low for c in self.get_candles(14)]
        return {"ema20": ema(20), "ema50": ema(50), "rsi14": rsi, "atr14": sum(true_ranges) / len(true_ranges), "vwap": sum(c.close * c.volume for c in self.get_candles(30)) / sum(c.volume for c in self.get_candles(30))}

    def measure_range(self, start_idx: int, end_idx: int) -> dict[str, float | int]:
        start_idx, end_idx = max(0, start_idx), min(self.index, end_idx)
        window = self.candles[start_idx:end_idx + 1]
        if not window: return {"pct_change": 0.0, "high": 0.0, "low": 0.0, "atr_multiple": 0.0, "bar_count": 0}
        start, end = window[0].close, window[-1].close
        atr = sum(c.high - c.low for c in window) / len(window)
        return {"pct_change": end / start - 1, "high": max(c.high for c in window), "low": min(c.low for c in window), "atr_multiple": (max(c.high for c in window) - min(c.low for c in window)) / atr if atr else 0.0, "bar_count": len(window)}

    def get_account_state(self) -> dict[str, Any]: return {"cash": self.broker.cash, "position": self.broker.position.side if self.broker.position else None}
    def draw_level(self, price: float, label: str) -> None: self.drawings.append(Drawing("level", {"price": price, "label": label}, self.agent, self.index))
    def draw_zone(self, low: float, high: float, label: str) -> None: self.drawings.append(Drawing("zone", {"low": low, "high": high, "label": label}, self.agent, self.index))
    def draw_measure(self, t1: int, p1: float, t2: int, p2: float, label: str) -> None: self.drawings.append(Drawing("measure", {"t1": t1, "p1": p1, "t2": t2, "p2": p2, "label": label}, self.agent, self.index))
    def clear_my_drawings(self) -> None: self.drawings[:] = [d for d in self.drawings if d.agent != self.agent]
    def open_paper_trade(self, side: str, size_pct: float, stop_loss: float | None, take_profit: float | None, reason: str) -> None: self.broker.queue_trade(side, size_pct, stop_loss, take_profit, reason); self.audit.add(self.agent, "trade_intent", {"side": side, "reason": reason})
    def close_paper_trade(self, reason: str) -> None: self.broker.queue_close(reason)
    def hold(self, reason: str) -> None: self.audit.add(self.agent, "hold", {"reason": reason})


def synthetic_candles(count: int = 240, start: float = 30_000.0) -> list[Candle]:
    candles = []
    for i in range(count):
        close = start * (1 + 0.0008 * i + 0.015 * math.sin(i / 9) + 0.006 * math.sin(i / 3.7))
        previous = candles[-1].close if candles else start
        candles.append(Candle(i * 300_000, previous, max(previous, close) * 1.002, min(previous, close) * 0.998, close, 100 + 10 * math.sin(i / 5)))
    return candles


def run_replay(candles: list[Candle], agent_names: list[str] | None = None, db_path: str | Path = ":memory:") -> dict[str, Any]:
    agent_names = agent_names or ["structure", "momentum", "mean_reversion"]
    result_agents = {}
    for name in agent_names:
        broker, drawings, audit = PaperBroker(), [], AuditLog(db_path)
        reasoning = []
        for index, candle in enumerate(candles):
            broker.process_bar(candle, index)
            tools = AgentTools(name, candles, index, broker, drawings, audit)
            ind = tools.get_indicators()
            if index < 50:
                tools.hold("warming up with causal history")
            elif name == "momentum" and ind["ema20"] and ind["ema50"] and ind["ema20"] > ind["ema50"] and broker.position is None:
                tools.draw_level(candle.close, "momentum entry"); tools.open_paper_trade("long", 0.5, candle.close * 0.985, candle.close * 1.03, "EMA20 above EMA50")
            elif name == "mean_reversion" and ind["rsi14"] is not None and ind["rsi14"] < 35 and broker.position is None:
                tools.draw_zone(candle.low, candle.close, "oversold zone"); tools.open_paper_trade("long", 0.5, candle.close * 0.98, candle.close * 1.02, "RSI14 oversold")
            elif name == "structure" and index % 40 == 0 and broker.position is None:
                tools.draw_level(candle.close, "structure checkpoint"); tools.hold("range structure is neutral")
            reasoning.append({"index": index, "agent": name, "message": "causal indicators inspected"})
        broker.finalize(candles[-1].close, len(candles) - 1)
        result_agents[name] = {"metrics": broker.metrics(), "stress_2x": broker.metrics(2.0), "trades": [t.__dict__ for t in broker.trades], "drawings": [d.__dict__ for d in drawings], "reasoning": reasoning[-20:]}
    return {"candles": [c.__dict__ for c in candles], "agents": result_agents}
