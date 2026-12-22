"""Global portfolio risk guard, emergency kill-switch, and causal Trade Autopsy snapshot builder."""
from __future__ import annotations

import json
import sqlite3
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .engine import AgentTools, AuditLog, Candle, PaperBroker
from .memory import TradeMemory
from .orderflow import (
    AggTrade,
    compute_orderflow_at,
    estimate_orderbook_walls_from_candles,
)
from .patterns import analyze_bar


class TradeProtections:
    """Freqtrade-style automated trading protections backed by SQLite.

    Enforces:
      - Stoploss Guard: global pause after `stoploss_limit` stops within `stoploss_window_min`
      - Max Drawdown Lock: global pause if rolling drawdown exceeds `max_drawdown_lock_pct`
      - Post-Exit Cooldown: per-symbol cooldown for `cooldown_min` after any exit
      - Losing-Symbol Lock: lock a symbol after `losing_streak_limit` consecutive losses
    """

    def __init__(
        self,
        conn: sqlite3.Connection,
        *,
        stoploss_limit: int = 3,
        stoploss_window_min: int = 60,
        stoploss_lock_min: int = 30,
        max_drawdown_lock_pct: float = 8.0,
        drawdown_lock_min: int = 60,
        cooldown_min: int = 5,
        losing_streak_limit: int = 2,
        losing_symbol_lock_min: int = 60,
    ) -> None:
        self.conn = conn
        self.stoploss_limit = int(stoploss_limit)
        self.stoploss_window_min = int(stoploss_window_min)
        self.stoploss_lock_min = int(stoploss_lock_min)
        self.max_drawdown_lock_pct = float(max_drawdown_lock_pct)
        self.drawdown_lock_min = int(drawdown_lock_min)
        self.cooldown_min = int(cooldown_min)
        self.losing_streak_limit = int(losing_streak_limit)
        self.losing_symbol_lock_min = int(losing_symbol_lock_min)
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS protection_outcomes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                symbol TEXT NOT NULL,
                net_pnl REAL NOT NULL,
                reason TEXT NOT NULL,
                ts_ms INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS protection_locks (
                scope TEXT PRIMARY KEY,
                lock_type TEXT NOT NULL,
                reason TEXT NOT NULL,
                until_ms INTEGER NOT NULL
            );
            """
        )
        self.conn.commit()

    def _set_lock(self, scope: str, lock_type: str, reason: str, until_ms: int) -> None:
        self.conn.execute(
            """INSERT INTO protection_locks(scope, lock_type, reason, until_ms)
               VALUES (?, ?, ?, ?)
               ON CONFLICT(scope) DO UPDATE SET
                   lock_type=excluded.lock_type,
                   reason=excluded.reason,
                   until_ms=MAX(protection_locks.until_ms, excluded.until_ms)""",
            (scope, lock_type, reason, int(until_ms)),
        )
        self.conn.commit()

    def record_trade_outcome(
        self,
        symbol: str,
        *,
        net_pnl: float,
        reason: str = "",
        ts_ms: int | None = None,
        initial_equity: float = 10_000.0,
    ) -> list[dict[str, Any]]:
        """Record a closed trade outcome and trigger any applicable protections."""
        sym = symbol.strip().upper()
        now_ms = int(ts_ms if ts_ms is not None else time.time() * 1000)
        self.conn.execute(
            "INSERT INTO protection_outcomes(symbol, net_pnl, reason, ts_ms) VALUES (?, ?, ?, ?)",
            (sym, float(net_pnl), str(reason), now_ms),
        )
        self.conn.commit()
        triggered: list[dict[str, Any]] = []

        # 1. Post-Exit Cooldown per symbol
        if self.cooldown_min > 0:
            until = now_ms + self.cooldown_min * 60_000
            msg = f"Post-exit cooldown on {sym} ({self.cooldown_min}m)"
            self._set_lock(f"symbol:{sym}:cooldown", "cooldown", msg, until)
            triggered.append({"lock_type": "cooldown", "scope": sym, "reason": msg, "until_ms": until})

        # 2. Stoploss Guard (global)
        if "stop" in reason.lower():
            win_start = now_ms - self.stoploss_window_min * 60_000
            row = self.conn.execute(
                """SELECT COUNT(*) FROM protection_outcomes
                   WHERE ts_ms >= ? AND LOWER(reason) LIKE '%stop%' AND net_pnl < 0""",
                (win_start,),
            ).fetchone()
            sl_count = int(row[0]) if row else 0
            if sl_count >= self.stoploss_limit:
                until = now_ms + self.stoploss_lock_min * 60_000
                msg = (
                    f"Stoploss Guard: {sl_count} stop-outs in {self.stoploss_window_min}m "
                    f"(paused {self.stoploss_lock_min}m)"
                )
                self._set_lock("global:stoploss_guard", "stoploss_guard", msg, until)
                triggered.append({"lock_type": "stoploss_guard", "scope": "global", "reason": msg, "until_ms": until})

        # 3. Losing-Symbol Lock (consecutive losses on same symbol)
        sym_rows = self.conn.execute(
            "SELECT net_pnl FROM protection_outcomes WHERE symbol = ? ORDER BY id DESC LIMIT ?",
            (sym, self.losing_streak_limit),
        ).fetchall()
        if len(sym_rows) >= self.losing_streak_limit and all(float(r[0]) < 0 for r in sym_rows):
            until = now_ms + self.losing_symbol_lock_min * 60_000
            msg = (
                f"Losing-Symbol Lock: {sym} had {self.losing_streak_limit} consecutive losses "
                f"(locked {self.losing_symbol_lock_min}m)"
            )
            self._set_lock(f"symbol:{sym}:losing", "losing_symbol", msg, until)
            triggered.append({"lock_type": "losing_symbol", "scope": sym, "reason": msg, "until_ms": until})

        # 4. Max Drawdown Lock (rolling equity curve peak-to-trough)
        if initial_equity > 0:
            all_rows = self.conn.execute(
                "SELECT net_pnl FROM protection_outcomes ORDER BY id ASC"
            ).fetchall()
            eq = float(initial_equity)
            peak = eq
            max_dd_pct = 0.0
            for r in all_rows:
                eq += float(r[0])
                peak = max(peak, eq)
                dd = ((peak - eq) / max(peak, 1e-9)) * 100.0
                max_dd_pct = max(max_dd_pct, dd)
            if max_dd_pct >= self.max_drawdown_lock_pct:
                until = now_ms + self.drawdown_lock_min * 60_000
                msg = (
                    f"Max Drawdown Lock: rolling drawdown {max_dd_pct:.1f}% >= "
                    f"{self.max_drawdown_lock_pct:.1f}% (paused {self.drawdown_lock_min}m)"
                )
                self._set_lock("global:max_drawdown", "max_drawdown", msg, until)
                triggered.append({"lock_type": "max_drawdown", "scope": "global", "reason": msg, "until_ms": until})

        return triggered

    def check(self, symbol: str | None = None, *, now_ms: int | None = None) -> dict[str, Any]:
        """Return whether trading is blocked globally or for `symbol` at `now_ms`."""
        cur_ms = int(now_ms if now_ms is not None else time.time() * 1000)
        rows = self.conn.execute(
            "SELECT scope, lock_type, reason, until_ms FROM protection_locks WHERE until_ms > ?",
            (cur_ms,),
        ).fetchall()
        sym = symbol.strip().upper() if symbol else None
        active: list[dict[str, Any]] = []
        for scope, lock_type, reason, until_ms in rows:
            if scope.startswith("global:") or (sym and scope.startswith(f"symbol:{sym}:")):
                active.append(
                    {
                        "scope": scope,
                        "lock_type": lock_type,
                        "reason": reason,
                        "until_ms": int(until_ms),
                        "remaining_sec": max(0, int((int(until_ms) - cur_ms) / 1000)),
                    }
                )
        return {
            "blocked": len(active) > 0,
            "reason": active[0]["reason"] if active else "",
            "active_locks": active,
        }

    def status(self, *, now_ms: int | None = None) -> dict[str, Any]:
        cur_ms = int(now_ms if now_ms is not None else time.time() * 1000)
        rows = self.conn.execute(
            "SELECT scope, lock_type, reason, until_ms FROM protection_locks WHERE until_ms > ? ORDER BY until_ms DESC",
            (cur_ms,),
        ).fetchall()
        active = [
            {
                "scope": r[0],
                "lock_type": r[1],
                "reason": r[2],
                "until_ms": int(r[3]),
                "remaining_sec": max(0, int((int(r[3]) - cur_ms) / 1000)),
            }
            for r in rows
        ]
        return {
            "blocked": any(a["scope"].startswith("global:") for a in active),
            "active_locks": active,
            "config": {
                "stoploss_limit": self.stoploss_limit,
                "stoploss_window_min": self.stoploss_window_min,
                "stoploss_lock_min": self.stoploss_lock_min,
                "max_drawdown_lock_pct": self.max_drawdown_lock_pct,
                "drawdown_lock_min": self.drawdown_lock_min,
                "cooldown_min": self.cooldown_min,
                "losing_streak_limit": self.losing_streak_limit,
                "losing_symbol_lock_min": self.losing_symbol_lock_min,
            },
        }

    def reset_locks(self) -> dict[str, Any]:
        self.conn.execute("DELETE FROM protection_locks")
        self.conn.commit()
        return self.status()


class GlobalRiskGuard:
    """Enforces portfolio-wide paper risk limits, Flatten-All kill-switch, and SQLite audit logging."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        max_daily_drawdown_pct: float = 5.0,
        max_concurrent_positions: int = 3,
        max_trade_risk_pct: float = 2.0,
        initial_equity: float = 10_000.0,
    ) -> None:
        self.db_path = str(db_path)
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.execute(
            """CREATE TABLE IF NOT EXISTS risk_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts TEXT NOT NULL,
                event_type TEXT NOT NULL,
                actor TEXT NOT NULL,
                details TEXT NOT NULL
            )"""
        )
        self.conn.commit()

        self.max_daily_drawdown_pct = float(max_daily_drawdown_pct)
        self.max_concurrent_positions = int(max_concurrent_positions)
        self.max_trade_risk_pct = float(max_trade_risk_pct)
        self.initial_equity = float(initial_equity)

        self.emergency_paused = False
        self.pause_reason = ""
        self.daily_realized_pnl = 0.0
        self.total_realized_pnl = 0.0
        self._pnl_day = datetime.now(UTC).date().isoformat()
        self.open_positions: dict[str, dict[str, Any]] = {}
        self.closed_positions: list[dict[str, Any]] = []
        self.protections = TradeProtections(self.conn)

    def _maybe_reset_daily_pnl(self, *, today: str | None = None) -> None:
        current_day = today or datetime.now(UTC).date().isoformat()
        if current_day != self._pnl_day:
            self._pnl_day = current_day
            self.daily_realized_pnl = 0.0

    def _log(self, event_type: str, actor: str, details: dict[str, Any]) -> None:
        self.conn.execute(
            "INSERT INTO risk_events(ts, event_type, actor, details) VALUES (?, ?, ?, ?)",
            (datetime.now(UTC).isoformat(), event_type, actor, json.dumps(details, sort_keys=True)),
        )
        self.conn.commit()

    def recent_events(self, limit: int = 25) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT id, ts, event_type, actor, details FROM risk_events ORDER BY id DESC LIMIT ?",
            (max(1, min(limit, 200)),),
        ).fetchall()
        return [
            {
                "id": r[0],
                "ts": r[1],
                "event_type": r[2],
                "actor": r[3],
                "details": json.loads(r[4]),
            }
            for r in rows
        ]

    @property
    def daily_drawdown_pct(self) -> float:
        self._maybe_reset_daily_pnl()
        if self.initial_equity <= 0:
            return 0.0
        return max(0.0, (-self.daily_realized_pnl / self.initial_equity) * 100.0)

    def update_limits(
        self,
        *,
        max_daily_drawdown_pct: float | None = None,
        max_concurrent_positions: int | None = None,
        max_trade_risk_pct: float | None = None,
        actor: str = "user",
    ) -> dict[str, Any]:
        if max_daily_drawdown_pct is not None:
            self.max_daily_drawdown_pct = max(0.5, min(50.0, float(max_daily_drawdown_pct)))
        if max_concurrent_positions is not None:
            self.max_concurrent_positions = max(1, min(20, int(max_concurrent_positions)))
        if max_trade_risk_pct is not None:
            self.max_trade_risk_pct = max(0.1, min(25.0, float(max_trade_risk_pct)))
        self._log(
            "limits_updated",
            actor,
            {
                "max_daily_drawdown_pct": self.max_daily_drawdown_pct,
                "max_concurrent_positions": self.max_concurrent_positions,
                "max_trade_risk_pct": self.max_trade_risk_pct,
            },
        )
        return self.status()

    def record_realized_pnl(self, pnl: float) -> None:
        self._maybe_reset_daily_pnl()
        self.daily_realized_pnl += float(pnl)
        self.total_realized_pnl += float(pnl)

    def check_can_open(
        self,
        agent: str,
        size_pct: float,
        *,
        risk_pct: float | None = None,
        current_drawdown_pct: float | None = None,
    ) -> tuple[bool, str]:
        self._maybe_reset_daily_pnl()
        if self.emergency_paused:
            return False, f"Emergency pause active: {self.pause_reason or 'kill-switch engaged'}"
        effective_dd = max(self.daily_drawdown_pct, float(current_drawdown_pct or 0.0))
        if effective_dd >= self.max_daily_drawdown_pct:
            return (
                False,
                f"Daily drawdown limit hit ({effective_dd:.2f}% >= {self.max_daily_drawdown_pct:.2f}%)",
            )
        if len(self.open_positions) >= self.max_concurrent_positions:
            return (
                False,
                f"Max concurrent positions reached ({len(self.open_positions)}/{self.max_concurrent_positions})",
            )
        if risk_pct is not None and risk_pct > self.max_trade_risk_pct:
            return (
                False,
                f"Trade risk {risk_pct:.2f}% exceeds per-trade max {self.max_trade_risk_pct:.2f}%",
            )
        if size_pct <= 0 or size_pct > 1.0:
            return False, "size_pct must be within (0, 1]"
        return True, "ok"

    def open_position(
        self,
        *,
        agent: str,
        side: str,
        market_price: float,
        size_pct: float = 0.25,
        stop_loss: float | None = None,
        take_profit: float | None = None,
        reason: str = "",
        symbol: str = "BTCUSDT",
        fee_bps: float = 10.0,
        slippage_bps: float = 5.0,
    ) -> dict[str, Any]:
        side_l = side.lower().strip()
        if side_l not in {"long", "short"}:
            raise ValueError("side must be 'long' or 'short'")
        if market_price <= 0:
            raise ValueError("market_price must be positive")

        risk_pct: float | None = None
        if stop_loss is not None and stop_loss > 0:
            stop_dist = abs(market_price - stop_loss) / market_price
            risk_pct = round(stop_dist * size_pct * 100.0, 4)

        allowed, msg = self.check_can_open(agent, size_pct, risk_pct=risk_pct)
        if not allowed:
            self._log(
                "trade_blocked",
                agent,
                {"side": side_l, "size_pct": size_pct, "risk_pct": risk_pct, "reason": msg},
            )
            raise PermissionError(msg)

        slip = slippage_bps / 10_000.0
        fee_rate = fee_bps / 10_000.0
        fill_price = market_price * (1.0 + slip if side_l == "long" else 1.0 - slip)
        notional = max(0.0, (self.initial_equity + self.total_realized_pnl) * size_pct)
        entry_fee = notional * fee_rate
        self.daily_realized_pnl -= entry_fee
        self.total_realized_pnl -= entry_fee

        pos_id = f"pos-{uuid.uuid4().hex[:8]}"
        pos = {
            "position_id": pos_id,
            "agent": agent,
            "symbol": symbol,
            "side": side_l,
            "size_pct": round(size_pct, 4),
            "entry_price": round(fill_price, 6),
            "notional": round(notional, 2),
            "entry_fee": round(entry_fee, 4),
            "stop_loss": stop_loss,
            "take_profit": take_profit,
            "reason": reason,
            "paper_only": True,
            "opened_at": time.time(),
            "fee_bps": fee_bps,
            "slippage_bps": slippage_bps,
        }
        self.open_positions[pos_id] = pos
        self._log("position_opened", agent, pos)
        return pos

    def close_position(
        self,
        identifier: str,
        market_price: float,
        *,
        reason: str = "manual_close",
        fee_bps: float | None = None,
        slippage_bps: float | None = None,
    ) -> dict[str, Any] | None:
        pos_id = identifier if identifier in self.open_positions else None
        if pos_id is None:
            for pid, p in self.open_positions.items():
                if p["agent"] == identifier:
                    pos_id = pid
                    break
        if pos_id is None:
            return None

        pos = self.open_positions.pop(pos_id)
        self._maybe_reset_daily_pnl()
        slip_bps = float(pos["slippage_bps"] if slippage_bps is None else slippage_bps)
        f_bps = float(pos["fee_bps"] if fee_bps is None else fee_bps)
        slip = slip_bps / 10_000.0
        exit_price = market_price * (1.0 - slip if pos["side"] == "long" else 1.0 + slip)
        raw_ret = (
            (exit_price / pos["entry_price"] - 1.0)
            if pos["side"] == "long"
            else (1.0 - exit_price / pos["entry_price"])
        )
        gross_pnl = pos["notional"] * raw_ret
        exit_notional = pos["notional"] * (exit_price / max(pos["entry_price"], 1e-9))
        exit_fee = abs(exit_notional) * (f_bps / 10_000.0)
        net_pnl = gross_pnl - exit_fee - pos["entry_fee"]
        self.daily_realized_pnl += gross_pnl - exit_fee
        self.total_realized_pnl += gross_pnl - exit_fee

        closed = {
            **pos,
            "exit_price": round(exit_price, 6),
            "exit_fee": round(exit_fee, 4),
            "total_fee": round(pos["entry_fee"] + exit_fee, 4),
            "gross_pnl": round(gross_pnl, 4),
            "net_pnl": round(net_pnl, 4),
            "pnl_pct": round(net_pnl / max(pos["notional"], 1e-9), 6),
            "close_reason": reason,
            "closed_at": time.time(),
        }
        self.closed_positions.append(closed)
        self._log("position_closed", pos["agent"], closed)
        return closed

    def process_candle(
        self,
        symbol: str,
        *,
        high: float,
        low: float,
        close: float,
        candle_open_ms: int | None = None,
        fee_bps: float | None = None,
        slippage_bps: float | None = None,
    ) -> list[dict[str, Any]]:
        """Process stop-loss / take-profit triggers for open positions on `symbol` (stop-first tie-break)."""
        sym = str(symbol).upper()
        triggered: list[dict[str, Any]] = []
        for pid, pos in list(self.open_positions.items()):
            if str(pos.get("symbol", "")).upper() != sym:
                continue
            opened_ms = int(float(pos.get("opened_at", 0.0)) * 1000.0)
            if candle_open_ms is not None and candle_open_ms < opened_ms:
                continue
            sl = pos.get("stop_loss")
            tp = pos.get("take_profit")
            side = pos["side"]
            fill_px: float | None = None
            reason = ""
            if side == "long":
                if sl is not None and low <= float(sl):
                    fill_px = float(sl)
                    reason = "stop_loss"
                elif tp is not None and high >= float(tp):
                    fill_px = float(tp)
                    reason = "take_profit"
            else:
                if sl is not None and high >= float(sl):
                    fill_px = float(sl)
                    reason = "stop_loss"
                elif tp is not None and low <= float(tp):
                    fill_px = float(tp)
                    reason = "take_profit"
            if fill_px is not None:
                closed = self.close_position(
                    pid,
                    fill_px,
                    reason=reason,
                    fee_bps=fee_bps,
                    slippage_bps=slippage_bps,
                )
                if closed is not None:
                    triggered.append(closed)
        return triggered

    def kill_switch(
        self,
        market_price: float,
        *,
        symbol: str | None = None,
        prices_by_symbol: dict[str, float] | None = None,
        fee_bps: float = 10.0,
        slippage_bps: float = 5.0,
        actor: str = "user",
        reason: str = "Emergency kill-switch: flatten all & pause",
    ) -> dict[str, Any]:
        self.emergency_paused = True
        self.pause_reason = reason
        price_map = {k.upper(): float(v) for k, v in (prices_by_symbol or {}).items() if float(v) > 0}
        if symbol and market_price > 0:
            price_map[str(symbol).upper()] = float(market_price)
        flattened: list[dict[str, Any]] = []
        for pid in list(self.open_positions.keys()):
            pos = self.open_positions.get(pid)
            if pos is None:
                continue
            pos_sym = str(pos.get("symbol", "")).upper()
            if pos_sym in price_map:
                px = price_map[pos_sym]
                close_reason = "kill_switch_flatten"
            elif symbol is None and market_price > 0:
                px = float(market_price)
                close_reason = "kill_switch_flatten"
            else:
                px = float(pos["entry_price"])
                close_reason = "kill_switch_flatten_entry_fallback"
            closed = self.close_position(
                pid,
                px,
                reason=close_reason,
                fee_bps=fee_bps,
                slippage_bps=slippage_bps,
            )
            if closed is not None:
                flattened.append(closed)
        total_pnl = round(sum(float(x["net_pnl"]) for x in flattened), 4)
        total_fees = round(sum(float(x["total_fee"]) for x in flattened), 4)
        summary = {
            "paused": True,
            "reason": reason,
            "flattened_count": len(flattened),
            "total_realized_pnl": total_pnl,
            "total_fees": total_fees,
            "flattened_positions": flattened,
            "paper_only": True,
        }
        self._log("kill_switch", actor, summary)
        return {**summary, "status": self.status()}

    def resume(self, actor: str = "user") -> dict[str, Any]:
        self.emergency_paused = False
        self.pause_reason = ""
        self._log("resume", actor, {"paused": False})
        return self.status()

    def reset_daily(self, actor: str = "user") -> dict[str, Any]:
        self.daily_realized_pnl = 0.0
        self._log("daily_reset", actor, {"daily_realized_pnl": 0.0})
        return self.status()

    def status(self) -> dict[str, Any]:
        return {
            "paper_only": True,
            "emergency_paused": self.emergency_paused,
            "pause_reason": self.pause_reason,
            "limits": {
                "max_daily_drawdown_pct": self.max_daily_drawdown_pct,
                "max_concurrent_positions": self.max_concurrent_positions,
                "max_trade_risk_pct": self.max_trade_risk_pct,
            },
            "open_count": len(self.open_positions),
            "open_positions": list(self.open_positions.values()),
            "closed_count": len(self.closed_positions),
            "daily_realized_pnl": round(self.daily_realized_pnl, 4),
            "daily_drawdown_pct": round(self.daily_drawdown_pct, 4),
            "initial_equity": self.initial_equity,
            "protections": self.protections.status(),
            "recent_events": self.recent_events(12),
        }


def build_trade_autopsy_snapshot(
    candles: list[Candle],
    *,
    agent: str,
    opened_index: int,
    closed_index: int | None = None,
    trade: dict[str, Any] | None = None,
    drawings: list[dict[str, Any]] | None = None,
    committee_decisions: list[dict[str, Any]] | None = None,
    memory: TradeMemory | None = None,
    real_trades_by_bar: dict[int, list[AggTrade]] | None = None,
) -> dict[str, Any]:
    """Build a strictly causal decision-time autopsy snapshot for any closed/open paper trade."""
    if not candles:
        raise ValueError("candles are required for trade autopsy")
    clamped_open = max(0, min(int(opened_index), len(candles) - 1))
    decision_index = max(0, clamped_open - 1)
    clamped_close = (
        max(clamped_open, min(int(closed_index), len(candles) - 1))
        if closed_index is not None
        else clamped_open
    )

    analysis = analyze_bar(candles, decision_index)
    indicators = AgentTools(agent, candles, decision_index, PaperBroker(), [], AuditLog()).get_indicators()
    orderflow = compute_orderflow_at(candles, decision_index, real_trades_by_bar=real_trades_by_bar)
    orderbook = estimate_orderbook_walls_from_candles(candles, decision_index)

    # Filter agent drawings strictly up to opened_index (causal)
    causal_drawings = [
        d
        for d in (drawings or [])
        if int(d.get("index", 0)) <= clamped_open and (not d.get("agent") or d.get("agent") == agent)
    ][-15:]

    # Retrieve relevant episodic memories
    regime_vec = {
        "trend": 1.0 if analysis["structure"].get("trend") == "bullish" else (-1.0 if analysis["structure"].get("trend") == "bearish" else 0.0),
        "rsi": float(indicators.get("rsi14") or 50.0) / 100.0,
        "atr_pct": float(indicators.get("atr14") or 0.0) / max(candles[decision_index].close, 1e-9),
    }
    retrieved_memories: list[dict[str, Any]] = []
    if memory is not None:
        retrieved_memories = memory.retrieve(regime_vec, agent=agent, top_k=3)
        if not retrieved_memories:
            retrieved_memories = memory.episodes(agent=agent, limit=3)

    # Find matching committee decision at decision_index or opened_index
    matched_committee: dict[str, Any] | None = None
    for cd in reversed(committee_decisions or []):
        bi = int(cd.get("bar_index", -1))
        if bi in {decision_index, clamped_open}:
            matched_committee = cd
            break

    t = dict(trade or {})
    entry_px = float(t.get("entry") or candles[clamped_open].open)
    exit_px = float(t["exit"]) if t.get("exit") is not None else candles[clamped_close].close
    pnl = float(t.get("pnl") or 0.0)
    pnl_pct = float(t.get("pnl_pct") or 0.0)
    fee_drag = float(t.get("fee") or 0.0)

    return {
        "agent": agent,
        "decision_index": decision_index,
        "opened_index": clamped_open,
        "closed_index": clamped_close,
        "window_start": max(0, clamped_open - 20),
        "window_end": min(len(candles) - 1, clamped_close + 10),
        "decision_candle": candles[decision_index].__dict__,
        "entry_candle": candles[clamped_open].__dict__,
        "exit_candle": candles[clamped_close].__dict__,
        "trade": {
            "side": str(t.get("side", "long")),
            "entry": entry_px,
            "exit": exit_px,
            "stop_loss": t.get("stop_loss"),
            "take_profit": t.get("take_profit"),
            "size_pct": float(t.get("size_pct") or 0.0),
            "pnl": round(pnl, 4),
            "pnl_pct": round(pnl_pct, 6),
            "r_multiple": t.get("r_multiple"),
            "fee_drag": round(fee_drag, 4),
            "reason": str(t.get("reason", "")),
            "regime_label": str(t.get("regime_label") or analysis["structure"].get("trend", "unknown")),
        },
        "patterns": analysis.get("patterns", []),
        "structure": analysis.get("structure", {}),
        "htf": analysis.get("htf", {}),
        "indicators": indicators,
        "orderflow": orderflow,
        "orderbook": orderbook,
        "drawings": causal_drawings,
        "retrieved_memories": retrieved_memories,
        "committee_decision": matched_committee,
    }
