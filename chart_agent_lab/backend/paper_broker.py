"""Pro Paper Broker with Bracket Orders, Trailing Stops, Scale-Outs & SQLite Persistence (v7).

Paper-only execution engine supporting:
- Market, Limit, Stop-Limit, and Bracket (entry + TP + SL) orders
- Trailing stops (ratcheted strictly causally on bar highs/lows)
- Partial scale-outs across multiple symbols simultaneously
- Realistic maker/taker fees and orderbook-depth or bps slippage
- Full SQLite persistence of positions, working orders, closed trades,
  equity curve, and regime-aware learner weights across restarts.
"""
from __future__ import annotations

import math
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .engine import Candle


@dataclass
class OrderbookSlippage:
    fill_price: float
    slippage_bps: float
    used_orderbook: bool


def estimate_execution_price(
    side: str,
    ref_price: float,
    notional_usd: float,
    *,
    fallback_slippage_bps: float = 5.0,
    orderbook: dict[str, Any] | None = None,
    is_maker: bool = False,
) -> OrderbookSlippage:
    """Compute realistic fill price using live orderbook depth when available, else bps fallback."""
    if is_maker:
        return OrderbookSlippage(fill_price=ref_price, slippage_bps=0.0, used_orderbook=False)

    is_buy = side.lower() in {"buy", "long"}
    if isinstance(orderbook, dict):
        levels = orderbook.get("asks" if is_buy else "bids")
        if isinstance(levels, list) and levels:
            remaining = max(notional_usd, 1.0)
            filled_usd = 0.0
            filled_qty = 0.0
            for lvl in levels:
                if isinstance(lvl, (list, tuple)) and len(lvl) >= 2:
                    px, qty = float(lvl[0]), float(lvl[1])
                elif isinstance(lvl, dict):
                    px, qty = float(lvl.get("price", 0.0)), float(lvl.get("qty", lvl.get("size", 0.0)))
                else:
                    continue
                if px <= 0 or qty <= 0:
                    continue
                lvl_usd = px * qty
                take_usd = min(remaining, lvl_usd)
                filled_usd += take_usd
                filled_qty += take_usd / px
                remaining -= take_usd
                if remaining <= 1e-6:
                    break
            if filled_qty > 0 and filled_usd > 0:
                vwap_px = filled_usd / filled_qty
                slip_bps = abs(vwap_px - ref_price) / max(ref_price, 1e-9) * 10_000.0
                return OrderbookSlippage(
                    fill_price=round(vwap_px, 6),
                    slippage_bps=round(slip_bps, 3),
                    used_orderbook=True,
                )

    mult = 1.0 + (fallback_slippage_bps / 10_000.0) if is_buy else 1.0 - (fallback_slippage_bps / 10_000.0)
    return OrderbookSlippage(
        fill_price=round(ref_price * mult, 6),
        slippage_bps=round(fallback_slippage_bps, 3),
        used_orderbook=False,
    )


class ProPaperBroker:
    """SQLite-persisted multi-symbol paper broker with bracket, trailing-stop, and scale-out support."""

    def __init__(
        self,
        db_path: Path,
        *,
        initial_equity: float = 10_000.0,
        maker_fee_bps: float = 4.0,
        taker_fee_bps: float = 10.0,
        slippage_bps: float = 5.0,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.maker_fee_bps = float(maker_fee_bps)
        self.taker_fee_bps = float(taker_fee_bps)
        self.slippage_bps = float(slippage_bps)
        self._mark_prices: dict[str, float] = {}
        self._lock = threading.RLock()

        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_schema(initial_equity)

    def _init_schema(self, initial_equity: float) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS broker_state (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                initial_equity REAL NOT NULL,
                cash REAL NOT NULL,
                realized_pnl REAL NOT NULL,
                updated_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS positions (
                symbol TEXT PRIMARY KEY,
                side TEXT NOT NULL,
                qty REAL NOT NULL,
                entry_price REAL NOT NULL,
                stop_loss REAL,
                take_profit REAL,
                trailing_stop_pct REAL,
                trailing_anchor REAL,
                opened_at INTEGER NOT NULL,
                session TEXT NOT NULL DEFAULT 'Off-hours',
                regime TEXT NOT NULL DEFAULT 'Low-Vol Range',
                notes TEXT NOT NULL DEFAULT '',
                entry_fee REAL NOT NULL DEFAULT 0.0
            );
            CREATE TABLE IF NOT EXISTS working_orders (
                id TEXT PRIMARY KEY,
                symbol TEXT NOT NULL,
                side TEXT NOT NULL,
                order_type TEXT NOT NULL,
                qty REAL NOT NULL,
                limit_price REAL,
                stop_price REAL,
                take_profit REAL,
                stop_loss REAL,
                trailing_stop_pct REAL,
                status TEXT NOT NULL DEFAULT 'open',
                parent_id TEXT,
                reduce_only INTEGER NOT NULL DEFAULT 0,
                triggered INTEGER NOT NULL DEFAULT 0,
                session TEXT NOT NULL DEFAULT 'Off-hours',
                regime TEXT NOT NULL DEFAULT 'Low-Vol Range',
                created_at INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS closed_trades (
                id TEXT PRIMARY KEY,
                symbol TEXT NOT NULL,
                side TEXT NOT NULL,
                qty REAL NOT NULL,
                entry_price REAL NOT NULL,
                exit_price REAL NOT NULL,
                gross_pnl REAL NOT NULL,
                fees REAL NOT NULL,
                net_pnl REAL NOT NULL,
                reason TEXT NOT NULL,
                opened_at INTEGER NOT NULL,
                closed_at INTEGER NOT NULL,
                session TEXT NOT NULL DEFAULT 'Off-hours',
                regime TEXT NOT NULL DEFAULT 'Low-Vol Range'
            );
            CREATE TABLE IF NOT EXISTS equity_curve (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts INTEGER NOT NULL,
                equity REAL NOT NULL,
                cash REAL NOT NULL,
                unrealized_pnl REAL NOT NULL,
                realized_pnl REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS learner_weights (
                agent TEXT NOT NULL,
                session TEXT NOT NULL,
                regime TEXT NOT NULL,
                trades INTEGER NOT NULL,
                wins INTEGER NOT NULL,
                alpha REAL NOT NULL,
                beta REAL NOT NULL,
                ewma_r REAL NOT NULL,
                ewma_pnl REAL NOT NULL,
                weight REAL NOT NULL,
                updated_at REAL NOT NULL,
                PRIMARY KEY (agent, session, regime)
            );
            """
        )
        # Migrate older positions tables lacking entry_fee
        pos_cols = {row[1] for row in self.conn.execute("PRAGMA table_info(positions)").fetchall()}
        if "entry_fee" not in pos_cols:
            self.conn.execute("ALTER TABLE positions ADD COLUMN entry_fee REAL NOT NULL DEFAULT 0.0")
        for col_name, col_ddl in (
            ("initial_risk", "REAL"),
            ("breakeven_r", "REAL"),
            ("scale_out_r", "REAL"),
            ("scale_out_fraction", "REAL"),
            ("breakeven_done", "INTEGER NOT NULL DEFAULT 0"),
            ("scale_out_done", "INTEGER NOT NULL DEFAULT 0"),
            ("realized_partial_pnl", "REAL NOT NULL DEFAULT 0.0"),
        ):
            if col_name not in pos_cols:
                self.conn.execute(f"ALTER TABLE positions ADD COLUMN {col_name} {col_ddl}")
        ord_cols = {r[1] for r in self.conn.execute("PRAGMA table_info(working_orders)").fetchall()}
        for col_name, col_ddl in (
            ("breakeven_r", "REAL"),
            ("scale_out_r", "REAL"),
            ("scale_out_fraction", "REAL"),
        ):
            if col_name not in ord_cols:
                self.conn.execute(f"ALTER TABLE working_orders ADD COLUMN {col_name} {col_ddl}")
        row = self.conn.execute("SELECT id FROM broker_state WHERE id = 1").fetchone()
        if row is None:
            now = time.time()
            self.conn.execute(
                "INSERT INTO broker_state(id, initial_equity, cash, realized_pnl, updated_at) VALUES (1, ?, ?, 0.0, ?)",
                (float(initial_equity), float(initial_equity), now),
            )
            self.conn.execute(
                "INSERT INTO equity_curve(ts, equity, cash, unrealized_pnl, realized_pnl) VALUES (?, ?, ?, 0.0, 0.0)",
                (int(now * 1000), float(initial_equity), float(initial_equity)),
            )
        self.conn.commit()

    def close_db(self) -> None:
        self.conn.close()

    def _get_state_row(self) -> dict[str, float]:
        row = self.conn.execute("SELECT initial_equity, cash, realized_pnl FROM broker_state WHERE id = 1").fetchone()
        return {
            "initial_equity": float(row["initial_equity"]),
            "cash": float(row["cash"]),
            "realized_pnl": float(row["realized_pnl"]),
        }

    def _update_cash(self, cash: float, realized_pnl: float) -> None:
        self.conn.execute(
            "UPDATE broker_state SET cash = ?, realized_pnl = ?, updated_at = ? WHERE id = 1",
            (round(cash, 6), round(realized_pnl, 6), time.time()),
        )

    def _record_equity_point(self, ts_ms: int) -> None:
        st = self._get_state_row()
        unreal = self.total_unrealized_pnl()
        eq = st["cash"] + self._open_cost_basis() + unreal
        self.conn.execute(
            "INSERT INTO equity_curve(ts, equity, cash, unrealized_pnl, realized_pnl) VALUES (?, ?, ?, ?, ?)",
            (int(ts_ms), round(eq, 4), round(st["cash"], 4), round(unreal, 4), round(st["realized_pnl"], 4)),
        )

    def _open_cost_basis(self) -> float:
        rows = self.conn.execute("SELECT qty, entry_price FROM positions").fetchall()
        return sum(float(r["qty"]) * float(r["entry_price"]) for r in rows)

    def list_positions(self) -> list[dict[str, Any]]:
        rows = self.conn.execute("SELECT * FROM positions ORDER BY opened_at DESC").fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            sym = str(r["symbol"])
            qty = float(r["qty"])
            entry = float(r["entry_price"])
            mark = self._mark_prices.get(sym, entry)
            side = str(r["side"])
            unreal = (mark - entry) * qty if side == "long" else (entry - mark) * qty
            notional = entry * qty
            out.append({
                "symbol": sym,
                "side": side,
                "qty": round(qty, 8),
                "entry_price": round(entry, 6),
                "mark_price": round(mark, 6),
                "unrealized_pnl": round(unreal, 4),
                "unrealized_pnl_pct": round((unreal / max(notional, 1e-9)) * 100.0, 3),
                "stop_loss": r["stop_loss"],
                "take_profit": r["take_profit"],
                "trailing_stop_pct": r["trailing_stop_pct"],
                "trailing_anchor": r["trailing_anchor"],
                "opened_at": int(r["opened_at"]),
                "session": str(r["session"]),
                "regime": str(r["regime"]),
                "notes": str(r["notes"]),
            })
        return out

    def total_unrealized_pnl(self) -> float:
        return sum(float(p["unrealized_pnl"]) for p in self.list_positions())

    def list_orders(self, status: str = "open") -> list[dict[str, Any]]:
        if status == "all":
            rows = self.conn.execute("SELECT * FROM working_orders ORDER BY created_at DESC LIMIT 100").fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM working_orders WHERE status = ? ORDER BY created_at DESC",
                (status,),
            ).fetchall()
        return [dict(r) for r in rows]

    def list_closed_trades(self, limit: int = 100) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM closed_trades ORDER BY closed_at DESC LIMIT ?",
            (max(1, min(limit, 500)),),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_equity_curve(self, limit: int = 300) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT ts, equity, cash, unrealized_pnl, realized_pnl FROM equity_curve ORDER BY id DESC LIMIT ?",
            (max(1, min(limit, 2000)),),
        ).fetchall()
        return [dict(r) for r in reversed(rows)]

    def snapshot(self) -> dict[str, Any]:
        st = self._get_state_row()
        positions = self.list_positions()
        unreal = sum(p["unrealized_pnl"] for p in positions)
        equity = st["cash"] + self._open_cost_basis() + unreal
        curve = self.get_equity_curve(2000)
        peak = float(st["initial_equity"])
        max_dd = 0.0
        for pt in curve:
            peak = max(peak, float(pt["equity"]))
            if peak > 0:
                max_dd = max(max_dd, (peak - float(pt["equity"])) / peak * 100.0)
        peak = max(peak, equity)
        drawdown_pct = max(0.0, (peak - equity) / max(peak, 1e-9) * 100.0)
        closed = self.list_closed_trades(500)
        wins = sum(1 for t in closed if float(t.get("net_pnl") or 0.0) > 0)
        day_start_ms = int(time.time() // 86_400 * 86_400 * 1000)
        daily_realized = sum(
            float(t.get("net_pnl") or 0.0)
            for t in closed
            if int(t.get("closed_at") or 0) >= day_start_ms
        )
        return {
            "paper_only": True,
            "initial_equity": round(st["initial_equity"], 2),
            "cash": round(st["cash"], 2),
            "equity": round(equity, 2),
            "realized_pnl": round(st["realized_pnl"], 2),
            "unrealized_pnl": round(unreal, 2),
            "peak_equity": round(peak, 2),
            "drawdown_pct": round(drawdown_pct, 3),
            "max_drawdown_pct": round(max(max_dd, drawdown_pct), 3),
            "daily_realized_pnl": round(daily_realized, 2),
            "closed_trade_count": len(closed),
            "win_rate": round((wins / len(closed)) if closed else 0.0, 4),
            "open_positions": len(positions),
            "maker_fee_bps": self.maker_fee_bps,
            "taker_fee_bps": self.taker_fee_bps,
            "slippage_bps": self.slippage_bps,
            "positions": positions,
            "working_orders": self.list_orders("open"),
            "closed_trades": closed[:50],
            "equity_curve": curve[-120:],
        }

    def place_order(
        self,
        *,
        symbol: str,
        side: str,
        order_type: str = "market",
        qty: float,
        price: float | None = None,
        limit_price: float | None = None,
        stop_price: float | None = None,
        take_profit: float | None = None,
        stop_loss: float | None = None,
        trailing_stop_pct: float | None = None,
        orderbook: dict[str, Any] | None = None,
        ts_ms: int | None = None,
        session: str = "Off-hours",
        regime: str = "Low-Vol Range",
        reduce_only: bool = False,
        breakeven_r: float | None = None,
        scale_out_r: float | None = None,
        scale_out_fraction: float | None = None,
        notes: str = "",
    ) -> dict[str, Any]:
        """Submit a Market, Limit, Stop-Limit, or Bracket paper order."""
        with self._lock:
            return self._place_order_locked(
                symbol=symbol,
                side=side,
                order_type=order_type,
                qty=qty,
                price=price,
                limit_price=limit_price,
                stop_price=stop_price,
                take_profit=take_profit,
                stop_loss=stop_loss,
                trailing_stop_pct=trailing_stop_pct,
                orderbook=orderbook,
                ts_ms=ts_ms,
                session=session,
                regime=regime,
                reduce_only=reduce_only,
                breakeven_r=breakeven_r,
                scale_out_r=scale_out_r,
                scale_out_fraction=scale_out_fraction,
                notes=notes,
            )

    def _place_order_locked(
        self,
        *,
        symbol: str,
        side: str,
        order_type: str = "market",
        qty: float,
        price: float | None = None,
        limit_price: float | None = None,
        stop_price: float | None = None,
        take_profit: float | None = None,
        stop_loss: float | None = None,
        trailing_stop_pct: float | None = None,
        orderbook: dict[str, Any] | None = None,
        ts_ms: int | None = None,
        session: str = "Off-hours",
        regime: str = "Low-Vol Range",
        reduce_only: bool = False,
        breakeven_r: float | None = None,
        scale_out_r: float | None = None,
        scale_out_fraction: float | None = None,
        notes: str = "",
    ) -> dict[str, Any]:
        sym = symbol.strip().upper()
        norm_side = "long" if side.strip().lower() in {"buy", "long"} else "short"
        otype = order_type.strip().lower()
        if otype not in {"market", "limit", "stop_limit", "bracket"}:
            raise ValueError(f"Unsupported order_type: {order_type}")
        qty_f = float(qty)
        if not math.isfinite(qty_f) or qty_f <= 0:
            raise ValueError("Order qty must be a positive finite number")
        now_ms = int(ts_ms if ts_ms is not None else time.time() * 1000)

        # Market or Market-Bracket executes immediately
        if otype == "market" or (otype == "bracket" and limit_price is None and stop_price is None):
            ref = float(price if price is not None else self._mark_prices.get(sym, 0.0))
            if ref <= 0:
                raise ValueError("Market order requires a positive reference price")
            self._mark_prices[sym] = ref
            fill = self._fill_entry_or_reduce(
                symbol=sym,
                side=norm_side,
                qty=qty_f,
                ref_price=ref,
                is_maker=False,
                orderbook=orderbook,
                ts_ms=now_ms,
                stop_loss=stop_loss,
                take_profit=take_profit,
                trailing_stop_pct=trailing_stop_pct,
                session=session,
                regime=regime,
                reduce_only=reduce_only,
                reason="market_fill",
                notes=notes,
                breakeven_r=breakeven_r,
                scale_out_r=scale_out_r,
                scale_out_fraction=scale_out_fraction,
            )
            self._record_equity_point(now_ms)
            self.conn.commit()
            return {"status": "filled", "order_type": otype, "fill": fill, "snapshot": self.snapshot()}

        # Working Limit / Stop-Limit / Limit-Bracket order
        if otype in {"limit", "bracket"} and (limit_price is None or float(limit_price) <= 0):
            raise ValueError("Limit order requires a positive limit_price")
        if otype == "stop_limit" and (
            stop_price is None or float(stop_price) <= 0 or limit_price is None or float(limit_price) <= 0
        ):
            raise ValueError("Stop-limit order requires positive stop_price and limit_price")

        oid = f"ord-{uuid.uuid4().hex[:8]}"
        self.conn.execute(
            """INSERT INTO working_orders(
                   id, symbol, side, order_type, qty, limit_price, stop_price,
                   take_profit, stop_loss, trailing_stop_pct, status, parent_id,
                   reduce_only, triggered, session, regime, created_at,
                   breakeven_r, scale_out_r, scale_out_fraction
               ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'open', NULL, ?, 0, ?, ?, ?, ?, ?, ?)""",
            (
                oid,
                sym,
                norm_side,
                otype,
                qty_f,
                float(limit_price) if limit_price is not None else None,
                float(stop_price) if stop_price is not None else None,
                float(take_profit) if take_profit is not None else None,
                float(stop_loss) if stop_loss is not None else None,
                float(trailing_stop_pct) if trailing_stop_pct is not None else None,
                1 if reduce_only else 0,
                session,
                regime,
                now_ms,
                float(breakeven_r) if breakeven_r is not None else None,
                float(scale_out_r) if scale_out_r is not None else None,
                float(scale_out_fraction) if scale_out_fraction is not None else None,
            ),
        )
        self.conn.commit()
        return {"status": "working", "order_id": oid, "order_type": otype, "snapshot": self.snapshot()}

    def cancel_order(self, order_id: str) -> bool:
        with self._lock:
            cur = self.conn.execute(
                "UPDATE working_orders SET status = 'cancelled' WHERE id = ? AND status = 'open'",
                (order_id,),
            )
            self.conn.commit()
            return cur.rowcount > 0

    def _fill_entry_or_reduce(
        self,
        *,
        symbol: str,
        side: str,
        qty: float,
        ref_price: float,
        is_maker: bool,
        orderbook: dict[str, Any] | None,
        ts_ms: int,
        stop_loss: float | None,
        take_profit: float | None,
        trailing_stop_pct: float | None,
        session: str,
        regime: str,
        reduce_only: bool,
        reason: str,
        notes: str = "",
        breakeven_r: float | None = None,
        scale_out_r: float | None = None,
        scale_out_fraction: float | None = None,
    ) -> dict[str, Any]:
        exec_res = estimate_execution_price(
            side,
            ref_price,
            qty * ref_price,
            fallback_slippage_bps=self.slippage_bps,
            orderbook=orderbook,
            is_maker=is_maker,
        )
        fill_px = exec_res.fill_price
        fee_bps = self.maker_fee_bps if is_maker else self.taker_fee_bps
        notional = fill_px * qty
        fee_usd = notional * (fee_bps / 10_000.0)

        existing = self.conn.execute("SELECT * FROM positions WHERE symbol = ?", (symbol,)).fetchone()
        st = self._get_state_row()

        if existing is not None and str(existing["side"]) != side:
            # Close or partially reduce opposite-side position; charge fee ONLY on executed close_qty
            close_qty = min(qty, float(existing["qty"]))
            actual_fee = fill_px * close_qty * (fee_bps / 10_000.0)
            return self._reduce_position_row(
                existing,
                close_qty=close_qty,
                exit_price=fill_px,
                fee_usd=actual_fee,
                ts_ms=ts_ms,
                reason=reason,
            )

        if reduce_only:
            return {"symbol": symbol, "skipped": True, "reason": "reduce_only_no_opposite_position"}

        if existing is not None and str(existing["side"]) == side:
            # Scale into existing position (weighted average entry)
            old_qty = float(existing["qty"])
            old_px = float(existing["entry_price"])
            new_qty = old_qty + qty
            avg_px = (old_qty * old_px + qty * fill_px) / new_qty
            sl = stop_loss if stop_loss is not None else existing["stop_loss"]
            tp = take_profit if take_profit is not None else existing["take_profit"]
            tr = trailing_stop_pct if trailing_stop_pct is not None else existing["trailing_stop_pct"]
            old_entry_fee = float(existing["entry_fee"] or 0.0)
            self.conn.execute(
                """UPDATE positions SET qty = ?, entry_price = ?, stop_loss = ?, take_profit = ?,
                   trailing_stop_pct = ?, entry_fee = ? WHERE symbol = ?""",
                (new_qty, avg_px, sl, tp, tr, old_entry_fee + fee_usd, symbol),
            )
        else:
            # Open new position (reserve entry notional + fee from cash)
            eff_sl = stop_loss
            if trailing_stop_pct is not None and trailing_stop_pct > 0 and eff_sl is None:
                eff_sl = (
                    fill_px * (1.0 - trailing_stop_pct / 100.0)
                    if side == "long"
                    else fill_px * (1.0 + trailing_stop_pct / 100.0)
                )
            init_risk = abs(fill_px - float(eff_sl)) if eff_sl is not None else None
            self.conn.execute(
                """INSERT INTO positions(
                       symbol, side, qty, entry_price, stop_loss, take_profit,
                       trailing_stop_pct, trailing_anchor, opened_at, session, regime, notes, entry_fee,
                       initial_risk, breakeven_r, scale_out_r, scale_out_fraction, breakeven_done, scale_out_done
                   ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 0)""",
                (
                    symbol,
                    side,
                    qty,
                    fill_px,
                    eff_sl,
                    take_profit,
                    trailing_stop_pct,
                    fill_px if trailing_stop_pct else None,
                    ts_ms,
                    session,
                    regime,
                    (notes or "").strip() or reason,
                    fee_usd,
                    init_risk,
                    float(breakeven_r) if breakeven_r is not None else None,
                    float(scale_out_r) if scale_out_r is not None else None,
                    float(scale_out_fraction) if scale_out_fraction is not None else None,
                ),
            )
        self._update_cash(st["cash"] - notional - fee_usd, st["realized_pnl"] - fee_usd)
        return {
            "symbol": symbol,
            "side": side,
            "qty": qty,
            "fill_price": fill_px,
            "fee_usd": round(fee_usd, 6),
            "slippage_bps": exec_res.slippage_bps,
            "used_orderbook": exec_res.used_orderbook,
            "is_maker": is_maker,
        }

    def _reduce_position_row(
        self,
        pos: sqlite3.Row,
        *,
        close_qty: float,
        exit_price: float,
        fee_usd: float,
        ts_ms: int,
        reason: str,
    ) -> dict[str, Any]:
        sym = str(pos["symbol"])
        side = str(pos["side"])
        total_qty = float(pos["qty"])
        entry_px = float(pos["entry_price"])
        q = max(0.0, min(close_qty, total_qty))
        gross_pnl = (exit_price - entry_px) * q if side == "long" else (entry_px - exit_price) * q
        net_pnl = gross_pnl - fee_usd
        pos_entry_fee = float(pos["entry_fee"] or 0.0)
        entry_fee_part = pos_entry_fee * (q / total_qty) if total_qty > 0 else 0.0
        roundtrip_net_pnl = net_pnl - entry_fee_part
        released_basis = entry_px * q

        st = self._get_state_row()
        self._update_cash(st["cash"] + released_basis + net_pnl, st["realized_pnl"] + net_pnl)

        prior_partial = float(pos["realized_partial_pnl"] or 0.0)
        rem_qty = total_qty - q
        if rem_qty <= 1e-9:
            self.conn.execute("DELETE FROM positions WHERE symbol = ?", (sym,))
        else:
            rem_entry_fee = max(0.0, pos_entry_fee - entry_fee_part)
            self.conn.execute(
                "UPDATE positions SET qty = ?, entry_fee = ?, realized_partial_pnl = ? WHERE symbol = ?",
                (rem_qty, rem_entry_fee, round(prior_partial + roundtrip_net_pnl, 6), sym),
            )

        tid = f"trd-{uuid.uuid4().hex[:8]}"
        self.conn.execute(
            """INSERT INTO closed_trades(
                   id, symbol, side, qty, entry_price, exit_price, gross_pnl,
                   fees, net_pnl, reason, opened_at, closed_at, session, regime
               ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                tid,
                sym,
                side,
                q,
                entry_px,
                exit_price,
                round(gross_pnl, 6),
                round(fee_usd, 6),
                round(net_pnl, 6),
                reason,
                int(pos["opened_at"]),
                int(ts_ms),
                str(pos["session"]),
                str(pos["regime"]),
            ),
        )
        return {
            "trade_id": tid,
            "symbol": sym,
            "side": side,
            "closed_qty": round(q, 8),
            "remaining_qty": round(max(0.0, rem_qty), 8),
            "entry_price": round(entry_px, 6),
            "exit_price": round(exit_price, 6),
            "gross_pnl": round(gross_pnl, 4),
            "fee_usd": round(fee_usd, 4),
            "entry_fee_usd": round(entry_fee_part, 4),
            "net_pnl": round(net_pnl, 4),
            "roundtrip_net_pnl": round(roundtrip_net_pnl, 4),
            "total_position_pnl": round(prior_partial + roundtrip_net_pnl, 4),
            "reason": reason,
            "session": str(pos["session"]),
            "regime": str(pos["regime"]),
        }

    def close_position(
        self,
        symbol: str,
        *,
        price: float | None = None,
        fraction: float = 1.0,
        reason: str = "manual_close",
        orderbook: dict[str, Any] | None = None,
        ts_ms: int | None = None,
    ) -> dict[str, Any] | None:
        """Close or partially scale out of an open position (`fraction` in (0, 1])."""
        with self._lock:
            return self._close_position_locked(
                symbol,
                price=price,
                fraction=fraction,
                reason=reason,
                orderbook=orderbook,
                ts_ms=ts_ms,
            )

    def _close_position_locked(
        self,
        symbol: str,
        *,
        price: float | None = None,
        fraction: float = 1.0,
        reason: str = "manual_close",
        orderbook: dict[str, Any] | None = None,
        ts_ms: int | None = None,
    ) -> dict[str, Any] | None:
        sym = symbol.strip().upper()
        pos = self.conn.execute("SELECT * FROM positions WHERE symbol = ?", (sym,)).fetchone()
        if pos is None:
            return None
        frac = max(0.01, min(1.0, float(fraction)))
        close_qty = float(pos["qty"]) * frac
        cached_mark = self._mark_prices.get(sym)
        if price is None and cached_mark is None:
            raise ValueError(f"Market price is required to close {sym} when no live mark is cached")
        ref = float(price if price is not None else cached_mark)
        exit_side = "short" if str(pos["side"]) == "long" else "long"
        exec_res = estimate_execution_price(
            exit_side,
            ref,
            close_qty * ref,
            fallback_slippage_bps=self.slippage_bps,
            orderbook=orderbook,
            is_maker=False,
        )
        fee_usd = exec_res.fill_price * close_qty * (self.taker_fee_bps / 10_000.0)
        now_ms = int(ts_ms if ts_ms is not None else time.time() * 1000)
        res = self._reduce_position_row(
            pos,
            close_qty=close_qty,
            exit_price=exec_res.fill_price,
            fee_usd=fee_usd,
            ts_ms=now_ms,
            reason=reason if frac >= 0.999 else f"scale_out_{int(frac * 100)}pct",
        )
        self._record_equity_point(now_ms)
        self.conn.commit()
        return res

    def update_position_levels(
        self,
        symbol: str,
        *,
        stop_loss: float | None = None,
        take_profit: float | None = None,
        entry_price: float | None = None,
    ) -> dict[str, Any] | None:
        """Update SL/TP (and optional entry display reference) on an active paper position."""
        sym = symbol.strip().upper()
        with self._lock:
            row = self.conn.execute("SELECT * FROM positions WHERE symbol = ?", (sym,)).fetchone()
            if row is None:
                return None
            new_sl = float(stop_loss) if stop_loss is not None else row["stop_loss"]
            new_tp = float(take_profit) if take_profit is not None else row["take_profit"]
            new_entry = float(entry_price) if (entry_price is not None and entry_price > 0) else row["entry_price"]
            now_ms = int(time.time() * 1000)
            self.conn.execute(
                "UPDATE positions SET stop_loss = ?, take_profit = ?, entry_price = ?, updated_at = ? WHERE symbol = ?",
                (new_sl, new_tp, new_entry, now_ms, sym),
            )
            self.conn.commit()
            updated = [p for p in self.list_positions() if p["symbol"] == sym]
            return updated[0] if updated else None

    def flatten_all(
        self,
        mark_prices: dict[str, float] | None = None,
        *,
        reason: str = "kill_switch_flatten",
        ts_ms: int | None = None,
    ) -> dict[str, Any]:
        """Cancel all working orders and market-close all open positions (Global Risk Guard integration)."""
        with self._lock:
            return self._flatten_all_locked(mark_prices=mark_prices, reason=reason, ts_ms=ts_ms)

    def _flatten_all_locked(
        self,
        mark_prices: dict[str, float] | None = None,
        *,
        reason: str = "kill_switch_flatten",
        ts_ms: int | None = None,
    ) -> dict[str, Any]:
        now_ms = int(ts_ms if ts_ms is not None else time.time() * 1000)
        cur = self.conn.execute("UPDATE working_orders SET status = 'cancelled' WHERE status = 'open'")
        cancelled_count = cur.rowcount
        closed: list[dict[str, Any]] = []
        for pos in self.list_positions():
            sym = pos["symbol"]
            px = (mark_prices or {}).get(sym) or self._mark_prices.get(sym) or pos["entry_price"]
            out = self.close_position(sym, price=float(px), fraction=1.0, reason=reason, ts_ms=now_ms)
            if out:
                closed.append(out)
        self.conn.commit()
        return {
            "cancelled_orders": cancelled_count,
            "closed_positions": closed,
            "snapshot": self.snapshot(),
        }

    def process_bar(
        self,
        symbol: str,
        candle: Candle,
        *,
        orderbook: dict[str, Any] | None = None,
        bar_duration_ms: int = 0,
        allow_new_entries: bool = True,
    ) -> list[dict[str, Any]]:
        """Causally advance working orders, bracket TP/SL, and trailing stops on a closed bar."""
        with self._lock:
            return self._process_bar_locked(
                symbol,
                candle,
                orderbook=orderbook,
                bar_duration_ms=bar_duration_ms,
                allow_new_entries=allow_new_entries,
            )

    def _process_bar_locked(
        self,
        symbol: str,
        candle: Candle,
        *,
        orderbook: dict[str, Any] | None = None,
        bar_duration_ms: int = 0,
        allow_new_entries: bool = True,
    ) -> list[dict[str, Any]]:
        sym = symbol.strip().upper()
        self._mark_prices[sym] = float(candle.close)
        events: list[dict[str, Any]] = []
        ts_ms = int(candle.open_time)
        filled_on_this_bar = False

        # 1. Evaluate working orders for this symbol
        orders = self.conn.execute(
            "SELECT * FROM working_orders WHERE symbol = ? AND status = 'open' ORDER BY created_at ASC",
            (sym,),
        ).fetchall()
        for o in orders:
            # Causal guard: never fill an order on a bar opened before order submission
            if ts_ms < int(o["created_at"]):
                continue
            otype = str(o["order_type"])
            side = str(o["side"])
            lim = float(o["limit_price"]) if o["limit_price"] is not None else None
            stp = float(o["stop_price"]) if o["stop_price"] is not None else None
            triggered = bool(o["triggered"])
            filled_px: float | None = None
            is_maker = False

            if otype in {"limit", "bracket"} and lim is not None:
                if (side == "long" and candle.low <= lim) or (side == "short" and candle.high >= lim):
                    # Gap-through improvement or exact limit fill
                    filled_px = min(candle.open, lim) if (side == "long" and candle.open <= lim) else (
                        max(candle.open, lim) if (side == "short" and candle.open >= lim) else lim
                    )
                    is_maker = True
            elif otype == "stop_limit" and stp is not None and lim is not None:
                if not triggered and ((side == "long" and candle.high >= stp) or (side == "short" and candle.low <= stp)):
                    triggered = True
                    self.conn.execute("UPDATE working_orders SET triggered = 1 WHERE id = ?", (o["id"],))
                if triggered and ((side == "long" and candle.low <= lim) or (side == "short" and candle.high >= lim)):
                    filled_px = lim
                    is_maker = False

            if filled_px is not None:
                if not allow_new_entries and not bool(o["reduce_only"]):
                    cur_pos = self.conn.execute("SELECT side FROM positions WHERE symbol = ?", (sym,)).fetchone()
                    if cur_pos is None or str(cur_pos["side"]) == side:
                        continue
                self.conn.execute("UPDATE working_orders SET status = 'filled' WHERE id = ?", (o["id"],))
                fill = self._fill_entry_or_reduce(
                    symbol=sym,
                    side=side,
                    qty=float(o["qty"]),
                    ref_price=filled_px,
                    is_maker=is_maker,
                    orderbook=orderbook,
                    ts_ms=ts_ms,
                    stop_loss=o["stop_loss"],
                    take_profit=o["take_profit"],
                    trailing_stop_pct=o["trailing_stop_pct"],
                    session=str(o["session"]),
                    regime=str(o["regime"]),
                    reduce_only=bool(o["reduce_only"]),
                    reason=f"{otype}_fill",
                    breakeven_r=o["breakeven_r"],
                    scale_out_r=o["scale_out_r"],
                    scale_out_fraction=o["scale_out_fraction"],
                )
                events.append({"event": "order_filled", "order_id": o["id"], **fill})
                filled_on_this_bar = True

        # 2. Evaluate open position trailing stop + bracket SL/TP (conservative: SL checked before TP)
        pos = self.conn.execute("SELECT * FROM positions WHERE symbol = ?", (sym,)).fetchone()
        dur_ms = max(0, int(bar_duration_ms))
        pos_eligible = (
            pos is not None
            and ((ts_ms + dur_ms > int(pos["opened_at"])) if dur_ms > 0 else (ts_ms >= int(pos["opened_at"])))
        )
        if pos_eligible and pos is not None:
            side = str(pos["side"])
            sl = float(pos["stop_loss"]) if pos["stop_loss"] is not None else None
            tp = float(pos["take_profit"]) if pos["take_profit"] is not None else None
            tr_pct = float(pos["trailing_stop_pct"]) if pos["trailing_stop_pct"] is not None else None
            anchor = float(pos["trailing_anchor"]) if pos["trailing_anchor"] is not None else float(pos["entry_price"])

            # For a mid-candle fill (ts_ms < opened_at < ts_ms + dur_ms) or an order filled intrabar
            # on this bar, intrabar high/low may predate entry; evaluate strictly against candle.close.
            mid_candle = (ts_ms < int(pos["opened_at"])) or filled_on_this_bar
            eval_open = candle.close if mid_candle else candle.open
            eval_high = candle.close if mid_candle else candle.high
            eval_low = candle.close if mid_candle else candle.low
            exit_ts_ms = (ts_ms + dur_ms) if mid_candle else ts_ms

            # Check SL/TP BEFORE ratcheting trailing stop with this bar's high/low (conservative causality)
            hit_reason: str | None = None
            hit_px: float | None = None
            is_maker_exit = False
            if side == "long":
                if sl is not None and eval_low <= sl:
                    hit_reason = "trailing_stop" if tr_pct else "stop_loss"
                    hit_px = min(eval_open, sl) if eval_open <= sl else sl
                elif tp is not None and eval_high >= tp:
                    hit_reason = "take_profit"
                    hit_px = tp if mid_candle else (max(eval_open, tp) if eval_open >= tp else tp)
                    is_maker_exit = True
            else:
                if sl is not None and eval_high >= sl:
                    hit_reason = "trailing_stop" if tr_pct else "stop_loss"
                    hit_px = max(eval_open, sl) if eval_open >= sl else sl
                elif tp is not None and eval_low <= tp:
                    hit_reason = "take_profit"
                    hit_px = tp if mid_candle else (min(eval_open, tp) if eval_open <= tp else tp)
                    is_maker_exit = True

            if hit_reason and hit_px is not None:
                exit_side = "short" if side == "long" else "long"
                qty_f = float(pos["qty"])
                exec_res = estimate_execution_price(
                    exit_side,
                    hit_px,
                    qty_f * hit_px,
                    fallback_slippage_bps=self.slippage_bps,
                    orderbook=orderbook,
                    is_maker=is_maker_exit,
                )
                fee_bps = self.maker_fee_bps if is_maker_exit else self.taker_fee_bps
                fee_usd = exec_res.fill_price * qty_f * (fee_bps / 10_000.0)
                closed = self._reduce_position_row(
                    pos,
                    close_qty=qty_f,
                    exit_price=exec_res.fill_price,
                    fee_usd=fee_usd,
                    ts_ms=exit_ts_ms,
                    reason=hit_reason,
                )
                events.append({"event": "position_closed", **closed})
            else:
                # Asymmetric exit management (strictly causal on post-entry bar):
                # 1. Partial scale-out at +scale_out_r * initial_risk
                init_risk = float(pos["initial_risk"]) if pos["initial_risk"] is not None else 0.0
                entry_px = float(pos["entry_price"])
                be_r = float(pos["breakeven_r"]) if pos["breakeven_r"] is not None else None
                so_r = float(pos["scale_out_r"]) if pos["scale_out_r"] is not None else None
                so_frac = float(pos["scale_out_fraction"]) if pos["scale_out_fraction"] is not None else None
                be_done = int(pos["breakeven_done"] or 0)
                so_done = int(pos["scale_out_done"] or 0)

                if init_risk > 0 and so_r is not None and so_r > 0 and not so_done and so_frac and 0.05 <= so_frac <= 0.9:
                    so_px = entry_px + so_r * init_risk if side == "long" else entry_px - so_r * init_risk
                    hit_so = (eval_high >= so_px) if side == "long" else (eval_low <= so_px)
                    if hit_so:
                        close_qty = round(float(pos["qty"]) * so_frac, 6)
                        if close_qty > 0 and close_qty < float(pos["qty"]):
                            fee_usd = (close_qty * so_px) * (self.maker_fee_bps / 10_000.0)
                            partial = self._reduce_position_row(
                                pos,
                                close_qty=close_qty,
                                exit_price=so_px,
                                fee_usd=fee_usd,
                                ts_ms=exit_ts_ms,
                                reason="partial_scale_out",
                            )
                            self.conn.execute("UPDATE positions SET scale_out_done = 1 WHERE symbol = ?", (sym,))
                            events.append({"event": "partial_scale_out", **partial})

                # 2. Automatic move-to-breakeven at +breakeven_r * initial_risk
                if init_risk > 0 and be_r is not None and be_r > 0 and not be_done:
                    be_trigger = entry_px + be_r * init_risk if side == "long" else entry_px - be_r * init_risk
                    hit_be = (eval_high >= be_trigger) if side == "long" else (eval_low <= be_trigger)
                    if hit_be and (
                        (side == "long" and (sl is None or entry_px > sl))
                        or (side == "short" and (sl is None or entry_px < sl))
                    ):
                        sl = entry_px
                        self.conn.execute(
                            "UPDATE positions SET stop_loss = ?, breakeven_done = 1 WHERE symbol = ?",
                            (round(entry_px, 6), sym),
                        )
                        events.append({"event": "moved_to_breakeven", "symbol": sym, "stop_loss": round(entry_px, 6)})

                # 3. Ratchet trailing stop causally for subsequent bars
                if tr_pct is not None and tr_pct > 0:
                    if side == "long" and eval_high > anchor:
                        new_anchor = eval_high
                        new_sl = new_anchor * (1.0 - tr_pct / 100.0)
                        if sl is None or new_sl > sl:
                            self.conn.execute(
                                "UPDATE positions SET stop_loss = ?, trailing_anchor = ? WHERE symbol = ?",
                                (round(new_sl, 6), round(new_anchor, 6), sym),
                            )
                    elif side == "short" and eval_low < anchor:
                        new_anchor = eval_low
                        new_sl = new_anchor * (1.0 + tr_pct / 100.0)
                        if sl is None or new_sl < sl:
                            self.conn.execute(
                                "UPDATE positions SET stop_loss = ?, trailing_anchor = ? WHERE symbol = ?",
                                (round(new_sl, 6), round(new_anchor, 6), sym),
                            )

        self._record_equity_point(ts_ms)
        self.conn.commit()
        return events

    # --- Persisted Regime-Aware Learner Weights ---

    def save_learner_weight(
        self,
        *,
        agent: str,
        session: str,
        regime: str,
        trades: int,
        wins: int,
        alpha: float,
        beta: float,
        ewma_r: float,
        ewma_pnl: float,
        weight: float,
    ) -> None:
        with self._lock:
            self.conn.execute(
                """INSERT INTO learner_weights(
                       agent, session, regime, trades, wins, alpha, beta,
                       ewma_r, ewma_pnl, weight, updated_at
                   ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                   ON CONFLICT(agent, session, regime) DO UPDATE SET
                       trades=excluded.trades, wins=excluded.wins, alpha=excluded.alpha,
                       beta=excluded.beta, ewma_r=excluded.ewma_r, ewma_pnl=excluded.ewma_pnl,
                       weight=excluded.weight, updated_at=excluded.updated_at""",
                (agent, session, regime, trades, wins, alpha, beta, ewma_r, ewma_pnl, weight, time.time()),
            )
            self.conn.commit()

    def load_learner_weights(self) -> list[dict[str, Any]]:
        rows = self.conn.execute("SELECT * FROM learner_weights ORDER BY agent, session, regime").fetchall()
        return [dict(r) for r in rows]
