"""Edge Analytics & Real-Time Alert Engine for Chart Agent Lab v6.

Provides:
- Underwater drawdown series aligned with equity curves
- Trading Session Heatmap (Asia / London / New York / After-Hours UTC)
- Pattern & Regime PnL Attribution (win rate, net PnL, expectancy, fee drag)
- Persistent SQLite-backed Real-Time AlertEngine for price level crosses,
  candlestick/orderflow patterns, and Swarm Consensus conviction thresholds
  with bar/cooldown deduplication.
"""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .engine import Candle
from .regimes import compute_session_regime_breakdown


def utc_session_bucket(timestamp_ms: float | None) -> str:
    """Classify a Unix timestamp (ms or s) into Asia / London / New York / Rollover UTC session."""
    if not timestamp_ms:
        return "Unknown"
    ts = float(timestamp_ms)
    if ts > 1e12:
        ts = ts / 1000.0
    hour = datetime.fromtimestamp(ts, tz=UTC).hour
    if 0 <= hour < 8:
        return "Asia (00-08 UTC)"
    if 8 <= hour < 13:
        return "London (08-13 UTC)"
    if 13 <= hour < 21:
        return "New York (13-21 UTC)"
    return "Rollover (21-24 UTC)"


def compute_underwater_drawdown(equity_curve: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compute underwater drawdown percentage series from an equity curve."""
    peak = 0.0
    out: list[dict[str, Any]] = []
    for pt in equity_curve:
        eq = float(pt.get("equity", 0.0))
        peak = max(peak, eq)
        dd_pct = ((eq - peak) / peak) * 100.0 if peak > 0 else 0.0
        out.append({
            "time": pt.get("time"),
            "equity": round(eq, 2),
            "drawdown_pct": round(dd_pct, 4),
        })
    return out


def _summarize_bucket(label: str, trades: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(trades)
    if n == 0:
        return {
            "label": label,
            "trades": 0,
            "wins": 0,
            "win_rate": 0.0,
            "net_pnl": 0.0,
            "expectancy": 0.0,
            "total_fees": 0.0,
            "profit_factor": 0.0,
        }
    pnls = [float(t.get("pnl") or 0.0) for t in trades]
    fees = sum(float(t.get("fee") or 0.0) for t in trades)
    wins = sum(1 for p in pnls if p > 0)
    gross_win = sum(p for p in pnls if p > 0)
    gross_loss = abs(sum(p for p in pnls if p < 0))
    net_pnl = sum(pnls)
    pf = (gross_win / gross_loss) if gross_loss > 1e-9 else (99.0 if gross_win > 0 else 0.0)
    return {
        "label": label,
        "trades": n,
        "wins": wins,
        "win_rate": round(wins / n, 4),
        "net_pnl": round(net_pnl, 4),
        "expectancy": round(net_pnl / n, 4),
        "total_fees": round(fees, 4),
        "profit_factor": round(min(pf, 99.0), 3),
    }


def compute_edge_analytics(
    trades: list[dict[str, Any]],
    candles: list[dict[str, Any]] | None = None,
    equity_curve: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute underwater drawdown, UTC session heatmap, and pattern/regime PnL attribution."""
    closed = [t for t in trades if t.get("pnl") is not None]
    candle_times: list[int] = [int(c.get("open_time", 0)) for c in (candles or [])]

    sessions_order = [
        "Asia (00-08 UTC)",
        "London (08-13 UTC)",
        "New York (13-21 UTC)",
        "Rollover (21-24 UTC)",
    ]
    by_session: dict[str, list[dict[str, Any]]] = {s: [] for s in sessions_order}
    by_pattern: dict[str, list[dict[str, Any]]] = {}
    by_regime: dict[str, list[dict[str, Any]]] = {}

    for t in closed:
        ts = t.get("open_time") or t.get("opened_at") or t.get("time")
        if ts is None and candle_times:
            oi = int(t.get("opened_index", 0) or 0)
            if 0 <= oi < len(candle_times):
                ts = candle_times[oi]
        sess = utc_session_bucket(ts)
        by_session.setdefault(sess, []).append(t)

        pats = t.get("patterns") or []
        if not pats:
            pats = ["untagged"]
        for p in pats:
            key = str(p).strip() or "untagged"
            by_pattern.setdefault(key, []).append(t)

        reg = str(t.get("regime_label") or "unknown").strip() or "unknown"
        by_regime.setdefault(reg, []).append(t)

    session_heatmap = [_summarize_bucket(s, by_session.get(s, [])) for s in sessions_order]
    if by_session.get("Unknown"):
        session_heatmap.append(_summarize_bucket("Unknown", by_session["Unknown"]))

    pattern_attribution = sorted(
        [_summarize_bucket(k, v) for k, v in by_pattern.items()],
        key=lambda r: (r["net_pnl"], r["trades"]),
        reverse=True,
    )
    regime_attribution = sorted(
        [_summarize_bucket(k, v) for k, v in by_regime.items()],
        key=lambda r: (r["net_pnl"], r["trades"]),
        reverse=True,
    )

    underwater = compute_underwater_drawdown(equity_curve or [])
    max_dd_pct = min((u["drawdown_pct"] for u in underwater), default=0.0)
    overall = _summarize_bucket("All Closed Trades", closed)
    candle_objs: list[Candle] | None = None
    if candles:
        candle_objs = [
            c if isinstance(c, Candle) else Candle(
                open_time=int(c.get("open_time", 0)),
                open=float(c.get("open", 0.0)),
                high=float(c.get("high", 0.0)),
                low=float(c.get("low", 0.0)),
                close=float(c.get("close", 0.0)),
                volume=float(c.get("volume", 0.0)),
            )
            for c in candles
        ]
    session_regime_breakdown = compute_session_regime_breakdown(closed, candles=candle_objs)

    return {
        "overall": overall,
        "max_drawdown_pct": round(max_dd_pct, 4),
        "underwater": underwater,
        "session_heatmap": session_heatmap,
        "pattern_attribution": pattern_attribution,
        "regime_attribution": regime_attribution,
        "session_regime_breakdown": session_regime_breakdown,
    }


class AlertEngine:
    """Persistent alert rule manager & real-time evaluator with cooldown/bar dedup."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.execute(
            """CREATE TABLE IF NOT EXISTS alert_rules (
                id TEXT PRIMARY KEY,
                kind TEXT NOT NULL,
                symbol TEXT NOT NULL,
                config_json TEXT NOT NULL,
                enabled INTEGER NOT NULL DEFAULT 1,
                cooldown_sec REAL NOT NULL DEFAULT 60.0,
                last_triggered_at REAL NOT NULL DEFAULT 0.0,
                last_bar_time INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
            )"""
        )
        self.conn.execute(
            """CREATE TABLE IF NOT EXISTS alert_events (
                id TEXT PRIMARY KEY,
                rule_id TEXT NOT NULL,
                kind TEXT NOT NULL,
                symbol TEXT NOT NULL,
                title TEXT NOT NULL,
                message TEXT NOT NULL,
                ts TEXT NOT NULL,
                bar_time INTEGER NOT NULL DEFAULT 0
            )"""
        )
        self.conn.commit()
        self._last_prices: dict[str, float] = {}

    def create_rule(
        self,
        *,
        kind: str,
        symbol: str = "BTCUSDT",
        config: dict[str, Any] | None = None,
        cooldown_sec: float = 60.0,
    ) -> dict[str, Any]:
        kind_l = kind.strip().lower()
        if kind_l not in {"price_cross", "pattern", "consensus"}:
            raise ValueError("kind must be one of: price_cross, pattern, consensus")
        cfg = dict(config or {})
        if kind_l == "price_cross":
            level = float(cfg.get("level", 0.0))
            if level <= 0:
                raise ValueError("price_cross requires a positive level")
            direction = str(cfg.get("direction", "above")).lower()
            if direction not in {"above", "below"}:
                raise ValueError("price_cross direction must be 'above' or 'below'")
            cfg = {"level": level, "direction": direction}
        elif kind_l == "pattern":
            pat = str(cfg.get("pattern_name", "")).strip()
            if not pat:
                raise ValueError("pattern alert requires pattern_name")
            cfg = {"pattern_name": pat}
        elif kind_l == "consensus":
            min_conv = max(0.1, min(1.0, float(cfg.get("min_conviction", 0.7))))
            side = str(cfg.get("side", "any")).lower()
            if side not in {"any", "long", "short"}:
                side = "any"
            cfg = {"min_conviction": round(min_conv, 3), "side": side}

        rule_id = f"alrt-{uuid.uuid4().hex[:8]}"
        now_iso = datetime.now(UTC).isoformat()
        sym = (symbol or "BTCUSDT").strip().upper()
        cd = max(0.0, min(86_400.0, float(cooldown_sec)))
        self.conn.execute(
            """INSERT INTO alert_rules(id, kind, symbol, config_json, enabled, cooldown_sec, last_triggered_at, last_bar_time, created_at)
               VALUES (?, ?, ?, ?, 1, ?, 0.0, 0, ?)""",
            (rule_id, kind_l, sym, json.dumps(cfg, sort_keys=True), cd, now_iso),
        )
        self.conn.commit()
        return self.get_rule(rule_id)  # type: ignore[return-value]

    def get_rule(self, rule_id: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT id, kind, symbol, config_json, enabled, cooldown_sec, last_triggered_at, last_bar_time, created_at FROM alert_rules WHERE id = ?",
            (rule_id,),
        ).fetchone()
        if not row:
            return None
        return {
            "id": row[0],
            "kind": row[1],
            "symbol": row[2],
            "config": json.loads(row[3]),
            "enabled": bool(row[4]),
            "cooldown_sec": float(row[5]),
            "last_triggered_at": float(row[6]),
            "last_bar_time": int(row[7]),
            "created_at": row[8],
        }

    def list_rules(self) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT id, kind, symbol, config_json, enabled, cooldown_sec, last_triggered_at, last_bar_time, created_at FROM alert_rules ORDER BY created_at DESC"
        ).fetchall()
        return [
            {
                "id": r[0],
                "kind": r[1],
                "symbol": r[2],
                "config": json.loads(r[3]),
                "enabled": bool(r[4]),
                "cooldown_sec": float(r[5]),
                "last_triggered_at": float(r[6]),
                "last_bar_time": int(r[7]),
                "created_at": r[8],
            }
            for r in rows
        ]

    def delete_rule(self, rule_id: str) -> bool:
        cur = self.conn.execute("DELETE FROM alert_rules WHERE id = ?", (rule_id,))
        self.conn.commit()
        return cur.rowcount > 0

    def set_enabled(self, rule_id: str, enabled: bool) -> dict[str, Any] | None:
        self.conn.execute("UPDATE alert_rules SET enabled = ? WHERE id = ?", (1 if enabled else 0, rule_id))
        self.conn.commit()
        return self.get_rule(rule_id)

    def recent_events(self, limit: int = 30) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT id, rule_id, kind, symbol, title, message, ts, bar_time FROM alert_events ORDER BY ts DESC LIMIT ?",
            (max(1, min(limit, 200)),),
        ).fetchall()
        return [
            {
                "id": r[0],
                "rule_id": r[1],
                "kind": r[2],
                "symbol": r[3],
                "title": r[4],
                "message": r[5],
                "ts": r[6],
                "bar_time": int(r[7]),
            }
            for r in rows
        ]

    def evaluate(
        self,
        *,
        symbol: str,
        price: float,
        bar_time: int = 0,
        patterns: list[str] | None = None,
        consensus: dict[str, Any] | None = None,
        now_ts: float | None = None,
    ) -> list[dict[str, Any]]:
        """Evaluate all enabled alert rules for `symbol` and return newly triggered events."""
        sym = (symbol or "BTCUSDT").strip().upper()
        now = float(now_ts if now_ts is not None else time.time())
        prev_price = self._last_prices.get(sym)
        self._last_prices[sym] = float(price)

        pats_lower = [str(p).lower() for p in (patterns or [])]
        fired: list[dict[str, Any]] = []

        for rule in self.list_rules():
            if not rule["enabled"]:
                continue
            if rule["symbol"] not in {sym, "*"}:
                continue
            if bar_time > 0 and rule["last_bar_time"] == bar_time:
                continue
            if rule["cooldown_sec"] > 0 and (now - rule["last_triggered_at"]) < rule["cooldown_sec"]:
                continue

            cfg = rule["config"]
            title = ""
            message = ""

            if rule["kind"] == "price_cross":
                level = float(cfg["level"])
                direction = cfg["direction"]
                crossed = False
                if direction == "above":
                    crossed = (price >= level) if prev_price is None else (prev_price < level <= price)
                else:
                    crossed = (price <= level) if prev_price is None else (prev_price > level >= price)
                if crossed:
                    title = f"{sym} crossed {direction} {level:g}"
                    message = f"{sym} price reached {price:.4f} ({direction} {level:g})."

            elif rule["kind"] == "pattern":
                needle = str(cfg.get("pattern_name", "")).lower()
                matched = [p for p in pats_lower if needle and needle in p]
                if matched:
                    title = f"{sym} pattern: {cfg['pattern_name']}"
                    message = f"Detected {', '.join(matched[:3])} on {sym} @ {price:.4f}."

            elif rule["kind"] == "consensus" and isinstance(consensus, dict):
                raw_conv = consensus.get("conviction")
                if raw_conv is None:
                    raw_conv = consensus.get("confidence")
                if raw_conv is None and consensus.get("conviction_pct") is not None:
                    raw_conv = float(consensus["conviction_pct"]) / 100.0
                conv = float(raw_conv or 0.0)
                if conv > 1.0:
                    conv = conv / 100.0
                side = str(
                    consensus.get("side")
                    or consensus.get("direction")
                    or consensus.get("action")
                    or "hold"
                ).lower()
                req_side = str(cfg.get("side", "any")).lower()
                min_conv = float(cfg.get("min_conviction", 0.7))
                if conv >= min_conv and side in {"long", "short"} and (req_side == "any" or req_side == side):
                    title = f"{sym} Swarm Consensus: {side.upper()} ({conv * 100:.0f}%)"
                    message = f"Swarm reached {conv * 100:.0f}% {side.upper()} conviction on {sym} @ {price:.4f}."

            if title:
                ev_id = f"ev-{uuid.uuid4().hex[:8]}"
                ts_iso = datetime.fromtimestamp(now, tz=UTC).isoformat()
                self.conn.execute(
                    "UPDATE alert_rules SET last_triggered_at = ?, last_bar_time = ? WHERE id = ?",
                    (now, int(bar_time), rule["id"]),
                )
                self.conn.execute(
                    """INSERT INTO alert_events(id, rule_id, kind, symbol, title, message, ts, bar_time)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                    (ev_id, rule["id"], rule["kind"], sym, title, message, ts_iso, int(bar_time)),
                )
                self.conn.commit()
                fired.append({
                    "id": ev_id,
                    "rule_id": rule["id"],
                    "kind": rule["kind"],
                    "symbol": sym,
                    "title": title,
                    "message": message,
                    "ts": ts_iso,
                    "bar_time": int(bar_time),
                })

        return fired

    def record_system_alert(self, symbol: str, message: str, *, title: str | None = None) -> dict[str, Any]:
        """Persist a system-generated alert (e.g. Autopilot drift auto-pause)."""
        ev_id = f"ev-{uuid.uuid4().hex[:8]}"
        sym = (symbol or "PORTFOLIO").strip().upper()
        ts_iso = datetime.now(UTC).isoformat()
        ev_title = title or f"{sym} Autopilot Drift Alert"
        self.conn.execute(
            """INSERT INTO alert_events(id, rule_id, kind, symbol, title, message, ts, bar_time)
               VALUES (?, 'system', 'autopilot', ?, ?, ?, ?, ?)""",
            (ev_id, sym, ev_title, message, ts_iso, int(time.time() * 1000)),
        )
        self.conn.commit()
        return {
            "id": ev_id,
            "rule_id": "system",
            "kind": "autopilot",
            "symbol": sym,
            "title": ev_title,
            "message": message,
            "ts": ts_iso,
            "bar_time": int(time.time() * 1000),
        }
