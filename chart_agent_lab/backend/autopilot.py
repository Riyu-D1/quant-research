"""Autonomous Paper-Trading Desk & Tournament-to-Paper Promotion (Chart Agent Lab v8).

Connects purged walk-forward Tournament results to the Live Paper Desk behind
strict honesty promotion gates (PASS verdict, positive net Sharpe at 2x costs,
drawdown within limit; paper-only manual override with explicit warning badge).
Includes a Live Drift Monitor comparing live paper performance against OOS
expectations and automatically pausing the promoted swarm + firing an alert on
drawdown or drift breach. Persists all state in SQLite.
"""
from __future__ import annotations

import json
import math
import sqlite3
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class PromotionGateResult:
    eligible: bool
    reasons: list[str]
    verdict: str
    sharpe_2x: float
    max_drawdown_pct: float
    max_drawdown_limit_pct: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "eligible": self.eligible,
            "reasons": list(self.reasons),
            "verdict": self.verdict,
            "sharpe_2x": round(self.sharpe_2x, 4),
            "max_drawdown_pct": round(self.max_drawdown_pct, 4),
            "max_drawdown_limit_pct": round(self.max_drawdown_limit_pct, 4),
        }


def evaluate_promotion_gate(
    candidate: dict[str, Any],
    *,
    max_drawdown_limit_pct: float = 15.0,
) -> PromotionGateResult:
    """Apply strict honesty gates before promoting a Tournament strategy to the live paper desk."""
    verdict = str(candidate.get("verdict") or candidate.get("badge") or "KILL").upper()
    sharpe_2x = float(candidate.get("sharpe_2x", candidate.get("stress_2x_sharpe", 0.0)) or 0.0)
    raw_dd = float(candidate.get("max_drawdown_pct", 0.0) or 0.0)
    # Normalize drawdown magnitude to positive percentage (e.g. 8.5 for 8.5%)
    dd_pct = abs(raw_dd)
    if 0.0 < dd_pct <= 1.0 and abs(raw_dd) <= 1.0 and candidate.get("max_drawdown_is_ratio"):
        dd_pct *= 100.0

    reasons: list[str] = []
    if verdict != "PASS":
        reasons.append(f"Tournament verdict is {verdict} (PASS required)")
    if sharpe_2x <= 0.0:
        reasons.append(f"2x-cost net Sharpe is {sharpe_2x:.2f} (must be > 0.0)")
    if dd_pct > max_drawdown_limit_pct:
        reasons.append(f"Max drawdown {dd_pct:.2f}% exceeds limit {max_drawdown_limit_pct:.2f}%")

    return PromotionGateResult(
        eligible=len(reasons) == 0,
        reasons=reasons,
        verdict=verdict,
        sharpe_2x=sharpe_2x,
        max_drawdown_pct=dd_pct,
        max_drawdown_limit_pct=max_drawdown_limit_pct,
    )


class AutopilotDesk:
    """SQLite-backed Autonomous Paper-Trading Desk and Live Drift Monitor."""

    def __init__(
        self,
        db_path: Path,
        *,
        max_drawdown_limit_pct: float = 15.0,
        min_drift_trades: int = 4,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.max_drawdown_limit_pct = float(max_drawdown_limit_pct)
        self.min_drift_trades = max(1, int(min_drift_trades))
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self.conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS autopilot_state (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    enabled INTEGER NOT NULL DEFAULT 0,
                    active_promotion_id TEXT,
                    paused INTEGER NOT NULL DEFAULT 0,
                    pause_reason TEXT NOT NULL DEFAULT '',
                    updated_at REAL NOT NULL,
                    last_bar_close_ms INTEGER NOT NULL DEFAULT 0,
                    last_bar_symbol TEXT NOT NULL DEFAULT ''
                );
                CREATE TABLE IF NOT EXISTS promoted_swarms (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    preset_id TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    interval TEXT NOT NULL,
                    verdict TEXT NOT NULL,
                    sharpe_1x REAL NOT NULL,
                    sharpe_2x REAL NOT NULL,
                    max_drawdown_pct REAL NOT NULL,
                    win_rate REAL NOT NULL,
                    dsr REAL NOT NULL,
                    trades INTEGER NOT NULL,
                    oos_expected_slippage_bps REAL NOT NULL DEFAULT 5.0,
                    manual_override INTEGER NOT NULL DEFAULT 0,
                    override_warning TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'active',
                    promoted_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS drift_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    promotion_id TEXT NOT NULL,
                    ts REAL NOT NULL,
                    live_trades INTEGER NOT NULL,
                    live_win_rate REAL NOT NULL,
                    live_sharpe REAL NOT NULL,
                    live_drawdown_pct REAL NOT NULL,
                    live_avg_slippage_bps REAL NOT NULL,
                    expected_win_rate REAL NOT NULL,
                    expected_sharpe REAL NOT NULL,
                    expected_drawdown_pct REAL NOT NULL,
                    drift_score REAL NOT NULL,
                    breached INTEGER NOT NULL,
                    breach_reasons TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS autopilot_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    event_type TEXT NOT NULL,
                    promotion_id TEXT,
                    severity TEXT NOT NULL,
                    message TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS autopilot_decisions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    promotion_id TEXT,
                    symbol TEXT NOT NULL,
                    interval TEXT NOT NULL,
                    bar_open_ms INTEGER NOT NULL,
                    bar_close_ms INTEGER NOT NULL,
                    action TEXT NOT NULL,
                    direction TEXT NOT NULL DEFAULT '',
                    conviction_pct REAL NOT NULL DEFAULT 0,
                    skip_reason TEXT NOT NULL DEFAULT '',
                    source TEXT NOT NULL DEFAULT '',
                    consensus_json TEXT NOT NULL DEFAULT '{}',
                    order_json TEXT NOT NULL DEFAULT '{}'
                );
                """
            )
            cols = {row[1] for row in self.conn.execute("PRAGMA table_info(autopilot_state)").fetchall()}
            if "last_bar_close_ms" not in cols:
                self.conn.execute("ALTER TABLE autopilot_state ADD COLUMN last_bar_close_ms INTEGER NOT NULL DEFAULT 0")
            if "last_bar_symbol" not in cols:
                self.conn.execute("ALTER TABLE autopilot_state ADD COLUMN last_bar_symbol TEXT NOT NULL DEFAULT ''")
            row = self.conn.execute("SELECT id FROM autopilot_state WHERE id = 1").fetchone()
            if row is None:
                self.conn.execute(
                    "INSERT INTO autopilot_state(id, enabled, active_promotion_id, paused, pause_reason, updated_at) "
                    "VALUES (1, 0, NULL, 0, '', ?)",
                    (time.time(),),
                )
            self.conn.commit()

    def close_db(self) -> None:
        with self._lock:
            self.conn.close()

    def _log_event(self, event_type: str, message: str, *, promotion_id: str | None = None, severity: str = "info") -> None:
        self.conn.execute(
            "INSERT INTO autopilot_events(ts, event_type, promotion_id, severity, message) VALUES (?, ?, ?, ?, ?)",
            (time.time(), event_type, promotion_id, severity, message),
        )

    def promote(
        self,
        candidate: dict[str, Any],
        *,
        symbol: str = "BTCUSDT",
        interval: str = "5m",
        manual_override: bool = False,
        max_drawdown_limit_pct: float | None = None,
    ) -> dict[str, Any]:
        """Promote a Tournament strategy/swarm to the live paper desk after honesty gate checks."""
        dd_limit = float(max_drawdown_limit_pct if max_drawdown_limit_pct is not None else self.max_drawdown_limit_pct)
        gate = evaluate_promotion_gate(candidate, max_drawdown_limit_pct=dd_limit)
        if not gate.eligible and not manual_override:
            raise ValueError("Promotion blocked by honesty gate: " + "; ".join(gate.reasons))

        override_warning = ""
        if not gate.eligible and manual_override:
            override_warning = (
                "PAPER-ONLY MANUAL OVERRIDE — Strategy failed honesty gate: " + "; ".join(gate.reasons)
            )

        pid = f"promo-{uuid.uuid4().hex[:8]}"
        name = str(candidate.get("name") or candidate.get("preset_id") or "custom_swarm")
        preset_id = str(candidate.get("preset_id") or name)
        sharpe_1x = float(candidate.get("sharpe_1x", candidate.get("net_sharpe", 0.0)) or 0.0)
        win_rate = float(candidate.get("win_rate", 0.5) or 0.5)
        if win_rate > 1.0:
            win_rate /= 100.0
        dsr = float(candidate.get("dsr", 0.0) or 0.0)
        trades = int(candidate.get("trades", candidate.get("oos_trades", 0)) or 0)
        exp_slip = float(candidate.get("oos_expected_slippage_bps", 5.0) or 5.0)
        now = time.time()

        with self._lock:
            # Retire previously active promotions
            self.conn.execute("UPDATE promoted_swarms SET status = 'retired' WHERE status = 'active'")
            self.conn.execute(
                """INSERT INTO promoted_swarms(
                       id, name, preset_id, symbol, interval, verdict, sharpe_1x, sharpe_2x,
                       max_drawdown_pct, win_rate, dsr, trades, oos_expected_slippage_bps,
                       manual_override, override_warning, status, promoted_at
                   ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', ?)""",
                (
                    pid,
                    name,
                    preset_id,
                    symbol.strip().upper(),
                    interval.strip(),
                    gate.verdict,
                    sharpe_1x,
                    gate.sharpe_2x,
                    gate.max_drawdown_pct,
                    win_rate,
                    dsr,
                    trades,
                    exp_slip,
                    1 if (not gate.eligible and manual_override) else 0,
                    override_warning,
                    now,
                ),
            )
            self.conn.execute(
                "UPDATE autopilot_state SET enabled = 1, active_promotion_id = ?, paused = 0, pause_reason = '', updated_at = ? WHERE id = 1",
                (pid, now),
            )
            self._log_event(
                "promoted",
                f"Promoted {name} ({symbol.upper()} {interval}) to Live Paper Desk"
                + (f" [{override_warning}]" if override_warning else " [PASS]"),
                promotion_id=pid,
                severity="warning" if override_warning else "info",
            )
            self.conn.commit()
            return self.get_promotion(pid) or {}

    def get_promotion(self, promotion_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self.conn.execute("SELECT * FROM promoted_swarms WHERE id = ?", (promotion_id,)).fetchone()
            return self._row_to_promo(row) if row else None

    @staticmethod
    def _row_to_promo(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": str(row["id"]),
            "name": str(row["name"]),
            "preset_id": str(row["preset_id"]),
            "symbol": str(row["symbol"]),
            "interval": str(row["interval"]),
            "verdict": str(row["verdict"]),
            "sharpe_1x": round(float(row["sharpe_1x"]), 4),
            "sharpe_2x": round(float(row["sharpe_2x"]), 4),
            "max_drawdown_pct": round(float(row["max_drawdown_pct"]), 4),
            "win_rate": round(float(row["win_rate"]), 4),
            "dsr": round(float(row["dsr"]), 4),
            "trades": int(row["trades"]),
            "oos_expected_slippage_bps": round(float(row["oos_expected_slippage_bps"]), 3),
            "manual_override": bool(row["manual_override"]),
            "override_warning": str(row["override_warning"] or ""),
            "status": str(row["status"]),
            "promoted_at": float(row["promoted_at"]),
        }

    def pause(self, reason: str, *, severity: str = "warning") -> dict[str, Any]:
        with self._lock:
            st = self.conn.execute("SELECT active_promotion_id FROM autopilot_state WHERE id = 1").fetchone()
            pid = str(st["active_promotion_id"]) if st and st["active_promotion_id"] else None
            now = time.time()
            self.conn.execute(
                "UPDATE autopilot_state SET paused = 1, pause_reason = ?, updated_at = ? WHERE id = 1",
                (reason, now),
            )
            if pid:
                self.conn.execute("UPDATE promoted_swarms SET status = 'paused' WHERE id = ?", (pid,))
            self._log_event("paused", reason, promotion_id=pid, severity=severity)
            self.conn.commit()
            return self.status()

    def resume(self) -> dict[str, Any]:
        with self._lock:
            st = self.conn.execute("SELECT active_promotion_id FROM autopilot_state WHERE id = 1").fetchone()
            pid = str(st["active_promotion_id"]) if st and st["active_promotion_id"] else None
            now = time.time()
            self.conn.execute(
                "UPDATE autopilot_state SET paused = 0, pause_reason = '', updated_at = ? WHERE id = 1",
                (now,),
            )
            if pid:
                self.conn.execute("UPDATE promoted_swarms SET status = 'active' WHERE id = ?", (pid,))
            self._log_event("resumed", "Autopilot paper desk resumed", promotion_id=pid, severity="info")
            self.conn.commit()
            return self.status()

    def evaluate_drift(
        self,
        *,
        live_trades: list[dict[str, Any]],
        current_drawdown_pct: float,
        risk_drawdown_limit_pct: float = 5.0,
        live_avg_slippage_bps: float | None = None,
        risk_guard: Any | None = None,
        alert_engine: Any | None = None,
    ) -> dict[str, Any]:
        """Compare live paper metrics against promoted swarm OOS expectations; auto-pause on breach."""
        with self._lock:
            st = self.conn.execute("SELECT * FROM autopilot_state WHERE id = 1").fetchone()
            pid = str(st["active_promotion_id"]) if st and st["active_promotion_id"] else None
            if not pid:
                return {"active": False, "breached": False, "reasons": [], "message": "No promoted swarm active"}
            promo_row = self.conn.execute("SELECT * FROM promoted_swarms WHERE id = ?", (pid,)).fetchone()
            if promo_row is None:
                return {"active": False, "breached": False, "reasons": [], "message": "Promoted swarm not found"}
            promo = self._row_to_promo(promo_row)

            n = len(live_trades)
            returns: list[float] = []
            wins = 0
            for t in live_trades:
                notional = max(float(t.get("entry_price", 0.0)) * float(t.get("qty", t.get("closed_qty", 0.0))), 1e-9)
                pnl = float(t.get("roundtrip_net_pnl", t.get("net_pnl", 0.0)))
                ret = pnl / notional
                returns.append(ret)
                if pnl > 0:
                    wins += 1

            live_wr = (wins / n) if n > 0 else promo["win_rate"]
            if n >= 2:
                mean_r = sum(returns) / n
                var_r = sum((r - mean_r) ** 2 for r in returns) / max(1, n - 1)
                live_sharpe = (mean_r / math.sqrt(var_r) * math.sqrt(n)) if var_r > 1e-12 else 0.0
            else:
                live_sharpe = 0.0

            dd_pct = abs(float(current_drawdown_pct))
            avg_slip = float(live_avg_slippage_bps if live_avg_slippage_bps is not None else promo["oos_expected_slippage_bps"])

            reasons: list[str] = []
            dd_thresh = max(0.5, float(risk_drawdown_limit_pct))
            if dd_pct >= dd_thresh:
                reasons.append(f"Live drawdown {dd_pct:.2f}% breached Risk Guard limit {dd_thresh:.2f}%")
            if n >= self.min_drift_trades and (promo["win_rate"] - live_wr) >= 0.20:
                reasons.append(
                    f"Live win rate {live_wr * 100:.1f}% drifted >20pp below OOS expectation {promo['win_rate'] * 100:.1f}%"
                )
            if n >= self.min_drift_trades and promo["sharpe_1x"] > 0.0 and live_sharpe < -0.5:
                reasons.append(f"Live Sharpe {live_sharpe:.2f} collapsed vs OOS {promo['sharpe_1x']:.2f}")
            if n >= max(3, self.min_drift_trades - 1) and avg_slip > max(1.0, promo["oos_expected_slippage_bps"]) * 2.5:
                reasons.append(
                    f"Live slippage {avg_slip:.1f} bps exceeded 2.5x OOS expectation ({promo['oos_expected_slippage_bps']:.1f} bps)"
                )

            wr_gap = max(0.0, promo["win_rate"] - live_wr)
            dd_ratio = dd_pct / dd_thresh
            drift_score = round(min(100.0, wr_gap * 100.0 + dd_ratio * 40.0), 2)
            breached = len(reasons) > 0
            now = time.time()

            self.conn.execute(
                """INSERT INTO drift_history(
                       promotion_id, ts, live_trades, live_win_rate, live_sharpe, live_drawdown_pct,
                       live_avg_slippage_bps, expected_win_rate, expected_sharpe, expected_drawdown_pct,
                       drift_score, breached, breach_reasons
                   ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    pid,
                    now,
                    n,
                    round(live_wr, 4),
                    round(live_sharpe, 4),
                    round(dd_pct, 4),
                    round(avg_slip, 3),
                    promo["win_rate"],
                    promo["sharpe_1x"],
                    promo["max_drawdown_pct"],
                    drift_score,
                    1 if breached else 0,
                    json.dumps(reasons),
                ),
            )

            if breached:
                pause_msg = "Autopilot drift auto-pause: " + "; ".join(reasons)
                self.conn.execute(
                    "UPDATE autopilot_state SET paused = 1, pause_reason = ?, updated_at = ? WHERE id = 1",
                    (pause_msg, now),
                )
                self.conn.execute("UPDATE promoted_swarms SET status = 'paused' WHERE id = ?", (pid,))
                self._log_event("drift_auto_pause", pause_msg, promotion_id=pid, severity="critical")
                if risk_guard is not None and dd_pct >= dd_thresh:
                    risk_guard.emergency_paused = True
                if alert_engine is not None and hasattr(alert_engine, "record_system_alert"):
                    alert_engine.record_system_alert(promo["symbol"], pause_msg)
            self.conn.commit()

            return {
                "active": True,
                "promotion_id": pid,
                "promotion_name": promo["name"],
                "live_trades": n,
                "live_win_rate": round(live_wr, 4),
                "live_sharpe": round(live_sharpe, 4),
                "live_drawdown_pct": round(dd_pct, 4),
                "live_avg_slippage_bps": round(avg_slip, 3),
                "expected_win_rate": promo["win_rate"],
                "expected_sharpe": promo["sharpe_1x"],
                "expected_drawdown_pct": promo["max_drawdown_pct"],
                "expected_slippage_bps": promo["oos_expected_slippage_bps"],
                "drift_score": drift_score,
                "breached": breached,
                "auto_paused": breached,
                "reasons": reasons,
            }

    def claim_bar(self, symbol: str, bar_close_ms: int) -> bool:
        """Atomically claim a closed bar for Autopilot evaluation. Returns False if already processed."""
        sym = symbol.strip().upper()
        close_ms = int(bar_close_ms)
        with self._lock:
            st = self.conn.execute(
                "SELECT last_bar_close_ms, last_bar_symbol FROM autopilot_state WHERE id = 1"
            ).fetchone()
            prev_sym = str(st["last_bar_symbol"] or "") if st else ""
            prev_close = int(st["last_bar_close_ms"] or 0) if st else 0
            if prev_sym == sym and close_ms <= prev_close:
                return False
            self.conn.execute(
                "UPDATE autopilot_state SET last_bar_close_ms = ?, last_bar_symbol = ?, updated_at = ? WHERE id = 1",
                (close_ms, sym, time.time()),
            )
            self.conn.commit()
            return True

    def last_claimed_bar(self) -> tuple[str, int]:
        with self._lock:
            st = self.conn.execute(
                "SELECT last_bar_close_ms, last_bar_symbol FROM autopilot_state WHERE id = 1"
            ).fetchone()
            if st is None:
                return "", 0
            return str(st["last_bar_symbol"] or ""), int(st["last_bar_close_ms"] or 0)

    def record_decision(
        self,
        *,
        promotion_id: str | None,
        symbol: str,
        interval: str,
        bar_open_ms: int,
        bar_close_ms: int,
        action: str,
        direction: str = "",
        conviction_pct: float = 0.0,
        skip_reason: str = "",
        source: str = "",
        consensus: dict[str, Any] | None = None,
        order: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload = {
            "ts": time.time(),
            "promotion_id": promotion_id,
            "symbol": symbol.strip().upper(),
            "interval": interval,
            "bar_open_ms": int(bar_open_ms),
            "bar_close_ms": int(bar_close_ms),
            "action": action,
            "direction": direction,
            "conviction_pct": round(float(conviction_pct), 2),
            "skip_reason": skip_reason,
            "source": source,
            "consensus": consensus or {},
            "order": order or {},
        }
        with self._lock:
            self.conn.execute(
                """INSERT INTO autopilot_decisions(
                       ts, promotion_id, symbol, interval, bar_open_ms, bar_close_ms,
                       action, direction, conviction_pct, skip_reason, source, consensus_json, order_json
                   ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    payload["ts"],
                    promotion_id,
                    payload["symbol"],
                    interval,
                    payload["bar_open_ms"],
                    payload["bar_close_ms"],
                    action,
                    direction,
                    payload["conviction_pct"],
                    skip_reason,
                    source,
                    json.dumps(payload["consensus"]),
                    json.dumps(payload["order"]),
                ),
            )
            severity = "warning" if action in {"skip", "error"} else "info"
            summary = skip_reason or f"{action} {direction} conviction {payload['conviction_pct']:.0f}%"
            self._log_event("decision", f"{payload['symbol']} {interval}: {summary}", promotion_id=promotion_id, severity=severity)
            self.conn.commit()
        return payload

    def list_decisions(self, limit: int = 40) -> list[dict[str, Any]]:
        with self._lock:
            rows = self.conn.execute(
                "SELECT * FROM autopilot_decisions ORDER BY id DESC LIMIT ?",
                (max(1, min(int(limit), 200)),),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            out.append({
                "id": int(r["id"]),
                "ts": float(r["ts"]),
                "promotion_id": str(r["promotion_id"]) if r["promotion_id"] else None,
                "symbol": str(r["symbol"]),
                "interval": str(r["interval"]),
                "bar_open_ms": int(r["bar_open_ms"]),
                "bar_close_ms": int(r["bar_close_ms"]),
                "action": str(r["action"]),
                "direction": str(r["direction"] or ""),
                "conviction_pct": float(r["conviction_pct"] or 0.0),
                "skip_reason": str(r["skip_reason"] or ""),
                "source": str(r["source"] or ""),
                "consensus": json.loads(str(r["consensus_json"] or "{}")),
                "order": json.loads(str(r["order_json"] or "{}")),
            })
        return out

    def status(self) -> dict[str, Any]:
        with self._lock:
            st = self.conn.execute("SELECT * FROM autopilot_state WHERE id = 1").fetchone()
            active_id = str(st["active_promotion_id"]) if st and st["active_promotion_id"] else None
            active_promo = self.get_promotion(active_id) if active_id else None
            promos = [
                self._row_to_promo(r)
                for r in self.conn.execute("SELECT * FROM promoted_swarms ORDER BY promoted_at DESC LIMIT 20").fetchall()
            ]
            drifts = [
                {
                    "id": int(r["id"]),
                    "promotion_id": str(r["promotion_id"]),
                    "ts": float(r["ts"]),
                    "live_trades": int(r["live_trades"]),
                    "live_win_rate": float(r["live_win_rate"]),
                    "live_sharpe": float(r["live_sharpe"]),
                    "live_drawdown_pct": float(r["live_drawdown_pct"]),
                    "live_avg_slippage_bps": float(r["live_avg_slippage_bps"]),
                    "expected_win_rate": float(r["expected_win_rate"]),
                    "expected_sharpe": float(r["expected_sharpe"]),
                    "drift_score": float(r["drift_score"]),
                    "breached": bool(r["breached"]),
                    "reasons": json.loads(str(r["breach_reasons"] or "[]")),
                }
                for r in self.conn.execute("SELECT * FROM drift_history ORDER BY id DESC LIMIT 30").fetchall()
            ]
            events = [
                {
                    "id": int(r["id"]),
                    "ts": float(r["ts"]),
                    "event_type": str(r["event_type"]),
                    "promotion_id": str(r["promotion_id"]) if r["promotion_id"] else None,
                    "severity": str(r["severity"]),
                    "message": str(r["message"]),
                }
                for r in self.conn.execute("SELECT * FROM autopilot_events ORDER BY id DESC LIMIT 30").fetchall()
            ]
            decisions = self.list_decisions(40)
            return {
                "enabled": bool(st["enabled"]) if st else False,
                "paused": bool(st["paused"]) if st else False,
                "pause_reason": str(st["pause_reason"] or "") if st else "",
                "active_promotion": active_promo,
                "promoted_swarms": promos,
                "latest_drift": drifts[0] if drifts else None,
                "drift_history": drifts,
                "events": events,
                "decisions": decisions,
                "latest_decision": decisions[0] if decisions else None,
                "last_bar_symbol": str(st["last_bar_symbol"] or "") if st else "",
                "last_bar_close_ms": int(st["last_bar_close_ms"] or 0) if st else 0,
                "max_drawdown_limit_pct": self.max_drawdown_limit_pct,
                "db_path": str(self.db_path),
            }
