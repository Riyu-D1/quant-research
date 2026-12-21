"""Bar-by-Bar Chart Replay Engine for Chart Agent Lab v7.

Strictly causal: at replay cursor `t`, ONLY `candles[: t + 1]` are ever passed
to agents, MTF confluence, regime tagging, or summary metrics. Future candles
`candles[t + 1 :]` are hidden until the replay advances to them.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from .engine import Candle, run_replay
from .mtf import get_higher_timeframe_context
from .regimes import tag_bar_regime

ALLOWED_REPLAY_SPEEDS: tuple[int, ...] = (1, 2, 5, 10, 25, 50)


def normalize_replay_speed(speed: float) -> int:
    """Snap any requested speed to the nearest supported replay multiplier."""
    val = round(float(speed))
    return min(ALLOWED_REPLAY_SPEEDS, key=lambda s: abs(s - val))


def speed_to_delay_sec(speed: int) -> float:
    """Return the wall-clock delay in seconds between bar steps for `speed`."""
    s = normalize_replay_speed(speed)
    return round(1.0 / s, 4)


def filter_candles_by_date_range(
    candles: list[Candle],
    start_date: str | None = None,
    end_date: str | None = None,
) -> list[Candle]:
    """Filter candles to an optional ISO date range (YYYY-MM-DD or ISO-8601 UTC)."""
    if not candles or (not start_date and not end_date):
        return list(candles)

    def _parse_ms(raw: str, end_of_day: bool = False) -> int | None:
        text = raw.strip()
        if not text:
            return None
        try:
            if len(text) == 10:
                dt = datetime.fromisoformat(text).replace(tzinfo=UTC)
                if end_of_day:
                    dt = dt.replace(hour=23, minute=59, second=59, microsecond=999000)
            else:
                dt = datetime.fromisoformat(text)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=UTC)
            return int(dt.timestamp() * 1000)
        except ValueError:
            return None

    start_ms = _parse_ms(start_date, False) if start_date else None
    end_ms = _parse_ms(end_date, True) if end_date else None
    filtered = [
        c
        for c in candles
        if (start_ms is None or int(c.open_time) >= start_ms)
        and (end_ms is None or int(c.open_time) <= end_ms)
    ]
    if len(filtered) < 20:
        raise ValueError(
            f"Requested date range ({start_date or '..'} to {end_date or '..'}) matched only {len(filtered)} bars "
            f"(minimum 20 required) in the loaded candle window."
        )
    return filtered


@dataclass
class ReplaySession:
    """Stateful bar-by-bar chart replay session with strict zero-lookahead evaluation."""

    session_id: str
    symbol: str
    interval: str
    candles: list[Candle]
    source: str = "auto"
    fee_bps: float = 10.0
    slippage_bps: float = 5.0
    enable_committee: bool = True
    warmup_bars: int = 30
    start_date: str | None = None
    end_date: str | None = None
    speed: int = 1
    playing: bool = False
    cursor: int = 0
    _last_eval: dict[str, Any] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self.speed = normalize_replay_speed(self.speed)
        self.warmup_bars = max(0, min(self.warmup_bars, max(0, len(self.candles) - 1)))
        self.cursor = self.warmup_bars

    @property
    def total_bars(self) -> int:
        return len(self.candles)

    @property
    def is_finished(self) -> bool:
        return self.cursor >= max(0, len(self.candles) - 1)

    def play(self) -> None:
        if not self.is_finished:
            self.playing = True

    def pause(self) -> None:
        self.playing = False

    def set_speed(self, speed: float) -> int:
        self.speed = normalize_replay_speed(speed)
        return self.speed

    def reset(self) -> dict[str, Any]:
        self.playing = False
        self.cursor = self.warmup_bars
        return self.evaluate_at_cursor()

    def step(self, steps: int = 1) -> dict[str, Any]:
        """Advance replay cursor by `steps` (>= 1) and evaluate strictly causally."""
        inc = max(1, int(steps))
        self.cursor = min(max(0, len(self.candles) - 1), self.cursor + inc)
        if self.is_finished:
            self.playing = False
        return self.evaluate_at_cursor()

    def evaluate_at_cursor(self) -> dict[str, Any]:
        """Evaluate agents, MTF confluence, regime tag, and summary strictly on `candles[: cursor + 1]`."""
        if not self.candles:
            return {
                "session_id": self.session_id,
                "symbol": self.symbol,
                "interval": self.interval,
                "cursor": 0,
                "total_bars": 0,
                "playing": False,
                "speed": self.speed,
                "is_finished": True,
                "candles": [],
                "summary": {},
            }

        visible = self.candles[: self.cursor + 1]
        replay_res = run_replay(
            visible,
            fee_bps=self.fee_bps,
            slippage_bps=self.slippage_bps,
            enable_committee=self.enable_committee,
            liquidate_open=False,
        )
        mtf = get_higher_timeframe_context(visible, len(visible) - 1, exec_interval=self.interval)
        regime = tag_bar_regime(visible, len(visible) - 1)
        summary = self._build_summary(visible, replay_res)

        payload = {
            "session_id": self.session_id,
            "symbol": self.symbol,
            "interval": self.interval,
            "source": self.source,
            "start_date": self.start_date,
            "end_date": self.end_date,
            "cursor": self.cursor,
            "warmup_bars": self.warmup_bars,
            "total_bars": len(self.candles),
            "playing": self.playing,
            "speed": self.speed,
            "delay_sec": speed_to_delay_sec(self.speed),
            "is_finished": self.is_finished,
            "current_candle": visible[-1].__dict__,
            "candles": [c.__dict__ for c in visible],
            "agents": replay_res["agents"],
            "patterns_feed": replay_res.get("patterns_feed", [])[-10:],
            "committee_decisions": replay_res.get("committee_decisions", [])[-10:],
            "guard_events": replay_res.get("guard_events", [])[-10:],
            "mtf": mtf,
            "regime": regime,
            "summary": summary,
        }
        self._last_eval = payload
        return payload

    def _build_summary(self, visible: list[Candle], replay_res: dict[str, Any]) -> dict[str, Any]:
        """Compute replay summary strip over `visible` vs Buy-and-Hold."""
        agents = replay_res.get("agents") or {}
        # Prefer committee if active, otherwise best agent by net PnL
        focus_name = "committee" if "committee" in agents else (next(iter(agents), None))
        focus = agents.get(focus_name) if focus_name else None

        trades: list[dict[str, Any]] = []
        if focus:
            trades = list(focus.get("trades") or [])
        else:
            for a in agents.values():
                trades.extend(a.get("trades") or [])

        n_trades = len(trades)
        wins = sum(1 for t in trades if float(t.get("pnl", 0.0)) > 0)
        win_rate = round(wins / n_trades, 4) if n_trades else 0.0

        eq_curve = (focus.get("equity_curve") or focus.get("equity") if focus else None) or [10_000.0]
        start_eq = float(eq_curve[0]) if eq_curve else 10_000.0
        end_eq = float(eq_curve[-1]) if eq_curve else 10_000.0
        pnl_usd = round(end_eq - start_eq, 2)
        pnl_pct = round(((end_eq - start_eq) / max(start_eq, 1e-9)) * 100.0, 3)

        peak = start_eq
        max_dd = 0.0
        for e in eq_curve:
            ev = float(e)
            peak = max(peak, ev)
            if peak > 0:
                dd = (peak - ev) / peak * 100.0
                max_dd = max(max_dd, dd)

        base_idx = min(self.warmup_bars, max(0, len(visible) - 1))
        bh_start = max(abs(visible[base_idx].close), 1e-9)
        bh_end = visible[-1].close
        bh_pct = round(((bh_end - bh_start) / bh_start) * 100.0, 3)

        return {
            "focus_agent": focus_name or "none",
            "replay_pnl_usd": pnl_usd,
            "replay_pnl_pct": pnl_pct,
            "win_rate": win_rate,
            "max_drawdown_pct": round(max_dd, 3),
            "trades_taken": n_trades,
            "buy_and_hold_pct": bh_pct,
            "alpha_vs_bh_pct": round(pnl_pct - bh_pct, 3),
            "bars_replayed": max(0, self.cursor - self.warmup_bars + 1),
        }


class ReplayManager:
    """In-memory registry of active bar-by-bar replay sessions."""

    def __init__(self, max_sessions: int = 16) -> None:
        self._sessions: dict[str, ReplaySession] = {}
        self._max_sessions = max_sessions

    def create(
        self,
        *,
        symbol: str,
        interval: str,
        candles: list[Candle],
        source: str = "auto",
        fee_bps: float = 10.0,
        slippage_bps: float = 5.0,
        enable_committee: bool = True,
        warmup_bars: int = 30,
        start_date: str | None = None,
        end_date: str | None = None,
        speed: int = 1,
    ) -> ReplaySession:
        filtered = filter_candles_by_date_range(candles, start_date=start_date, end_date=end_date)
        if len(self._sessions) >= self._max_sessions:
            oldest_key = next(iter(self._sessions))
            self._sessions.pop(oldest_key, None)
        sid = f"rep-{uuid.uuid4().hex[:8]}"
        session = ReplaySession(
            session_id=sid,
            symbol=symbol.upper(),
            interval=interval,
            candles=filtered,
            source=source,
            fee_bps=fee_bps,
            slippage_bps=slippage_bps,
            enable_committee=enable_committee,
            warmup_bars=warmup_bars,
            start_date=start_date,
            end_date=end_date,
            speed=speed,
        )
        self._sessions[sid] = session
        return session

    def get(self, session_id: str) -> ReplaySession | None:
        return self._sessions.get(session_id)

    def delete(self, session_id: str) -> bool:
        return self._sessions.pop(session_id, None) is not None
