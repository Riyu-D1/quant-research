"""Lightweight background price & stop poller for Chart Agent Lab v8.

Tracks every symbol that has an open ProPaperBroker position or a working
limit / stop-limit / bracket / trailing-stop order even when no chart pane is
currently streaming that symbol. Deduplicates against active live WebSocket
chart feeds so watched symbols are never double-polled, and deduplicates bars
by `(symbol, candle.open_time)` so each closed bar is processed at most once.
"""
from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Callable
from typing import Any

from .engine import Candle


class BackgroundPricePoller:
    """Deduplicated background monitor for unwatched paper positions and working orders."""

    def __init__(
        self,
        broker: Any,
        *,
        risk_guard: Any | None = None,
        regime_learner: Any | None = None,
        on_position_closed: Callable[[], Any] | None = None,
        fetch_bar: Callable[[str], Candle | None] | None = None,
        interval_sec: float = 5.0,
    ) -> None:
        self.broker = broker
        self.risk_guard = risk_guard
        self.regime_learner = regime_learner
        self._on_position_closed = on_position_closed
        self._fetch_bar = fetch_bar
        self.interval_sec = max(0.5, float(interval_sec))

        self._lock = threading.RLock()
        self._active_feeds: dict[str, int] = {}
        self._last_processed_ts: dict[str, int] = {}
        self._task: asyncio.Task[None] | None = None
        self._running = False

        # Diagnostics
        self.ticks = 0
        self.last_tick_ts: float | None = None
        self.last_polled_symbols: list[str] = []
        self.triggered_events_count = 0
        self.recent_events: list[dict[str, Any]] = []
        self.last_error: str | None = None

    def register_active_feed(self, symbol: str) -> None:
        sym = symbol.strip().upper()
        if not sym:
            return
        with self._lock:
            self._active_feeds[sym] = self._active_feeds.get(sym, 0) + 1

    def unregister_active_feed(self, symbol: str) -> None:
        sym = symbol.strip().upper()
        if not sym:
            return
        with self._lock:
            cur = self._active_feeds.get(sym, 0)
            if cur <= 1:
                self._active_feeds.pop(sym, None)
            else:
                self._active_feeds[sym] = cur - 1

    def mark_bar_processed(self, symbol: str, open_time_ms: int, bar_duration_ms: int = 60_000) -> bool:
        """Atomically claim `open_time_ms + bar_duration_ms` for `symbol`; returns False if already processed."""
        sym = symbol.strip().upper()
        bar_close_ms = int(open_time_ms) + max(0, int(bar_duration_ms))
        with self._lock:
            prev = self._last_processed_ts.get(sym, -1)
            if bar_close_ms <= prev:
                return False
            self._last_processed_ts[sym] = bar_close_ms
            return True

    def active_feed_symbols(self) -> list[str]:
        with self._lock:
            return sorted(s for s, c in self._active_feeds.items() if c > 0)

    def tracked_symbols(self) -> list[str]:
        """All symbols with an open paper position or working order."""
        syms: set[str] = set()
        for pos in self.broker.list_positions():
            s = str(pos.get("symbol") or "").strip().upper()
            if s:
                syms.add(s)
        for order in self.broker.list_orders("open"):
            s = str(order.get("symbol") or "").strip().upper()
            if s:
                syms.add(s)
        return sorted(syms)

    def unwatched_symbols(self) -> list[str]:
        active = set(self.active_feed_symbols())
        return [s for s in self.tracked_symbols() if s not in active]

    def _default_fetch_bar(self, symbol: str) -> Candle | None:
        from .markets import load_market_candles

        candles, _source, meta = load_market_candles(symbol, "1m", limit=5)
        if not candles or bool(meta.get("is_synthetic")):
            return None
        return candles[-1]

    def poll_once(self) -> list[dict[str, Any]]:
        """Run one synchronous poll cycle across all unwatched tracked symbols."""
        unwatched = self.unwatched_symbols()
        self.ticks += 1
        self.last_tick_ts = time.time()
        self.last_polled_symbols = list(unwatched)
        all_events: list[dict[str, Any]] = []

        fetcher = self._fetch_bar or self._default_fetch_bar
        for sym in unwatched:
            try:
                bar = fetcher(sym)
                if bar is None:
                    continue
                bar_ts = int(bar.open_time)
                bar_close_ts = bar_ts + 60_000
                with self._lock:
                    # Skip if an active feed registered mid-poll or bar was already processed
                    if self._active_feeds.get(sym, 0) > 0:
                        continue
                    if bar_close_ts <= self._last_processed_ts.get(sym, -1):
                        continue
                    self._last_processed_ts[sym] = bar_close_ts

                if self.risk_guard is not None:
                    self.risk_guard.process_candle(
                        sym,
                        high=bar.high,
                        low=bar.low,
                        close=bar.close,
                        candle_open_ms=bar_ts,
                    )

                allow_new = True
                if self.risk_guard is not None and hasattr(self.risk_guard, "protections"):
                    allow_new = not bool(self.risk_guard.protections.check(sym).get("blocked"))
                events = self.broker.process_bar(sym, bar, bar_duration_ms=60_000, allow_new_entries=allow_new)
                for ev in events:
                    ev_copy = {**ev, "poller": True, "ts": time.time()}
                    all_events.append(ev_copy)
                    self.triggered_events_count += 1
                    self.recent_events.append(ev_copy)
                    if len(self.recent_events) > 50:
                        self.recent_events = self.recent_events[-50:]

                    if (
                        ev.get("event") == "position_closed"
                        and self.regime_learner is not None
                        and hasattr(self.regime_learner, "record_session_regime_trade")
                    ):
                        notional = max(float(ev.get("entry_price", 0.0)) * float(ev.get("closed_qty", 0.0)), 1e-9)
                        rt_pnl = float(ev.get("roundtrip_net_pnl", ev.get("net_pnl", 0.0)))
                        pnl_pct = rt_pnl / notional
                        self.regime_learner.record_session_regime_trade(
                            "pro_broker",
                            str(ev.get("session") or "Off-hours"),
                            str(ev.get("regime") or "Low-Vol Range"),
                            pnl_pct,
                            pnl_pct / 0.01,
                            persist_broker=self.broker,
                        )
                    if ev.get("event") == "position_closed" and self.risk_guard is not None and hasattr(self.risk_guard, "protections"):
                        total_pnl = float(ev.get("total_position_pnl", ev.get("roundtrip_net_pnl", ev.get("net_pnl", 0.0))))
                        self.risk_guard.protections.record_trade_outcome(
                            sym,
                            net_pnl=total_pnl,
                            reason=str(ev.get("reason") or "close"),
                            ts_ms=int(ev.get("closed_at") or time.time() * 1000),
                        )
                    if ev.get("event") == "position_closed" and self._on_position_closed is not None:
                        self._on_position_closed()
                self.last_error = None
            except (OSError, ValueError, RuntimeError) as exc:
                self.last_error = f"{sym}: {exc}"
        return all_events

    async def _loop(self) -> None:
        while self._running:
            try:
                await asyncio.to_thread(self.poll_once)
            except asyncio.CancelledError:
                break
            except (OSError, ValueError, RuntimeError) as exc:
                self.last_error = str(exc)
            await asyncio.sleep(self.interval_sec)

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        try:
            loop = asyncio.get_running_loop()
            self._task = loop.create_task(self._loop())
        except RuntimeError:
            self._running = False

    async def stop(self) -> None:
        self._running = False
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    def status(self) -> dict[str, Any]:
        return {
            "running": self._running,
            "interval_sec": self.interval_sec,
            "ticks": self.ticks,
            "last_tick_ts": self.last_tick_ts,
            "tracked_symbols": self.tracked_symbols(),
            "active_feed_symbols": self.active_feed_symbols(),
            "unwatched_symbols": self.unwatched_symbols(),
            "last_polled_symbols": list(self.last_polled_symbols),
            "triggered_events_count": self.triggered_events_count,
            "recent_events": list(self.recent_events[-10:]),
            "last_error": self.last_error,
        }
