"""Independent Autopilot paper loop: evaluate every closed bar even with no chart open.

The live WebSocket path and this background runner share one bar-claim so a
promoted swarm is evaluated at most once per closed bar. Missed bars after a
restart are logged and never backfilled as trades.
"""
from __future__ import annotations

import asyncio
import os
import time
from collections.abc import Callable
from typing import Any

from .engine import Candle
from .regime_context import compute_regime_features, fetch_live_derivatives, no_trade_gate
from .regimes import tag_bar_regime
from .rule_strategies import RULE_STRATEGIES, evaluate_rule_strategy, rule_signal_to_consensus
from .swarm import SWARM_PRESETS, SwarmManager

MIN_CONVICTION_PCT = 60.0
LoadCandles = Callable[[str, str, int, str], tuple[list[Candle], str]]


def runner_disabled() -> bool:
    return os.getenv("CHART_LAB_DISABLE_AUTOPILOT_RUNNER", "").strip().lower() in {"1", "true", "yes"}


class AutopilotRunner:
    """Poll closed bars for the promoted symbol and persist every accept/skip."""

    def __init__(
        self,
        desk: Any,
        broker: Any,
        risk_guard: Any,
        *,
        load_candles: LoadCandles,
        interval_ms: Callable[[str], int],
        process_closed_bar: Callable[[str, str, Candle], None] | None = None,
        on_trade: Callable[[], Any] | None = None,
        fee_bps: float = 10.0,
        slippage_bps: float = 5.0,
        poll_sec: float = 8.0,
    ) -> None:
        self.desk = desk
        self.broker = broker
        self.risk_guard = risk_guard
        self._load_candles = load_candles
        self._interval_ms = interval_ms
        self._process_closed_bar = process_closed_bar
        self._on_trade = on_trade
        self.fee_bps = float(fee_bps)
        self.slippage_bps = float(slippage_bps)
        self.poll_sec = max(2.0, float(poll_sec))
        self._task: asyncio.Task[None] | None = None
        self._running = False
        self.ticks = 0
        self.last_tick_ts: float | None = None
        self.last_error: str | None = None
        self.last_source: str | None = None

    def status(self) -> dict[str, Any]:
        return {
            "running": self._running,
            "poll_sec": self.poll_sec,
            "ticks": self.ticks,
            "last_tick_ts": self.last_tick_ts,
            "last_error": self.last_error,
            "last_source": self.last_source,
            "disabled": runner_disabled(),
        }

    def start(self) -> None:
        if runner_disabled() or self._running:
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

    async def _loop(self) -> None:
        while self._running:
            try:
                await self.tick_once()
            except asyncio.CancelledError:
                break
            except Exception as exc:  # noqa: BLE001 - runner must stay alive overnight
                self.last_error = f"{type(exc).__name__}: {exc}"
            await asyncio.sleep(self.poll_sec)

    async def tick_once(self) -> dict[str, Any] | None:
        self.ticks += 1
        self.last_tick_ts = time.time()
        st = self.desk.status()
        promo = st.get("active_promotion")
        if not st.get("enabled") or not promo:
            return None
        symbol = str(promo.get("symbol") or "").strip().upper()
        interval = str(promo.get("interval") or "5m").strip() or "5m"
        if not symbol:
            return None
        try:
            candles, source = await asyncio.to_thread(self._load_candles, symbol, interval, 180, "auto")
        except Exception as exc:  # noqa: BLE001
            self.last_error = f"feed: {exc}"
            self.desk.record_decision(
                promotion_id=str(promo.get("id") or "") or None,
                symbol=symbol,
                interval=interval,
                bar_open_ms=0,
                bar_close_ms=0,
                action="error",
                skip_reason=f"Market data fetch failed: {exc}",
                source="runner",
            )
            return None
        self.last_source = source
        if not candles:
            self.last_error = "empty candle history"
            return None
        latest = candles[-1]
        bar_dur = self._interval_ms(interval)
        bar_close_ms = int(latest.open_time) + bar_dur
        prev_sym, prev_close = self.desk.last_claimed_bar()
        if prev_sym == symbol and prev_close > 0 and bar_close_ms <= prev_close:
            if self._process_closed_bar is not None:
                self._process_closed_bar(symbol, interval, latest)
            return {"action": "duplicate"}
        if prev_sym == symbol and prev_close > 0 and bar_close_ms > prev_close + bar_dur:
            missed = max(0, int((bar_close_ms - prev_close) / bar_dur) - 1)
            if missed:
                self.desk.record_decision(
                    promotion_id=str(promo.get("id") or "") or None,
                    symbol=symbol,
                    interval=interval,
                    bar_open_ms=int(latest.open_time),
                    bar_close_ms=bar_close_ms,
                    action="skip",
                    skip_reason=f"Missed {missed} closed bar(s) while Autopilot was offline; not backfilling paper trades.",
                    source=source,
                )
        if self._process_closed_bar is not None:
            self._process_closed_bar(symbol, interval, latest)
        consensus = await self._consensus_for(promo, candles, interval)
        result = apply_autopilot_decision(
            desk=self.desk,
            broker=self.broker,
            risk_guard=self.risk_guard,
            promo=promo,
            paused=bool(st.get("paused")),
            symbol=symbol,
            interval=interval,
            history=candles,
            consensus=consensus,
            source=source,
            bar_duration_ms=bar_dur,
            on_trade=self._on_trade,
            fee_bps=self.fee_bps,
            slippage_bps=self.slippage_bps,
            derivatives=fetch_live_derivatives(symbol),
        )
        self.last_error = None
        return result

    async def _consensus_for(self, promo: dict[str, Any], candles: list[Candle], interval: str) -> dict[str, Any]:
        preset_id = str(promo.get("preset_id") or "")
        if preset_id in RULE_STRATEGIES:
            deriv = fetch_live_derivatives(str(promo.get("symbol") or ""))
            signal = evaluate_rule_strategy(
                preset_id,
                candles,
                len(candles) - 1,
                interval=interval,
                fee_bps=self.fee_bps,
                slippage_bps=self.slippage_bps,
                derivatives=deriv,
            )
            return rule_signal_to_consensus(signal)
        runner = SwarmManager(concurrency=4)
        if preset_id in SWARM_PRESETS:
            runner.load_preset(preset_id)
        else:
            runner.load_preset("scalping_6")
        if getattr(self.risk_guard, "emergency_paused", False):
            runner.set_swarm_paused(True)
        replay = await runner.run_swarm_async(
            candles,
            fee_bps=self.fee_bps,
            slippage_bps=self.slippage_bps,
            enable_committee=True,
            liquidate_open=False,
            llm_latest_bar_only=True,
        )
        return replay.get("consensus") or runner.last_consensus.to_dict()


def apply_autopilot_decision(
    *,
    desk: Any,
    broker: Any,
    risk_guard: Any,
    promo: dict[str, Any] | None,
    paused: bool,
    symbol: str,
    interval: str,
    history: list[Candle],
    consensus: dict[str, Any] | None,
    source: str,
    bar_duration_ms: int,
    on_trade: Callable[[], Any] | None = None,
    fee_bps: float = 10.0,
    slippage_bps: float = 5.0,
    derivatives: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Claim the closed bar, then paper-trade or persist a skip reason."""
    if not history:
        return {"action": "skip", "skip_reason": "No candle history"}
    latest = history[-1]
    bar_open_ms = int(latest.open_time)
    bar_close_ms = bar_open_ms + max(0, int(bar_duration_ms))
    promo_id = str(promo.get("id") or "") if promo else None
    consensus = consensus or {}
    raw_dir = str(consensus.get("direction") or "").lower()
    direction = {"bullish": "long", "long": "long", "bearish": "short", "short": "short"}.get(raw_dir, "")
    conviction = float(consensus.get("conviction_pct", 0.0) or 0.0)

    def _record(action: str, skip_reason: str = "", order: dict[str, Any] | None = None) -> dict[str, Any]:
        return desk.record_decision(
            promotion_id=promo_id,
            symbol=symbol,
            interval=interval,
            bar_open_ms=bar_open_ms,
            bar_close_ms=bar_close_ms,
            action=action,
            direction=direction,
            conviction_pct=conviction,
            skip_reason=skip_reason,
            source=source,
            consensus={
                "direction": consensus.get("direction"),
                "conviction_pct": conviction,
                "participating": consensus.get("participating"),
                "long_votes": consensus.get("long_votes"),
                "short_votes": consensus.get("short_votes"),
                "hold_votes": consensus.get("hold_votes"),
            },
            order=order,
        )

    if not promo:
        return {"action": "idle"}
    if str(promo.get("symbol") or "").upper() != symbol.strip().upper():
        return {"action": "idle"}
    promo_iv = str(promo.get("interval") or "").strip()
    if promo_iv and interval and promo_iv != interval:
        return {"action": "idle"}
    if not desk.claim_bar(symbol, bar_close_ms):
        return {"action": "duplicate"}
    if paused or str(promo.get("status") or "") != "active":
        return _record("skip", "Autopilot is paused.")

    if source in {"synthetic", "synthetic_demo"}:
        return _record("skip", "Refusing to paper-trade synthetic demo candles.")
    if getattr(risk_guard, "emergency_paused", False):
        return _record("skip", "Emergency kill switch is active.")
    protections = getattr(risk_guard, "protections", None)
    if protections is not None:
        prot = protections.check(symbol)
        if prot.get("blocked"):
            return _record("skip", str(prot.get("reason") or "Automated risk protection active."))
    if latest.close <= 0:
        return _record("skip", "Latest close is not a positive price.")
    features = compute_regime_features(
        history,
        len(history) - 1,
        interval=interval,
        derivatives=derivatives,
    )
    gate = no_trade_gate(features, fee_bps=fee_bps, slippage_bps=slippage_bps)
    if gate.get("blocked"):
        return _record("skip", str(gate.get("reason") or "NO TRADE: regime abstention."))
    if direction not in {"long", "short"}:
        rule_reason = str(consensus.get("rule_reason") or "").strip()
        if rule_reason:
            return _record("skip", rule_reason)
        participating = consensus.get("participating")
        total_active = consensus.get("total_active")
        vote_txt = ""
        if participating is not None and total_active is not None:
            vote_txt = f", {participating}/{total_active} directional votes"
        return _record(
            "skip",
            f"Swarm consensus is {raw_dir or 'neutral'} (conviction {conviction:.1f}%{vote_txt}; need bullish/bearish).",
        )
    if conviction < MIN_CONVICTION_PCT:
        return _record("skip", f"Conviction {conviction:.1f}% is below the {MIN_CONVICTION_PCT:.0f}% Autopilot threshold.")

    existing = next(
        (p for p in broker.list_positions() if str(p.get("symbol") or "").upper() == symbol.strip().upper()),
        None,
    )
    if existing is not None and str(existing.get("side")) != direction:
        broker.close_position(symbol, latest.close, ts_ms=bar_open_ms, reason="autopilot_flip")
        existing = None
        if on_trade is not None:
            on_trade()
    if existing is not None:
        return _record("hold", f"Already in a {existing.get('side')} paper position on {symbol}.")

    snap = broker.snapshot()
    risk_notional = max(float(snap.get("equity", 10_000.0)) * 0.02, 10.0)
    qty = round(risk_notional / latest.close, 6)
    if qty <= 0:
        return _record("skip", "Computed paper quantity is zero.")
    reg = tag_bar_regime(history, len(history) - 1)
    sl = latest.close * (0.985 if direction == "long" else 1.015)
    tp = latest.close * (1.03 if direction == "long" else 0.97)
    try:
        placed = broker.place_order(
            symbol=symbol,
            side=direction,
            order_type="bracket",
            qty=qty,
            price=latest.close,
            stop_loss=round(sl, 6),
            take_profit=round(tp, 6),
            session=str(reg.get("session") or "Off-hours"),
            regime=str(reg.get("regime") or "Low-Vol Range"),
            ts_ms=bar_open_ms,
            breakeven_r=1.0,
            scale_out_r=1.35,
            scale_out_fraction=0.45,
            notes=f"autopilot:{promo_id}",
        )
    except (ValueError, RuntimeError) as exc:
        return _record("error", f"Paper order rejected: {exc}")
    if on_trade is not None:
        on_trade()
    return _record("trade", order={"side": direction, "qty": qty, "fill": placed.get("fill")})
