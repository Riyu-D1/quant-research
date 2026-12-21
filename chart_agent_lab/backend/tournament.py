"""Honest Purged Walk-Forward Swarm Tournament runner for Chart Agent Lab v4.

Evaluates swarm presets, top individual agents, and a Buy-and-Hold baseline
over historical candles using strictly causal purged walk-forward splits
(train/adaptation -> purge gap -> out-of-sample test). Computes 1x net Sharpe,
2x-cost stress Sharpe, max drawdown, win rate, profit factor, fee drag, trade
count, Deflated Sharpe Ratio (DSR), and PASS / BORDERLINE / KILL honesty badges.
Exports out-of-sample profitable trajectories (SFT + DPO JSONL) to
``CHART_LAB_DATA_DIR/datasets/``.
"""
from __future__ import annotations

import itertools
import json
import math
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests

from .config_store import get_data_dir
from .engine import (
    AgentTools,
    AuditLog,
    Candle,
    PaperBroker,
    RiskVetoCommittee,
    _build_dataset_event,
    _decide_persona_bar,
    _record_post_trade,
    synthetic_candles,
)
from .learner import PatternRegimeLearner
from .memory import SelfHealingGuard, TradeMemory
from .patterns import analyze_bar
from .swarm import SWARM_PRESETS


@dataclass(frozen=True)
class PurgedSplit:
    fold: int
    train_start: int
    train_end: int
    purge_bars: int
    test_start: int
    test_end: int


def build_purged_splits(
    n_bars: int,
    n_splits: int = 3,
    train_ratio: float = 0.55,
    purge_bars: int = 12,
) -> list[PurgedSplit]:
    """Build chronological purged walk-forward splits with zero overlap/leakage."""
    if n_bars < 90:
        raise ValueError(f"need at least 90 bars for walk-forward tournament, got {n_bars}")
    k = max(1, min(5, int(n_splits)))
    purge = max(2, min(int(purge_bars), n_bars // 12))
    # Expanding or rolling equal-test-size folds
    min_train = max(40, int(n_bars * train_ratio * 0.65))
    usable_test = max(20, n_bars - min_train - purge)
    test_len = max(20, usable_test // k)

    splits: list[PurgedSplit] = []
    for fold in range(k):
        test_end = n_bars - (k - 1 - fold) * test_len
        test_start = test_end - test_len
        train_end = test_start - purge
        train_start = 0
        if train_end - train_start < 30 or test_end - test_start < 15:
            continue
        splits.append(
            PurgedSplit(
                fold=len(splits) + 1,
                train_start=train_start,
                train_end=train_end,
                purge_bars=purge,
                test_start=test_start,
                test_end=test_end,
            )
        )
    if not splits:
        mid = max(35, int(n_bars * train_ratio))
        t_start = min(n_bars - 15, mid + purge)
        splits.append(PurgedSplit(fold=1, train_start=0, train_end=mid, purge_bars=purge, test_start=t_start, test_end=n_bars))
    return splits


def _norm_cdf(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def _norm_ppf(p: float) -> float:
    """Acklam's rational approximation to standard normal inverse CDF."""
    p = max(1e-12, min(1.0 - 1e-12, p))
    a = [-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02, 1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00]
    b = [-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02, 6.680131188771972e01, -1.328068155288572e01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00, -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00]
    d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00, 3.754408661907416e00]
    plow, phigh = 0.02425, 1.0 - 0.02425
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    if p <= phigh:
        q = p - 0.5
        r = q * q
        return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)


def compute_deflated_sharpe(
    sharpe: float,
    returns: list[float],
    n_trials: int,
    annualization: float = 252.0,
) -> float:
    """Deflated Sharpe Ratio (Bailey & López de Prado 2014) in [0, 1]."""
    t = len(returns)
    if t < 5 or not math.isfinite(sharpe):
        return 0.0
    sr_per_bar = sharpe / math.sqrt(max(1.0, annualization))
    mean = sum(returns) / t
    var = sum((r - mean) ** 2 for r in returns) / max(1, t - 1)
    if var <= 1e-18:
        return 0.0
    std = math.sqrt(var)
    skew = sum(((r - mean) / std) ** 3 for r in returns) / t
    kurt = sum(((r - mean) / std) ** 4 for r in returns) / t

    n_eff = max(1, int(n_trials))
    if n_eff == 1:
        sr_star = 0.0
    else:
        euler_gamma = 0.5772156649
        z1 = _norm_ppf(1.0 - 1.0 / n_eff)
        z2 = _norm_ppf(1.0 - 1.0 / (n_eff * math.e))
        sr_star = ((1.0 - euler_gamma) * z1 + euler_gamma * z2) / math.sqrt(max(1, t - 1))

    denom_sq = max(1e-9, 1.0 - skew * sr_per_bar + ((kurt - 1.0) / 4.0) * (sr_per_bar ** 2))
    z = (sr_per_bar - sr_star) * math.sqrt(max(1, t - 1)) / math.sqrt(denom_sq)
    return round(max(0.0, min(1.0, _norm_cdf(z))), 4)


def assign_honesty_badge(
    net_sharpe_1x: float,
    stress_sharpe_2x: float,
    oos_net_return: float,
    dsr: float,
    trade_count: int,
) -> tuple[str, str]:
    """Apply strict PASS / BORDERLINE / KILL honesty rules."""
    if trade_count < 3:
        return "KILL", "insufficient OOS trades (< 3)"
    if oos_net_return <= 0.0:
        return "KILL", "negative OOS net return"
    if net_sharpe_1x < 0.7:
        return "KILL", "1x net Sharpe < 0.7"
    if stress_sharpe_2x <= 0.0:
        return "KILL", "dies at 2x cost stress"
    if stress_sharpe_2x < 0.5 or dsr < 0.5:
        return "BORDERLINE", "survives 1x but weakens at 2x costs or DSR < 0.5"
    return "PASS", "beats 1x & 2x costs with DSR >= 0.5"


def fetch_historical_candles(
    symbol: str,
    interval: str = "5m",
    bars: int = 1000,
    source: str = "auto",
) -> tuple[list[Candle], str]:
    """Fetch 1,000-3,000 closed historical candles from Binance Vision REST (or synthetic fallback)."""
    target = max(120, min(3000, int(bars)))
    if source == "synthetic":
        return synthetic_candles(target), "synthetic_demo"

    url = "https://data-api.binance.vision/api/v3/klines"
    units = {"m": 60_000, "h": 3_600_000, "d": 86_400_000}
    iv_ms = int(interval[:-1]) * units[interval[-1]] if interval and interval[-1] in units and interval[:-1].isdigit() else 300_000
    now_ms = int(time.time() * 1000)

    collected: dict[int, Candle] = {}
    end_time: int | None = None
    pages = (target // 999) + 2
    try:
        for _ in range(min(pages, 4)):
            params: dict[str, Any] = {"symbol": symbol.upper(), "interval": interval, "limit": 1000}
            if end_time is not None:
                params["endTime"] = end_time
            resp = requests.get(url, params=params, timeout=10)
            resp.raise_for_status()
            rows = resp.json()
            if not rows:
                break
            for row in rows:
                ot = int(row[0])
                if ot + iv_ms <= now_ms:
                    collected[ot] = Candle(ot, float(row[1]), float(row[2]), float(row[3]), float(row[4]), float(row[5]))
            earliest = int(rows[0][0])
            end_time = earliest - 1
            if len(collected) >= target or len(rows) < 1000:
                break
        if len(collected) >= 90:
            ordered = [collected[k] for k in sorted(collected.keys())][-target:]
            return ordered, "binance_rest"
    except requests.RequestException:
        pass

    return synthetic_candles(target), "synthetic_demo"


def _run_preset_slice(
    candles: list[Candle],
    agent_specs: list[dict[str, Any]],
    fee_bps: float,
    slippage_bps: float,
    learner: PatternRegimeLearner,
    collect_events: bool = True,
) -> dict[str, Any]:
    """Run a preset roster causally on one candle slice, returning committee + per-agent metrics."""
    memory = TradeMemory(":memory:")
    guard = SelfHealingGuard()
    audit = AuditLog(":memory:")

    brokers = {s["name"]: PaperBroker(fee_bps=fee_bps, slippage_bps=slippage_bps) for s in agent_specs}
    stress_brokers = {s["name"]: PaperBroker(fee_bps=fee_bps * 2.0, slippage_bps=slippage_bps * 2.0) for s in agent_specs}
    drawings = {s["name"]: [] for s in agent_specs}
    committee = RiskVetoCommittee()
    c_broker = PaperBroker(fee_bps=fee_bps, slippage_bps=slippage_bps)
    c_stress = PaperBroker(fee_bps=fee_bps * 2.0, slippage_bps=slippage_bps * 2.0)
    agent_events: list[dict[str, Any]] = []
    committee_events: list[dict[str, Any]] = []

    for idx, candle in enumerate(candles):
        for s in agent_specs:
            nm = s["name"]
            closed = brokers[nm].process_bar(candle, idx)
            stress_brokers[nm].process_bar(candle, idx)
            if closed is not None:
                _record_post_trade(nm, closed, idx, learner, memory)
                if collect_events:
                    agent_events.append(_build_dataset_event(nm, closed))

        c_closed = c_broker.process_bar(candle, idx)
        c_stress.process_bar(candle, idx)
        if c_closed is not None:
            _record_post_trade("committee", c_closed, idx, learner, memory)
            if collect_events:
                committee_events.append(_build_dataset_event("committee", c_closed))

        analysis = analyze_bar(candles, idx)
        proposals: list[dict[str, Any]] = []
        guard_states: dict[str, dict[str, Any]] = {}
        for s in agent_specs:
            nm = s["name"]
            g_state = guard.status(brokers[nm].trade_returns, agent=nm, bar_index=idx)
            guard_states[nm] = g_state
            tools = AgentTools(nm, candles, idx, brokers[nm], drawings[nm], audit, memory)
            ind = tools.get_indicators()
            recalled = tools.recall_memory({
                "trend": 1.0 if candle.close >= candle.open else -1.0,
                "volatility": (candle.high - candle.low) / max(candle.close, 1e-9),
                "rsi": (ind.get("rsi14") or 50.0) / 100.0,
            })
            prop, _, _ = _decide_persona_bar(
                str(s["persona"]),
                candle,
                idx,
                candles,
                tools,
                ind,
                analysis,
                learner,
                g_state,
                recalled,
                learner_agent=nm,
                risk_scale=float(s.get("risk_scale", 1.0)),
            )
            if prop is not None:
                prop["agent"] = nm
                proposals.append(prop)
                stress_brokers[nm].queue_trade(
                    prop["side"],
                    prop["size_pct"],
                    prop["stop_loss"],
                    prop["take_profit"],
                    prop["reason"],
                    prop.get("patterns", []),
                    prop.get("regime_label", "unknown"),
                    prop.get("regime_vector", {}),
                    signal_index=idx,
                )

        c_guard = guard.status(c_broker.trade_returns, agent="committee", bar_index=idx)
        decision = committee.evaluate(
            proposals,
            idx,
            candle.open_time,
            c_broker,
            c_guard,
            learner,
            guard_states,
        )
        if decision is not None and decision.get("verdict") == "approve":
            c_broker.queue_trade(
                decision["side"],
                decision["size_pct"],
                decision["stop_loss"],
                decision["take_profit"],
                decision["reason"],
                decision.get("patterns", []),
                decision.get("regime_label", "unknown"),
                decision.get("regime_vector", {}),
                signal_index=idx,
            )
            c_stress.queue_trade(
                decision["side"],
                decision["size_pct"],
                decision["stop_loss"],
                decision["take_profit"],
                decision["reason"],
                decision.get("patterns", []),
                decision.get("regime_label", "unknown"),
                decision.get("regime_vector", {}),
                signal_index=idx,
            )

    last_c = candles[-1]
    last_i = len(candles) - 1
    for s in agent_specs:
        nm = s["name"]
        closed = brokers[nm].finalize(last_c.close, last_i, last_c.open_time)
        stress_brokers[nm].finalize(last_c.close, last_i, last_c.open_time)
        if closed is not None:
            _record_post_trade(nm, closed, last_i, learner, memory)
            if collect_events:
                agent_events.append(_build_dataset_event(nm, closed))
    c_closed = c_broker.finalize(last_c.close, last_i, last_c.open_time)
    c_stress.finalize(last_c.close, last_i, last_c.open_time)
    if c_closed is not None:
        _record_post_trade("committee", c_closed, last_i, learner, memory)
        if collect_events:
            committee_events.append(_build_dataset_event("committee", c_closed))

    return {
        "committee_1x": c_broker,
        "committee_2x": c_stress,
        "agents_1x": brokers,
        "agents_2x": stress_brokers,
        "committee_events": committee_events,
        "agent_events": agent_events,
    }


def _aggregate_oos_brokers(
    brokers_1x: list[PaperBroker],
    brokers_2x: list[PaperBroker],
    n_trials: int,
) -> dict[str, Any]:
    """Aggregate out-of-sample metrics across walk-forward folds."""
    rets_1x: list[float] = []
    rets_2x: list[float] = []
    trades_1x = []
    fee_drag_sum = 0.0
    for b1, b2 in zip(brokers_1x, brokers_2x, strict=True):
        rets_1x.extend([b / a - 1.0 for a, b in itertools.pairwise(b1.equity) if a > 0])
        rets_2x.extend([b / a - 1.0 for a, b in itertools.pairwise(b2.equity) if a > 0])
        trades_1x.extend([t for t in b1.trades if t.pnl is not None])
        fee_drag_sum += sum(t.fee for t in b1.trades)

    def _sharpe(rs: list[float]) -> float:
        if len(rs) < 2:
            return 0.0
        m = sum(rs) / len(rs)
        v = sum((x - m) ** 2 for x in rs) / max(1, len(rs) - 1)
        return (m / math.sqrt(v) * math.sqrt(252.0)) if v > 1e-18 else 0.0

    # Compound OOS equity across folds
    eq = 1.0
    peak = 1.0
    mdd = 0.0
    for r in rets_1x:
        eq *= 1.0 + r
        peak = max(peak, eq)
        mdd = min(mdd, eq / peak - 1.0)

    net_ret = eq - 1.0
    sh_1x = _sharpe(rets_1x)
    sh_2x = _sharpe(rets_2x)
    wins = [t for t in trades_1x if (t.pnl or 0.0) > 0]
    losses = [t for t in trades_1x if (t.pnl or 0.0) < 0]
    win_rate = (len(wins) / len(trades_1x)) if trades_1x else 0.0
    gross_win = sum(t.pnl or 0.0 for t in wins)
    gross_loss = abs(sum(t.pnl or 0.0 for t in losses))
    pf = round(gross_win / gross_loss, 3) if gross_loss > 1e-9 else (round(gross_win, 3) if gross_win > 0 else None)
    dsr = compute_deflated_sharpe(sh_1x, rets_1x, n_trials=n_trials)
    badge, badge_reason = assign_honesty_badge(sh_1x, sh_2x, net_ret, dsr, len(trades_1x))

    return {
        "oos_net_return": round(net_ret, 6),
        "net_sharpe_1x": round(sh_1x, 4),
        "stress_sharpe_2x": round(sh_2x, 4),
        "max_drawdown": round(mdd, 6),
        "win_rate": round(win_rate, 4),
        "profit_factor": pf,
        "fee_drag": round(fee_drag_sum, 2),
        "trade_count": len(trades_1x),
        "deflated_sharpe": dsr,
        "badge": badge,
        "badge_reason": badge_reason,
    }


def run_walk_forward_tournament(
    candles: list[Candle],
    symbol: str = "BTCUSDT",
    interval: str = "5m",
    source: str = "synthetic_demo",
    fee_bps: float = 10.0,
    slippage_bps: float = 5.0,
    n_splits: int = 3,
    purge_bars: int = 12,
    preset_ids: list[str] | None = None,
    compare_models: list[str] | None = None,
) -> dict[str, Any]:
    """Run purged walk-forward head-to-head Swarm Tournament (with optional local model comparison)."""
    splits = build_purged_splits(len(candles), n_splits=n_splits, purge_bars=purge_bars)
    chosen_ids = preset_ids or list(SWARM_PRESETS.keys())
    presets = [SWARM_PRESETS[pid] for pid in chosen_ids if pid in SWARM_PRESETS]
    clean_models = [str(m).strip() for m in (compare_models or []) if str(m).strip()]

    # Count total evaluated configs for honest Deflated Sharpe adjustment
    unique_agent_names = {
        f"{p['id']}::{a['name']}"
        for p in presets
        for a in p["agents"]
    }
    n_configs_tested = len(presets) + len(unique_agent_names) + len(clean_models) + 1  # +1 for Buy-and-Hold

    rows: list[dict[str, Any]] = []
    oos_events_by_config: dict[str, list[dict[str, Any]]] = {}
    oos_trades_sample: list[dict[str, Any]] = []

    for preset in presets:
        pid = preset["id"]
        committee_1x_folds: list[PaperBroker] = []
        committee_2x_folds: list[PaperBroker] = []
        agent_1x_folds: dict[str, list[PaperBroker]] = {a["name"]: [] for a in preset["agents"]}
        agent_2x_folds: dict[str, list[PaperBroker]] = {a["name"]: [] for a in preset["agents"]}
        preset_committee_events: list[dict[str, Any]] = []
        preset_agent_events: list[dict[str, Any]] = []

        for sp in splits:
            # 1) Train/adaptation window (strictly before purge gap)
            learner = PatternRegimeLearner()
            train_candles = candles[sp.train_start : sp.train_end]
            _run_preset_slice(train_candles, preset["agents"], fee_bps, slippage_bps, learner, collect_events=False)

            # 2) Out-of-sample test window (strictly after purge gap)
            test_candles = candles[sp.test_start : sp.test_end]
            oos = _run_preset_slice(test_candles, preset["agents"], fee_bps, slippage_bps, learner, collect_events=True)
            committee_1x_folds.append(oos["committee_1x"])
            committee_2x_folds.append(oos["committee_2x"])
            for t in oos["committee_1x"].trades:
                if t.pnl is not None and len(oos_trades_sample) < 40:
                    oos_trades_sample.append({
                        "agent": f"{pid}::committee",
                        "side": t.side,
                        "entry": t.entry,
                        "exit": t.exit,
                        "stop_loss": t.stop_loss,
                        "take_profit": t.take_profit,
                        "size_pct": t.size_pct,
                        "pnl": round(t.pnl, 4),
                        "pnl_pct": round(t.pnl_pct or 0.0, 6),
                        "r_multiple": t.r_multiple,
                        "fee": round(t.fee, 4),
                        "reason": t.reason,
                        "opened_index": sp.test_start + t.opened_index,
                        "closed_index": sp.test_start + (t.closed_index if t.closed_index is not None else t.opened_index),
                        "fold_start": sp.test_start,
                        "fold_end": sp.test_end,
                        "patterns": list(t.patterns),
                        "regime_label": t.regime_label,
                    })
            for a in preset["agents"]:
                agent_1x_folds[a["name"]].append(oos["agents_1x"][a["name"]])
                agent_2x_folds[a["name"]].append(oos["agents_2x"][a["name"]])
            for ev in oos["committee_events"]:
                obs = ev.get("observation")
                if isinstance(obs, dict):
                    local_idx = max(0, min(int(obs.get("bar_index", 0)), len(test_candles) - 1))
                    obs["open_time"] = int(test_candles[local_idx].open_time)
                    obs["global_bar_index"] = int(sp.test_start + local_idx)
                preset_committee_events.append(ev)
            for ev in oos["agent_events"]:
                obs = ev.get("observation")
                if isinstance(obs, dict):
                    local_idx = max(0, min(int(obs.get("bar_index", 0)), len(test_candles) - 1))
                    obs["open_time"] = int(test_candles[local_idx].open_time)
                    obs["global_bar_index"] = int(sp.test_start + local_idx)
                preset_agent_events.append(ev)

        has_llm_specs = any(a.get("engine") == "llm" for a in preset["agents"])
        preset_label = f"{preset['name']} [Algo-Persona Sim]" if has_llm_specs else preset["name"]
        c_metrics = _aggregate_oos_brokers(committee_1x_folds, committee_2x_folds, n_trials=n_configs_tested)
        rows.append({
            "id": pid,
            "name": preset_label,
            "kind": "swarm_preset",
            "preset_id": pid,
            "uses_llm_calls": False,
            **c_metrics,
        })
        oos_events_by_config[pid] = preset_committee_events

        # Also evaluate top individual agents in this preset
        agent_rows = []
        for a in preset["agents"]:
            aname = a["name"]
            am = _aggregate_oos_brokers(agent_1x_folds[aname], agent_2x_folds[aname], n_trials=n_configs_tested)
            aid = f"{pid}::{aname}"
            a_suffix = f"{a['persona']}, algo-sim" if a.get("engine") == "llm" else str(a["persona"])
            agent_rows.append({
                "id": aid,
                "name": f"{aname} ({a_suffix})",
                "kind": "individual_agent",
                "preset_id": pid,
                "uses_llm_calls": False,
                **am,
            })
            oos_events_by_config[aid] = [
                ev for ev in preset_agent_events if (ev.get("observation") or {}).get("agent") == aname
            ]
        agent_rows.sort(key=lambda r: (r["net_sharpe_1x"], r["oos_net_return"]), reverse=True)
        rows.extend(agent_rows[:2])  # Keep top 2 individual agents per preset on scoreboard

    # Optional head-to-head local/fine-tuned LLM comparison on identical OOS folds
    if clean_models:
        from .llm import LLMClient, LLMConfigurationError, LLMSettings

        for model_name in clean_models:
            try:
                settings = LLMSettings.from_env(model_override=model_name)
                llm_client = LLMClient(settings)
                # Quick reachability check so offline models fail fast & honestly
                probe = requests.get(f"{settings.base_url.rstrip('/')}/models", timeout=2.0)
                if probe.status_code >= 500:
                    raise requests.RequestException(f"HTTP {probe.status_code}")
                m_1x_folds: list[PaperBroker] = []
                m_2x_folds: list[PaperBroker] = []
                for sp in splits:
                    tc = candles[sp.test_start : sp.test_end]
                    b1 = PaperBroker(fee_bps=fee_bps, slippage_bps=slippage_bps)
                    b2 = PaperBroker(fee_bps=fee_bps * 2.0, slippage_bps=slippage_bps * 2.0)
                    for idx, c in enumerate(tc):
                        b1.process_bar(c, idx)
                        b2.process_bar(c, idx)
                        if idx >= 15 and idx % 5 == 0 and b1.position is None:
                            analysis = analyze_bar(tc, idx)
                            obs = {
                                "close": c.close,
                                "patterns": analysis.get("patterns", []),
                                "structure": analysis.get("structure", {}),
                                "indicators": analysis.get("indicators", {}),
                            }
                            dec = llm_client.decide(f"model:{model_name}", "local_model", obs)
                            act = str(dec.get("action", "hold")).lower()
                            if act in {"long", "short"}:
                                atr = float(analysis["indicators"].get("atr14") or c.close * 0.01)
                                sl = c.close - 1.5 * atr if act == "long" else c.close + 1.5 * atr
                                tp = c.close + 2.5 * atr if act == "long" else c.close - 2.5 * atr
                                b1.queue_trade(act, 0.25, sl, tp, str(dec.get("reason", model_name)), analysis.get("patterns", []), signal_index=idx)
                                b2.queue_trade(act, 0.25, sl, tp, str(dec.get("reason", model_name)), analysis.get("patterns", []), signal_index=idx)
                    b1.finalize(tc[-1].close, len(tc) - 1, tc[-1].open_time)
                    b2.finalize(tc[-1].close, len(tc) - 1, tc[-1].open_time)
                    m_1x_folds.append(b1)
                    m_2x_folds.append(b2)
                mm = _aggregate_oos_brokers(m_1x_folds, m_2x_folds, n_trials=n_configs_tested)
                rows.append({
                    "id": f"model::{model_name}",
                    "name": f"Local Model: {model_name}",
                    "kind": "local_model",
                    "preset_id": "model_comparison",
                    "uses_llm_calls": True,
                    **mm,
                })
            except (LLMConfigurationError, requests.RequestException, ValueError) as exc:
                rows.append({
                    "id": f"model::{model_name}",
                    "name": f"Local Model: {model_name} (offline)",
                    "kind": "local_model",
                    "preset_id": "model_comparison",
                    "uses_llm_calls": False,
                    "oos_net_return": 0.0,
                    "net_sharpe_1x": 0.0,
                    "stress_sharpe_2x": 0.0,
                    "max_drawdown": 0.0,
                    "win_rate": 0.0,
                    "profit_factor": None,
                    "fee_drag": 0.0,
                    "trade_count": 0,
                    "deflated_sharpe": 0.0,
                    "badge": "KILL",
                    "badge_reason": f"Local model endpoint unavailable ({type(exc).__name__})",
                })

    # Passive Buy-and-Hold baseline across exact same OOS folds
    bh_rets: list[float] = []
    for sp in splits:
        tc = candles[sp.test_start : sp.test_end]
        closes = [c.close for c in tc]
        bh_rets.extend([b / a - 1.0 for a, b in itertools.pairwise(closes) if a > 0])
    eq, peak, bh_mdd = 1.0, 1.0, 0.0
    for r in bh_rets:
        eq *= 1.0 + r
        peak = max(peak, eq)
        bh_mdd = min(bh_mdd, eq / peak - 1.0)
    bh_mean = sum(bh_rets) / len(bh_rets) if bh_rets else 0.0
    bh_var = sum((x - bh_mean) ** 2 for x in bh_rets) / max(1, len(bh_rets) - 1)
    bh_sharpe = (bh_mean / math.sqrt(bh_var) * math.sqrt(252.0)) if bh_var > 1e-18 else 0.0
    bh_dsr = compute_deflated_sharpe(bh_sharpe, bh_rets, n_trials=n_configs_tested)
    bh_badge, bh_reason = assign_honesty_badge(bh_sharpe, bh_sharpe, eq - 1.0, bh_dsr, len(splits) * 3)
    rows.append({
        "id": "buy_and_hold",
        "name": "Buy-and-Hold Baseline",
        "kind": "baseline",
        "preset_id": "baseline",
        "oos_net_return": round(eq - 1.0, 6),
        "net_sharpe_1x": round(bh_sharpe, 4),
        "stress_sharpe_2x": round(bh_sharpe, 4),
        "max_drawdown": round(bh_mdd, 6),
        "win_rate": round(sum(x > 0 for x in bh_rets) / len(bh_rets), 4) if bh_rets else 0.0,
        "profit_factor": None,
        "fee_drag": 0.0,
        "trade_count": len(splits),
        "deflated_sharpe": bh_dsr,
        "badge": bh_badge,
        "badge_reason": bh_reason,
    })

    # Rank: PASS > BORDERLINE > KILL, then 2x stress Sharpe, then 1x net Sharpe
    rank_order = {"PASS": 3, "BORDERLINE": 2, "KILL": 1}
    rows.sort(
        key=lambda r: (rank_order.get(r["badge"], 0), r["stress_sharpe_2x"], r["net_sharpe_1x"], r["oos_net_return"]),
        reverse=True,
    )

    winning_ids = [r["id"] for r in rows if r["kind"] != "baseline" and r["oos_net_return"] > 0]
    profitable_events: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    for cid in winning_ids:
        for ev in oos_events_by_config.get(cid, []):
            if float(ev.get("outcome", 0.0)) > 0:
                key = json.dumps(ev, sort_keys=True)
                if key not in seen_keys:
                    seen_keys.add(key)
                    profitable_events.append(ev)
    # Fallback: if no config had positive total return, still collect individual profitable OOS trades for inspection
    if not profitable_events:
        for evs in oos_events_by_config.values():
            for ev in evs:
                if float(ev.get("outcome", 0.0)) > 0:
                    key = json.dumps(ev, sort_keys=True)
                    if key not in seen_keys:
                        seen_keys.add(key)
                        profitable_events.append(ev)

    profitable_events.sort(
        key=lambda ev: (
            int((ev.get("observation") or {}).get("open_time", 0)),
            int((ev.get("observation") or {}).get("global_bar_index", (ev.get("observation") or {}).get("bar_index", 0))),
        )
    )

    return {
        "run_id": uuid.uuid4().hex[:12],
        "symbol": symbol,
        "interval": interval,
        "source": source,
        "total_bars": len(candles),
        "fee_bps": fee_bps,
        "slippage_bps": slippage_bps,
        "n_configs_tested": n_configs_tested,
        "splits": [
            {
                "fold": sp.fold,
                "train_bars": sp.train_end - sp.train_start,
                "purge_bars": sp.purge_bars,
                "test_bars": sp.test_end - sp.test_start,
                "train_range": [sp.train_start, sp.train_end],
                "test_range": [sp.test_start, sp.test_end],
            }
            for sp in splits
        ],
        "leaderboard": rows,
        "oos_trades": oos_trades_sample,
        "summary": {
            "pass_count": sum(1 for r in rows if r["badge"] == "PASS"),
            "borderline_count": sum(1 for r in rows if r["badge"] == "BORDERLINE"),
            "kill_count": sum(1 for r in rows if r["badge"] == "KILL"),
            "profitable_oos_trajectories": len(profitable_events),
        },
        "profitable_oos_events": profitable_events,
    }


def export_winning_trajectories(
    events: list[dict[str, Any]],
    prefix: str = "tournament_winners",
    data_dir: Path | None = None,
) -> dict[str, Any]:
    """Export strictly out-of-sample profitable trajectories (SFT + DPO JSONL) to CHART_LAB_DATA_DIR/datasets/."""
    base_dir = (data_dir or get_data_dir()) / "datasets"
    base_dir.mkdir(parents=True, exist_ok=True)
    safe_prefix = "".join(ch if ch.isalnum() or ch in {"_", "-"} else "_" for ch in prefix).strip("_") or "tournament_winners"
    ts = int(time.time())
    sft_path = base_dir / f"{safe_prefix}_{ts}_sft.jsonl"
    dpo_path = base_dir / f"{safe_prefix}_{ts}_dpo.jsonl"

    sft_rows: list[dict[str, Any]] = []
    dpo_rows: list[dict[str, Any]] = []
    for ev in events:
        if float(ev.get("outcome", 0.0)) <= 0.0:
            continue
        obs = ev.get("observation", {})
        act = ev.get("action", {})
        sft_rows.append({
            "messages": [
                {"role": "user", "content": json.dumps(obs, sort_keys=True)},
                {"role": "assistant", "content": json.dumps(act, sort_keys=True)},
            ],
            "outcome": ev.get("outcome"),
            "agent": ev.get("agent"),
        })
        chosen = ev.get("chosen") or json.dumps(act, sort_keys=True)
        rejected = ev.get("rejected") or json.dumps({"action": "hold", "reason": "missed profitable setup"}, sort_keys=True)
        dpo_rows.append({
            "prompt": json.dumps(obs, sort_keys=True),
            "chosen": chosen,
            "rejected": rejected,
            "outcome": ev.get("outcome"),
            "agent": ev.get("agent"),
        })

    sft_path.write_text("\n".join(json.dumps(r, sort_keys=True) for r in sft_rows) + ("\n" if sft_rows else ""), encoding="utf-8")
    dpo_path.write_text("\n".join(json.dumps(r, sort_keys=True) for r in dpo_rows) + ("\n" if dpo_rows else ""), encoding="utf-8")

    return {
        "datasets_dir": str(base_dir),
        "sft_path": str(sft_path),
        "dpo_path": str(dpo_path),
        "sft_rows": len(sft_rows),
        "dpo_rows": len(dpo_rows),
    }
