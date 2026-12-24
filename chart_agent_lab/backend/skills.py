"""Pluggable Agent Trading Skill Packs for Chart Agent Lab v9.

Strictly causal, paper-only, regime-disciplined trading playbooks:
  1. `liquidity_sweep_smc`  — Stop-run / sweep of swing high/low + reclaim + HTF alignment
  2. `momentum_breakout`    — Volatility expansion breakout with volume/orderflow confirmation
  3. `vwap_mean_reversion`  — Stretched deviation from rolling VWAP/bands (Range regimes ONLY)
  4. `orderflow_imbalance`  — CVD divergence + real/estimated orderbook wall absorption
  5. `volatility_squeeze`   — Bollinger/Keltner compression release in direction of HTF trend

Every skill reads ONLY `candles[: index + 1]` and generates plain-English thesis bullets
for the Decision Card plus per-skill asymmetric exit templates.
"""
from __future__ import annotations

import json
import math
import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .confluence import ConfluenceResult, evaluate_confluence
from .engine import Candle
from .mtf import get_higher_timeframe_context
from .orderflow import compute_orderflow_at, estimate_orderbook_walls_from_candles
from .patterns import detect_market_structure
from .regimes import tag_bar_regime
from .sizing import compute_position_size, realized_bar_vol_pct

SKILLS_DIR = Path(__file__).resolve().parent.parent / "skills"


@dataclass(frozen=True)
class SkillPackSpec:
    id: str
    name: str
    category: str
    description: str
    allowed_regimes: tuple[str, ...]
    min_confluence: float
    min_net_rr: float
    stop_atr_mult: float
    target_atr_mult: float
    breakeven_r: float
    scale_out_r: float
    scale_out_fraction: float
    trailing_atr_mult: float
    exit_style: str  # "trend_runner" | "range_mean"
    default_enabled: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "category": self.category,
            "description": self.description,
            "allowed_regimes": list(self.allowed_regimes),
            "min_confluence": self.min_confluence,
            "min_net_rr": self.min_net_rr,
            "stop_atr_mult": self.stop_atr_mult,
            "target_atr_mult": self.target_atr_mult,
            "exit_template": {
                "breakeven_r": self.breakeven_r,
                "scale_out_r": self.scale_out_r,
                "scale_out_fraction": self.scale_out_fraction,
                "trailing_atr_mult": self.trailing_atr_mult,
                "exit_style": self.exit_style,
            },
            "default_enabled": self.default_enabled,
        }


BUILTIN_SKILL_SPECS: dict[str, SkillPackSpec] = {
    "liquidity_sweep_smc": SkillPackSpec(
        id="liquidity_sweep_smc",
        name="Liquidity Sweep (SMC)",
        category="structure",
        description="Stop-run sweep of a prior swing high/low followed by an immediate close reclaim aligned with higher-timeframe structure.",
        allowed_regimes=("Trending Up", "Trending Down", "High-Vol Range"),
        min_confluence=60.0,
        min_net_rr=1.6,
        stop_atr_mult=1.25,
        target_atr_mult=2.6,
        breakeven_r=1.0,
        scale_out_r=1.35,
        scale_out_fraction=0.45,
        trailing_atr_mult=1.4,
        exit_style="trend_runner",
    ),
    "momentum_breakout": SkillPackSpec(
        id="momentum_breakout",
        name="Momentum Breakout",
        category="trend",
        description="Volatility expansion breakout above/below the 20-bar range with volume surge and positive directional orderflow. Blocked in Low-Vol Range.",
        allowed_regimes=("Trending Up", "Trending Down", "High-Vol Range"),
        min_confluence=62.0,
        min_net_rr=1.6,
        stop_atr_mult=1.3,
        target_atr_mult=2.8,
        breakeven_r=1.0,
        scale_out_r=1.4,
        scale_out_fraction=0.40,
        trailing_atr_mult=1.5,
        exit_style="trend_runner",
    ),
    "vwap_mean_reversion": SkillPackSpec(
        id="vwap_mean_reversion",
        name="VWAP Mean Reversion",
        category="mean_reversion",
        description="Fades stretched 1.8+ standard-deviation moves away from rolling VWAP back toward fair value. Strictly restricted to Range regimes.",
        allowed_regimes=("Low-Vol Range", "High-Vol Range"),
        min_confluence=58.0,
        min_net_rr=1.5,
        stop_atr_mult=1.1,
        target_atr_mult=2.1,
        breakeven_r=1.0,
        scale_out_r=1.25,
        scale_out_fraction=0.50,
        trailing_atr_mult=1.0,
        exit_style="range_mean",
    ),
    "orderflow_imbalance": SkillPackSpec(
        id="orderflow_imbalance",
        name="Orderflow Imbalance",
        category="orderflow",
        description="Captures cumulative volume delta (CVD) divergence and bid/ask wall absorption at key structural levels.",
        allowed_regimes=("Trending Up", "Trending Down", "High-Vol Range", "Low-Vol Range"),
        min_confluence=60.0,
        min_net_rr=1.5,
        stop_atr_mult=1.2,
        target_atr_mult=2.4,
        breakeven_r=1.0,
        scale_out_r=1.3,
        scale_out_fraction=0.45,
        trailing_atr_mult=1.3,
        exit_style="trend_runner",
    ),
    "volatility_squeeze": SkillPackSpec(
        id="volatility_squeeze",
        name="Volatility Squeeze",
        category="trend",
        description="Bollinger-inside-Keltner compression release firing in the direction of higher-timeframe trend. Blocked in Low-Vol Range.",
        allowed_regimes=("Trending Up", "Trending Down", "High-Vol Range"),
        min_confluence=62.0,
        min_net_rr=1.7,
        stop_atr_mult=1.2,
        target_atr_mult=2.8,
        breakeven_r=1.0,
        scale_out_r=1.5,
        scale_out_fraction=0.40,
        trailing_atr_mult=1.45,
        exit_style="trend_runner",
    ),
}


def load_skill_specs() -> dict[str, SkillPackSpec]:
    """Load inspectable JSON skill specs from `chart_agent_lab/skills/` with built-in fallback."""
    specs = dict(BUILTIN_SKILL_SPECS)
    if SKILLS_DIR.is_dir():
        for p in sorted(SKILLS_DIR.glob("*.json")):
            try:
                raw = json.loads(p.read_text(encoding="utf-8"))
                sid = str(raw["id"])
                ex = raw.get("exit_template") or {}
                specs[sid] = SkillPackSpec(
                    id=sid,
                    name=str(raw["name"]),
                    category=str(raw.get("category", "general")),
                    description=str(raw.get("description", "")),
                    allowed_regimes=tuple(str(r) for r in raw.get("allowed_regimes", ())),
                    min_confluence=float(raw.get("min_confluence", 60.0)),
                    min_net_rr=float(raw.get("min_net_rr", 1.5)),
                    stop_atr_mult=float(raw.get("stop_atr_mult", 1.25)),
                    target_atr_mult=float(raw.get("target_atr_mult", 2.5)),
                    breakeven_r=float(ex.get("breakeven_r", 1.0)),
                    scale_out_r=float(ex.get("scale_out_r", 1.35)),
                    scale_out_fraction=float(ex.get("scale_out_fraction", 0.45)),
                    trailing_atr_mult=float(ex.get("trailing_atr_mult", 1.4)),
                    exit_style=str(ex.get("exit_style", "trend_runner")),
                    default_enabled=bool(raw.get("default_enabled", True)),
                )
            except (OSError, ValueError, KeyError, TypeError):
                continue
    return specs


# ---------------------------------------------------------------------------
# Strictly causal indicator helpers (index-bounded)
# ---------------------------------------------------------------------------

def _atr_at(candles: list[Candle], index: int, period: int = 14) -> float:
    idx = max(0, min(index, len(candles) - 1))
    start = max(1, idx - period + 1)
    trs: list[float] = []
    for i in range(start, idx + 1):
        c = candles[i]
        prev_c = candles[i - 1].close
        trs.append(max(c.high - c.low, abs(c.high - prev_c), abs(c.low - prev_c)))
    if not trs:
        c = candles[idx]
        return max(c.high - c.low, abs(c.close) * 0.002, 1e-6)
    return max(sum(trs) / len(trs), abs(candles[idx].close) * 0.001, 1e-6)


def _rolling_vwap_bands(candles: list[Candle], index: int, period: int = 24) -> tuple[float, float]:
    idx = max(0, min(index, len(candles) - 1))
    start = max(0, idx - period + 1)
    pv = 0.0
    vol_sum = 0.0
    tps: list[float] = []
    for i in range(start, idx + 1):
        c = candles[i]
        tp = (c.high + c.low + c.close) / 3.0
        v = max(float(c.volume), 1e-6)
        pv += tp * v
        vol_sum += v
        tps.append(tp)
    vwap = pv / max(vol_sum, 1e-9)
    var = sum((x - vwap) ** 2 for x in tps) / max(len(tps), 1)
    return vwap, max(math.sqrt(var), abs(vwap) * 0.0015)


def _bollinger_keltner_at(candles: list[Candle], index: int, period: int = 20) -> dict[str, float]:
    idx = max(0, min(index, len(candles) - 1))
    start = max(0, idx - period + 1)
    closes = [candles[i].close for i in range(start, idx + 1)]
    mean = sum(closes) / max(len(closes), 1)
    std = math.sqrt(sum((x - mean) ** 2 for x in closes) / max(len(closes), 1))
    atr = _atr_at(candles, idx, period=min(period, 14))
    bb_upper = mean + 2.0 * std
    bb_lower = mean - 2.0 * std
    kc_upper = mean + 1.5 * atr
    kc_lower = mean - 1.5 * atr
    squeezed = (bb_upper <= kc_upper) and (bb_lower >= kc_lower)
    return {
        "mean": mean,
        "std": std,
        "atr": atr,
        "bb_upper": bb_upper,
        "bb_lower": bb_lower,
        "kc_upper": kc_upper,
        "kc_lower": kc_lower,
        "squeezed": 1.0 if squeezed else 0.0,
    }


def _avg_volume_at(candles: list[Candle], index: int, period: int = 20) -> float:
    idx = max(0, min(index, len(candles) - 1))
    start = max(0, idx - period)
    vols = [max(float(candles[i].volume), 0.0) for i in range(start, idx)]
    return sum(vols) / max(len(vols), 1) if vols else max(float(candles[idx].volume), 1.0)


@dataclass
class SkillSignal:
    skill_id: str
    skill_name: str
    direction: str  # "long" | "short" | "flat"
    entry: float
    stop: float
    target: float
    invalidation: str
    trigger_score: float
    structure_score: float
    orderflow_score: float
    thesis_bullets: list[str]
    confluence: ConfluenceResult | None = None
    exit_template: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "skill_id": self.skill_id,
            "skill_name": self.skill_name,
            "direction": self.direction,
            "entry": round(self.entry, 6),
            "stop": round(self.stop, 6),
            "target": round(self.target, 6),
            "invalidation": self.invalidation,
            "trigger_score": round(self.trigger_score, 3),
            "structure_score": round(self.structure_score, 3),
            "orderflow_score": round(self.orderflow_score, 3),
            "thesis_bullets": list(self.thesis_bullets),
            "confluence": self.confluence.to_dict() if self.confluence else None,
            "exit_template": self.exit_template or {},
        }


def evaluate_skill(
    spec: SkillPackSpec,
    candles: list[Candle],
    index: int,
    *,
    exec_interval: str = "5m",
    htf_context: dict[str, Any] | None = None,
    regime_info: dict[str, Any] | None = None,
    orderflow_snap: dict[str, Any] | None = None,
    fee_bps: float = 4.0,
    slippage_bps: float = 3.0,
    use_pac: bool = True,
) -> SkillSignal:
    """Evaluate a single Skill Pack strictly causally at `candles[index]`.

    `use_pac=False` reproduces the pre-v10 (v9) scoring path so benchmarks can compare
    the v10 PAC alignment boost against a like-for-like v9 baseline.
    """
    if not candles or index < 20 or index >= len(candles):
        return SkillSignal(
            skill_id=spec.id,
            skill_name=spec.name,
            direction="flat",
            entry=candles[index].close if candles and 0 <= index < len(candles) else 0.0,
            stop=0.0,
            target=0.0,
            invalidation="Insufficient lookback bars (need >= 20).",
            trigger_score=0.0,
            structure_score=0.0,
            orderflow_score=0.0,
            thesis_bullets=["Waiting for at least 20 closed candles before evaluating setups."],
        )

    c = candles[index]
    prev = candles[index - 1]
    atr = _atr_at(candles, index, 14)
    avg_vol = _avg_volume_at(candles, index, 20)
    vol_ratio = float(c.volume) / max(avg_vol, 1e-9)

    reg = regime_info or tag_bar_regime(candles, index)
    regime = str(reg.get("regime", "Low-Vol Range"))
    session = str(reg.get("session", "Off-hours"))

    htf = htf_context or get_higher_timeframe_context(candles, index, exec_interval=exec_interval)
    htf_score = float(htf.get("alignment_score", 0.0))
    htf_bias = "up" if htf_score > 0.15 else ("down" if htf_score < -0.15 else "neutral")

    of = orderflow_snap or compute_orderflow_at(candles, index)
    cvd_delta = float(of.get("bar_delta", 0.0))
    cvd_div = str(of.get("cvd_divergence", "none"))
    imbalance = float(of.get("imbalance_ratio", 0.5))

    # Prior 15-bar swing high/low (strictly excluding current bar)
    look_start = max(0, index - 16)
    prior_high = max(candles[i].high for i in range(look_start, index))
    prior_low = min(candles[i].low for i in range(look_start, index))
    bar_range = max(c.high - c.low, 1e-9)
    close_pos = (c.close - c.low) / bar_range  # 0 at low, 1 at high

    direction = "flat"
    trigger_score = 0.0
    structure_score = 0.45
    orderflow_score = 0.45
    bullets: list[str] = []
    entry = c.close
    stop = c.close
    target = c.close
    invalidation = ""

    if spec.id == "liquidity_sweep_smc":
        # Bullish sweep: wick below prior swing low, close back above prior_low
        if c.low < prior_low and c.close > prior_low and close_pos >= 0.55:
            direction = "long"
            sweep_depth = (prior_low - c.low) / atr
            trigger_score = min(1.0, 0.62 + 0.25 * min(sweep_depth, 1.5))
            structure_score = 0.85
            orderflow_score = 0.80 if (cvd_delta > 0 or imbalance >= 0.54) else 0.50
            stop = min(c.low, prior_low) - 0.35 * atr
            risk = max(entry - stop, spec.stop_atr_mult * atr * 0.7)
            stop = entry - risk
            target = entry + risk * max(2.1, spec.target_atr_mult / spec.stop_atr_mult)
            invalidation = f"Close below swept low ({stop:.2f})"
            bullets = [
                f"Price swept prior 15-bar low ({prior_low:.2f}) and reclaimed it on strong close.",
                f"Higher-timeframe bias is {htf_bias} ({htf_score:+.2f}) in {regime} ({session}).",
                f"Orderflow {'confirms buying' if cvd_delta > 0 else 'is neutral'} with {target - entry:.2f} upside to target.",
            ]
        # Bearish sweep: wick above prior swing high, close back below prior_high
        elif c.high > prior_high and c.close < prior_high and close_pos <= 0.45:
            direction = "short"
            sweep_depth = (c.high - prior_high) / atr
            trigger_score = min(1.0, 0.62 + 0.25 * min(sweep_depth, 1.5))
            structure_score = 0.85
            orderflow_score = 0.80 if (cvd_delta < 0 or imbalance <= 0.46) else 0.50
            stop = max(c.high, prior_high) + 0.35 * atr
            risk = max(stop - entry, spec.stop_atr_mult * atr * 0.7)
            stop = entry + risk
            target = entry - risk * max(2.1, spec.target_atr_mult / spec.stop_atr_mult)
            invalidation = f"Close above swept high ({stop:.2f})"
            bullets = [
                f"Price swept prior 15-bar high ({prior_high:.2f}) and rejected back inside range.",
                f"Higher-timeframe bias is {htf_bias} ({htf_score:+.2f}) in {regime} ({session}).",
                f"Orderflow {'confirms selling' if cvd_delta < 0 else 'is neutral'} toward {target:.2f} target.",
            ]

    elif spec.id == "momentum_breakout":
        rng_start = max(0, index - 20)
        box_high = max(candles[i].high for i in range(rng_start, index))
        box_low = min(candles[i].low for i in range(rng_start, index))
        if c.close > box_high and vol_ratio >= 1.15 and close_pos >= 0.65:
            direction = "long"
            trigger_score = min(1.0, 0.65 + 0.2 * min(vol_ratio - 1.0, 1.5))
            structure_score = 0.80
            orderflow_score = 0.85 if (cvd_delta > 0 and vol_ratio >= 1.25) else 0.60
            stop = entry - spec.stop_atr_mult * atr
            target = entry + spec.target_atr_mult * atr
            invalidation = f"Breakout failure below {stop:.2f}"
            bullets = [
                f"Closed above 20-bar range high ({box_high:.2f}) on {vol_ratio:.1f}x average volume.",
                f"Higher-timeframe trend is {htf_bias} ({htf_score:+.2f}); regime is {regime}.",
                f"ATR stop at {stop:.2f} with {spec.target_atr_mult / spec.stop_atr_mult:.1f}R trend runner target.",
            ]
        elif c.close < box_low and vol_ratio >= 1.15 and close_pos <= 0.35:
            direction = "short"
            trigger_score = min(1.0, 0.65 + 0.2 * min(vol_ratio - 1.0, 1.5))
            structure_score = 0.80
            orderflow_score = 0.85 if (cvd_delta < 0 and vol_ratio >= 1.25) else 0.60
            stop = entry + spec.stop_atr_mult * atr
            target = entry - spec.target_atr_mult * atr
            invalidation = f"Breakout failure above {stop:.2f}"
            bullets = [
                f"Closed below 20-bar range low ({box_low:.2f}) on {vol_ratio:.1f}x average volume.",
                f"Higher-timeframe trend is {htf_bias} ({htf_score:+.2f}); regime is {regime}.",
                f"ATR stop at {stop:.2f} targeting {target:.2f}.",
            ]

    elif spec.id == "vwap_mean_reversion":
        vwap, std = _rolling_vwap_bands(candles, index, 24)
        z = (c.close - vwap) / max(std, 1e-9)
        if z <= -1.75 and c.close > c.open:
            direction = "long"
            trigger_score = min(1.0, 0.60 + 0.18 * min(abs(z) - 1.5, 2.0))
            structure_score = 0.82
            orderflow_score = 0.75 if (cvd_delta > 0 or close_pos >= 0.6) else 0.55
            stop = entry - spec.stop_atr_mult * atr
            target = max(vwap, entry + spec.target_atr_mult * atr)
            invalidation = f"Breakdown below {stop:.2f} away from VWAP"
            bullets = [
                f"Price stretched {abs(z):.1f} sigma below rolling VWAP ({vwap:.2f}) and printed a reversal bar.",
                f"Range regime ({regime}) permits mean-reversion toward fair value.",
                f"Targeting VWAP mean ({target:.2f}) with tight {spec.stop_atr_mult:.1f}x ATR stop.",
            ]
        elif z >= 1.75 and c.close < c.open:
            direction = "short"
            trigger_score = min(1.0, 0.60 + 0.18 * min(abs(z) - 1.5, 2.0))
            structure_score = 0.82
            orderflow_score = 0.75 if (cvd_delta < 0 or close_pos <= 0.4) else 0.55
            stop = entry + spec.stop_atr_mult * atr
            target = min(vwap, entry - spec.target_atr_mult * atr)
            invalidation = f"Breakout above {stop:.2f} away from VWAP"
            bullets = [
                f"Price stretched +{abs(z):.1f} sigma above rolling VWAP ({vwap:.2f}) and rejected lower.",
                f"Range regime ({regime}) permits fading back toward fair value.",
                f"Targeting VWAP mean ({target:.2f}) with tight {spec.stop_atr_mult:.1f}x ATR stop.",
            ]

    elif spec.id == "orderflow_imbalance":
        walls = estimate_orderbook_walls_from_candles(candles, index)
        bid_walls = walls.get("bid_walls") or []
        ask_walls = walls.get("ask_walls") or []
        near_bid = any(abs(c.low - float(w.get("price", 0.0))) <= 1.2 * atr for w in bid_walls)
        near_ask = any(abs(c.high - float(w.get("price", 0.0))) <= 1.2 * atr for w in ask_walls)
        if (cvd_div == "bullish" or (imbalance >= 0.62 and cvd_delta > 0)) and (near_bid or c.close > prev.close):
            direction = "long"
            trigger_score = 0.82 if cvd_div == "bullish" else 0.70
            structure_score = 0.82 if near_bid else 0.62
            orderflow_score = min(1.0, 0.65 + (imbalance - 0.5))
            stop = entry - spec.stop_atr_mult * atr
            target = entry + spec.target_atr_mult * atr
            invalidation = f"Bid absorption fails below {stop:.2f}"
            bullets = [
                f"Orderflow shows {'bullish CVD divergence' if cvd_div == 'bullish' else f'{imbalance * 100:.0f}% buy imbalance'}.",
                "Bid-side liquidity wall absorbed selling pressure near current level." if near_bid else "Buyers stepped in with rising delta.",
                f"Higher-timeframe bias is {htf_bias}; risk capped at {stop:.2f}.",
            ]
        elif (cvd_div == "bearish" or (imbalance <= 0.38 and cvd_delta < 0)) and (near_ask or c.close < prev.close):
            direction = "short"
            trigger_score = 0.82 if cvd_div == "bearish" else 0.70
            structure_score = 0.82 if near_ask else 0.62
            orderflow_score = min(1.0, 0.65 + (0.5 - imbalance))
            stop = entry + spec.stop_atr_mult * atr
            target = entry - spec.target_atr_mult * atr
            invalidation = f"Ask absorption fails above {stop:.2f}"
            bullets = [
                f"Orderflow shows {'bearish CVD divergence' if cvd_div == 'bearish' else f'{(1 - imbalance) * 100:.0f}% sell imbalance'}.",
                "Ask-side wall absorbed buying pressure near resistance." if near_ask else "Sellers stepped in with negative delta.",
                f"Higher-timeframe bias is {htf_bias}; risk capped at {stop:.2f}.",
            ]

    elif spec.id == "volatility_squeeze":
        prev_sq = _bollinger_keltner_at(candles, index - 1, 20)
        cur_sq = _bollinger_keltner_at(candles, index, 20)
        was_squeezed = prev_sq["squeezed"] > 0.5
        if was_squeezed and cur_sq["squeezed"] < 0.5:
            if c.close > cur_sq["mean"] and c.close > prev.high and htf_score >= -0.05:
                direction = "long"
                trigger_score = 0.84
                structure_score = 0.76
                orderflow_score = 0.80 if (cvd_delta > 0 or vol_ratio >= 1.1) else 0.55
                stop = entry - spec.stop_atr_mult * atr
                target = entry + spec.target_atr_mult * atr
                invalidation = f"Squeeze release fails below {stop:.2f}"
                bullets = [
                    "Bollinger-inside-Keltner volatility squeeze just released upward.",
                    f"Aligned with {htf_bias} higher-timeframe trend ({htf_score:+.2f}) in {regime}.",
                    f"Targeting {spec.target_atr_mult / spec.stop_atr_mult:.1f}R expansion with trailing runner.",
                ]
            elif c.close < cur_sq["mean"] and c.close < prev.low and htf_score <= 0.05:
                direction = "short"
                trigger_score = 0.84
                structure_score = 0.76
                orderflow_score = 0.80 if (cvd_delta < 0 or vol_ratio >= 1.1) else 0.55
                stop = entry + spec.stop_atr_mult * atr
                target = entry - spec.target_atr_mult * atr
                invalidation = f"Squeeze release fails above {stop:.2f}"
                bullets = [
                    "Bollinger-inside-Keltner volatility squeeze just released downward.",
                    f"Aligned with {htf_bias} higher-timeframe trend ({htf_score:+.2f}) in {regime}.",
                    f"Targeting {spec.target_atr_mult / spec.stop_atr_mult:.1f}R expansion with trailing runner.",
                ]

    if direction == "flat":
        return SkillSignal(
            skill_id=spec.id,
            skill_name=spec.name,
            direction="flat",
            entry=entry,
            stop=0.0,
            target=0.0,
            invalidation="No active trigger on latest closed bar.",
            trigger_score=0.0,
            structure_score=structure_score,
            orderflow_score=orderflow_score,
            thesis_bullets=[],
            exit_template=spec.to_dict()["exit_template"],
        )

    # v10 PAC/SMC structure alignment boost (strictly causal)
    pac = detect_market_structure(candles, index, lookback=80) if use_pac else {}
    if pac:
        pac_notes: list[str] = []
        pd_zone = (pac.get("premium_discount") or {}).get("zone")
        if direction == "long" and pd_zone == "discount":
            structure_score = min(1.0, structure_score + 0.08)
            pac_notes.append("discount zone")
        elif direction == "short" and pd_zone == "premium":
            structure_score = min(1.0, structure_score + 0.08)
            pac_notes.append("premium zone")

        want_dir = "bullish" if direction == "long" else "bearish"
        cp_flag = str(pac.get("choch_plus") or "")
        bos_flag = str(pac.get("bos") or "")
        choch_flag = str(pac.get("choch") or "")
        if cp_flag.startswith(want_dir):
            structure_score = min(1.0, structure_score + 0.10)
            pac_notes.append("CHoCH+/MSS")
        elif choch_flag.startswith(want_dir):
            structure_score = min(1.0, structure_score + 0.07)
            pac_notes.append("CHoCH")
        elif bos_flag.startswith(want_dir):
            structure_score = min(1.0, structure_score + 0.05)
            pac_notes.append("BOS")

        has_ob = any(ob.get("direction") == want_dir for ob in pac.get("order_blocks", []))
        has_fvg = any(f.get("direction") == want_dir for f in pac.get("fair_value_gaps", []))
        has_br = any(b.get("direction") == want_dir for b in pac.get("breaker_blocks", []))
        if has_ob or has_fvg or has_br:
            structure_score = min(1.0, structure_score + 0.05)
            parts = [p for p, ok in (("OB", has_ob), ("FVG", has_fvg), ("Breaker", has_br)) if ok]
            pac_notes.append("/".join(parts))

        if pac_notes:
            bullets = [*bullets[:2], f"PAC alignment: {', '.join(pac_notes)}."]

    conf = evaluate_confluence(
        direction=direction,
        entry=entry,
        stop=stop,
        target=target,
        htf_alignment_score=htf_score,
        regime=regime,
        allowed_regimes=spec.allowed_regimes,
        structure_score=structure_score,
        orderflow_score=orderflow_score,
        trigger_score=trigger_score,
        min_confluence=spec.min_confluence,
        min_net_rr=spec.min_net_rr,
        fee_bps=fee_bps,
        slippage_bps=slippage_bps,
    )
    return SkillSignal(
        skill_id=spec.id,
        skill_name=spec.name,
        direction=direction,
        entry=entry,
        stop=stop,
        target=target,
        invalidation=invalidation,
        trigger_score=trigger_score,
        structure_score=structure_score,
        orderflow_score=orderflow_score,
        thesis_bullets=bullets[:3],
        confluence=conf,
        exit_template=spec.to_dict()["exit_template"],
    )


class SkillRegistry:
    """SQLite-backed registry for Skill Packs, toggles, live/OOS stats, and Bayesian pruning."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        self._lock = threading.RLock()
        self.specs: dict[str, SkillPackSpec] = load_skill_specs()
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self.conn.execute(
                """CREATE TABLE IF NOT EXISTS skill_state (
                    skill_id TEXT PRIMARY KEY,
                    enabled INTEGER NOT NULL DEFAULT 1,
                    pruned INTEGER NOT NULL DEFAULT 0,
                    prune_reason TEXT NOT NULL DEFAULT '',
                    live_trades INTEGER NOT NULL DEFAULT 0,
                    live_wins INTEGER NOT NULL DEFAULT 0,
                    live_sum_r REAL NOT NULL DEFAULT 0.0,
                    live_sum_pnl_pct REAL NOT NULL DEFAULT 0.0,
                    oos_expectancy_pct REAL NOT NULL DEFAULT 0.0,
                    oos_sharpe_2x REAL NOT NULL DEFAULT 0.0,
                    oos_win_rate REAL NOT NULL DEFAULT 0.0,
                    oos_trades INTEGER NOT NULL DEFAULT 0
                )"""
            )
            for sid, spec in self.specs.items():
                self.conn.execute(
                    "INSERT OR IGNORE INTO skill_state(skill_id, enabled) VALUES (?, ?)",
                    (sid, 1 if spec.default_enabled else 0),
                )
            self.conn.commit()

    def list_skills(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = {
                r["skill_id"]: dict(r)
                for r in self.conn.execute("SELECT * FROM skill_state").fetchall()
            }
            out: list[dict[str, Any]] = []
            for sid, spec in self.specs.items():
                st = rows.get(sid) or {}
                live_trades = int(st.get("live_trades", 0))
                live_wins = int(st.get("live_wins", 0))
                live_sum_r = float(st.get("live_sum_r", 0.0))
                live_sum_pnl = float(st.get("live_sum_pnl_pct", 0.0))
                # Bayesian posterior win rate Beta(2 + wins, 2 + losses)
                post_wr = (2.0 + live_wins) / (4.0 + live_trades)
                item = spec.to_dict()
                item.update(
                    {
                        "enabled": bool(st.get("enabled", 1)),
                        "pruned": bool(st.get("pruned", 0)),
                        "prune_reason": str(st.get("prune_reason", "")),
                        "live_trades": live_trades,
                        "live_win_rate": round(live_wins / live_trades, 4) if live_trades else 0.0,
                        "posterior_win_rate": round(post_wr, 4),
                        "live_expectancy_pct": round(live_sum_pnl / live_trades, 4) if live_trades else 0.0,
                        "live_avg_r": round(live_sum_r / live_trades, 3) if live_trades else 0.0,
                        "oos_expectancy_pct": round(float(st.get("oos_expectancy_pct", 0.0)), 4),
                        "oos_sharpe_2x": round(float(st.get("oos_sharpe_2x", 0.0)), 3),
                        "oos_win_rate": round(float(st.get("oos_win_rate", 0.0)), 4),
                        "oos_trades": int(st.get("oos_trades", 0)),
                    }
                )
                out.append(item)
            return out

    def enabled_ids(self) -> list[str]:
        """Return IDs of currently enabled (non-pruned) skill packs."""
        with self._lock:
            rows = self.conn.execute("SELECT skill_id, enabled FROM skill_state").fetchall()
            enabled = {str(r["skill_id"]) for r in rows if bool(r["enabled"])}
            return [sid for sid in self.specs if sid in enabled]

    def toggle_skill(self, skill_id: str, enabled: bool | None = None) -> dict[str, Any]:
        if skill_id not in self.specs:
            raise KeyError(f"Unknown skill_id: {skill_id}")
        with self._lock:
            row = self.conn.execute(
                "SELECT enabled FROM skill_state WHERE skill_id = ?", (skill_id,)
            ).fetchone()
            cur = bool(row["enabled"]) if row else True
            new_val = (not cur) if enabled is None else bool(enabled)
            # Re-enabling manually clears Bayesian prune flag so user stays in control
            if new_val:
                self.conn.execute(
                    "UPDATE skill_state SET enabled = 1, pruned = 0, prune_reason = '' WHERE skill_id = ?",
                    (skill_id,),
                )
            else:
                self.conn.execute(
                    "UPDATE skill_state SET enabled = 0 WHERE skill_id = ?",
                    (skill_id,),
                )
            self.conn.commit()
        return next(s for s in self.list_skills() if s["id"] == skill_id)

    def mark_pruned(self, skill_id: str, reason: str) -> None:
        if skill_id not in self.specs:
            return
        with self._lock:
            self.conn.execute(
                "UPDATE skill_state SET pruned = 1, enabled = 0, prune_reason = ? WHERE skill_id = ?",
                (reason, skill_id),
            )
            self.conn.commit()

    def record_live_trade(
        self,
        skill_id: str,
        *,
        net_pnl_pct: float,
        r_multiple: float,
        min_prune_trades: int = 8,
    ) -> dict[str, Any]:
        if skill_id not in self.specs:
            return {}
        with self._lock:
            row = self.conn.execute(
                "SELECT live_trades, live_wins, live_sum_r, live_sum_pnl_pct FROM skill_state WHERE skill_id = ?",
                (skill_id,),
            ).fetchone()
            trades = (int(row["live_trades"]) if row else 0) + 1
            wins = (int(row["live_wins"]) if row else 0) + (1 if net_pnl_pct > 0 else 0)
            sum_r = (float(row["live_sum_r"]) if row else 0.0) + float(r_multiple)
            sum_pnl = (float(row["live_sum_pnl_pct"]) if row else 0.0) + float(net_pnl_pct)
            self.conn.execute(
                """UPDATE skill_state
                   SET live_trades = ?, live_wins = ?, live_sum_r = ?, live_sum_pnl_pct = ?
                   WHERE skill_id = ?""",
                (trades, wins, sum_r, sum_pnl, skill_id),
            )
            # Bayesian self-pruning check: posterior expectancy negative after min_prune_trades
            post_wr = (2.0 + wins) / (4.0 + trades)
            avg_r = sum_r / max(trades, 1)
            posterior_exp = (sum_pnl / max(trades, 1)) * (trades / (trades + 4.0))
            if trades >= min_prune_trades and posterior_exp < 0.0 and avg_r < 0.0:
                reason = (
                    f"Auto-paused by Bayesian self-pruning after {trades} trades "
                    f"(posterior WR {post_wr * 100:.0f}%, avg {avg_r:+.2f}R)."
                )
                self.conn.execute(
                    "UPDATE skill_state SET pruned = 1, enabled = 0, prune_reason = ? WHERE skill_id = ?",
                    (reason, skill_id),
                )
            self.conn.commit()
        return next(s for s in self.list_skills() if s["id"] == skill_id)

    def update_oos_stats(
        self,
        skill_id: str,
        *,
        expectancy_pct: float,
        sharpe_2x: float,
        win_rate: float,
        trades: int,
    ) -> None:
        if skill_id not in self.specs:
            return
        with self._lock:
            self.conn.execute(
                """UPDATE skill_state
                   SET oos_expectancy_pct = ?, oos_sharpe_2x = ?, oos_win_rate = ?, oos_trades = ?
                   WHERE skill_id = ?""",
                (float(expectancy_pct), float(sharpe_2x), float(win_rate), int(trades), skill_id),
            )
            self.conn.commit()

    def build_decision_card(
        self,
        candles: list[Candle],
        index: int,
        *,
        exec_interval: str = "5m",
        equity: float = 10_000.0,
        max_trade_risk_pct: float = 2.0,
        fee_bps: float = 4.0,
        slippage_bps: float = 3.0,
        swarm_consensus: dict[str, Any] | None = None,
        protections_status: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Evaluate all enabled Skill Packs and build the plain-English Decision Card payload."""
        if not candles or index < 0 or index >= len(candles):
            return {
                "action": "NO TRADE",
                "confidence_pct": 0,
                "regime": "Low-Vol Range",
                "session": "Off-hours",
                "why": ["Waiting for market candles to load."],
                "entry": None,
                "stop": None,
                "target": None,
                "net_rr": None,
                "risk_pct": 0.0,
                "size_qty": 0.0,
                "size_notional": 0.0,
                "active_skills": [],
                "selected_skill": None,
                "blocked_by": None,
                "swarm_summary": "Swarm idle",
            }

        reg = tag_bar_regime(candles, index)
        regime = str(reg.get("regime", "Low-Vol Range"))
        session = str(reg.get("session", "Off-hours"))
        htf = get_higher_timeframe_context(candles, index, exec_interval=exec_interval)
        of = compute_orderflow_at(candles, index)
        rvol = realized_bar_vol_pct(candles, index, 20)

        all_skills = self.list_skills()
        enabled_skills = [s for s in all_skills if s["enabled"] and not s["pruned"]]
        active_skill_names = [s["name"] for s in enabled_skills]

        # Build compact 1-line swarm vote summary (never confusing "0/5 voting · Hold 5")
        swarm_summary = "No active swarm votes"
        if swarm_consensus:
            bc = int(swarm_consensus.get("bullish_count", 0))
            sc = int(swarm_consensus.get("bearish_count", 0))
            hc = int(swarm_consensus.get("hold_count", 0))
            total = bc + sc + hc
            if total > 0:
                if bc > sc and bc > 0:
                    swarm_summary = f"Swarm leans Long ({bc} long · {sc} short · {hc} flat)"
                elif sc > bc and sc > 0:
                    swarm_summary = f"Swarm leans Short ({sc} short · {bc} long · {hc} flat)"
                else:
                    swarm_summary = f"Swarm waiting ({total} agents flat)"

        # Check protections lock first
        if protections_status and protections_status.get("blocked"):
            return {
                "action": "NO TRADE",
                "confidence_pct": 0,
                "regime": regime,
                "session": session,
                "why": [
                    f"Trading paused by Risk Protection: {protections_status.get('reason', 'Protection active')}.",
                    f"Current regime is {regime} during {session} session.",
                ],
                "entry": round(candles[index].close, 6),
                "stop": None,
                "target": None,
                "net_rr": None,
                "risk_pct": 0.0,
                "size_qty": 0.0,
                "size_notional": 0.0,
                "active_skills": active_skill_names,
                "selected_skill": None,
                "blocked_by": str(protections_status.get("reason", "Risk protection active")),
                "swarm_summary": swarm_summary,
            }

        candidates: list[tuple[SkillSignal, dict[str, Any]]] = []
        rejected_notes: list[str] = []
        for sk in enabled_skills:
            spec = self.specs[sk["id"]]
            sig = evaluate_skill(
                spec,
                candles,
                index,
                exec_interval=exec_interval,
                htf_context=htf,
                regime_info=reg,
                orderflow_snap=of,
                fee_bps=fee_bps,
                slippage_bps=slippage_bps,
            )
            if sig.direction != "flat" and sig.confluence is not None:
                if sig.confluence.passed:
                    candidates.append((sig, sk))
                elif sig.confluence.rejection_reasons:
                    rejected_notes.append(f"{spec.name}: {sig.confluence.rejection_reasons[0]}")

        if not candidates:
            htf_score = float(htf.get("alignment_score", 0.0))
            htf_txt = "bullish" if htf_score > 0.15 else ("bearish" if htf_score < -0.15 else "mixed")
            why = [
                f"No enabled skill pack meets the confluence and 1.5R after-fee filter in {regime} ({session}).",
                f"Higher-timeframe alignment is {htf_txt} ({htf_score:+.2f}); waiting for a clean trigger.",
            ]
            if rejected_notes:
                why.append(f"Nearest candidate filtered: {rejected_notes[0]}.")
            return {
                "action": "NO TRADE",
                "confidence_pct": 0,
                "regime": regime,
                "session": session,
                "why": why[:3],
                "entry": round(candles[index].close, 6),
                "stop": None,
                "target": None,
                "net_rr": None,
                "risk_pct": 0.0,
                "size_qty": 0.0,
                "size_notional": 0.0,
                "active_skills": active_skill_names,
                "selected_skill": None,
                "blocked_by": None,
                "swarm_summary": swarm_summary,
            }

        # Pick highest confluence score candidate
        candidates.sort(key=lambda pair: pair[0].confluence.score if pair[0].confluence else 0.0, reverse=True)
        best_sig, best_sk = candidates[0]
        assert best_sig.confluence is not None

        sizing = compute_position_size(
            equity=equity,
            entry_price=best_sig.entry,
            stop_price=best_sig.stop,
            realized_vol_pct=rvol,
            target_vol_pct=1.0,
            base_risk_pct=min(1.0, max_trade_risk_pct),
            posterior_win_rate=float(best_sk.get("posterior_win_rate", 0.5)),
            payoff_ratio=max(1.2, best_sig.confluence.net_rr),
            kelly_fraction=0.35,
            max_trade_risk_pct=max_trade_risk_pct,
        )

        return {
            "action": "LONG" if best_sig.direction == "long" else "SHORT",
            "confidence_pct": round(best_sig.confluence.score),
            "regime": regime,
            "session": session,
            "why": best_sig.thesis_bullets[:3],
            "entry": round(best_sig.entry, 6),
            "stop": round(best_sig.stop, 6),
            "target": round(best_sig.target, 6),
            "invalidation": best_sig.invalidation,
            "net_rr": round(best_sig.confluence.net_rr, 2),
            "risk_pct": sizing["effective_risk_pct"],
            "size_qty": sizing["qty"],
            "size_notional": sizing["notional"],
            "vol_scale": sizing["vol_scale"],
            "active_skills": active_skill_names,
            "selected_skill": {
                "id": best_sig.skill_id,
                "name": best_sig.skill_name,
                "confluence_score": round(best_sig.confluence.score, 1),
                "exit_template": best_sig.exit_template,
            },
            "blocked_by": None,
            "swarm_summary": swarm_summary,
        }
