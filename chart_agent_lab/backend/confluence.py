"""Causal Multi-Factor Confluence Gate & After-Fee R:R Filter for Chart Agent Lab v9.

Scores every candidate trade across 5 independent causal factors:
  (a) HTF trend alignment
  (b) Regime match
  (c) Structure / liquidity level proximity
  (d) Orderflow / volume confirmation
  (e) Skill / pattern trigger strength

Rejects any trade below `min_confluence` or with net reward-to-risk < `min_net_rr`
(default 1.5R) after round-trip fees + slippage.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ConfluenceResult:
    passed: bool
    score: float  # 0.0 to 100.0
    min_required: float
    net_rr: float
    gross_rr: float
    min_net_rr: float
    roundtrip_cost_bps: float
    factors: dict[str, float]
    reasons: list[str]
    rejection_reasons: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "score": round(self.score, 1),
            "min_required": round(self.min_required, 1),
            "net_rr": round(self.net_rr, 2),
            "gross_rr": round(self.gross_rr, 2),
            "min_net_rr": round(self.min_net_rr, 2),
            "roundtrip_cost_bps": round(self.roundtrip_cost_bps, 2),
            "factors": {k: round(v, 3) for k, v in self.factors.items()},
            "reasons": list(self.reasons),
            "rejection_reasons": list(self.rejection_reasons),
        }


def compute_after_fee_rr(
    *,
    entry: float,
    stop: float,
    target: float,
    direction: str,
    fee_bps: float = 4.0,
    slippage_bps: float = 3.0,
) -> tuple[float, float, float]:
    """Return `(gross_rr, net_rr, roundtrip_cost_bps)` for a candidate setup."""
    if entry <= 0:
        return 0.0, 0.0, 2.0 * (fee_bps + slippage_bps)
    if direction == "long":
        gross_reward = target - entry
        gross_risk = entry - stop
    else:
        gross_reward = entry - target
        gross_risk = stop - entry

    rt_bps = max(0.0, 2.0 * (float(fee_bps) + float(slippage_bps)))
    if gross_risk <= 0 or gross_reward <= 0:
        return 0.0, 0.0, rt_bps

    cost_px = entry * (rt_bps / 10_000.0)
    gross_rr = gross_reward / gross_risk
    net_reward = gross_reward - cost_px
    net_risk = gross_risk + cost_px
    net_rr = net_reward / max(net_risk, 1e-12) if net_reward > 0 else 0.0
    return gross_rr, net_rr, rt_bps


def evaluate_confluence(
    *,
    direction: str,
    entry: float,
    stop: float,
    target: float,
    htf_alignment_score: float,  # -1.0 (bearish) to +1.0 (bullish)
    regime: str,
    allowed_regimes: tuple[str, ...] | list[str],
    structure_score: float,  # 0.0 to 1.0
    orderflow_score: float,  # 0.0 to 1.0
    trigger_score: float,  # 0.0 to 1.0
    min_confluence: float = 60.0,
    min_net_rr: float = 1.5,
    fee_bps: float = 4.0,
    slippage_bps: float = 3.0,
) -> ConfluenceResult:
    """Evaluate the 5-factor causal confluence gate and after-fee R:R filter."""
    dir_sign = 1.0 if direction == "long" else -1.0
    # (a) HTF trend alignment mapped to [0, 1]
    raw_htf = dir_sign * float(htf_alignment_score)
    htf_factor = max(0.0, min(1.0, 0.5 + 0.5 * raw_htf))

    # (b) Regime discipline: binary gate (1.0 if allowed else 0.0)
    regime_allowed = regime in allowed_regimes
    regime_factor = 1.0 if regime_allowed else 0.0

    # (c, d, e) Clamped component scores
    struct_factor = max(0.0, min(1.0, float(structure_score)))
    flow_factor = max(0.0, min(1.0, float(orderflow_score)))
    trig_factor = max(0.0, min(1.0, float(trigger_score)))

    # Weighted 0..100 confluence score
    weights = {
        "htf_alignment": 0.22,
        "regime_match": 0.20,
        "structure_level": 0.20,
        "orderflow_volume": 0.18,
        "skill_trigger": 0.20,
    }
    factors = {
        "htf_alignment": htf_factor,
        "regime_match": regime_factor,
        "structure_level": struct_factor,
        "orderflow_volume": flow_factor,
        "skill_trigger": trig_factor,
    }
    score = 100.0 * sum(factors[k] * w for k, w in weights.items())

    gross_rr, net_rr, rt_bps = compute_after_fee_rr(
        entry=entry,
        stop=stop,
        target=target,
        direction=direction,
        fee_bps=fee_bps,
        slippage_bps=slippage_bps,
    )

    reasons: list[str] = []
    rejection_reasons: list[str] = []

    if htf_factor >= 0.65:
        reasons.append(f"Higher-timeframe trend aligns {direction}")
    elif htf_factor <= 0.35:
        rejection_reasons.append("Higher-timeframe trend opposes trade direction")

    if regime_allowed:
        reasons.append(f"Regime ({regime}) permits this skill pack")
    else:
        rejection_reasons.append(f"Blocked by regime discipline: not allowed in {regime}")

    if struct_factor >= 0.6:
        reasons.append("Clean structure / key liquidity level confirmation")
    if flow_factor >= 0.6:
        reasons.append("Orderflow and volume confirm directional pressure")
    if net_rr >= min_net_rr:
        reasons.append(f"Net reward-to-risk is {net_rr:.2f}R after {rt_bps:.0f} bps costs")
    else:
        rejection_reasons.append(
            f"Net R:R {net_rr:.2f}R is below {min_net_rr:.1f}R minimum after {rt_bps:.0f} bps costs"
        )

    if score < min_confluence:
        rejection_reasons.append(
            f"Confluence score {score:.0f}/100 is below {min_confluence:.0f} threshold"
        )

    passed = bool(regime_allowed and score >= min_confluence and net_rr >= min_net_rr)
    return ConfluenceResult(
        passed=passed,
        score=score,
        min_required=min_confluence,
        net_rr=net_rr,
        gross_rr=gross_rr,
        min_net_rr=min_net_rr,
        roundtrip_cost_bps=rt_bps,
        factors=factors,
        reasons=reasons,
        rejection_reasons=rejection_reasons,
    )
