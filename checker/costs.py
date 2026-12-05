from __future__ import annotations

import numpy as np
import pandas as pd

from checker.ingest import InputData


def asset_cost(cfg: dict, asset_type: str) -> dict:
    return cfg["costs"]["asset_types"].get(asset_type, cfg["costs"]["asset_types"]["other"])


def side_bps(cost: dict, side: str) -> float:
    fee = float(cost["sell_fee_bps"]) if side == "sell" else 0.0
    return float(cost["half_spread_bps"]) + float(cost["slippage_bps"]) + fee


def roundtrip_bps(cost: dict) -> float:
    return 2.0 * (float(cost["half_spread_bps"]) + float(cost["slippage_bps"])) + float(cost["sell_fee_bps"])


def average_side_rate(cost: dict) -> float:
    return (float(cost["half_spread_bps"]) + float(cost["slippage_bps"]) + 0.5 * float(cost["sell_fee_bps"])) / 1e4


def annual_turnover(turnover: pd.Series | None) -> float | None:
    if turnover is None or turnover.empty:
        return None
    return float(turnover.fillna(0.0).mean() * 252.0)


def _trade_costs(data: InputData, cost: dict) -> tuple[pd.Series, dict]:
    trades = data.trades.copy()
    rates = trades["side"].map(lambda s: side_bps(cost, s) / 1e4)
    model = trades["qty"] * trades["price"] * rates
    recorded = trades["fees"].fillna(0.0)
    extra = (model - recorded).clip(lower=0.0)
    by_day = extra.groupby(trades["_parsed_date"]).sum()
    daily = by_day.reindex(data.equity.index, fill_value=0.0)
    return daily, {"model_cost_usd": float(model.sum()), "recorded_fees_usd": float(recorded.sum()),
                   "extra_cost_usd": float(extra.sum())}


def apply_costs(data: InputData, cfg: dict, costs_included: bool | None) -> tuple[pd.Series, pd.Series, dict]:
    """Return (net returns, daily cost drag, cost details).

    The drag is deterministic. A trade list is costed trade by trade. A return
    or equity upload is costed from its optional daily turnover column; when
    costs are missing and turnover is absent, the asset type's fixed default
    turnover is used and the report labels it as an assumption.
    """
    cost = asset_cost(cfg, data.asset_type)
    assumptions: list[str] = []
    drag = pd.Series(0.0, index=data.returns.index)
    details: dict = {
        "asset_type": data.asset_type,
        "half_spread_bps": float(cost["half_spread_bps"]),
        "slippage_bps": float(cost["slippage_bps"]),
        "sell_fee_bps": float(cost["sell_fee_bps"]),
        "roundtrip_bps": float(roundtrip_bps(cost)),
        "turnover_annual": annual_turnover(data.turnover),
        "costs_were_said_included": costs_included,
        "cost_independent_check": False,
        "assumptions": assumptions,
    }
    if data.kind == "trades":
        dollars, extra = _trade_costs(data, cost)
        details.update(extra)
        denominator = data.equity.shift(1).fillna(float(data.starting_capital or data.equity.iloc[0])).abs().clip(lower=1.0)
        daily_drag = (dollars / denominator).replace([np.inf, -np.inf], 0.0).fillna(0.0)
        drag = daily_drag.reindex(data.returns.index, fill_value=0.0)
        details["cost_independent_check"] = True
    elif costs_included is not True:
        turnover = data.turnover
        if turnover is None:
            per_day = float(cost["default_annual_turnover"]) / 252.0
            turnover = pd.Series(per_day, index=data.returns.index)
            assumptions.append(
                f"No turnover was given, so the cost check assumes the whole book changes hands "
                f"{cost['default_annual_turnover']:.1f} time(s) a year."
            )
        aligned = turnover.reindex(data.returns.index).fillna(float(cost["default_annual_turnover"]) / 252.0)
        drag = aligned * average_side_rate(cost)
        details["turnover_annual"] = annual_turnover(aligned)
        details["cost_independent_check"] = True
    else:
        assumptions.append("The form says costs are already included, so the after-cost curve is unchanged unless a trade list shows otherwise.")
        if data.turnover is None:
            assumptions.append("No turnover was given, so whether those costs were large enough cannot be checked.")
    drag = drag.reindex(data.returns.index, fill_value=0.0).clip(lower=0.0, upper=0.999)
    net = ((1.0 + data.returns) * (1.0 - drag) - 1.0).dropna()
    drag = drag.reindex(net.index, fill_value=0.0)
    details["cost_drag_annual"] = float(drag.mean() * 252.0) if len(drag) else 0.0
    details["cost_drag_total"] = float(drag.sum())
    details["assumptions"] = assumptions
    return net, drag, details
