"""Phase-15 intraday monitoring rules for the META book (configs/meta_bot.yaml
`monitor:`). Pure function: positions + quotes + news in, actions out.

Rules, in priority order (actions are capped per day; flags are not):
  universe   a stock that is no longer an S&P 500 member       -> sell
  stop       net position down `stop_from_entry` from its cost   -> sell
  adverse    last vs prior close <= adverse_move AND negative
             news or an 8-K today                              -> trim trim_frac
             (without news it is only a flag)
  gap        open vs prior close <= gap_down                     -> flag
  halt       no trade for halt_stale_min while the market is open -> flag
  event      an 8-K accepted today                                -> flag
ETFs and the `exempt` symbols are never trimmed or stopped. A (symbol,
rule) pair acts at most once a day.
"""
from __future__ import annotations

import pandas as pd


def evaluate(pos: pd.DataFrame, quotes: dict[str, dict], news: dict[str, dict], members: set[str] | None,
             etfs: set[str], now: pd.Timestamp, market_open: bool, cfg: dict,
             done_today: set[tuple[str, str]], actions_today: int) -> list[dict]:
    """pos: index sym, columns qty, cost (average cost per share).
    quotes[sym]: prev_close, open, last, last_trade (UTC timestamp).
    news[sym]: sentiment (lowest headline today, or None), items (8-K item
    codes accepted today, comma string). Returns [{sym, rule, action,
    frac, reason}] — action in {sell, trim, flag}."""
    out, acts = [], []
    for sym, p in pos.iterrows():
        q = quotes.get(sym)
        if not q or p["qty"] <= 0:
            continue
        nw = news.get(sym, {})
        last, prev = q.get("last"), q.get("prev_close")
        move = last / prev - 1 if last and prev else None
        neg_news = nw.get("sentiment") is not None and nw["sentiment"] <= cfg["negative_news"]
        protected = sym in etfs or sym in cfg["exempt"]
        if not protected and members is not None and sym not in members:
            acts.append({"sym": sym, "rule": "universe", "action": "sell", "frac": 1.0,
                         "reason": f"{sym} is no longer an S&P 500 member"})
        elif not protected and last and p["cost"] > 0 and last / p["cost"] - 1 <= cfg["stop_from_entry"]:
            acts.append({"sym": sym, "rule": "stop", "action": "sell", "frac": 1.0,
                         "reason": f"{sym} {last / p['cost'] - 1:+.1%} from cost {p['cost']:.2f} "
                                   f"(stop {cfg['stop_from_entry']:.0%})"})
        elif move is not None and move <= cfg["adverse_move"]:
            why = f"{sym} {move:+.1%} vs prior close"
            if not protected and (neg_news or nw.get("items")):
                acts.append({"sym": sym, "rule": "adverse", "action": "trim", "frac": cfg["trim_frac"],
                             "reason": why + (f", negative news ({nw['sentiment']:+.2f})" if neg_news else "")
                             + (f", 8-K items {nw['items']}" if nw.get("items") else "")})
            else:
                out.append({"sym": sym, "rule": "adverse", "action": "flag", "frac": 0.0,
                            "reason": why + (" (protected: index/ETF)" if protected else ", no news or filing")})
        if q.get("open") and prev and q["open"] / prev - 1 <= cfg["gap_down"]:
            out.append({"sym": sym, "rule": "gap", "action": "flag", "frac": 0.0,
                        "reason": f"{sym} opened {q['open'] / prev - 1:+.1%} vs prior close"})
        lt = q.get("last_trade")
        if market_open and lt is not None and (now - pd.Timestamp(lt)).total_seconds() > 60 * cfg["halt_stale_min"]:
            out.append({"sym": sym, "rule": "halt", "action": "flag", "frac": 0.0,
                        "reason": f"{sym}: no trade since {pd.Timestamp(lt):%H:%M} UTC — possible halt"})
        if nw.get("items"):
            out.append({"sym": sym, "rule": "event", "action": "flag", "frac": 0.0,
                        "reason": f"{sym}: 8-K today, items {nw['items']}"})
    acts.sort(key=lambda a: (a["action"] != "sell", a["sym"]))
    room = max(0, cfg["max_actions_per_day"] - actions_today)
    kept = []
    for a in acts:
        if (a["sym"], a["rule"]) in done_today:
            continue
        if len(kept) < room:
            kept.append(a)
        else:
            out.append({**a, "action": "flag", "frac": 0.0, "reason": a["reason"] + " — daily action cap reached"})
    return kept + [f for f in out if (f["sym"], f["rule"]) not in done_today]
