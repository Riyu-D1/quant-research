"""Phase-17 paper day-trading test: common intraday setups, RECORD ONLY.

Nothing here places an order. One rule for the backtest
(scripts/phase17_us.py daytrade) and the live shadow recorder
(scripts/meta_bot.py collect, configs/meta_services.yaml `daytrade`).

Bars: 1-minute bars of one regular session (09:30-15:59 ET, the minute is
the bar's start), columns o h l c v. Long only, one trade per (setup,
symbol, session), market orders filled at a bar's open (a stop at its
price, or the bar's open if it gapped through), the end-of-day exit at the
15:59 bar's close. Sessions that close early are skipped.

  ORB30     opening-range breakout: range = high / low of the first
            `range_min` minutes; the first close above the high between
            10:00 and `last_entry` -> buy at the next bar's open; stop at
            the range low; else out at the close.
  VWAP_RC   VWAP reclaim: session VWAP of the typical price; a close back
            above VWAP after at least `below_min` consecutive closes below
            it (signal bar from 10:00 to `last_entry`) -> buy at the next
            open; out at the open after the first close back below VWAP,
            else at the close.
  IMOM      intraday momentum (Gao, Han, Li & Zhou 2018, JFE): if the
            return from the prior close to the 09:59 bar's close is > 0,
            buy at the `entry` bar's open and sell at the close
            (`symbols` only: the index ETFs).

Costs per side: half-spread (micro.HALF_SPREAD_BUCKETS on the prior
session's regular-hours dollar volume) + `slip_bps`; sells also pay
`fee_bps` (SEC fee + FINRA TAF). Alpaca charges no commission.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from quant_research import micro as MC

ETZ = "America/New_York"
OPEN_M, LAST_M = 9 * 60 + 30, 15 * 60 + 59
TRADE_COLS = ["session", "setup", "symbol", "entry_t", "entry_px", "exit_t", "exit_px", "reason", "gross",
              "cost", "net"]


def minute(hhmm: str) -> int:
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)


def to_sessions(df: pd.DataFrame) -> dict[tuple[str, pd.Timestamp], pd.DataFrame]:
    """Long minute bars (symbol, t UTC, o h l c v) -> {(symbol, session):
    regular-hours bars indexed by minute of day}."""
    t = pd.to_datetime(df["t"], utc=True).dt.tz_convert(ETZ).dt.tz_localize(None)
    m = t.dt.hour * 60 + t.dt.minute
    d = df.assign(session=t.dt.normalize(), m=m)[(m >= OPEN_M) & (m <= LAST_M)]
    return {(s, day): g.set_index("m")[["o", "h", "l", "c", "v"]].astype(float).sort_index()
            for (s, day), g in d.groupby(["symbol", "session"])}


def full_session(b: pd.DataFrame) -> bool:
    """A regular (not early-close) session: a bar at or after 15:55."""
    return len(b) > 0 and b.index[-1] >= LAST_M - 4


def _exit_close(b: pd.DataFrame) -> tuple[int, float, str]:
    return int(b.index[-1]), float(b["c"].iloc[-1]), "close"


def orb(b: pd.DataFrame, p: dict) -> tuple | None:
    m = b.index.values
    rng = b[m < OPEN_M + p["range_min"]]
    if rng.empty:
        return None
    hi, lo = rng["h"].max(), rng["l"].min()
    win = b[(m >= minute("10:00")) & (m <= minute(p["last_entry"]))]
    sig = win.index[win["c"].values > hi]
    after = b[b.index > sig[0]] if len(sig) else b.iloc[:0]
    if after.empty:
        return None
    t0, px0 = int(after.index[0]), float(after["o"].iloc[0])
    hit = after.index[after["l"].values <= lo]
    if len(hit):
        t1 = int(hit[0])
        return t0, px0, t1, float(min(lo, after.at[t1, "o"])), "stop"
    return (t0, px0, *_exit_close(b))


def vwap_reclaim(b: pd.DataFrame, p: dict) -> tuple | None:
    tp = (b["h"] + b["l"] + b["c"]) / 3
    cv = b["v"].cumsum()
    vw = ((tp * b["v"]).cumsum() / cv.where(cv > 0)).values
    c, m = b["c"].values, b.index.values
    below = c < vw
    run = np.zeros(len(c), dtype=int)
    for i in range(len(c)):
        run[i] = run[i - 1] + 1 if below[i] and i else int(below[i])
    ok = (m >= minute("10:00")) & (m <= minute(p["last_entry"])) & (c > vw)
    ok[1:] &= run[:-1] >= p["below_min"]
    ok[0] = False
    sig = np.flatnonzero(ok)
    if not len(sig) or sig[0] + 1 >= len(c):
        return None
    i0 = sig[0] + 1
    t0, px0 = int(m[i0]), float(b["o"].iloc[i0])
    out = np.flatnonzero((np.arange(len(c)) >= i0) & (c < vw))
    if len(out) and out[0] + 1 < len(c):
        return t0, px0, int(m[out[0] + 1]), float(b["o"].iloc[out[0] + 1]), "below vwap"
    return (t0, px0, *_exit_close(b))


def imom(b: pd.DataFrame, prev_close: float, p: dict) -> tuple | None:
    first = b[b.index <= minute("09:59")]
    late = b[b.index >= minute(p["entry"])]
    if first.empty or late.empty or not np.isfinite(prev_close) or prev_close <= 0:
        return None
    if first["c"].iloc[-1] / prev_close - 1 <= 0:
        return None
    return (int(late.index[0]), float(late["o"].iloc[0]), *_exit_close(b))


def side_cost(dollar_vol: float, p: dict) -> float:
    dv = dollar_vol if np.isfinite(dollar_vol) else 0.0
    return (MC.half_spread_bps(dv) + p["slip_bps"]) / 1e4


def session_trades(session: pd.Timestamp, bars: dict[str, pd.DataFrame], prev_close: dict[str, float],
                   prev_dv: dict[str, float], symbols: dict[str, list[str]], cfg: dict) -> list[dict]:
    """Every setup on every symbol of one session -> trade rows (record only).
    symbols: setup -> the symbols it may trade this session."""
    st, rows = cfg["setups"], []
    fee = cfg["costs"]["fee_bps"] / 1e4
    for setup, syms in symbols.items():
        for s in syms:
            b = bars.get(s)
            if b is None or not full_session(b):
                continue
            if setup == "ORB30":
                tr = orb(b, st[setup])
            elif setup == "VWAP_RC":
                tr = vwap_reclaim(b, st[setup])
            else:
                tr = imom(b, prev_close.get(s, np.nan), st[setup])
            if tr is None:
                continue
            t0, px0, t1, px1, why = tr
            c = side_cost(prev_dv.get(s, np.nan), cfg["costs"])
            gross = px1 / px0 - 1
            net = px1 * (1 - c - fee) / (px0 * (1 + c)) - 1
            hm = lambda x: f"{x // 60:02d}:{x % 60:02d}"  # noqa: E731
            rows.append({"session": f"{session:%Y-%m-%d}", "setup": setup, "symbol": s, "entry_t": hm(t0),
                         "entry_px": px0, "exit_t": hm(t1), "exit_px": px1, "reason": why, "gross": gross,
                         "cost": gross - net, "net": net})
    return rows


def rth_close_dv(bars: pd.DataFrame) -> tuple[float, float]:
    """(last close, regular-hours dollar volume) of one session's bars."""
    return float(bars["c"].iloc[-1]), float((bars["c"] * bars["v"]).sum())


def run_sessions(df: pd.DataFrame, picks: list[str], cfg: dict, keep) -> list[dict]:
    """Trades of every session `keep(day)` accepts, in date order. The prior
    close and dollar volume come from each symbol's previous session in
    `df`; a session is scored only if some earlier session is in `df`."""
    S = to_sessions(df)
    syms, prev, rows = setup_symbols(picks, cfg), {}, []
    for d in sorted({d for _, d in S}):
        bars = {s: S[(s, d)] for s in picks if (s, d) in S}
        if prev and keep(d):
            rows += session_trades(d, bars, {s: v[0] for s, v in prev.items()},
                                   {s: v[1] for s, v in prev.items()}, syms, cfg)
        prev.update({s: rth_close_dv(b) for s, b in bars.items()})
    return rows


def pick_symbols(dollar_vol: pd.DataFrame, member: pd.DataFrame, year: int, cfg: dict) -> list[str]:
    """The fixed ETFs + the `n_stocks` S&P 500 members (on the last session
    before `year`) with the highest mean daily dollar volume over the last
    `lookback` sessions before `year`."""
    u = cfg["universe"]
    past = dollar_vol.index[dollar_vol.index < pd.Timestamp(f"{year}-01-01")]
    if not len(past):
        return list(u["fixed"])
    d = past[-1]
    mem = member.loc[d] if d in member.index else pd.Series(dtype=bool)
    ok = [s for s in mem.index[mem.astype(bool)] if s in dollar_vol.columns and s not in u["fixed"]]
    dv = dollar_vol.loc[past[-u["lookback"]:], ok].mean().dropna().sort_values(ascending=False)
    return list(u["fixed"]) + list(dv.index[:u["n_stocks"]])


def setup_symbols(picked: list[str], cfg: dict) -> dict[str, list[str]]:
    """setup -> the picked symbols it trades (all, or its own `symbols` list)."""
    return {k: [s for s in picked if not v.get("symbols") or s in v["symbols"]] for k, v in cfg["setups"].items()}


def account_daily(trades: pd.DataFrame, days: pd.DatetimeIndex, slots: pd.Series) -> pd.Series:
    """Daily return of a setup's record-only account: equal slots, one per
    symbol it may trade that year; a slot earns its trade's net return or
    0 (idle cash earns nothing)."""
    r = pd.Series(0.0, index=days)
    if len(trades):
        s = trades.groupby(pd.to_datetime(trades["session"]))["net"].sum()
        s = s.reindex(days).fillna(0.0)
        r = s / slots.reindex(days).ffill().bfill()
    return r


def day_t(trades: pd.DataFrame, col: str = "net") -> dict:
    """Per-trade mean and a day-clustered t (daily mean over days with trades)."""
    if trades.empty:
        return {"n": 0, "mean": None, "hit": None, "days": 0, "t_day": None}
    d = trades.groupby("session")[col].mean()
    t = float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))) if len(d) > 2 and d.std(ddof=1) > 0 else None
    return {"n": int(len(trades)), "mean": float(trades[col].mean()), "hit": float((trades[col] > 0).mean()),
            "days": int(len(d)), "t_day": t}
