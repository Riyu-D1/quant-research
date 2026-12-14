"""Phase-4 live signal computation — the daily-facing half of the bot.

The research harness (adaptive.py) runs over a parquet feature store; the
paper bot needs the SAME signal math computed from live inputs instead:

  mom   close[t-21] / close[t-252] - 1          (Alpaca daily bars, iex feed)
  rev   -(close[t] / close[t-21] - 1)           (Alpaca daily bars)
  vq    latest composite XBRL value/quality rank (snapshot parquet — the
        fundamentals move quarterly, refreshed by the refresh_snapshot job)
  news  latest EW FinBERT score per symbol      (snapshot parquet from the
        Kaggle daily_sentiment push, if present)

Model signals (gbdt/ev) are intentionally NOT computable live — they need
the monthly-retrain store pipeline. If a pinned config lists a signal this
module can't produce, the bot drops it and renormalises, logging loudly.

Weighting: 'equal' = 1/k each; 'ewic' = EW rank-IC weights exactly like
adaptive.ew_ic_weights, computed on bars-derived signals (mom/rev) plus
any snapshot signal that carries a dated history — currently none, so
snapshot signals take equal share under ewic (documented limitation).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from quant_research import adaptive as ad

BARS_URL = "https://data.alpaca.markets/v2/stocks/bars"
BAR_LOOKBACK_D = 270         # enough for 252d momentum + buffer
SPY_LOOKBACK_D = 560         # regime needs 504d vol lookback


def log(msg: str) -> None:
    print(f"[live {time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------------------
# Alpaca market data (free iex feed — no subscription)


def to_alpaca(sym: str) -> str:
    """canon ticker (BRK-B) -> Alpaca ticker (BRK.B)."""
    return sym.replace("-", ".")


def _bar_pages(key: str, secret: str, symbols: list[str], start: str,
               end: str, timeframe: str, feed: str, pause: float,
               batch: int):
    """Raw Alpaca bar dicts {symbol: [bars]}, one page at a time.

    Paginates the multi-symbol bars endpoint, batching `batch` tickers per
    request (the endpoint caps the symbol list)."""
    hdr = {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}
    for i in range(0, len(symbols), batch):
        chunk = ",".join(to_alpaca(s) for s in symbols[i:i + batch])
        token = None
        while True:
            params = {"symbols": chunk, "timeframe": timeframe,
                      "start": start, "end": end,
                      "limit": 10000, "feed": feed,
                      "adjustment": "all", "sort": "asc"}
            if token:
                params["page_token"] = token
            r = requests.get(BARS_URL, headers=hdr, params=params,
                             timeout=60)
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(2.0)
                r = requests.get(BARS_URL, headers=hdr, params=params,
                                 timeout=60)
            r.raise_for_status()
            d = r.json()
            yield d.get("bars", {})
            token = d.get("next_page_token")
            if not token:
                break
            time.sleep(pause)


def alpaca_bars(key: str, secret: str, symbols: list[str],
                start: pd.Timestamp, end: pd.Timestamp,
                timeframe: str = "1Day", feed: str = "iex",
                pause: float = 0.35, batch: int = 100,
                now: pd.Timestamp | None = None) -> pd.DataFrame:
    """Daily closes for `symbols` between start/end -> (symbol, date) frame.
    Missing rows -> NaN. Daily-bar timestamps are normalised to their
    US/Eastern trading date (Alpaca stamps them in UTC, e.g. 05:00Z in
    winter). When `end` is today's date, today's bar is dropped until the
    16:00 ET regular close: before then it is still being built."""
    frames = []
    for bars in _bar_pages(key, secret, symbols, start.strftime("%Y-%m-%d"),
                           end.strftime("%Y-%m-%d"), timeframe, feed, pause,
                           batch):
        rows = [{"symbol": s, "date": b["t"], "close": b["c"]}
                for s, bl in bars.items() for b in bl]
        if rows:
            frames.append(pd.DataFrame(rows))
    if not frames:
        return pd.DataFrame(columns=["close"])
    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"], utc=True).dt.tz_convert(
        "America/New_York").dt.tz_localize(None).dt.normalize()
    wide = df.pivot(index="date", columns="symbol", values="close") \
             .sort_index()
    n = pd.Timestamp.now(tz="UTC") if now is None else pd.Timestamp(now)
    if n.tzinfo is None:
        n = n.tz_localize("UTC")
    n_et = n.tz_convert("America/New_York")
    today = n_et.normalize().tz_localize(None)
    regular_close = n_et.normalize() + pd.Timedelta(hours=16)
    end_day = pd.Timestamp(end)
    if end_day.tzinfo is not None:
        end_day = end_day.tz_convert("America/New_York").tz_localize(None)
    if end_day.normalize() >= today and n_et < regular_close:
        wide = wide[wide.index < today]
    # Alpaca uses dots in class shares (BRK.B); canon uses dashes (BRK-B)
    wide.columns = [str(c).replace(".", "-") for c in wide.columns]
    return wide


def alpaca_ohlcv(key: str, secret: str, symbols: list[str],
                 start: pd.Timestamp, end: pd.Timestamp, feed: str = "sip",
                 pause: float = 0.35, batch: int = 100
                 ) -> dict[str, pd.DataFrame]:
    """Daily open/close/volume panels (date x canon symbol). `end` may carry
    a time (the free plan serves SIP only up to 15 minutes ago); the bar of
    a session in progress then holds its official open."""
    rows = []
    for bars in _bar_pages(key, secret, symbols, start.strftime("%Y-%m-%d"),
                           pd.Timestamp(end).strftime("%Y-%m-%dT%H:%M:%SZ"),
                           "1Day", feed, pause, batch):
        rows += [{"symbol": s.replace(".", "-"), "date": b["t"],
                  "open": b["o"], "close": b["c"], "volume": b["v"]}
                 for s, bl in bars.items() for b in bl]
    df = pd.DataFrame(rows, columns=["symbol", "date", "open", "close", "volume"])
    df["date"] = pd.to_datetime(df["date"], utc=True).dt.tz_convert(
        "America/New_York").dt.tz_localize(None).dt.normalize()
    return {f: df.pivot_table(index="date", columns="symbol", values=f,
                              aggfunc="last").sort_index()
            for f in ("open", "close", "volume")}


def alpaca_minutes(key: str, secret: str, symbols: list[str], start: pd.Timestamp, end: pd.Timestamp,
                   feed: str = "sip", pause: float = 0.35, batch: int = 20) -> pd.DataFrame:
    """1-minute bars (all hours) -> long frame symbol, t (UTC), o h l c v."""
    rows = []
    for bars in _bar_pages(key, secret, symbols, pd.Timestamp(start).strftime("%Y-%m-%dT%H:%M:%SZ"),
                           pd.Timestamp(end).strftime("%Y-%m-%dT%H:%M:%SZ"), "1Min", feed, pause, batch):
        rows += [{"symbol": s.replace(".", "-"), "t": b["t"], "o": b["o"], "h": b["h"], "l": b["l"],
                  "c": b["c"], "v": b["v"]} for s, bl in bars.items() for b in bl]
    return pd.DataFrame(rows, columns=["symbol", "t", "o", "h", "l", "c", "v"])


def spy_closes(key: str, secret: str, end: pd.Timestamp,
               days: int = SPY_LOOKBACK_D) -> pd.Series:
    wide = alpaca_bars(key, secret, ["SPY"],
                       end - pd.Timedelta(days=days * 1.6), end)
    if "SPY" not in wide.columns:
        raise RuntimeError("no SPY bars returned")
    return wide["SPY"].dropna()


# ---------------------------------------------------------------------------
# signal math (same formulas as adaptive.static_signals / phase4_build)


def momentum(close: pd.Series, day: pd.Timestamp) -> float:
    """close[t-21]/close[t-252]-1 using closes strictly <= day."""
    px = close.loc[:day].dropna()
    if len(px) < 253:
        return np.nan
    return float(px.iloc[-22] / px.iloc[-253] - 1.0)


def reversal(close: pd.Series, day: pd.Timestamp) -> float:
    """-(close[t]/close[t-21]-1) — negative one-month return."""
    px = close.loc[:day].dropna()
    if len(px) < 22:
        return np.nan
    return -float(px.iloc[-1] / px.iloc[-22] - 1.0)


def reversal5(close: pd.Series, day: pd.Timestamp) -> float:
    """-(close[t]/close[t-5]-1) — negative one-week return (phase 6)."""
    px = close.loc[:day].dropna()
    if len(px) < 6:
        return np.nan
    return -float(px.iloc[-1] / px.iloc[-6] - 1.0)


def momentum6(close: pd.Series, day: pd.Timestamp) -> float:
    """close[t-21]/close[t-126]-1 — 6-month momentum, skip last month."""
    px = close.loc[:day].dropna()
    if len(px) < 127:
        return np.nan
    return float(px.iloc[-22] / px.iloc[-127] - 1.0)


def lowvol(close: pd.Series, day: pd.Timestamp) -> float:
    """-std(daily returns, 20) — low realised-volatility tilt."""
    px = close.loc[:day].dropna()
    if len(px) < 21:
        return np.nan
    return -float(px.pct_change().iloc[-20:].std())


def lowbeta(close: pd.Series, mkt: pd.Series, day: pd.Timestamp) -> float:
    """-cov(r, r_mkt)/var(r_mkt) over 60d — market = equal-weight universe."""
    px = close.loc[:day].dropna()
    if len(px) < 61:
        return np.nan
    r = px.pct_change().iloc[-60:]
    rm = mkt.loc[r.index]
    v = float(rm.var())
    return -float(r.cov(rm) / v) if v > 0 else np.nan


_BARS_FNS = {"mom": momentum, "rev": reversal, "srev5": reversal5,
             "mom6": momentum6, "lowvol": lowvol}


def fwd_return(close: pd.Series, day: pd.Timestamp,
               skip: int = 1, horizon: int = 1) -> float:
    """close[day+skip+horizon]/close[day+skip]-1 — same 2-day shifted label
    as the research pipeline (Ref($close,-2)/Ref($close,-1)-1)."""
    px = close.loc[day:].dropna()
    if len(px) <= skip + horizon:
        return np.nan
    return float(px.iloc[skip + horizon] / px.iloc[skip] - 1.0)


def bars_signals(closes: pd.DataFrame, days: pd.DatetimeIndex,
                 names: list[str]) -> dict[str, pd.Series]:
    """bars-derived signals per (date, symbol) — point-in-time via .loc[:day].

    Known names: mom, rev, srev5, mom6, lowvol, beta (equal-weight-universe
    market proxy). Snapshot-sourced signals (vq/news) are handled
    elsewhere."""
    out: dict[str, pd.Series] = {}
    mkt = closes.pct_change().mean(axis=1)
    for sig in names:
        if sig not in _BARS_FNS and sig != "beta":
            continue
        recs = {}
        for d in days:
            if sig == "beta":
                recs[d] = {s: lowbeta(closes[s], mkt, d)
                           for s in closes.columns}
            else:
                recs[d] = {s: _BARS_FNS[sig](closes[s], d)
                           for s in closes.columns}
        s_ = pd.DataFrame(recs).T.stack()
        s_.index.names = ["datetime", "instrument"]
        out[sig] = s_
    return out


def labels_from_bars(closes: pd.DataFrame, days: pd.DatetimeIndex) -> pd.Series:
    """Forward label for every (day, symbol) — used by ewic IC history."""
    recs = {}
    for d in days:
        recs[d] = {s: fwd_return(closes[s], d) for s in closes.columns}
    s_ = pd.DataFrame(recs).T.stack()
    s_.index.names = ["datetime", "instrument"]
    return s_


def snapshot_signal(path: Path, name: str, stale_days: int = 45,
                    asof_day: pd.Timestamp | None = None
                    ) -> tuple[pd.Series, str]:
    """Latest per-symbol score from a snapshot parquet -> (series, note).

    Staleness is measured against `asof_day` (the signal day) — wall-clock
    'now' would make backtests and --date runs look artificially stale.
    Snapshot schemas: columns [symbol, score, asof] — asof optional."""
    note = ""
    if not path.exists():
        return pd.Series(dtype=float, name=name), f"{name}: snapshot missing"
    snap = pd.read_parquet(path)
    if "asof" in snap.columns and not snap.empty:
        asof = pd.to_datetime(snap["asof"]).max()
        ref = pd.Timestamp(asof_day) if asof_day is not None \
            else pd.Timestamp.now().normalize()
        age = (ref - asof).days
        note = f"{name}: snapshot asof {asof.date()} (age {age}d)"
        if age > stale_days:
            return pd.Series(dtype=float, name=name), \
                f"{note} — STALE >{stale_days}d, dropped"
    s = pd.Series(snap["score"].values, index=snap["symbol"], name=name)
    return s.groupby(level=0).mean(), note


# ---------------------------------------------------------------------------
# QV50 — the phase-11 value/quality sleeve, computed live from filing inputs

QV_INPUT_COLS = ("ebit", "assets", "cash", "debt", "gp", "ni", "shares")


def qv_snapshot_inputs(path: Path, stale_days: int = 45,
                       asof_day: pd.Timestamp | None = None
                       ) -> tuple[pd.DataFrame, str]:
    """QV filing-input snapshot -> (frame, note), with the same staleness
    rule as the score snapshots plus a hard no-lookahead guard: a snapshot
    built after the requested signal day can never be used."""
    empty = pd.DataFrame(columns=["symbol", *QV_INPUT_COLS, "asof"])
    if not path.exists():
        return empty, "qv: snapshot missing"
    snap = pd.read_parquet(path)
    missing = [c for c in ("symbol", "asof", *QV_INPUT_COLS)
               if c not in snap.columns]
    if missing:
        return empty, f"qv: snapshot missing columns {missing} — dropped"
    if snap.empty:
        return empty, "qv: snapshot empty — dropped"
    asof = pd.to_datetime(snap["asof"]).max()
    ref = pd.Timestamp(asof_day) if asof_day is not None \
        else pd.Timestamp.now().normalize()
    note = f"qv: snapshot asof {asof.date()}"
    if asof > ref:
        return empty, f"{note} is after signal day {ref.date()} — dropped"
    age = (ref - asof).days
    note += f" (age {age}d)"
    if age > stale_days:
        return empty, f"{note} — STALE >{stale_days}d, dropped"
    return snap.copy(), note


def pit_members(path: Path, day: pd.Timestamp) -> set[str]:
    """S&P 500 members on `day` from the phase-11 spell table:
    start <= day < end; an empty end is an open spell."""
    win = pd.read_csv(path)
    win["start"] = pd.to_datetime(win["start"])
    win["end"] = pd.to_datetime(win["end"])
    day = pd.Timestamp(day).normalize()
    ok = (win["start"] <= day) & (win["end"].isna() | (day < win["end"]))
    return set(win.loc[ok, "symbol"].astype(str))


def qv50_scores(inputs: pd.DataFrame, closes: pd.DataFrame,
                day: pd.Timestamp, members: set[str]) -> pd.Series:
    """Phase-11 QV50 composite at `day`, ranked among PIT members only.

    0.5 * rank(EBIT/TEV) + 0.5 * mean rank(GP/A, ROA), then a final
    cross-sectional member rank — scripts/phase11_us.py's qv_comp exactly,
    except market cap uses the signal day's close. `inputs` is the filing
    snapshot written by scripts/live_snapshot.py --qv50-only."""
    if inputs.empty or not members:
        return pd.Series(dtype=float, name="qv")
    x = inputs.copy()
    x["symbol"] = x["symbol"].astype(str).str.upper().str.replace(".", "-",
                                                                  regex=False)
    x = x.drop_duplicates("symbol", keep="last").set_index("symbol")
    for c in QV_INPUT_COLS:
        x[c] = pd.to_numeric(x[c], errors="coerce")
    members = {str(s).upper().replace(".", "-") for s in members}
    x = x[x.index.isin(members)]
    if x.empty:
        return pd.Series(dtype=float, name="qv")
    hist = closes.loc[:pd.Timestamp(day)]
    if hist.empty:
        return pd.Series(dtype=float, name="qv")
    px = hist.ffill().iloc[-1].reindex(x.index)
    mcap = x["shares"] * px
    tev = mcap + x["debt"].fillna(0.0) - x["cash"].fillna(0.0)
    assets = x["assets"].where(x["assets"] > 0)
    raw = pd.DataFrame({
        "ebit_tev": x["ebit"] / tev.where(tev > 0),
        "gpa": x["gp"] / assets,
        "roa": x["ni"] / assets}, index=x.index)
    v = raw["ebit_tev"].rank(pct=True)
    gpa_r = raw["gpa"].rank(pct=True)
    roa_r = raw["roa"].rank(pct=True)
    cnt = gpa_r.notna().astype(float) + roa_r.notna().astype(float)
    qual = (gpa_r.fillna(0.0) + roa_r.fillna(0.0)) / cnt.where(cnt > 0)
    comp = (v + qual) / 2.0
    return comp.rank(pct=True).dropna().rename("qv")


# ---------------------------------------------------------------------------
# regime + weights + final picks


def regime_state(spy: pd.Series, cfg: dict,
                 day: pd.Timestamp) -> tuple[float, str]:
    """(exposure, reason) for `day` using the predeclared guard math."""
    exp = ad.regime_exposure(spy, sma=cfg["sma"], vol_win=cfg["vol_win"],
                             vol_lookback=cfg["vol_lookback"],
                             vol_q=cfg["vol_q"], action=cfg["action"])
    e = float(exp.loc[:day].iloc[-1]) if len(exp.loc[:day]) else 1.0
    spy_l = spy.loc[:day]
    ma = spy_l.rolling(cfg["sma"], min_periods=cfg["sma"] // 2).mean()
    below = bool(len(ma.dropna()) and spy_l.iloc[-1] < ma.iloc[-1])
    rv = spy_l.pct_change().rolling(cfg["vol_win"]).std()
    thr = rv.shift(1).rolling(cfg["vol_lookback"],
                            min_periods=cfg["vol_lookback"] // 2).quantile(
                            cfg["vol_q"])
    hot = bool(len(thr.dropna()) and rv.iloc[-1] > thr.iloc[-1])
    why = "+".join(x for x, on in (("spy<sma", below), ("vol>q", hot)) if on) \
        or "calm"
    return e, why


def final_scores(signals: dict[str, pd.Series], weights: dict[str, float],
                 day: pd.Timestamp) -> pd.Series:
    """Weighted cross-sectional-rank composite for `day`."""
    parts = []
    for s, w in weights.items():
        v = signals.get(s)
        if v is None or v.empty or w <= 0:
            continue
        day_v = v.xs(day, level="datetime") if isinstance(
            v.index, pd.MultiIndex) else v
        parts.append(day_v.rank(pct=True) * w)
    if not parts:
        return pd.Series(dtype=float)
    return sum(parts).dropna().sort_values(ascending=False)


# ---------------------------------------------------------------------------
# phase-8 additions — sector-neutral legs + trailing-IC machinery, all
# recomputed on the bot's own bars with the same math the walk-forward
# gate uses (scripts/phase8_us.py).


def load_sector_map(path: Path) -> dict[str, str]:
    """symbol -> GICS sector from the sp500 sector csv; unmapped/blank
    names map to their own singleton sector so a missing label can never
    cap-deny a pick. Same convention as the walk-forward gate."""
    if not path.exists():
        return {}
    sm = pd.read_csv(path)
    out = {}
    for r in sm.itertuples():
        sec = r.sector if isinstance(r.sector, str) and r.sector.strip() \
            else f"UNK:{r.symbol}"
        out[str(r.symbol).upper().replace(".", "-")] = sec
    return out


def sector_neutralise(day_scores: pd.Series,
                      smap: dict[str, str]) -> pd.Series:
    """score minus its sector's same-day cross-sectional mean. A name
    missing from the map is its own sector -> neutral 0 (it can never be
    a top pick off a label it doesn't have)."""
    sec = day_scores.index.map(lambda s: smap.get(s, f"UNK:{s}"))
    return day_scores - day_scores.groupby(sec).transform("mean")


def mom_wide(close: pd.DataFrame) -> pd.DataFrame:
    """Vectorised 12-1 momentum — identical to momentum() evaluated per
    day per column (positional on each column's own non-NaN history)."""
    return pd.DataFrame(
        {s: c.dropna().shift(21) / c.dropna().shift(252) - 1.0
         for s, c in close.items()}).reindex(close.index)


def trailing_mom_ic(close: pd.DataFrame, day: pd.Timestamp, h: int = 21,
                    win: int = 252, hl: float = 63.0) -> tuple[float, int]:
    """(EW rank-IC, n_obs) of momentum vs the h-day forward return, using
    only signal days whose forward window has CLOSED by `day` — the sim's
    ic.shift(h+1) boundary: the last usable signal day is the (h+1)-th
    bar back. Returns (nan, n) when too few closed ICs exist."""
    days = close.index[close.index <= day]
    if len(days) <= h + 1:
        return float("nan"), 0
    end = days[-(h + 1)]
    mom = mom_wide(close).loc[:end]
    fwd = close.shift(-(h + 1)) / close.shift(-1) - 1.0
    df = pd.concat([mom.stack().rename("s"),
                    fwd.loc[:end].stack().rename("y")], axis=1).dropna()
    if df.empty:
        return float("nan"), 0
    ic = df.groupby(level=0).apply(
        lambda g: g["s"].corr(g["y"], method="spearman")
        if len(g) > 20 else np.nan).dropna()
    tail = ic.iloc[-win:]
    if not len(tail):
        return float("nan"), 0
    age = np.arange(len(tail))[::-1].astype(float)
    w = 0.5 ** (age / max(hl, 1e-9))
    return float((tail.values * w).sum() / w.sum()), int(len(tail))


def sleeve_ic_scale(close: pd.DataFrame, day: pd.Timestamp,
                    cfg: dict) -> float:
    """The ic_shrink sleeve scale on the bot's own bars — the same stat
    the walk-forward gate scores: clip(EW_ic / full_at, 0, 1), falling
    back to prior_scale while history is thinner than min_obs."""
    ew, n = trailing_mom_ic(close, day, h=int(cfg.get("fwd_h", 21)),
                            win=int(cfg["ic_days"]),
                            hl=float(cfg["halflife_days"]))
    if n < int(cfg["min_obs"]):
        return float(cfg["prior_scale"])
    return float(np.clip(ew / cfg["full_at"], 0.0, 1.0))


def leg_ic_on(close: pd.DataFrame, day: pd.Timestamp, cfg: dict) -> bool:
    """ic_gate mask for the momentum leg: ON while its trailing EW
    rank-IC is positive, or while fewer than min_obs closed ICs exist
    (no evidence -> don't gate)."""
    ew, n = trailing_mom_ic(close, day, h=int(cfg.get("fwd_h", 21)),
                            win=int(cfg["ic_days"]),
                            hl=float(cfg["halflife_days"]))
    return bool(n < int(cfg["min_obs"]) or ew > 0)


def gbpusd() -> float:
    """GBP->USD from a free FX endpoint; falls back to the research static."""
    try:
        r = requests.get("https://open.er-api.com/v6/latest/GBP", timeout=15)
        rate = float(r.json()["rates"]["USD"])
        if 1.0 < rate < 2.0:
            return rate
    except (requests.RequestException, KeyError, ValueError, TypeError):
        return 1.27
    return 1.27
