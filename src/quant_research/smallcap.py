"""Phase-19 small / micro-cap toolkit (configs/experiments/phase19_us.yaml):
point-in-time universe, realistic small-cap costs, rule-based filing events
and slot books for quant_research.leaderboard.simulate.

Assets are SEC issuers ("C<cik>"), not tickers: an issuer's bars are joined
over its symbol spells (Form 4 issuer trading symbols), so a ticker change
keeps one history and a recycled ticker never joins two companies.

sec        form345_parts (insider purchases + symbol spells), concept_shares,
           submission_parts (8-K items with acceptance times, 10-K list, SIC)
bars       fetch_plan (which symbol / asof / date window per spell) and
           join_bars (per-issuer wide panels)
panels     pit_cap, eligible, side_costs, returns_with_delistings
events     insider_events, low52_filter, ear_events, gc_events, lazy_events,
           deletion_events — each a frame (day index, asset, rank)
books      slot_targets (event books + placebos), taxloss_targets,
           rotation_targets, wf_selection; event_study; judge
text       doc_features: filings.doc_stats + the going-concern flag
Nothing here sends an order or calls an LLM.
"""
from __future__ import annotations

import math
import re

import numpy as np
import pandas as pd

from quant_research import filings as FI
from quant_research import xsfeat as XS

CASH = "CASH"


def aid(cik) -> str:
    return f"C{int(cik)}"


# ---------------------------------------------------------------------------
# SEC parsing


def clean_symbol(raw, rx: str, drop=()) -> str | None:
    if not isinstance(raw, str):
        return None
    s = raw.strip().upper()
    if ":" in s:
        s = s.split(":")[-1].strip()
    s = re.sub(r"\s+", "", s).replace("-", ".").replace("/", ".")
    return s if re.fullmatch(rx, s) and s not in drop else None


def _date(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, format="%d-%b-%Y", errors="coerce")


def form345_parts(t: dict[str, pd.DataFrame], rx: str, drop=()) -> dict[str, pd.DataFrame]:
    """One quarter's DERA tables -> {'filers': cik, symbol, name, filing_date;
    'buys': open-market purchases (code P, acquired) with the owner roles}."""
    sub = t["SUBMISSION"].copy()
    if sub.empty or "ISSUERCIK" not in sub:
        return {"filers": pd.DataFrame(columns=["cik", "symbol", "name", "filing_date"]),
                "buys": pd.DataFrame(columns=["accession", "cik", "symbol", "filing_date", "trans_date", "shares",
                                              "price", "value", "owned_after", "do"])}
    sub["cik"] = pd.to_numeric(sub["ISSUERCIK"], errors="coerce")
    drop = set(drop)
    sub["symbol"] = sub["ISSUERTRADINGSYMBOL"].map(lambda x: clean_symbol(x, rx, drop))
    sub["filing_date"] = _date(sub["FILING_DATE"])
    sub = sub.dropna(subset=["cik", "symbol", "filing_date"])
    filers = sub[["cik", "symbol", "ISSUERNAME", "filing_date"]].rename(columns={"ISSUERNAME": "name"})
    own = t["REPORTINGOWNER"]
    rel = own.assign(do=own["RPTOWNER_RELATIONSHIP"].fillna("").str.contains("Director|Officer", case=False))
    rel = rel.groupby("ACCESSION_NUMBER")["do"].any()
    tr = t["NONDERIV_TRANS"]
    tr = tr[(tr["TRANS_CODE"] == "P") & (tr["TRANS_ACQUIRED_DISP_CD"] == "A")].copy()
    tr["shares"] = pd.to_numeric(tr["TRANS_SHARES"], errors="coerce")
    tr["price"] = pd.to_numeric(tr["TRANS_PRICEPERSHARE"], errors="coerce")
    tr["owned_after"] = pd.to_numeric(tr["SHRS_OWND_FOLWNG_TRANS"], errors="coerce")
    tr = tr.merge(sub[sub["DOCUMENT_TYPE"] == "4"][["ACCESSION_NUMBER", "cik", "symbol", "filing_date"]],
                  on="ACCESSION_NUMBER")
    tr["do"] = tr["ACCESSION_NUMBER"].map(rel).fillna(False).astype(bool)
    tr["trans_date"] = _date(tr["TRANS_DATE"])
    tr = tr[(tr["price"] > 0) & (tr["shares"] > 0)]
    buys = tr.assign(value=tr["shares"] * tr["price"])[
        ["ACCESSION_NUMBER", "cik", "symbol", "filing_date", "trans_date", "shares", "price", "value",
         "owned_after", "do"]].rename(columns={"ACCESSION_NUMBER": "accession"})
    return {"filers": filers.astype({"cik": int}), "buys": buys.astype({"cik": int})}


def symbol_spells(filers: pd.DataFrame) -> pd.DataFrame:
    """(cik, symbol) -> first / last Form 3/4/5 filing date with that symbol."""
    g = filers.groupby(["cik", "symbol"])["filing_date"]
    return pd.DataFrame({"start": g.min(), "end": g.max(), "n": g.size()}).reset_index()


def concept_shares(d: dict) -> pd.DataFrame:
    """companyconcept JSON (dei shares outstanding) -> (filed, end, val);
    one value per filing (the largest, for filers that split by class)."""
    rows = [{"filed": f.get("filed"), "end": f.get("end"), "val": f.get("val"), "form": f.get("form")}
            for f in d.get("units", {}).get("shares", [])]
    df = pd.DataFrame(rows, columns=["filed", "end", "val", "form"])
    if df.empty:
        return df
    df["val"] = pd.to_numeric(df["val"], errors="coerce")
    return df.dropna(subset=["val", "filed"]).sort_values("val").drop_duplicates("filed", keep="last")


def submission_parts(d: dict, pages: list[dict]) -> dict:
    """submissions JSON (+ older pages) -> {'sic', 'name', 'eightk': 8-K rows
    (items, accepted UTC), 'tenk': 10-K rows (accepted, report date, doc)}."""
    keys = ("form", "accessionNumber", "filingDate", "acceptanceDateTime", "items", "primaryDocument", "reportDate")
    parts = []
    for b in [d["filings"]["recent"], *pages]:
        n = len(b.get("accessionNumber", []))
        parts.append(pd.DataFrame({k: b.get(k, [None] * n) for k in keys}))
    df = pd.concat(parts, ignore_index=True).rename(columns={
        "accessionNumber": "accession", "filingDate": "filing_date", "acceptanceDateTime": "accepted",
        "primaryDocument": "primary_doc", "reportDate": "report_date"})
    return {"sic": str(d.get("sic") or ""), "name": str(d.get("name") or ""),
            "eightk": df[df["form"] == "8-K"][["accession", "filing_date", "accepted", "items"]],
            "tenk": df[df["form"] == "10-K"][["form", "accession", "filing_date", "accepted", "report_date",
                                              "primary_doc"]]}


# ---------------------------------------------------------------------------
# bars


def fetch_plan(spells: pd.DataFrame, data_end: pd.Timestamp, pad: tuple[int, int], current_within: int) -> pd.DataFrame:
    """One row per (cik, symbol) spell: the Alpaca `asof` (None for current
    spells) and the [lo, hi] window of bars kept for the issuer. A recycled
    symbol bounds the earlier issuer's window at the next issuer's start."""
    s = spells.sort_values(["symbol", "start"]).reset_index(drop=True).copy()
    end = pd.Timestamp(data_end)
    nxt = s.groupby("symbol")["start"].shift(-1)
    other = s.groupby("symbol")["cik"].shift(-1) != s["cik"]
    s["current"] = s["end"] >= end - pd.Timedelta(days=current_within)
    month = (s["end"] - pd.Timedelta(days=30)).dt.to_period("M").dt.start_time     # asof bucketed by month
    s["asof"] = np.where(s["current"], None, month.where(month > s["start"], s["start"]).dt.strftime("%Y-%m-%d"))
    s["lo"] = s["start"] - pd.Timedelta(days=pad[0])
    hi = pd.Series(end, index=s.index)
    bound = nxt.notna() & other
    hi[bound] = (nxt[bound] - pd.Timedelta(days=1)).clip(upper=end)
    s["hi"] = hi
    return s


def join_bars(plan: pd.DataFrame, bars: dict[tuple, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """bars[(symbol, asof)] = frame(date, close, volume, close_raw) -> wide
    issuer panels close (adjusted), raw (unadjusted close), dv (dollar
    volume). Overlapping spells of one issuer: the later spell wins."""
    parts = []
    for r in plan.sort_values("start").itertuples():
        b = bars.get((r.symbol, r.asof))
        if b is None or b.empty:
            continue
        d = pd.to_datetime(b["date"])
        b = b[(d >= r.lo) & (d <= r.hi)]
        parts.append(b.assign(asset=aid(r.cik), date=pd.to_datetime(b["date"])))
    if not parts:
        return {k: pd.DataFrame() for k in ("close", "raw", "dv")}
    long = pd.concat(parts, ignore_index=True).drop_duplicates(["asset", "date"], keep="last")
    long["dv"] = long["close"] * long["volume"]
    return {k: long.pivot(index="date", columns="asset", values=v).sort_index().astype("float32")
            for k, v in (("close", "close"), ("raw", "close_raw"), ("dv", "dv"))}


# ---------------------------------------------------------------------------
# panels


GAP = 20      # sessions: a longer run without a bar splits an issuer's history (amendment 3)


def _since(nb: pd.DataFrame) -> pd.DataFrame:
    """Sessions since the last bar (0 on a bar day, NaN before the first)."""
    k = pd.DataFrame(np.arange(len(nb))[:, None].repeat(nb.shape[1], 1), index=nb.index, columns=nb.columns)
    return k - k.where(nb).ffill()


def fill_inside(close: pd.DataFrame, gap: int = GAP) -> pd.DataFrame:
    """Forward-fill no-trade days inside each issuer's bar segments only: a
    run of more than `gap` sessions without a bar ends a segment (the name
    went dark: delisted to OTC, a long halt) and stays NaN."""
    nb = close.notna()
    ds, du = _since(nb), _since(nb.iloc[::-1]).iloc[::-1]
    inside = nb | ((ds + du - 1) <= gap)
    return close.ffill().where(inside)


def segment_ends(close: pd.DataFrame, gap: int = GAP) -> list[tuple[str, pd.Timestamp]]:
    """(asset, last day) of every bar segment that ends before the panel's
    last day."""
    f = fill_inside(close, gap).notna().to_numpy()
    end = f[:-1] & ~f[1:]
    out = []
    for j, i in zip(*np.nonzero(end.T)):
        out.append((close.columns[j], close.index[i]))
    return out


def clean_close(adj: pd.DataFrame, raw: pd.DataFrame, dv: pd.DataFrame, cl: dict) -> tuple[pd.DataFrame, dict]:
    """A total-return index that survives broken price data (amendment 3):
    zero-volume bars are not trades; a one-day spike (x3 away and back
    within x1.5 the next day) is replaced by the previous price; the
    adjusted log return is used unless it differs from the raw one by more
    than tol_log (a split, or an adjustment-factor jump: Alpaca `asof`
    series carry factors of 10^3-10^6 after some corporate actions), then
    the smaller of the two if it is below max_log in size, else 0; and any
    one-day rise above max_up_log is set to 0 (an unadjusted reverse split
    looks like a ten-bagger; this can only make long books look worse).
    NaN outside each issuer's bar segments."""
    raw = raw.reindex(index=adj.index, columns=adj.columns)
    dvr = dv.reindex(index=adj.index, columns=adj.columns)
    live = dvr.fillna(0.0) > 0
    n_zero = int(((dvr == 0) & adj.notna()).to_numpy().sum())
    adj, raw = adj.where(live & adj.notna()), raw.where(live & raw.notna())

    def despike(x: pd.DataFrame) -> pd.DataFrame:
        f = fill_inside(x)
        with np.errstate(divide="ignore", invalid="ignore"):
            a, b, c = np.log(f / f.shift()), np.log(f.shift(-1) / f), np.log(f.shift(-1) / f.shift())
        sp = (a.abs() > np.log(3)) & (b.abs() > np.log(3)) & (np.sign(a) != np.sign(b)) & (c.abs() < np.log(1.5)) \
            & x.notna()
        return x.mask(sp, f.shift()), int(sp.to_numpy().sum())

    adj, n_sp = despike(adj)
    raw, _ = despike(raw)
    A, B = fill_inside(adj), fill_inside(raw)
    with np.errstate(divide="ignore", invalid="ignore"):
        la = np.log(A / A.shift()).to_numpy()
        lb = np.log(B / B.shift()).to_numpy()
    la[~np.isfinite(la)] = np.nan
    lb[~np.isfinite(lb)] = np.nan
    bad = np.abs(la - lb) > cl["tol_log"]
    small = np.where(np.abs(la) <= np.abs(lb), la, lb)
    fix = np.where(np.abs(small) <= cl["max_log"], small, 0.0)
    lr = np.where(bad, fix, la)
    up = lr > cl["max_up_log"]
    lr = np.where(up, 0.0, lr)
    idx = np.exp(np.cumsum(np.nan_to_num(lr, nan=0.0), axis=0))
    out = pd.DataFrame(np.where(A.notna().to_numpy(), idx, np.nan), index=adj.index, columns=adj.columns).where(adj.notna())
    return out, {"repaired_days": int(bad.sum()), "zeroed_days": int((bad & (np.abs(small) > cl["max_log"])).sum()),
                 "capped_rises": int(up.sum()), "spikes": n_sp, "zero_volume_bars": n_zero,
                 "issuers_repaired": int(bad.any(axis=0).sum())}


def last_bar(close: pd.DataFrame) -> pd.Series:
    return close.apply(lambda c: c.last_valid_index())


def pit_cap(shares: dict[str, pd.DataFrame], close: pd.DataFrame, raw: pd.DataFrame, max_age: int = 400) -> pd.DataFrame:
    """Market cap at each close from the latest dei shares value filed before
    that day: shares_f x raw_f x adj_t / adj_f (split-consistent; f = the last
    session on or before the filing date). NaN when none or older than max_age."""
    days = close.index
    out = pd.DataFrame(np.nan, index=days, columns=close.columns, dtype="float64")
    dn = days.values.astype("datetime64[D]")
    for a in close.columns:
        sh = shares.get(a)
        if sh is None or sh.empty:
            continue
        f = pd.to_datetime(sh["filed"]).values.astype("datetime64[D]")
        order = np.argsort(f)
        f, val = f[order], sh["val"].to_numpy(float)[order]
        fi = np.searchsorted(dn, f, side="right") - 1          # session on/before the filing date
        c, rw = close[a].to_numpy(float), raw[a].to_numpy(float)
        ok = fi >= 0
        f, val, fi = f[ok], val[ok], fi[ok]
        if not len(f):
            continue
        base = val * rw[fi] / c[fi]                              # shares x raw_f / adj_f
        k = np.searchsorted(f, dn, side="left") - 1              # latest filing strictly before day t
        has = k >= 0
        kk = np.clip(k, 0, len(f) - 1)
        age = (dn - f[kk]).astype(int)
        v = np.where(has & (age <= max_age), base[kk] * c, np.nan)
        out[a] = v
    return out


def adv(dv: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    return dv.rolling(n, min_periods=max(5, n // 2)).median()


def sigma(close: pd.DataFrame, n: int = 63) -> pd.DataFrame:
    return close.pct_change(fill_method=None).rolling(n, min_periods=n * 2 // 3).std()


def eligible(cap: pd.DataFrame, raw: pd.DataFrame, advp: pd.DataFrame, nbars: pd.DataFrame,
             member: pd.DataFrame | None, ok_assets: set[str], u: dict) -> pd.DataFrame:
    lo, hi = u["cap_usd"]
    e = (cap >= lo) & (cap <= hi) & (raw >= u["min_price"]) & (advp >= u["min_adv_usd"]) & (nbars >= u["min_history"])
    if member is not None and u.get("exclude_sp500", True):
        e &= ~member.reindex(index=e.index, columns=e.columns, fill_value=False).astype(bool)
    return e & pd.Series(e.columns.isin(list(ok_assets)), index=e.columns)


def member_panel(memb: pd.DataFrame, spells: pd.DataFrame, days: pd.DatetimeIndex, cols) -> pd.DataFrame:
    """S&P 500 membership by issuer: a member symbol's day maps to the issuer
    whose Form 4 symbol spell (start .. next issuer) covers it."""
    out = pd.DataFrame(False, index=days, columns=pd.Index(cols))
    sp = spells.sort_values(["symbol", "start"])
    for r in memb.itertuples():
        s = str(r.symbol).replace("-", ".")
        a0, a1 = pd.Timestamp(r.start), (pd.Timestamp(r.end) if pd.notna(r.end) else days[-1])
        cand = sp[sp["symbol"] == s]
        for c in cand.itertuples():
            col = aid(c.cik)
            if col in out.columns:
                lo = max(a0, c.start - pd.Timedelta(days=400))
                out.loc[(days >= lo) & (days <= a1), col] = True
    return out


def half_spread_bps(advp: pd.DataFrame, buckets: list, floor: float) -> pd.DataFrame:
    x = advp.to_numpy(float)
    out = np.full(x.shape, float(floor))
    for thr, bps in sorted(buckets, key=lambda b: b[0]):   # ascending: larger ADV overwrites
        out = np.where(x >= thr, float(bps), out)
    return pd.DataFrame(out, index=advp.index, columns=advp.columns)


def pos_usd(advp: pd.DataFrame, c: dict) -> pd.DataFrame:
    return np.minimum(c["capital_usd"] / c["slots"], c["max_adv_frac"] * advp)


def side_costs(advp: pd.DataFrame, sig: pd.DataFrame, c: dict, mult: float = 1.0) -> pd.DataFrame:
    """Per-side cost (decimal) of trading each name on each day, from the
    liquidity known the session before: half-spread bucket + slippage +
    coef x sigma x sqrt(position / ADV)."""
    a, s = advp.shift(1), sig.shift(1)
    hs = half_spread_bps(a, c["hs_buckets"], c["hs_floor_bps"])
    imp = c["impact_coef"] * s.fillna(0.05) * np.sqrt((pos_usd(a, c) / a).clip(lower=0.0)).fillna(0.0)
    return mult * ((hs + c["slip_bps"]) / 1e4 + imp.fillna(0.0))


def etf_costs(cols, c: dict, mult: float = 1.0) -> dict[str, float]:
    return {e: mult * (c["etf_hs_bps"].get(e, 2) + c["etf_slip_bps"]) / 1e4 for e in cols}


def returns_with_delistings(close: pd.DataFrame, raw: pd.DataFrame, distress: dict[str, np.ndarray], c: dict) -> tuple:
    """Daily returns (no-trade days filled inside a segment; no return across
    a gap). Every bar segment that ends before the panel's last day (the
    final delisting, or a name going dark for more than GAP sessions) gets
    one delisting return on the next session: c['delist']['ret'] if the last
    raw close is below the price line or a distress 8-K falls in the window,
    else 0; then NaN. Returns (R, {asset: (last day, return)}) for the last
    such segment end of each asset."""
    cl = fill_inside(close)
    R = cl.pct_change(fill_method=None)
    d = c["delist"]
    rw = fill_inside(raw.reindex(columns=close.columns))
    info = {}
    for a, L in segment_ends(close):
        i = close.index.get_loc(L)
        px = float(rw[a].iloc[i])
        dd = distress.get(a, np.array([], dtype="datetime64[D]"))
        hi = np.datetime64((L + pd.Timedelta(days=d.get("after_days", 0))).date())
        recent = bool(((dd <= hi) & (dd > np.datetime64((L - pd.Timedelta(days=d["lookback_days"])).date()))).any())
        r = d["ret"] if (np.isfinite(px) and px < d["price_below"]) or recent else 0.0
        R.iat[i + 1, R.columns.get_loc(a)] = r
        info[a] = (L, r)
    return R, info


def distress_rows(eightk: pd.DataFrame, d: dict) -> pd.Series:
    """8-K rows that signal a performance delisting: a listed distress item
    (1.03 bankruptcy, 3.01 delisting notice) in a filing that is not a
    completed merger (no 2.01 / 5.01 in the same filing; amendment 2)."""
    items = eightk["items"].fillna("").map(lambda x: {i.strip() for i in str(x).split(",")})
    merger = set(d.get("merger_items", []))
    return items.map(lambda s: bool(s & set(d["items"])) and not (s & merger))


def dist_high(close: pd.DataFrame, n: int = 252) -> pd.DataFrame:
    c = fill_inside(close)
    return c / c.rolling(n, min_periods=int(n * 0.8)).max() - 1


# ---------------------------------------------------------------------------
# events: frames with columns day (index into days), asset, rank


def next_session_after(dates: pd.Series, days: pd.DatetimeIndex) -> np.ndarray:
    return np.searchsorted(days.values, pd.to_datetime(dates).values.astype("datetime64[ns]"), side="right")


def insider_events(buys: pd.DataFrame, days: pd.DatetimeIndex, min_value: float) -> pd.DataFrame:
    b = buys[buys["do"]]
    g = b.groupby(["cik", "filing_date"])["value"].sum().reset_index()
    g = g[g["value"] >= min_value]
    ev = pd.DataFrame({"day": next_session_after(g["filing_date"], days), "asset": g["cik"].map(aid),
                       "rank": g["value"].values, "info": pd.to_datetime(g["filing_date"]).values})
    return ev[ev["day"] < len(days)].reset_index(drop=True)


def _trailing_keep(ev: pd.DataFrame, x: np.ndarray, days: pd.DatetimeIndex, q: float, win_days: int, min_n: int,
                   low: bool) -> np.ndarray:
    """Keep events whose x is beyond the q-quantile of the x of earlier
    events (decision day strictly before) of the last win_days."""
    t = days.values[ev["day"].values]
    order = np.argsort(t, kind="stable")
    keep = np.zeros(len(ev), dtype=bool)
    ts, xs = t[order], x[order]
    for k, j in enumerate(order):
        lo = np.searchsorted(ts, ts[k] - np.timedelta64(win_days, "D"), side="left")
        hi = np.searchsorted(ts, ts[k], side="left")
        past = xs[lo:hi]
        past = past[np.isfinite(past)]
        if len(past) < min_n or not np.isfinite(xs[k]):
            continue
        cut = np.quantile(past, q)
        keep[j] = xs[k] <= cut if low else xs[k] >= cut
    return keep


def at(panel: pd.DataFrame, ev: pd.DataFrame) -> np.ndarray:
    ci = panel.columns.get_indexer(ev["asset"])
    v = panel.to_numpy(float)
    out = np.full(len(ev), np.nan)
    ok = ci >= 0
    out[ok] = v[ev["day"].values[ok], ci[ok]]
    return out


def low52_filter(ev: pd.DataFrame, dist: pd.DataFrame, days: pd.DatetimeIndex, q: float, win: int,
                 min_n: int = 50) -> pd.DataFrame:
    return ev[_trailing_keep(ev, at(dist, ev), days, q, win, min_n, low=True)].reset_index(drop=True)


def ear_events(eightk: pd.DataFrame, close: pd.DataFrame, spy: pd.Series, elig: pd.DataFrame, q: float, win: int,
               min_n: int = 100) -> pd.DataFrame:
    """8-K Item 2.02 -> announcement day d0 -> EAR known at d0+1 (decision)."""
    days = close.index
    e = eightk[eightk["items"].fillna("").str.split(",").map(lambda x: "2.02" in [i.strip() for i in x])]
    d0 = XS.announcement_day(e["accepted"].reset_index(drop=True), days)
    ev = pd.DataFrame({"d0": days.get_indexer(d0), "asset": e["asset"].values}).dropna()
    ev = ev[(ev["d0"] >= 1) & (ev["d0"] + 1 < len(days))].drop_duplicates(["asset", "d0"])
    c = fill_inside(close)
    ci = c.columns.get_indexer(ev["asset"])
    ev = ev[ci >= 0]
    ci = ci[ci >= 0]
    cv, sv = c.to_numpy(float), spy.reindex(days).to_numpy(float)
    i0 = ev["d0"].values.astype(int)
    ear = cv[i0 + 1, ci] / cv[i0 - 1, ci] - sv[i0 + 1] / sv[i0 - 1]
    ev = pd.DataFrame({"day": i0 + 1, "asset": ev["asset"].values, "rank": ear, "info": days[i0]})
    ev = ev[at(elig.astype(float), ev) > 0].reset_index(drop=True)
    return ev[_trailing_keep(ev, ev["rank"].to_numpy(float), days, q, win, min_n, low=False)].reset_index(drop=True)


def gc_flag(text: str, patterns: list[str], neg: str) -> bool:
    for sent in re.split(r"(?<=[.;])\s+", text):
        low = sent.lower()
        if neg in low:
            continue
        if any(re.search(p, low) for p in patterns):
            return True
    return False


def doc_features(raw: bytes, gc: dict) -> dict:
    text = FI.html_text(raw)
    return {**FI.doc_stats(text), "gc": gc_flag(text, gc["patterns"], gc["not"])}


def tenk_features(tenk: pd.DataFrame, stats: dict) -> pd.DataFrame:
    """One issuer's 10-K rows + {row index: doc_features} -> sim_doc etc.
    plus gc (this filing) and gc_prior (the 10-K 330-400 days earlier)."""
    f = FI.issuer_features(tenk, stats)
    pr = FI.prior_of(tenk)
    gc = {tenk.at[i, "accession"]: stats[i]["gc"] for i in stats}
    f["gc"] = f["accession"].map(gc)
    f["gc_prior"] = [gc.get(tenk.at[j, "accession"]) if j is not None else None for j in pr.values]
    return f


def gc_events(text: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
    t = text[(text["gc_prior"] == True) & (text["gc"] == False)]  # noqa: E712 — None means unread
    ev = pd.DataFrame({"day": FI.decision_days(t["accepted"], days), "asset": t["asset"].values, "rank": 1.0,
                       "info": pd.to_datetime(t["accepted"], utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None).values})
    return ev[ev["day"] < len(days)].reset_index(drop=True)


def lazy_events(text: pd.DataFrame, days: pd.DatetimeIndex, elig: pd.DataFrame, feature: str, q: float, win: int,
                min_n: int = 100) -> pd.DataFrame:
    t = text.dropna(subset=[feature])
    ev = pd.DataFrame({"day": FI.decision_days(t["accepted"], days), "asset": t["asset"].values,
                       "rank": t[feature].astype(float).values,
                       "info": pd.to_datetime(t["accepted"], utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None).values})
    ev = ev[ev["day"] < len(days)]
    ev = ev[at(elig.astype(float), ev) > 0].reset_index(drop=True)
    return ev[_trailing_keep(ev, ev["rank"].to_numpy(float), days, q, win, min_n, low=False)].reset_index(drop=True)


def deletion_events(memb: pd.DataFrame, spells: pd.DataFrame, days: pd.DatetimeIndex, close: pd.DataFrame) -> pd.DataFrame:
    """First session after an S&P 500 exit, for an issuer still trading then."""
    rows = []
    for r in memb.dropna(subset=["end"]).itertuples():
        e = pd.Timestamp(r.end)
        sym = str(r.symbol).replace("-", ".")
        c = spells[(spells["symbol"] == sym) & (spells["start"] - pd.Timedelta(days=400) <= e)]
        if c.empty:
            continue
        a = aid(c.sort_values("start")["cik"].iloc[-1])
        i = int(np.searchsorted(days.values, np.datetime64(e), side="right"))
        if i < len(days) and a in close.columns and np.isfinite(close[a].iloc[i]):
            rows.append({"day": i, "asset": a, "rank": 1.0, "info": e})
    return pd.DataFrame(rows, columns=["day", "asset", "rank", "info"])


# ---------------------------------------------------------------------------
# books


def cap_weight(advp: pd.DataFrame, c: dict) -> pd.DataFrame:
    """Largest weight a new position may take: min(1/slots, 1% ADV / capital)."""
    return np.minimum(1.0 / c["slots"], c["max_adv_frac"] * advp / c["capital_usd"])


def slot_targets(ev: pd.DataFrame, close: pd.DataFrame, capw: pd.DataFrame, c: dict, start_i: int,
                 core: str = "SPY", allow=None, placebo: np.random.Generator | None = None,
                 pool: pd.DataFrame | None = None) -> tuple[dict, list]:
    """Event slots: on each decision day, drop names whose exit is due or
    whose bars have ended, open slots for that day's events (rank order,
    ties by capped weight then id), the rest of the book in `core`.
    allow(day_index, event_row) filters events (walk-forward selection).
    placebo: replace each opened name with a random name from `pool`
    (eligible that day, capped weight >= band). `close` should be causal
    (e.g. ffill(limit=5)): a held name with no bar is treated as ended.
    Returns (targets, entries)."""
    days = close.index
    N, H, band = c["slots"], c["hold_days"], c["band"]
    cv, cw = close.to_numpy(float), capw.to_numpy(float)
    col = {a: j for j, a in enumerate(close.columns)}
    pv = pool.to_numpy(bool) if pool is not None else None
    by_day = {d: g for d, g in ev[ev["day"] >= start_i].groupby("day")}
    held: dict[str, tuple[int, float]] = {}
    out, entries = {days[start_i]: {core: 1.0}}, []
    for i in range(start_i, len(days)):
        changed = False
        for a in list(held):
            if held[a][0] <= i or not np.isfinite(cv[i, col[a]]):
                held.pop(a)
                changed = True
        g = by_day.get(i)
        if g is not None and len(held) < N:
            g = g.assign(w=[cw[i, col[a]] if a in col else np.nan for a in g["asset"]])
            for r in g.sort_values(["rank", "w", "asset"], ascending=[False, False, True]).itertuples():
                if len(held) >= N:
                    break
                if allow is not None and not allow(i, r):
                    continue
                a = r.asset
                if placebo is not None:
                    cand = np.flatnonzero(pv[i])
                    a = None
                    for _ in range(20 if len(cand) else 0):
                        x = close.columns[cand[int(placebo.integers(len(cand)))]]
                        if x not in held:
                            a = x
                            break
                    if a is None:
                        continue
                if a in held or a not in col:
                    continue
                w = cw[i, col[a]]
                if not np.isfinite(w) or w < band or not np.isfinite(cv[i, col[a]]):
                    continue
                held[a] = (i + 1 + H, float(w))
                entries.append((i, a))
                changed = True
        if changed:
            tw = {a: w for a, (_, w) in held.items()}
            out[days[i]] = {**tw, core: max(0.0, 1.0 - sum(tw.values()))}
    return out, entries


def first_on_or_after(days: pd.DatetimeIndex, month: int, day: int) -> list[int]:
    out = []
    for y in sorted(set(days.year)):
        i = int(np.searchsorted(days.values, np.datetime64(f"{y}-{month:02d}-{day:02d}"), side="left"))
        if i < len(days) and days[i].year == y and days[i].month == month:
            out.append(i)
    return out


def month_last(days: pd.DatetimeIndex) -> list[int]:
    s = pd.Series(np.arange(len(days)), index=days)
    return list(s.groupby([days.year, days.month]).max().values)


def taxloss_targets(close: pd.DataFrame, elig: pd.DataFrame, capw: pd.DataFrame, c: dict, n: int, lookback: int,
                    start_i: int, core: str = "SPY", placebo: np.random.Generator | None = None) -> dict:
    days = close.index
    cl = fill_inside(close)
    ret = (cl / cl.shift(lookback) - 1).to_numpy(float)
    ev, cw = elig.to_numpy(bool), capw.to_numpy(float)
    jan_end = [i for i in month_last(days) if days[i].month == 1]
    out = {days[start_i]: {core: 1.0}}
    for i in first_on_or_after(days, 12, 15):
        if i < start_i:
            continue
        ok = np.where(ev[i] & np.isfinite(ret[i]) & (cw[i] >= c["band"]))[0]
        if placebo is not None:
            pick = placebo.permutation(ok)[:n]
        else:
            pick = ok[np.argsort(ret[i, ok], kind="stable")][:n]
        tw = {close.columns[j]: float(min(1.0 / n, cw[i, j])) for j in pick}
        out[days[i]] = {**tw, core: max(0.0, 1.0 - sum(tw.values()))}
        nxt = [j for j in jan_end if j > i]
        if nxt:
            out[days[nxt[0]]] = {core: 1.0}
    return out


def rotation_targets(days: pd.DatetimeIndex, window: str, risk: str, base: str, start_i: int) -> dict:
    out = {days[start_i]: {base: 1.0}}
    if window == "tom":
        for me in month_last(days):
            if me - 2 >= start_i:
                out[days[me - 2]] = {risk: 1.0}
            if me + 2 < len(days) and me + 2 >= start_i:
                out[days[me + 2]] = {base: 1.0}
    elif window == "dec15_jan":
        jan_end = [i for i in month_last(days) if days[i].month == 1]
        for i in first_on_or_after(days, 12, 15):
            if i >= start_i:
                out[days[i]] = {risk: 1.0}
                nxt = [j for j in jan_end if j > i]
                if nxt:
                    out[days[nxt[0]]] = {base: 1.0}
    else:
        raise ValueError(window)
    return dict(sorted(out.items()))


def levels(R: pd.DataFrame) -> pd.DataFrame:
    return (1 + R.fillna(0.0)).cumprod()


def event_study(ev: pd.DataFrame, L: pd.DataFrame, spy_l: pd.Series, cost: pd.DataFrame, hold: int,
                upto: int | None = None) -> pd.DataFrame:
    """Per event: entry at close day+1, exit at close day+1+hold; return
    minus SPY's, gross and net of a round trip at the entry-day cost."""
    n = len(L)
    e = ev[(ev["day"] + 1 + hold) < (n if upto is None else upto + 1)]
    ci = L.columns.get_indexer(e["asset"])
    e, ci = e[ci >= 0], ci[ci >= 0]
    i0 = e["day"].values + 1
    i1 = i0 + hold
    Lv, sv = L.to_numpy(float), spy_l.to_numpy(float)
    gross = Lv[i1, ci] / Lv[i0, ci] - sv[i1] / sv[i0]
    cv = cost.reindex(columns=L.columns).to_numpy(float)
    rt = 2 * np.nan_to_num(cv[i0, ci], nan=0.03)
    return pd.DataFrame({"day": e["day"].values, "asset": e["asset"].values, "gross": gross, "net": gross - rt,
                         "cost": rt})


def monthly_t(es: pd.DataFrame, days: pd.DatetimeIndex, col: str = "net") -> tuple[float, float, int]:
    if es.empty:
        return float("nan"), float("nan"), 0
    m = es.groupby(days[es["day"].values].to_period("M"))[col].mean()
    if len(m) < 3 or m.std() == 0:
        return float(m.mean()), float("nan"), len(es)
    return float(m.mean()), float(m.mean() / (m.std(ddof=1) / math.sqrt(len(m)))), len(es)


def wf_selection(evs: dict[str, pd.DataFrame], L: pd.DataFrame, spy_l: pd.Series, cost: pd.DataFrame, hold: int,
                 start_i: int, min_years: int, t_min: float) -> dict[int, list[str]]:
    """{year: event types used that year}, decided at the year's first
    session from events whose full window ended before it."""
    days = L.index
    first = {}
    for i in range(start_i, len(days)):
        first.setdefault(days[i].year, i)
    y0 = days[start_i].year
    out = {}
    for y, i in sorted(first.items()):
        if y < y0 + min_years:
            out[y] = sorted(evs)
            continue
        sel = []
        for k, ev in evs.items():
            es = event_study(ev[ev["day"] >= start_i], L, spy_l, cost, hold, upto=i)
            mu, t, nn = monthly_t(es, days)
            if nn and np.isfinite(t) and mu > 0 and t > t_min:
                sel.append(k)
        out[y] = sorted(sel)
    return out


# ---------------------------------------------------------------------------
# judging (configs/experiments/phase19_us.yaml `bar`)


def judge_dev(m: dict, spy: dict, gross: dict, m2x: dict, plc_p95: float | None, lit: bool, bar: dict) -> dict:
    b = bar["dev"]
    d = m.get("dsr") or {}
    out = {"ir": m.get("ir", 0.0) > b["ir"],
           "mdd": m["mdd"] >= spy["mdd"],
           "deflated": bool(d) and d["SR_ann"] > d["SR_star"],
           "haircut": (not lit) or ((1 - b["haircut"]) * (gross["ar"] - spy["ar"]) - m.get("cost_ann", 0.0) > 0),
           "cost2x": m2x.get("ir", 0.0) > b["cost2x_ir"]}
    if plc_p95 is not None:
        out["placebo"] = m["sharpe"] > plc_p95
    out = {k: bool(v) for k, v in out.items()}               # plain bools (numpy bools serialise as strings)
    out["pass"] = all(out.values())
    out["dsr_095"] = bool(bool(d) and d["DSR"] >= 0.95)
    return out


def judge_holdout(m: dict, spy: dict, bar: dict) -> dict:
    out = {"ir": bool(m.get("ir", 0.0) > bar["holdout"]["ir"]), "mdd": bool(m["mdd"] >= spy["mdd"])}
    out["pass"] = all(out.values())
    return out
