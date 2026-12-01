#!/usr/bin/env python3
"""Phase-14 US — deep research for a real, tradeable edge.

    uv run python scripts/phase14_us.py universe  # S&P 400 PIT membership (Wikipedia, no key)
    uv run python scripts/phase14_us.py etf       # extra ETF bars (Alpaca, existing paper data keys)
    uv run python scripts/phase14_us.py sec       # FF factors, CIKs, midcap SEC facts, 8-K items (no key)
    uv run python scripts/phase14_us.py check     # every composite + target, PIT checks, no returns
    uv run python scripts/phase14_us.py dev       # the main record (S&P 500 nested WF), ONCE
    uv run python scripts/phase14_us.py sealed    # the sealed S&P 400 / 900 record + promotion, ONCE
    uv run python scripts/phase14_us.py llm       # LLM 8-K books on the post-release window, ONCE
    uv run python scripts/phase14_us.py report    # markdown tables from the committed json (light)

Heavy commands run on GitHub Actions only (.github/workflows/phase14.yml).
Spec (predeclared, hash in docs/PHASE14_RESEARCH.md): configs/experiments/phase14.yaml.
"""
from __future__ import annotations

import argparse
import datetime as dt
import io
import json
import os
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import phase8_us as P8  # noqa: E402
import phase10_us as P10  # noqa: E402
import phase11_us as P11  # noqa: E402
import phase12_us as P12  # noqa: E402
import phase13_us as P13  # noqa: E402
from quant_research import attribution as AT  # noqa: E402
from quant_research import edgar as E  # noqa: E402
from quant_research import events as ev  # noqa: E402
from quant_research import fundamentals as F  # noqa: E402
from quant_research import micro as mc  # noqa: E402
from quant_research import mlrank as ML  # noqa: E402
from quant_research import multiasset as MA  # noqa: E402
from quant_research import pit  # noqa: E402
from quant_research import pitsources as PS  # noqa: E402
from quant_research import xsfeat as X  # noqa: E402

SPEC_PATH = REPO / "configs" / "experiments" / "phase14.yaml"
OUT = REPO / "results" / "phase14"
DEV_OUT, DEV_DAILY = OUT / "dev.json", OUT / "dev_daily.csv"
SEALED_OUT, SEALED_DAILY = OUT / "sealed.json", OUT / "sealed_daily.csv"
LLM_DIR = OUT / "llm"
LLM_OUT = LLM_DIR / "result.json"
TABLES = OUT / "tables.md"
CAND_DIR = REPO / "configs" / "candidates"
LOG_PATH = P12.LOG_PATH
SPEC_TAG = "phase14.yaml"
WF = "WF_procedure"
FUND_FEATS = ("ebit_tev", "bm", "ep", "gpa", "roa", "fscore", "accruals", "issuance")


def log(msg: str) -> None:
    print(f"[phase14 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_spec() -> dict:
    return yaml.safe_load(SPEC_PATH.read_text())


def session() -> requests.Session:
    s = requests.Session()
    s.headers["User-Agent"] = pit.UA
    return s


# ---------------------------------------------------------------------------
# data stages


def cmd_universe(spec: dict) -> dict:
    """Weekly Wikipedia snapshots of the S&P 400 -> PIT spells, latest
    company/sector per symbol, and the Alpaca universe CSV of the names
    the S&P 500 dump does not already hold."""
    cfg, s = spec["mid_universe"], session()
    revs = PS.revisions(cfg["wiki_title"], cfg["from"], spec["sample_end"], s)
    weekly = PS.last_per_week(revs, cfg["from"], spec["sample_end"])
    tables, snaps, sizes = {}, {}, {}
    lo, hi = cfg["size_ok"]
    for d, rid in weekly.items():
        if rid not in tables:
            try:
                html = s.get(PS.WIKI_API, params={"action": "parse", "oldid": rid, "prop": "text",
                                                  "format": "json", "formatversion": "2"},
                             timeout=60).json()["parse"]["text"]
                tables[rid] = PS.constituents_table(html)
            except Exception as e:  # noqa: BLE001 — one unreadable revision must not stop the pull
                log(f"revision {rid}: {e}")
                tables[rid] = None
        t = tables[rid]
        sizes[str(d.date())] = 0 if t is None else len(t)
        if t is not None and lo <= len(t) <= hi:
            snaps[d] = set(t["symbol"])
    sp = PS.spells(snaps, cfg["persist"])
    OUT.mkdir(parents=True, exist_ok=True)
    sp.to_csv(REPO / spec["membership_mid_csv"], index=False, date_format="%Y-%m-%d")
    info = pd.concat([t for t in tables.values() if t is not None]).drop_duplicates("symbol", keep="last")
    info.to_csv(REPO / spec["sectors_mid_csv"], index=False)
    end = pd.Timestamp(spec["sample_end"])
    sp500 = set(P11.load_membership(REPO / spec["membership_csv"])["symbol"])
    u = sp[~sp["symbol"].isin(sp500)].copy()
    u["symbol"] = u["symbol"].str.replace("-", ".")
    u["in_date"] = u["start"].clip(lower=pd.Timestamp(spec["data_start"])).dt.strftime("%Y-%m-%d")
    u["out_date"] = u["end"].fillna(end).clip(upper=end).dt.strftime("%Y-%m-%d")
    u = u.assign(sector="", sub_industry="", source="wikipedia-sp400-weekly")
    (REPO / "build").mkdir(exist_ok=True)
    u[["symbol", "in_date", "out_date", "sector", "sub_industry", "source"]] \
        .to_csv(REPO / "build/universe_sp400.csv", index=False)
    audit = {"revisions": int(len(revs)), "weekly_snapshots": len(weekly), "used": len(snaps),
             "skipped_sizes": {k: v for k, v in sizes.items() if not lo <= v <= hi},
             "spells": int(len(sp)), "symbols": int(sp["symbol"].nunique()),
             "also_sp500": int(sp["symbol"].isin(sp500).sum()),
             "alpaca_fetch_symbols": int(u["symbol"].nunique()),
             "first_snapshot": str(min(snaps).date()), "last_snapshot": str(max(snaps).date()),
             "members_at_end": int((sp["end"].isna()).sum())}
    (OUT / "sp400_audit.json").write_text(json.dumps(audit, indent=1))
    log(f"sp400: {json.dumps({k: v for k, v in audit.items() if k != 'skipped_sizes'})}")
    return audit


def cmd_etf(spec: dict) -> dict:
    """Extra ETF daily bars (Alpaca adjustment=all), as phase 10's fetch."""
    return P10.cmd_fetch({"etfs": {"p14": spec["etfs_p14"]}, "data_start": spec["data_start"],
                          "sample_end": spec["sample_end"]},
                         REPO / spec["etf_bars_p14"], OUT / "etf_coverage.json")


def fetch_factors(spec: dict) -> None:
    s, parts = session(), []
    for key in ("ff5", "mom"):
        r = s.get(spec["factors"][key], timeout=120)
        r.raise_for_status()
        z = zipfile.ZipFile(io.BytesIO(r.content))
        parts.append(AT.parse_french_csv(z.read(z.namelist()[0]).decode("latin-1")))
    ff = pd.concat(parts, axis=1, join="inner")
    ff = ff.rename(columns={c: "MOM" for c in ff.columns if c.lower().startswith("mom")})
    ff[ff.index >= pd.Timestamp(spec["data_start"])].to_csv(
        REPO / spec["factors"]["out"], float_format="%.6f", index_label="date")
    log(f"factors to {ff.index[-1].date()}")


def cmd_sec(spec: dict) -> dict:
    """FF factors; CIKs for every S&P 500 and S&P 400 symbol; SEC
    companyfacts for midcaps the phase-11 pull lacks; 8-K rows (items,
    acceptance time) for every CIK; the LLM input list."""
    OUT.mkdir(parents=True, exist_ok=True)
    fetch_factors(spec)
    ed = E.Edgar()
    c500 = P11.universe_ciks(spec, ed).assign(how="phase11", universe="sp500")
    info = pd.read_csv(REPO / spec["sectors_mid_csv"])
    mid_syms = set(pd.read_csv(REPO / spec["membership_mid_csv"])["symbol"])
    known = pd.read_parquet(REPO / spec["cik_map"])[["symbol", "cik"]].dropna()
    known["symbol"] = known["symbol"].map(ev.canon)
    lookup = PS.parse_cik_lookup(ed.get("https://www.sec.gov/Archives/edgar/cik-lookup-data.txt")
                                 .content.decode("latin-1"))
    names = info[info["symbol"].isin(mid_syms)].fillna("")
    spells = pd.read_csv(REPO / spec["membership_mid_csv"], parse_dates=["start", "end"])
    span = spells.groupby("symbol").agg(start=("start", "min"), end=("end", lambda x: x.max() if x.notna().all()
                                                                     else pd.Timestamp(spec["sample_end"])))
    current = set(spells.loc[spells["end"].isna(), "symbol"])
    cmid = PS.match_ciks(names, pd.concat([known, c500[["symbol", "cik"]]]), E.ticker_cik_map(ed),
                         lookup, current)
    # name matches and unmatched names: the candidate CIK that filed 10-K/10-Q during the spell
    check = names[~names["symbol"].isin(set(cmid.loc[cmid["how"] != "name", "symbol"]))]
    fixed = []
    for r in check.itertuples():
        cands = sorted(lookup.get(PS.name_key(r.company), ()))[:8]
        periodic = {}
        for c in cands:
            try:
                rec = ed.get(f"https://data.sec.gov/submissions/CIK{c:010d}.json").json()["filings"]["recent"]
                periodic[c] = [d for f, d in zip(rec["form"], rec["filingDate"]) if f in ("10-K", "10-Q")]
            except Exception as e:  # noqa: BLE001 — a missing entity just drops out
                log(f"submissions {c}: {e}")
        c = PS.pick_cik(periodic, *span.loc[r.symbol]) if r.symbol in span.index else None
        if c is not None:
            fixed.append((r.symbol, c, "name+filings"))
    cmid = pd.concat([cmid[cmid["how"] != "name"], pd.DataFrame(fixed, columns=["symbol", "cik", "how"])]) \
        .assign(universe="sp400")
    ciks = pd.concat([c500, cmid]).drop_duplicates("symbol")
    ciks.to_csv(REPO / spec["ciks_csv"], index=False)

    have = set(P11.read_facts(REPO / spec["fundamentals"])["symbol"])
    todo = cmid[~cmid["symbol"].isin(have)]
    order = spec["sec_p13"]["groups"]
    g13 = [(g, [t]) for g, tags in order.items() for t in tags]
    funds, f13s, shares, failed = [], [], [], []
    for i, r in enumerate(todo.itertuples()):
        try:
            d = ed.get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{int(r.cik):010d}.json").json()
        except Exception as e:  # noqa: BLE001 — one bad issuer must not stop the pull
            failed.append(r.symbol)
            log(f"companyfacts {r.symbol}: {e}")
            continue
        for out, f in ((funds, F.parse_companyfacts(d, F.VQ_GROUPS + F.QV_GROUPS)),
                       (f13s, F.parse_companyfacts(d, g13)), (shares, E.parse_shares(d))):
            if not f.empty:
                out.append(f.assign(symbol=r.symbol, cik=int(r.cik)))
        if i % 100 == 0:
            log(f"companyfacts {i}/{len(todo)}")
    pd.concat(funds, ignore_index=True).to_parquet(REPO / spec["fund_mid"], index=False)
    F.merge_tags(pd.concat(f13s, ignore_index=True), order).to_parquet(REPO / spec["fund_mid_p13"],
                                                                       index=False)
    pd.concat(shares, ignore_index=True).to_parquet(REPO / spec["shares_mid"], index=False)

    rows, bad = [], []
    for i, cik in enumerate(sorted(set(ciks["cik"].astype(int)))):
        try:
            d = ed.get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json").json()
            blocks = [d["filings"]["recent"]] + [
                ed.get("https://data.sec.gov/submissions/" + f["name"]).json()
                for f in d["filings"].get("files", []) if f.get("filingTo", "9999") >= "2015-12-01"]
            rows += [PS.filing_rows(b).assign(cik=cik, name=d.get("name", "")) for b in blocks]
        except Exception as e:  # noqa: BLE001
            bad.append(cik)
            log(f"submissions {cik}: {e}")
        if i % 200 == 0:
            log(f"submissions {i}")
    fl = pd.concat(rows, ignore_index=True)
    fl = fl[fl["filing_date"] >= "2015-12-01"].drop_duplicates("accession")
    fl.to_parquet(REPO / spec["filings_8k"], index=False)
    n_llm = len(llm_inputs(spec, fl, ciks))
    cov = {"ciks": {"sp500": int(len(c500)), "sp400_symbols": len(mid_syms),
                    "sp400_matched": int(len(cmid)),
                    "sp400_by_how": cmid["how"].value_counts().to_dict(),
                    "sp400_unmatched": sorted(mid_syms - set(cmid["symbol"]))},
           "companyfacts": {"requested": int(len(todo)), "with_facts": len(funds),
                            "with_shares": len(shares), "failed": failed},
           "filings_8k": {"rows": int(len(fl)), "earnings": int(PS.is_earnings(fl["items"]).sum()),
                          "failed_ciks": bad},
           "llm_inputs": n_llm}
    (OUT / "data_coverage.json").write_text(json.dumps(cov, indent=1))
    log(f"sec: {json.dumps({k: v for k, v in cov.items() if k != 'ciks'})}")
    return cov


def llm_inputs(spec: dict, fl: pd.DataFrame, ciks: pd.DataFrame) -> pd.DataFrame:
    """Every 8-K accepted inside the LLM window by a company that was an
    S&P 500 member on its announcement day -> results/phase14/llm/inputs.csv
    (the Kaggle notebook's work list; no text, just pointers)."""
    a, b = (pd.Timestamp(x) for x in spec["llm"]["window"])
    f = fl[fl["form"] == "8-K"].copy()
    cal = ev.load_calendar(REPO / spec["provider"])
    f["day0"] = X.announcement_day(f["accepted"], cal)
    f = f[(f["day0"] >= a) & (f["day0"] <= b)]
    f = f.merge(ciks[ciks["universe"] == "sp500"][["symbol", "cik"]], on="cik")
    win = P11.load_membership(REPO / spec["membership_csv"])
    m = pit.member_mask(win, pd.DatetimeIndex(sorted(f["day0"].unique())),
                        pd.Index(sorted(f["symbol"].unique())))
    f = f[[bool(m.at[d, s]) for d, s in zip(f["day0"], f["symbol"])]]
    LLM_DIR.mkdir(parents=True, exist_ok=True)
    cols = ["symbol", "cik", "name", "accession", "accepted", "day0", "items", "primary_doc"]
    f[cols].drop_duplicates("accession").sort_values(["day0", "symbol"]).to_csv(LLM_DIR / "inputs.csv", index=False,
                                                   date_format="%Y-%m-%d")
    return f


# ---------------------------------------------------------------------------
# universes


def _bars(provider: Path, universe: str) -> dict[str, pd.DataFrame]:
    return mc.load_bars(provider, universe, ("close", "open", "volume"), masked=False)


def load_feed(spec: dict, universe: str) -> tuple[dict, dict[str, Path]]:
    """The phase-8 feed (main dump, SPY appended) plus, for the midcap
    universes, the S&P 400-only dump. Returns (feed, symbol -> provider)."""
    main = REPO / spec["provider"]
    feed = P8.load_feed(main)
    src = {s: main for s in feed["close"].columns}
    if universe != "main":
        mid = REPO / spec["provider_mid"]
        extra = _bars(mid, "sp400")
        new = sorted(set(extra["close"].index.get_level_values("instrument")) - set(src))
        bars = {}
        for f in ("close", "open", "volume"):
            e = extra[f][extra[f].index.get_level_values("instrument").isin(new)]
            e = e[e.index.get_level_values("datetime").isin(feed["cal"])]
            bars[f] = pd.concat([feed["bars"][f], e]).sort_index()
        feed = {**feed, "bars": bars, "close": bars["close"]["close"].unstack("instrument").sort_index()}
        src.update({s: mid for s in new})
    return feed, src


def etf_frame(spec: dict, days: pd.DatetimeIndex) -> pd.DataFrame:
    old = P10.load_etf_bars(spec, days)
    new = pd.read_parquet(REPO / spec["etf_bars_p14"])
    new["datetime"] = pd.to_datetime(new["datetime"])
    new = new[new["datetime"].isin(days) & ~new["instrument"].isin(set(old["instrument"]) | {"SPY"})]
    return pd.concat([old, new], ignore_index=True)


def membership(spec: dict, universe: str) -> pd.DataFrame:
    a = P11.load_membership(REPO / spec["membership_csv"])
    b = pd.read_csv(REPO / spec["membership_mid_csv"], parse_dates=["start", "end"])
    return {"main": a, "mid": b, "s900": pd.concat([a, b], ignore_index=True)}[universe]


def read_shares(path: Path) -> dict[str, pd.DataFrame]:
    sh = pd.read_parquet(path)
    sh["filed"] = pd.to_datetime(sh["filed"])
    sh["symbol"] = sh["symbol"].map(ev.canon)
    return {s: g.rename(columns={"val": "shares"}) for s, g in sh.groupby("symbol")}


def build_core(spec: dict, universe: str) -> dict:
    """Feed, sim feed (stocks + every ETF), PIT member mask, costs, PIT
    price/shares, facts. universe: main (S&P 500) | mid (S&P 400) |
    s900 (either index on the day)."""
    feed, src = load_feed(spec, universe)
    days, close = feed["days"], feed["close"]
    log(f"{universe}: feed {days[0].date()} .. {days[-1].date()} ({len(days)} days, {close.shape[1]} symbols)")
    sfeed = P10.sim_feed(feed, etf_frame(spec, days))
    win = membership(spec, universe)
    member = pit.member_mask(win, days, close.columns)
    cmap = mc.liquidity_cost_map(sfeed["bars"]["close"], sfeed["bars"]["volume"],
                                 flat_bps=spec["costs"]["flat_bps"])
    cals = {p: ev.load_calendar(p) for p in set(src.values())}   # bins index their own dump's calendar
    fac = pd.DataFrame({s: pd.Series(ev.load_field(src[s], s, cals[src[s]], "factor"), index=cals[src[s]])
                        .reindex(days).values for s in close.columns}, index=days)
    raw_sh = P11.read_shares(spec)
    if universe != "main":
        raw_sh.update({s: g for s, g in read_shares(REPO / spec["shares_mid"]).items() if s not in raw_sh})
    price, shr, K = {}, {}, {}
    for s in close.columns:
        price[s], K[s] = X.pit_price(close[s], fac[s], **spec["split_index"])
        if s in raw_sh:
            shr[s] = F.split_adjust_shares(raw_sh[s], days, K[s])
    facts = P11.read_facts(REPO / spec["fundamentals"])
    f13 = P11.read_facts(REPO / spec["fundamentals_p13"])
    if universe != "main":
        fm, fm13 = (P11.read_facts(REPO / spec[k]) for k in ("fund_mid", "fund_mid_p13"))
        facts = pd.concat([facts, fm[~fm["symbol"].isin(set(facts["symbol"]))]], ignore_index=True)
        f13 = pd.concat([f13, fm13[~fm13["symbol"].isin(set(f13["symbol"]))]], ignore_index=True)
    ox = feed["bars"]["open"]["open"].unstack("instrument").reindex(index=days, columns=close.columns)
    vx = feed["bars"]["volume"]["volume"].unstack("instrument").reindex(index=days, columns=close.columns)
    sec = pd.read_csv(REPO / spec["sector_pit"]).set_index("symbol")["sector"].to_dict()
    if universe != "main":
        mid_sec = pd.read_csv(REPO / spec["sectors_mid_csv"]).set_index("symbol")["sector"].to_dict()
        sec = {**mid_sec, **sec}
    return {"universe": universe, "feed": feed, "sfeed": sfeed, "days": days, "member": member,
            "win": win, "cmap": cmap, "rf": sfeed["close"][spec["cash_symbol"]].pct_change(),
            "spy_r": feed["spy"].pct_change(), "price": pd.DataFrame(price, index=days),
            "shr": shr, "raw_sh": raw_sh, "K": K, "fac": fac, "facts": facts, "f13": f13, "open": ox, "volume": vx,
            "sector": sec}


# ---------------------------------------------------------------------------
# features + composites


def cap_guard(core: dict, n_check: int = 50) -> dict:
    """Assert the cap panel is raw close x split-consistent shares, never
    shares x the adjusted close: for names that split later, on the first
    pre-split day with a share count, cap == shares x raw close and
    != shares x adjusted close (their ratio is the future split factor)."""
    days, close, fac = core["days"], core["feed"]["close"], core["fac"]
    checked, bad = 0, []
    for s, sh in core["raw_sh"].items():
        K = core["K"].get(s)
        if K is None or not (np.diff(K) != 0).any():
            continue
        cap = F.shares_visible(core["shr"][s], days) * core["price"][s].values
        raw_vis = F.shares_visible(sh, days)
        ok = np.flatnonzero(np.isfinite(cap) & np.isfinite(raw_vis) & (K == K[0]))
        if not len(ok):
            continue
        i = ok[0]
        adj = close[s].values[i]
        raw = adj / fac[s].ffill().bfill().values[i]
        if not np.isclose(cap[i], raw_vis[i] * raw, rtol=1e-6) or np.isclose(cap[i], raw_vis[i] * adj, rtol=0.05):
            bad.append(s)
        checked += 1
        if checked >= n_check:
            break
    assert checked and not bad, f"caps not point in time (adjusted close?): checked {checked}, bad {bad}"
    return {"split_names_checked": checked}


def features(spec: dict, core: dict) -> dict[str, pd.DataFrame]:
    """Every phase-14 feature panel (raw values, not ranks)."""
    close, open_, vol_ = core["feed"]["close"], core["open"], core["volume"]
    days, price, shr = core["days"], core["price"], core["shr"]
    spy = core["feed"]["spy"]
    log(f"{core['universe']}: price/volume features")
    cap = pd.DataFrame({s: F.shares_visible(shr.get(s), days) * price[s].values
                        for s in close.columns}, index=days)
    cap = cap.where(cap > 0)
    dv = (close * vol_).where(vol_ > 0)
    f = {"mom12_1": X.ret(close, 252, 21), "mom6_1": X.ret(close, 126, 21),
         "rev21": -X.ret(close, 21), "rev5": -X.ret(close, 5), "vol63": X.vol(close, 63),
         "beta252": X.beta(close, spy, 252), "max21": X.max_ret(close, 21, 5),
         "hi52": X.hi52(close, 252), "on21": X.overnight(open_, close, 21),
         "id21": X.intraday(open_, close, 21), "dvol": X.dvol_shock(close, vol_, *spec["g"]["dvol"]),
         "size": np.log(cap), "turn": np.log(dv.rolling(63, min_periods=50).mean() / cap),
         "srev5": -X.group_demean(X.ret(close, 5), core["sector"]),
         "on5": X.overnight(open_, close, 5)}
    log(f"{core['universe']}: fundamentals (PIT cap)")
    feed = {"days": days, "close": close}
    qvp = P11.fund_panels(spec, feed, F.qv_features, facts=core["facts"], shr=shr, price=price)
    vqp = P11.fund_panels(spec, feed, F.vq_features, facts=core["facts"], shr=shr, price=price)
    fq = pd.concat([core["facts"][core["facts"]["group"] != "rev"], core["f13"]], ignore_index=True)
    c = spec["qvx"]
    qual = P11.fund_panels(spec, feed, lambda fs, sh, _px, d: F.quality_legs(
        fs, sh, d, c["lag"], c["fscore_min"], c["ni_vol"]["quarters"], c["ni_vol"]["min"]),
        facts=fq, shr=shr)
    f.update({"ebit_tev": qvp["ebit_tev"], "gpa": qvp["gpa"], "roa": qvp["roa"],
              "bm": vqp["vq_bm"], "ep": vqp["vq_ep"], "fscore": qual["fscore"],
              "accruals": qual["accruals"], "issuance": qual["issuance"]})
    f["ear"] = ear(spec, core)
    core["qv_parts"] = qvp
    return {k: v.reindex(index=days, columns=close.columns) for k, v in f.items()}


def ear(spec: dict, core: dict) -> pd.DataFrame:
    fl = pd.read_parquet(REPO / spec["filings_8k"])
    fl = fl[(fl["form"] == "8-K") & PS.is_earnings(fl["items"])]
    ciks = pd.read_csv(REPO / spec["ciks_csv"])
    fl = fl.merge(ciks[["symbol", "cik"]], on="cik")
    fl["day0"] = X.announcement_day(fl["accepted"], core["feed"]["cal"])
    evs = {s: pd.DatetimeIndex(g["day0"].dropna()) for s, g in fl.groupby("symbol")}
    return X.ear_panel(evs, core["feed"]["close"], core["feed"]["spy"], spec["g"]["ear_max_age"])


class Comps:
    """Lazily built composites (days x symbols, member-ranked; NaN = not
    pickable) for one universe."""

    def __init__(self, spec: dict, core: dict):
        self.spec, self.core, self.m = spec, core, core["member"]
        self.f = features(spec, core)
        self.memo: dict[str, pd.DataFrame] = {}
        self.ml_info: dict = {}

    def rank(self, x: pd.DataFrame) -> pd.DataFrame:
        return ML.member_rank(x, self.m)

    def get(self, name: str) -> pd.DataFrame:
        if name not in self.memo:
            self.memo[name] = getattr(self, f"_{name}")() if hasattr(self, f"_{name}") \
                else self.rank(self.f[name])
        return self.memo[name]

    def _qvp(self):
        return P11.qv_comp({"member": self.m, "qv_parts": self.core["qv_parts"]})

    def _lin(self):
        return ML.signed_mean_rank(self.f, {k: v["sign"] for k, v in self.spec["features"].items()}, self.m)

    def _gcombo(self):
        return ML.signed_mean_rank(self.f, {"srev5": 1, "on5": 1, "ear": 1, "dvol": 1}, self.m)

    def _arrays(self, names: list[str]) -> np.ndarray:
        return np.stack([self.rank(self.f[k]).values.astype(np.float32) for k in names], axis=-1)

    def _wf(self, tag: str, names: list[str], h: int, every: int, fit: ML.Fit, fit_pos) -> pd.DataFrame:
        c = self.spec["ml"]
        days, M = self.core["days"], self.m.values
        Y = ML.fwd_open_label(self.core["open"], self.m, h).values
        sample_pos = np.arange(0, len(days), every)
        start = int(np.searchsorted(days, pd.Timestamp(f"{self.spec['dev_start_year']}-01-01")))
        t0 = time.time()
        S = ML.walk_forward(self._arrays(names), M, Y, fit_pos, sample_pos, h, c["embargo"], fit,
                            c["min_dates"], self.get("lin").values, start=start)
        self.ml_info[tag] = {"features": names, "horizon": h, "sample_every": every,
                             "fits": int((fit_pos >= start).sum()), "seconds": round(time.time() - t0, 1)}
        log(f"{self.core['universe']}: {tag} walk-forward {self.ml_info[tag]}")
        return pd.DataFrame(S, index=days, columns=self.m.columns)

    def _gbm_raw(self):
        c = self.spec["ml"]
        return self._wf("gbm", list(self.spec["features"]), c["horizon"], c["sample_every"],
                        ML.gbm(c["gbm"]["params"], c["gbm"]["rounds"]), ML.month_starts(self.core["days"]))

    def _gbm(self):
        return self.rank(self.get("gbm_raw"))

    def _mlp(self):
        c = self.spec["ml"]
        m = c["mlp"]
        return self.rank(self._wf("mlp", list(self.spec["features"]), c["horizon"], c["sample_every"],
                                  ML.mlp(m["hidden"], m["alpha"], m["max_iter"], m["seed"]),
                                  ML.year_starts(self.core["days"])))

    def _ens(self):
        return self.rank((self.get("gbm") + self.get("mlp")) / 2)

    def _gbmd(self):
        c = self.spec["ml"]
        names = list(self.spec["features"]) + list(self.spec["short"])
        return self.rank(self._wf("gbmd", names, c["daily"]["horizon"], c["daily"]["sample_every"],
                                  ML.gbm(c["gbm"]["params"], c["gbm"]["rounds"]),
                                  ML.month_starts(self.core["days"])))

    def _gbmf(self):
        c, days = self.spec["ml"], self.core["days"]
        fb = c["fallback"]
        close = self.core["feed"]["close"]
        R1 = (close.shift(-1) / close - 1).values
        Y = ML.fwd_open_label(self.core["open"], self.m, c["horizon"]).values
        g, q = self.get("gbm"), self.get("qvp")
        mask = ML.drift_fallback(g.values, q.values, Y, R1, self.m.values, ML.month_starts(days),
                                 c["horizon"], fb["win"], fb["ic_floor"], fb["rel_floor"], fb["n"])
        self.ml_info["fallback_months"] = sorted({f"{d:%Y-%m}" for d in days[mask]})
        return pd.DataFrame(np.where(mask[:, None], q.values, g.values), index=days, columns=g.columns)

    def _veto(self):
        return self.get("qvp").where(self.get("gbm") >= self.spec["ml"]["veto"])


# ---------------------------------------------------------------------------
# books


def etf_ctx(spec: dict, core: dict) -> MA.Ctx:
    P = core["sfeed"]["close"].reindex(index=core["days"])
    return MA.Ctx(P[[c for c in spec["wide"] + [spec["cash_symbol"]] if c in P.columns]],
                  spec["est"], spec["cash_symbol"])


def book_targets(spec: dict, core: dict, C: Comps, cands: list[dict], core_sym: str = "SPY") -> dict:
    days, close, cap = core["days"], core["feed"]["close"], spec["max_stock_weight"]
    tg, ctx = {}, None
    for c in cands:
        if c["kind"] == "hold":
            tg[c["name"]] = P11.hold_targets(c["weights"], days)
        elif c["kind"] == "sleeve":
            log(f"targets {c['name']}")
            tg[c["name"]] = P12.sleeve_book(C.get(c["comp"]), close, days, c["n"], cap,
                                            core_w=c["core"], keep=c.get("keep"), core_sym=core_sym)
        elif c["kind"] == "etf":
            ctx = ctx or etf_ctx(spec, core)
            u = [s for s in spec["wide"] if s in ctx.P.columns]
            rule = MA.w_dualmom(u, int(c["k"])) if c["rule"] == "dualmom" else MA.w_gtaa(u)
            tg[c["name"]] = MA.monthly_book(ctx, rule, days)
    return tg


def adaptive_result(res: dict, parts: list[str], eps: dict, rf: pd.Series, mode: str,
                    win: int, min_obs: int, bps: float) -> dict:
    """Sub-accounts re-split on each month's first trading day. oos_sharpe:
    weights ∝ max(0, trailing-`win` Sharpe of each part's realised returns
    strictly before the day; equal when any part has < min_obs days or all
    are <= 0). equal: fixed 1/N. Re-splitting pays bps x one-way turnover."""
    by_ep, dailies, costs, wlog, tovs = {}, [], [], {}, []
    for ep, days in eps.items():
        R = pd.DataFrame({p: res[p]["daily"] for p in parts}).reindex(days).fillna(0.0)
        Cc = pd.DataFrame({p: res[p]["cost"] for p in parts}).reindex(days).fillna(0.0)
        ms = set(days[ML.month_starts(days)])
        v, r_out, c_out, extra = None, [], [], 0.0
        for d in days:
            if d in ms:
                w = np.full(len(parts), 1.0 / len(parts))
                if mode == "oos_sharpe":
                    past = [res[p]["daily"][res[p]["daily"].index < d].tail(win) for p in parts]
                    if all(len(x) >= min_obs for x in past):
                        sr = np.array([max(0.0, MA.perf(x, rf)["sharpe"]) for x in past])
                        w = sr / sr.sum() if sr.sum() > 0 else w
                wlog[str(d.date())] = dict(zip(parts, np.round(w, 4).tolist()))
                tot = 1.0 if v is None else v.sum()
                drift = w if v is None else v / tot
                t_cost = 0.0 if v is None else bps / 1e4 * 0.5 * np.abs(w - drift).sum()
                extra += 0.0 if v is None else 0.5 * np.abs(w - drift).sum()
                v = w * tot * (1 - t_cost)
            else:
                t_cost = 0.0
            prev = v.sum() / (1 - t_cost) if t_cost else v.sum()
            wt = v / v.sum()
            v = v * (1 + R.loc[d].values)
            r_out.append(v.sum() / prev - 1)
            c_out.append(float(wt @ Cc.loc[d].values) + t_cost)
        r = pd.Series(r_out, index=days)
        by_ep[ep] = MA.perf(r)
        dailies.append(r)
        costs.append(pd.Series(c_out, index=days))
        tovs.append(extra / len(days))
    tov = float(np.mean([res[p]["turnover"] for p in parts]) + np.mean(tovs))
    return {"by_episode": by_ep, "daily": pd.concat(dailies).sort_index(),
            "cost": pd.concat(costs).sort_index(), "turnover": tov,
            "n_trades": sum(res[p]["n_trades"] for p in parts), "weights": wlog}


def score_books(spec: dict, core: dict, tg: dict, cands: list[dict], eps: dict) -> dict:
    res = {}
    for c in cands:
        log(c["name"])
        if c["kind"] == "mix":
            res[c["name"]] = P12.mix_result(res, c["parts"], eps)
        elif c["kind"] == "adaptive":
            a = spec["adaptive"]
            res[c["name"]] = adaptive_result(res, a["parts"], eps, core["rf"], c["mode"], a["win"],
                                             a["min_obs"], a["transfer_bps"])
        else:
            res[c["name"]] = P12.run_book(spec, core, tg[c["name"]], eps)
    return res


def extra_metrics(spec: dict, res: dict, summ: dict, refs: dict[str, pd.Series]) -> None:
    """Cost-stress CAGR, correlations to SPY / QV50p, yearly totals."""
    k = spec["cost_stress"]
    for name, r in res.items():
        m = summ[name]
        if "cost" in r:
            stressed = r["daily"] - (k - 1) * r["cost"].reindex(r["daily"].index).fillna(0.0)
            m["cagr_cost_x2"] = MA.perf(stressed)["ar"]
            m["gross_cagr"] = MA.perf(r["daily"] + r["cost"].reindex(r["daily"].index).fillna(0.0))["ar"]
        for ref, d in refs.items():
            m[f"corr_{ref}"] = float(pd.concat([r["daily"], d], axis=1).dropna().corr().iloc[0, 1])
        m["n_trades"] = r.get("n_trades")


# ---------------------------------------------------------------------------
# trial accounting


def prior_trials(exclude_stages: tuple[str, ...]) -> int:
    rows = P12._rows()
    return max([int(r.get("n_trials") or 0) for r in rows
                if not (r.get("spec") == SPEC_TAG and r.get("stage") in exclude_stages)] or [0])


def write_log(rows: list[dict], stage: str) -> None:
    keep = [r for r in P12._rows() if not (r.get("spec") == SPEC_TAG and r.get("stage") == stage)]
    lines = [r["_raw"] if "_raw" in r else json.dumps(r, default=str) for r in keep]
    LOG_PATH.write_text("\n".join(lines + [json.dumps(r, default=str) for r in rows]) + "\n")


def log_rows(stage: str, summ: dict, names: list[str], n: int) -> list[dict]:
    ts = dt.datetime.now().isoformat()
    return [{"ts": ts, "market": "us", "git_sha": P12.git_sha(), "spec": SPEC_TAG, "stage": stage,
             "candidate": f"phase14:{k}", "re_viewed_holdout": stage == "dev",
             **{kk: summ[k][kk] for kk in ("ar", "sharpe", "mdd", "n_days")},
             "dsr": summ[k]["dsr"], "n_trials": n} for k in names]


def summarise_all(spec: dict, core: dict, res: dict, names: list[str], n: int | None) -> dict:
    sets = P12.frozen_sharpes(core["spy_r"])
    ff = pd.read_csv(REPO / spec["factors"]["out"], index_col=0, parse_dates=True)
    lags = spec["factors"]["nw_lags"]
    return {k: P12.summarise(k, res[k], core, ff, lags, n if k in names else None,
                             sets if k in names else None) for k in res}


# ---------------------------------------------------------------------------
# check / dev


def prepare(spec: dict, universe: str = "main") -> dict:
    core = build_core(spec, universe)
    assert core["days"][-1] <= pd.Timestamp(spec["sample_end"])
    guard = cap_guard(core)
    C = Comps(spec, core)
    cands = spec["candidates"]
    tg = book_targets(spec, core, C, cands)
    sleeves = [c["name"] for c in cands if c["kind"] == "sleeve"]
    P12.check_picks(tg, sleeves, core["win"])
    eps = P10.dev_episodes(core["days"], spec["dev_start_year"])
    m = core["member"].loc[[d for ds in eps.values() for d in ds]]
    cover = {k: float(v.loc[m.index].where(m).notna().sum().sum() / m.sum().sum()) for k, v in C.f.items()}
    return {"core": core, "C": C, "tg": tg, "eps": eps,
            "diag": {"cap_guard": guard, "feature_coverage_of_member_days": cover,
                     "members_per_day": float(m.sum(axis=1).mean())}}


def cmd_check(spec: dict) -> dict:
    """Builds every composite and target and asserts PIT picks. Computes
    no book returns and no ICs, so it is not a trial."""
    p = prepare(spec)
    out = {"stage": "phase14_check", "git_sha": P12.git_sha(), "episodes": list(p["eps"]),
           "diagnostics": p["diag"], "ml": p["C"].ml_info}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "check.json").write_text(json.dumps(out, indent=1, default=str))
    log(f"check ok: {json.dumps(p['diag'], default=str)[:2000]}")
    return out


def reproduction(spec: dict, summ: dict) -> dict:
    cfg = spec["reproduce"]
    old = json.loads((REPO / cfg["file"]).read_text())["summary"]
    diff = {k: max(abs(summ[k]["by_episode"][y]["total"] - old[k]["by_episode"][y]["total"])
                   for y in old[k]["by_episode"]) for k in cfg["books"]}
    return {"max_abs_yearly_total_diff": diff, "ok": all(v <= cfg["tol"] for v in diff.values())}


def wf_metrics(res: dict, years: list[str], wf_daily: pd.Series, rf, spy_r) -> dict:
    d = {k: P13.years_of(r["daily"], years) for k, r in res.items()}
    d[WF] = wf_daily
    return {k: AT.risk_metrics(v, rf, spy_r) for k, v in d.items() if len(v)}


def cmd_dev(spec: dict) -> dict:
    if DEV_OUT.exists():
        sys.exit(f"{DEV_OUT} exists — phase 14 scores its main record ONCE (predeclared)")
    t0 = time.time()
    p = prepare(spec)
    core, tg, eps, C = p["core"], p["tg"], p["eps"], p["C"]
    cands = spec["candidates"]
    res = score_books(spec, core, tg, cands, eps)
    pres = P11.score_proxies(spec, core, eps)
    prior = prior_trials(("dev", "sealed", "llm"))
    assert prior == spec["prior_trials"], f"log total {prior} != spec {spec['prior_trials']}"
    names = [c["name"] for c in cands]
    n_win = sum(len(res[k]["by_episode"]) for k in names)
    n = prior + n_win
    summ = summarise_all(spec, core, {**res, **pres}, names, n)
    extra_metrics(spec, {**res, **pres}, summ, {"A_spy": res["A_spy"]["daily"], "QV50p": res["QV50p"]["daily"]})
    pool = [c["name"] for c in cands if not c.get("ref")]
    years = list(eps)
    wf = P13.nested_wf(res, pool, years, core["rf"], spec["nested_wf"])
    wfc = wf_metrics({**res, **pres}, wf["test_years"], wf["daily"], core["rf"], core["spy_r"])
    Y = ML.fwd_open_label(core["open"], core["member"], spec["ml"]["horizon"]).values
    ic = {k: pd.Series(ML.rank_ic(C.get(k).values, Y, core["member"].values), index=core["days"])
          for k in ("lin", "gbm", "ens", "qvp")}
    ic_y = {k: {str(y): float(v[v.index.year == int(y)].mean()) for y in years} for k, v in ic.items()}
    ic_y["gbmd_5d"] = {str(y): float(np.nanmean(ML.rank_ic(
        C.get("gbmd").values, ML.fwd_open_label(core["open"], core["member"], 5).values,
        core["member"].values)[core["days"].year == int(y)])) for y in years}
    write_log(log_rows("dev", summ, names, n), "dev")
    pd.DataFrame({**{k: r["daily"] for k, r in {**res, **pres}.items()}, WF: wf["daily"]}) \
        .to_csv(DEV_DAILY, float_format="%.10g")
    out = {"stage": "phase14_dev", "git_sha": P12.git_sha(), "ts": dt.datetime.now().isoformat(),
           "run": os.environ.get("GITHUB_RUN_ID", "local"),
           "window": [str(eps[years[0]][0].date()), str(core["days"][-1].date())], "episodes": years,
           "prior_trials": prior, "n_windows": n_win, "n_trials": n,
           "reproduction": reproduction(spec, summ), "summary": summ,
           "nested_wf": {k: v for k, v in wf.items() if k != "daily"}, "wf_compare": wfc,
           "rank_ic_by_year": ic_y, "ml": C.ml_info,
           "adaptive_weights": res["AD_OOS"]["weights"], "diagnostics": p["diag"],
           "runtime_s": round(time.time() - t0, 1)}
    DEV_OUT.write_text(json.dumps(out, indent=1, default=str))
    log(f"n_trials = {prior} + {n_win} = {n}; final pick {wf['final_pick']}; "
        f"reproduction {out['reproduction']}; wrote {DEV_OUT} ({out['runtime_s']}s)")
    return out


# ---------------------------------------------------------------------------
# sealed record + promotion


def pick_recipe(spec: dict, final: str) -> dict:
    c = next(x for x in spec["candidates"] if x["name"] == final)
    if c["kind"] != "sleeve":
        c = next(x for x in spec["candidates"] if x["name"] == spec["nested_wf"]["fallback"])
    return {"comp": c["comp"], "keep": c.get("keep"), "from": c["name"]}


def sealed_books(spec: dict, recipe: dict) -> tuple[list[dict], dict[str, str]]:
    """(the sealed list with `pick` resolved, {universe: the book holding
    the pick recipe}). A recipe already in the list for the same universe
    is scored once (the duplicate is dropped)."""
    out, seen, picks = [], {}, {}
    for b in spec["sealed"]["books"]:
        comp, keep = (recipe["comp"], recipe["keep"]) if b["comp"] == "pick" else (b["comp"], None)
        key = (b["universe"], comp, keep)
        if key not in seen:
            seen[key] = b["name"]
            out.append({"name": b["name"], "kind": "sleeve", "universe": b["universe"], "comp": comp,
                        "keep": keep, "n": 20, "core": 0.5})
        if b["comp"] == "pick":
            picks[b["universe"]] = seen[key]
    return out, picks


def beats(a: dict, bs: list[dict]) -> bool:
    return all(a["sharpe"] > b["sharpe"] and a["ar"] > b["ar"] for b in bs)


def promotion(spec: dict, dev: dict, sealed: dict, n_final: int) -> dict:
    """The predeclared rule, at the final n (see the spec's `promotion`)."""
    cfg, base, tol = spec["promotion"], spec["nested_wf"]["fallback"], spec["promotion"]["mdd_tol"]
    S, W, final = dev["summary"], dev["wf_compare"], dev["nested_wf"]["final_pick"]
    M, MW = sealed["summary"], sealed["wf_years"]
    bar = max(cfg["min_dsr_floor"], S[base]["dsr_final"]["DSR"])
    out = {"final_pick": final, "baseline": base, "n_trials_final": n_final, "dsr_bar": bar}
    if final == base:
        out.update({"promoted": None, "reason": f"the final pick is {base} itself"})
    else:
        p, x = W[WF], S[final]
        chk = {"wf_beats_qv50p_and_spy": beats(p, [W[base], W["A_spy"]]),
               "wf_mdd_ok": p["mdd"] >= W[base]["mdd"] - tol,
               "full_beats_qv50p_and_spy": beats(x, [S[base], S["A_spy"]]),
               "full_mdd_ok": x["mdd"] >= S[base]["mdd"] - tol,
               "full_dsr_gt_bar": x["dsr_final"]["DSR"] > bar}
        lever = ("LIN50" if final in cfg["ml_books"] else "EQB" if final == "AD_OOS"
                 else base if final == "HY_VETO50" else None)
        if lever:
            chk[f"beats_{lever}_wf_and_full"] = beats(W[final], [W[lever]]) and beats(x, [S[lever]])
        if sealed["recipe"]["from"] == final:
            chk["sealed_mid_confirms"] = beats(M[sealed["picks"]["mid"]], [M["MID_QV50"], M["X_IJH"]])
        out.update({"checks": chk, "promoted": final if all(chk.values()) else None})
    k = sealed["picks"]["s900"]
    b, bw = M[k], MW[k]
    bchk = {"full_beats_qv50p_and_spy": beats(b, [S[base], S["A_spy"]]),
            "wf_years_beat_qv50p_and_spy": beats(bw, [W[base], W["A_spy"]]),
            "mdd_ok": b["mdd"] >= S[base]["mdd"] - tol, "dsr_gt_bar": b["dsr"]["DSR"] > bar}
    out["breadth_primary"] = {"book": k, "checks": bchk, "promoted": all(bchk.values())}
    out["validated"] = False
    return out


def write_candidate(spec: dict, name: str, body: dict) -> Path:
    CAND_DIR.mkdir(parents=True, exist_ok=True)
    p = CAND_DIR / f"{name.lower()}.yaml"
    body = json.loads(json.dumps({"strategy": name, "status": "paper_shadow_candidate", "validated": False,
                                  "live_trading": False, "source": f"configs/experiments/{SPEC_TAG}", **body},
                                 default=lambda x: x.item() if hasattr(x, "item") else str(x)))
    p.write_text("# Phase-14 candidate. NOT validated; not read by any paper/live job.\n"
                 + yaml.safe_dump(body, sort_keys=False))
    return p


def cmd_sealed(spec: dict) -> dict:
    if SEALED_OUT.exists():
        sys.exit(f"{SEALED_OUT} exists — the sealed record is scored ONCE (predeclared)")
    if not DEV_OUT.exists():
        sys.exit("run dev first: the sealed books use the main record's final pick")
    t0 = time.time()
    dev = json.loads(DEV_OUT.read_text())
    recipe = pick_recipe(spec, dev["nested_wf"]["final_pick"])
    books, picks = sealed_books(spec, recipe)
    res, info = {}, {}
    for uni in ("mid", "s900"):
        bs = [b for b in books if b["universe"] == uni]
        core = build_core(spec, uni)
        guard = cap_guard(core)
        C = Comps(spec, core)
        tg = book_targets(spec, core, C, bs, core_sym=spec["sealed"]["mid_core"] if uni == "mid" else "SPY")
        csym = spec["sealed"]["mid_core"] if uni == "mid" else "SPY"
        P12.check_picks({k: {d: {s: w for s, w in b.items() if s != csym} for d, b in t.items()}
                         for k, t in tg.items()}, [b["name"] for b in bs], core["win"])
        eps = P10.dev_episodes(core["days"], spec["dev_start_year"])
        res.update(score_books(spec, core, tg, bs, eps))
        if uni == "mid":
            res.update(P11.score_proxies({**spec, "proxies": spec["sealed"]["proxies"]}, core, eps))
        m = core["member"]
        info[uni] = {"cap_guard": guard, "ml": C.ml_info, "members_per_day": float(m.sum(axis=1).mean()),
                     "feature_coverage_of_member_days":
                         {k: float(v.where(m).notna().sum().sum() / m.sum().sum()) for k, v in C.f.items()}}
        del C, tg
    prior = prior_trials(("sealed", "llm"))
    assert prior == dev["n_trials"], f"log total {prior} != dev's {dev['n_trials']}"
    names = [b["name"] for b in books]
    n = prior + sum(len(res[k]["by_episode"]) for k in names)
    dd = pd.read_csv(DEV_DAILY, index_col=0, parse_dates=True)
    summ = summarise_all(spec, core, res, names, n)
    extra_metrics(spec, res, summ, {"A_spy": core["spy_r"], "QV50p": dd["QV50p"]})
    wf_years = {k: AT.risk_metrics(P13.years_of(r["daily"], dev["nested_wf"]["test_years"]),
                                   core["rf"], core["spy_r"]) for k, r in res.items()}
    sets = P12.frozen_sharpes(core["spy_r"])
    for k, v in dev["summary"].items():           # main-record DSRs at the final n
        if v.get("dsr"):
            v["dsr_final"] = P10.dsr(dd[k].dropna(), core["rf"], n, sets[0])
    sealed = {"summary": summ, "wf_years": wf_years, "recipe": recipe, "picks": picks}
    promo = promotion(spec, dev, sealed, n)
    run_id = os.environ.get("GITHUB_RUN_ID", "local")
    if promo.get("promoted"):
        c = next(x for x in spec["candidates"] if x["name"] == promo["promoted"])
        promo["config"] = os.path.relpath(write_candidate(spec, c["name"], {
            "definition": c, "features": spec["features"], "ml": spec["ml"],
            "evidence": {"full": {k: dev["summary"][c["name"]][k] for k in ("ar", "sharpe", "mdd")},
                         "dsr_final": dev["summary"][c["name"]]["dsr_final"], "run": run_id}}), REPO)
    bp = promo["breadth_primary"]
    if bp["promoted"]:
        bp["config"] = os.path.relpath(write_candidate(spec, bp["book"], {
            "definition": next(x for x in books if x["name"] == bp["book"]), "features": spec["features"],
            "ml": spec["ml"], "evidence": {"full": {k: summ[bp["book"]][k] for k in ("ar", "sharpe", "mdd")},
                                           "dsr": summ[bp["book"]]["dsr"], "run": run_id}}), REPO)
    write_log(log_rows("sealed", summ, names, n), "sealed")
    pd.DataFrame({k: r["daily"] for k, r in res.items()}).to_csv(SEALED_DAILY, float_format="%.10g")
    out = {"stage": "phase14_sealed", "git_sha": P12.git_sha(), "ts": dt.datetime.now().isoformat(),
           "run": run_id, "recipe": recipe, "books": books, "picks": picks, "prior_trials": prior,
           "n_trials": n, "summary": summ, "wf_years": wf_years, "promotion": promo,
           "dev_dsr_final": {k: v.get("dsr_final") for k, v in dev["summary"].items() if v.get("dsr_final")},
           "universes": info, "runtime_s": round(time.time() - t0, 1)}
    SEALED_OUT.write_text(json.dumps(out, indent=1, default=str))
    log(f"n_trials = {n}; promotion {json.dumps(promo, default=str)}")
    return out


# ---------------------------------------------------------------------------
# LLM books (after the Kaggle run)


def llm_scores(spec: dict, cal: pd.DatetimeIndex) -> pd.DataFrame:
    s = pd.read_csv(LLM_DIR / "scores.csv")
    s["day0"] = X.announcement_day(s["accepted"], cal)
    return s.dropna(subset=["day0", "score"])


def llm_comps(spec: dict, core: dict, sc: pd.DataFrame, qvp: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(agent composite, veto composite). A filing's score is usable from
    its announcement day's close (the sim fills at the next open)."""
    days, m, cfg = core["days"], core["member"], spec["llm"]
    agent = pd.DataFrame(np.nan, index=days, columns=m.columns)
    bad = pd.DataFrame(False, index=days, columns=m.columns)
    pos = days.get_indexer(pd.DatetimeIndex(sc["day0"]))
    for i, s, v in zip(pos, sc["symbol"], sc["score"]):
        if i < 0 or s not in agent.columns:
            continue
        j = agent.columns.get_loc(s)
        seg = agent.iloc[i:i + cfg["agent"]["recent"], j]
        agent.iloc[i:i + cfg["agent"]["recent"], j] = np.fmax(seg.values, v) if v > 0 else seg.values
        if v <= cfg["veto"]["score"]:
            bad.iloc[i:i + cfg["veto"]["days"], j] = True
    return ML.member_rank(agent.where(agent > 0), m), qvp.where(~bad)


def cmd_llm(spec: dict) -> dict:
    if LLM_OUT.exists():
        sys.exit(f"{LLM_OUT} exists — the LLM books are scored ONCE (predeclared)")
    if not (LLM_DIR / "scores.csv").exists():
        sys.exit("results/phase14/llm/scores.csv missing — run notebooks/phase14_llm_kaggle.ipynb first")
    core = build_core(spec, "main")
    C = Comps(spec, core)
    sc = llm_scores(spec, core["feed"]["cal"])
    agent, veto = llm_comps(spec, core, sc, C.get("qvp"))
    a, b = (pd.Timestamp(x) for x in spec["llm"]["window"])
    days = core["days"][(core["days"] >= a) & (core["days"] <= b)]
    eps = {str(y): days[days.year == y] for y in sorted(set(days.year))}
    close, cap = core["feed"]["close"], spec["max_stock_weight"]
    tg = {"A_spy": P11.hold_targets({"SPY": 1.0}, days),
          "QV50p": P12.sleeve_book(C.get("qvp"), close, days, 20, cap),
          "LLM_AGENT50": P12.sleeve_book(agent, close, days, spec["llm"]["agent"]["n"], cap),
          "HY_LLMVETO": P12.sleeve_book(veto, close, days, 20, cap)}
    P12.check_picks(tg, ["QV50p", "LLM_AGENT50", "HY_LLMVETO"], core["win"])
    res = {k: P12.run_book(spec, core, t, eps) for k, t in tg.items()}
    prior = prior_trials(("llm",))
    names = list(res)
    n = prior + sum(len(res[k]["by_episode"]) for k in names)
    summ = summarise_all(spec, core, res, names, n)
    extra_metrics(spec, res, summ, {"A_spy": res["A_spy"]["daily"], "QV50p": res["QV50p"]["daily"]})
    last = days[-1]
    picks = [{"symbol": s, "rank": float(agent.at[last, s]),
              "reason": sc[sc["symbol"] == s].sort_values("day0")["reason"].iloc[-1]}
             for s in agent.loc[last].dropna().sort_values(ascending=False).index[:20]]
    write_log(log_rows("llm", summ, names, n), "llm")
    out = {"stage": "phase14_llm", "git_sha": P12.git_sha(), "window": [str(days[0].date()), str(last.date())],
           "n_scored_filings": int(len(sc)), "prior_trials": prior, "n_trials": n, "summary": summ,
           "agent_picks_last_day": picks, "run": os.environ.get("GITHUB_RUN_ID", "local")}
    LLM_OUT.write_text(json.dumps(out, indent=1, default=str))
    log(f"llm: n_trials {n}; {json.dumps({k: (summ[k]['ar'], summ[k]['sharpe']) for k in names})}")
    return out


# ---------------------------------------------------------------------------
# report


def _p(x, f="{:+.1%}"):
    return P12._p(x, f)


def _row(k: str, m: dict, w: dict | None) -> str:
    f = m["ff"]
    w = w or {}
    return (f"| {k} | {_p(m['ar'])} | {_p(m['sharpe'], '{:.2f}')} | {_p(m['sortino'], '{:.2f}')} "
            f"| {_p(m['mdd'])} | {_p(m.get('turnover'), '{:.3f}')} | {_p(m.get('cost_paid_ann'), '{:.2%}')} "
            f"| {_p(m.get('cagr_cost_x2'))} | {_p(f['alpha_ann'])} ({f['t_alpha']:+.1f}) "
            f"| {_p((m.get('dsr') or {}).get('DSR'), '{:.2f}')} | {_p(m.get('corr_A_spy'), '{:.2f}')} "
            f"| {_p(m.get('corr_QV50p'), '{:.2f}')} | {_p(w.get('ar'))} | {_p(w.get('sharpe'), '{:.2f}')} "
            f"| {_p(w.get('mdd'))} |")


HEAD = ["| book | CAGR | Sharpe | Sortino | MDD | turnover/day | cost/yr | CAGR @2x cost | FF5+MOM alpha (t) "
        "| DSR | ρ SPY | ρ QV50p | WF yrs CAGR | WF yrs Sharpe | WF yrs MDD |", "|---" * 15 + "|"]


def cmd_report() -> str:
    L = []
    if DEV_OUT.exists():
        d = json.loads(DEV_OUT.read_text())
        S, W = d["summary"], d["wf_compare"]
        books = [k for k in S if not k.startswith("X_")]
        L += [f"## Main record ({d['window'][0]} .. {d['window'][1]}, n_trials = {d['n_trials']})", ""] + HEAD
        L += [_row(k, S[k], W.get(k)) for k in S]
        w = W[WF]
        L += [f"| **{WF}** | | | | | | | | | | | | {_p(w['ar'])} | {_p(w['sharpe'], '{:.2f}')} | {_p(w['mdd'])} |",
              "", "### Per-year total return", "", "| year | " + " | ".join(books) + " |",
              "|---" * (len(books) + 1) + "|"]
        L += [f"| {y} | " + " | ".join(_p(S[k]["by_episode"][y]["total"]) for k in books) + " |"
              for y in d["episodes"]]
        L += ["", "### Nested walk-forward", "", "| test year | trained on | pick | test return | test Sharpe |",
              "|---|---|---|---|---|"]
        L += [f"| {f['test']} | {f['train'][0]}-{f['train'][1]} | {f['pick']} | {_p(f['test_perf']['total'])} "
              f"| {f['test_perf']['sharpe']:.2f} |" for f in d["nested_wf"]["folds"]]
        L += ["", f"Final pick: **{d['nested_wf']['final_pick']}**", "",
              "### Mean daily rank IC by year (21-day label; gbmd_5d: 5-day label)", "",
              "| year | " + " | ".join(d["rank_ic_by_year"]) + " |", "|---" * (len(d["rank_ic_by_year"]) + 1) + "|"]
        L += [f"| {y} | " + " | ".join(f"{d['rank_ic_by_year'][k][y]:+.3f}" for k in d["rank_ic_by_year"]) + " |"
              for y in d["episodes"]]
        L += ["", f"Reproduction of phase 13: {d['reproduction']}", "",
              "```", json.dumps({"ml": d["ml"], "diagnostics": d["diagnostics"]}, indent=1, default=str)[:6000],
              "```"]
    if SEALED_OUT.exists():
        s = json.loads(SEALED_OUT.read_text())
        L += ["", f"## Sealed midcap record (n_trials = {s['n_trials']}; recipe {s['recipe']})", ""] + HEAD
        L += [_row(k, m, s["wf_years"].get(k)) for k, m in s["summary"].items()]
        bks = list(s["summary"])
        L += ["", "| year | " + " | ".join(bks) + " |", "|---" * (len(bks) + 1) + "|"]
        L += [f"| {y} | " + " | ".join(_p(s["summary"][k]["by_episode"].get(y, {}).get("total")) for k in bks)
              + " |" for y in next(iter(s["summary"].values()))["by_episode"]]
        L += ["", "### Promotion (final n)", "", "```", json.dumps(s["promotion"], indent=1, default=str), "```",
              "", "```", json.dumps(s["universes"], indent=1, default=str)[:6000], "```"]
    if LLM_OUT.exists():
        s = json.loads(LLM_OUT.read_text())
        L += ["", f"## LLM 8-K books ({s['window'][0]} .. {s['window'][1]}, n_trials = {s['n_trials']})", ""] + HEAD
        L += [_row(k, m, None) for k, m in s["summary"].items()]
    txt = "\n".join(L) + "\n"
    TABLES.write_text(txt)
    print(txt)
    return txt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["universe", "etf", "sec", "check", "dev", "sealed", "llm", "report"])
    args = ap.parse_args()
    if args.cmd == "report":
        cmd_report()
        return
    spec = load_spec()
    {"universe": cmd_universe, "etf": cmd_etf, "sec": cmd_sec, "check": cmd_check, "dev": cmd_dev,
     "sealed": cmd_sealed, "llm": cmd_llm}[args.cmd](spec)


if __name__ == "__main__":
    main()
