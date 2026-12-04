#!/usr/bin/env python3
"""Phase 19 — niche edges: under-covered small / micro-cap events,
structural flows, a fair benchmark of the field, and the forward clock.

    uv run python scripts/phase19_us.py sec            # SEC: Form 4 sets, submissions (8-K items, 10-K list), shares
    uv run python scripts/phase19_us.py bars           # Alpaca SIP daily bars per issuer spell + ETFs (paper data keys)
    uv run python scripts/phase19_us.py text --shard 0 # 10-K documents of ever-eligible issuers -> similarity, going concern
    uv run python scripts/phase19_us.py check          # universe, events, costs, PIT checks — no returns
    uv run python scripts/phase19_us.py dev            # 2017-2023, every book, ONCE
    uv run python scripts/phase19_us.py holdout        # 2024-2026 + the stream-3 benchmark table, ONCE
    uv run python scripts/phase19_us.py report         # markdown tables from the jsons (light)

Heavy stages run on GitHub Actions only (.github/workflows/phase19.yml).
Spec (predeclared, sha256 in docs/PHASE19_NICHE_EDGES.md):
configs/experiments/phase19_us.yaml.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from quant_research import edgar as E  # noqa: E402
from quant_research import leaderboard as LB  # noqa: E402
from quant_research import smallcap as SC  # noqa: E402
from quant_research import trendcore as TC  # noqa: E402

SPEC_PATH = REPO / "configs" / "experiments" / "phase19_us.yaml"
OUT = REPO / "results" / "phase19"
DATA = REPO / "data" / "phase19"
LOG_PATH = REPO / "results" / "holdout_log.jsonl"
SPEC_TAG = "phase19_us.yaml"
MEMB_CSV = REPO / "results" / "phase11" / "sp500_membership.csv"
ETF_BENCH = ["SPY", "IWM", "IJR", "R6040", "R200", "QV50p", "B50p"]


def log(msg: str) -> None:
    print(f"[phase19 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_spec(path: Path = SPEC_PATH) -> dict:
    raw = Path(path).read_bytes()
    return {**yaml.safe_load(raw), "_sha256": hashlib.sha256(raw).hexdigest()}


def once(path: Path) -> None:
    if path.exists():
        sys.exit(f"{path} exists — phase 19 scores each stage ONCE (predeclared)")


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=str))


def git_sha() -> str:
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"], check=False, cwd=REPO,
                          capture_output=True, text=True).stdout.strip()


# ---------------------------------------------------------------------------
# trial accounting (as phase 18)


def _rows(path: Path) -> list[dict]:
    out = []
    for ln in (path.read_text().splitlines() if path.exists() else []):
        try:
            out.append(json.loads(ln))
        except json.JSONDecodeError:
            out.append({"_raw": ln})
    return out


def n_trials(stage: str, k: int, path: Path = LOG_PATH) -> int:
    prior = max([int(r.get("n_trials") or 0) for r in _rows(path)
                 if not (r.get("spec") == SPEC_TAG and r.get("stage") == stage)] or [0])
    return prior + k


def write_log(stage: str, rows: list[dict], path: Path = LOG_PATH) -> None:
    keep = [r for r in _rows(path) if not (r.get("spec") == SPEC_TAG and r.get("stage") == stage)]
    lines = [r["_raw"] if "_raw" in r else json.dumps(r, default=str) for r in keep]
    path.write_text("\n".join(lines + [json.dumps(r, default=str) for r in rows]) + "\n")


# ---------------------------------------------------------------------------
# stage sec (no secrets, no returns)


def cmd_sec(spec: dict, ed=None, data: Path = DATA, out_dir: Path = OUT, today: pd.Timestamp | None = None,
            max_ciks: int | None = None) -> dict:
    d = spec["data"]
    ed = ed or E.Edgar(rps=d["sec_rps"])
    today = pd.Timestamp(today or pd.Timestamp.now().normalize())
    filers, buys, qs = [], [], []
    y0, q0 = d["form345_from"]
    for y, q in E.form345_quarters(y0, today.year):
        if (y, q) < (y0, q0) or pd.Timestamp(year=y, month=3 * q - 2, day=1) > today:
            continue
        t = E.fetch_form345(ed, y, q)
        if t is None:
            log(f"form345 {y}q{q}: not published")
            continue
        p = SC.form345_parts(t, d["symbol_re"], d.get("symbol_drop", ()))
        if len(p["filers"]):
            filers.append(p["filers"].drop_duplicates(["cik", "symbol", "filing_date"]))
        if len(p["buys"]):
            buys.append(p["buys"])
        qs.append(f"{y}q{q}")
        log(f"form345 {y}q{q}: {len(p['filers'])} filings, {len(p['buys'])} purchase lines")
    fl = pd.concat(filers, ignore_index=True)
    spells = SC.symbol_spells(fl)
    names = fl.sort_values("filing_date").drop_duplicates("cik", keep="last").set_index("cik")["name"]
    ciks = sorted(spells["cik"].unique())[:max_ciks]
    ek, tk, sh, iss, errs = [], [], [], [], 0
    t0 = time.time()
    for n, cik in enumerate(ciks):
        try:
            js = ed.get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json").json()
            pages = [ed.get("https://data.sec.gov/submissions/" + f["name"]).json()
                     for f in js["filings"].get("files", []) if f.get("filingTo", "9999") >= d["submissions_since"]]
            sp = SC.submission_parts(js, pages)
            ek.append(sp["eightk"][sp["eightk"]["filing_date"] >= d["submissions_since"]].assign(cik=cik))
            tk.append(sp["tenk"][sp["tenk"]["filing_date"] >= d["submissions_since"]].assign(cik=cik))
            iss.append({"cik": cik, "name": sp["name"] or names.get(cik, ""), "sic": sp["sic"]})
        except Exception as e:  # noqa: BLE001 — a missing issuer drops out, counted
            errs += 1
            iss.append({"cik": cik, "name": names.get(cik, ""), "sic": ""})
            log(f"submissions {cik}: {type(e).__name__}: {e}"[:160])
        try:
            r = ed.get(f"https://data.sec.gov/api/xbrl/companyconcept/CIK{cik:010d}/{d['shares_concept']}.json")
            sh.append(SC.concept_shares(r.json()).assign(cik=cik))
        except requests.HTTPError:
            pass                                   # 404: no dei shares (non-XBRL filer)
        except Exception as e:  # noqa: BLE001
            log(f"shares {cik}: {type(e).__name__}: {e}"[:160])
        if n % 250 == 0:
            log(f"sec: {n}/{len(ciks)} issuers, {errs} errors, {ed.requests} requests, {time.time() - t0:.0f}s")
    data.mkdir(parents=True, exist_ok=True)
    spells.to_parquet(data / "spells.parquet", index=False)
    pd.concat(buys, ignore_index=True).to_parquet(data / "buys.parquet", index=False)
    pd.DataFrame(iss).to_parquet(data / "issuers.parquet", index=False)
    cat = lambda xs, cols: pd.concat(xs, ignore_index=True) if xs else pd.DataFrame(columns=cols)  # noqa: E731
    cat(ek, ["accession", "filing_date", "accepted", "items", "cik"]).to_parquet(data / "eightk.parquet", index=False)
    cat(tk, ["form", "accession", "filing_date", "accepted", "report_date", "primary_doc", "cik"]) \
        .to_parquet(data / "tenk.parquet", index=False)
    cat(sh, ["filed", "end", "val", "form", "cik"]).astype({"val": float}).to_parquet(data / "shares.parquet", index=False)
    cov = {"form345_quarters": qs, "spells": int(len(spells)), "issuers": len(ciks), "errors": errs,
           "requests": ed.requests, "eightk": int(sum(len(x) for x in ek)), "tenk": int(sum(len(x) for x in tk)),
           "issuers_with_shares": int(sum(len(x) > 0 for x in sh)),
           "purchase_lines": int(sum(len(b) for b in buys)), "spec_sha256": spec["_sha256"]}
    write_json(out_dir / "sec_coverage.json", cov)
    log(f"sec: {json.dumps(cov)[:400]}")
    return cov


# ---------------------------------------------------------------------------
# stage bars (Alpaca paper data keys; market data only)


def frame_of(rows: list[dict], raw: list[dict] | None) -> pd.DataFrame:
    df = pd.DataFrame({"date": [b["t"][:10] for b in rows], "close": [b["c"] for b in rows],
                       "volume": [b["v"] for b in rows]})
    rm = {b["t"][:10]: b["c"] for b in (raw or [])}
    return df.assign(close_raw=df["date"].map(rm)).drop_duplicates("date")


def fetch_group(client, syms: list[str], start: str, end: str, asof: str | None, chunk: int = 80) -> dict:
    """Adjusted + raw bars for symbols sharing one `asof`. A request the API
    rejects (e.g. one malformed symbol) is split in halves until the bad
    symbol is isolated and skipped."""
    out = {}

    def get(part: list[str]) -> None:
        try:
            adj = client.bars(part, start, end, "all", asof=asof)
            raw = client.bars(part, start, end, "raw", asof=asof)
        except requests.HTTPError as e:
            if len(part) == 1:
                log(f"bars {part[0]} (asof {asof}): skipped — {e}"[:200])
                return
            h = len(part) // 2
            get(part[:h])
            get(part[h:])
            return
        for s in part:
            if adj.get(s):
                out[(s, asof)] = frame_of(adj[s], raw.get(s))

    for i in range(0, len(syms), chunk):
        get(syms[i:i + chunk])
    return out


def cmd_bars(spec: dict, client=None, data: Path = DATA, out_dir: Path = OUT, end: str | None = None) -> dict:
    d = spec["data"]
    if client is None:
        import alpaca_us_data as AU
        client = AU.Alpaca(feed="sip")
    end = end or (pd.Timestamp.now(tz="UTC").normalize() - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    spells = pd.read_parquet(data / "spells.parquet")
    plan = SC.fetch_plan(spells, pd.Timestamp(end), tuple(d["spell_pad_days"]), d["current_within_days"])
    bars = {}
    groups = list(plan.groupby(plan["asof"].fillna("")))
    for k, (asof, g) in enumerate(groups):
        bars.update(fetch_group(client, sorted(g["symbol"].unique()), d["bars_start"], end, asof or None))
        if k % 10 == 0:
            log(f"bars: group {k}/{len(groups)} (asof {asof or 'current'}), {len(bars)} series")
    P = SC.join_bars(plan, bars)
    etf = fetch_group(client, d["etfs"], d["bars_start"], end, None)
    ec = pd.DataFrame({s: f.set_index(pd.to_datetime(f["date"]))["close"] for (s, _), f in etf.items()}).sort_index()
    data.mkdir(parents=True, exist_ok=True)
    for k, v in P.items():
        v.to_parquet(data / f"{k}.parquet")
    ec.to_parquet(data / "etf_close.parquet")
    lb = SC.last_bar(P["close"]) if len(P["close"]) else pd.Series(dtype=object)
    cov = {"end": end, "plan_spells": int(len(plan)), "spells_with_bars": int(sum(1 for _ in bars)),
           "issuers_with_bars": int(P["close"].shape[1]), "days": int(P["close"].shape[0]),
           "ended_before_end": int((pd.to_datetime(lb) < pd.Timestamp(end) - pd.Timedelta(days=10)).sum()),
           "etfs": {s: [str(ec[s].first_valid_index().date()), int(ec[s].notna().sum())] for s in ec},
           "requests": int(getattr(client, "requests", 0))}
    write_json(out_dir / "bars_coverage.json", cov)
    log(f"bars: {json.dumps({k: v for k, v in cov.items() if k != 'etfs'})}")
    return cov


# ---------------------------------------------------------------------------
# panels shared by text / check / dev / holdout


def load_raw(data: Path = DATA) -> dict:
    rd = lambda n: pd.read_parquet(data / f"{n}.parquet")  # noqa: E731
    raw = {k: rd(k) for k in ("spells", "buys", "issuers", "eightk", "tenk", "shares", "close", "raw", "dv",
                              "etf_close")}
    for k in ("start", "end"):
        raw["spells"][k] = pd.to_datetime(raw["spells"][k])
    raw["buys"]["filing_date"] = pd.to_datetime(raw["buys"]["filing_date"])
    txt = sorted(data.glob("text_*.parquet"))
    raw["text"] = pd.concat([pd.read_parquet(p) for p in txt], ignore_index=True) if txt else None
    raw["memb"] = pd.read_csv(MEMB_CSV, parse_dates=["start", "end"])
    return raw


def prepare(spec: dict, raw: dict, before: str | None = None, with_text: bool = True) -> dict:
    """Panels, eligibility, costs, returns with delistings and every event
    frame. `before`: drop every day >= that date first (the dev slice)."""
    u, c = spec["universe"], spec["costs"]
    close, rw, dv = (raw[k].astype("float64") for k in ("close", "raw", "dv"))
    etf = raw["etf_close"].astype("float64")
    days = close.index.union(etf.index)
    days = days[(days >= pd.Timestamp(spec["data"]["bars_start"]))]
    if before:
        days = days[days < pd.Timestamp(before)]
    days = days[etf.reindex(days)["SPY"].notna().values]
    close, rw, dv, etf = (x.reindex(days) for x in (close, rw, dv, etf))
    dq = {}
    if spec.get("clean"):                                  # amendment 3: repair broken adjustment factors
        close, dq = SC.clean_close(close, rw, dv, spec["clean"])
    iss = raw["issuers"]
    bad = iss["sic"].astype(str).isin([str(s) for s in u["exclude_sic"]]) | \
        iss["name"].fillna("").str.upper().str.contains(u["exclude_name_re"], regex=True)
    ok = {SC.aid(x) for x in iss.loc[~bad, "cik"]} | {a for a in close.columns if int(a[1:]) not in set(iss["cik"])}
    shares = {SC.aid(k): g for k, g in raw["shares"].groupby("cik")}
    cap = SC.pit_cap(shares, SC.fill_inside(close), SC.fill_inside(rw)).where(close.ffill(limit=5).notna())
    advp = SC.adv(dv.fillna(0.0).where(close.notna()))
    sig = SC.sigma(SC.fill_inside(close))
    nb = close.notna().cumsum()
    member = SC.member_panel(raw["memb"], raw["spells"], days, close.columns)
    elig = SC.eligible(cap, SC.fill_inside(rw), advp, nb, member, ok, u)
    dele = SC.deletion_events(raw["memb"], raw["spells"], days, close)
    keep = sorted(set(elig.columns[elig.any()]) | set(dele["asset"]))
    close, rw, advp, sig, cap, elig = (x[keep] for x in (close, rw, advp, sig, cap, elig))
    ek = raw["eightk"].assign(asset=raw["eightk"]["cik"].map(SC.aid))
    ek = ek[ek["asset"].isin(keep)]
    if before:                                  # the dev slice reads no filing from the holdout either
        ek = ek[pd.to_datetime(ek["accepted"], utc=True, format="ISO8601").dt.tz_convert(None) < pd.Timestamp(before)]
    dist = ek[SC.distress_rows(ek, c["delist"])]
    distress = {a: pd.to_datetime(g["accepted"], utc=True, format="ISO8601").dt.tz_convert(None).values.astype("datetime64[D]")
                for a, g in dist.groupby("asset")}
    R, delist = SC.returns_with_delistings(close, rw, distress, c)
    eR = etf.pct_change(fill_method=None).rename(columns={"BIL": SC.CASH})
    capw = SC.cap_weight(advp, c)
    cost = SC.side_costs(advp, sig, c)
    ev = {}
    e = spec["events"]
    ins = SC.insider_events(raw["buys"], days, e["INS_BUY"]["min_value_usd"])
    ev["INS_BUY"] = ins[SC.at(elig.astype(float), ins) > 0].reset_index(drop=True)
    ev["INS_52L"] = SC.low52_filter(ev["INS_BUY"], SC.dist_high(close), days, e["INS_52L"]["quantile"],
                                    e["INS_52L"]["breakpoint_days"])
    ev["PEAD_S"] = SC.ear_events(ek, close, etf["SPY"], elig, e["PEAD_S"]["quantile"], e["PEAD_S"]["breakpoint_days"])
    text = None
    if with_text and raw.get("text") is not None and len(raw["text"]):
        text = raw["text"].assign(asset=raw["text"]["cik"].map(SC.aid))
        text = text[text["asset"].isin(keep)]
        g = SC.gc_events(text, days)
        ev["GC_GONE"] = g[SC.at(elig.astype(float), g) > 0].reset_index(drop=True)
        ev["LAZY_S"] = SC.lazy_events(text, days, elig, e["LAZY_S"]["feature"], e["LAZY_S"]["quantile"],
                                      e["LAZY_S"]["breakpoint_days"])
    else:
        ev["GC_GONE"] = ev["LAZY_S"] = pd.DataFrame(columns=["day", "asset", "rank"])
    ev["IDX_DEL"] = dele[(SC.at(capw, dele) >= c["band"])].reset_index(drop=True)
    start_i = int(np.searchsorted(days.values, np.datetime64(spec["sample"]["sim_start"]), side="left"))
    return {"days": days, "close": close, "alive": close.ffill(limit=5), "pool": elig & (capw >= c["band"]), "raw": rw, "advp": advp, "cap": cap, "elig": elig, "capw": capw,
            "cost": cost, "R": R, "eR": eR, "delist": delist, "ev": ev, "text": text, "start_i": start_i,
            "member": member, "n_issuers_all": int(raw["close"].shape[1]), "data_quality": dq}


def ever_eligible(spec: dict, raw: dict) -> list[int]:
    p = prepare(spec, raw, with_text=False)
    return sorted(int(a[1:]) for a in p["elig"].columns[p["elig"].any()])


# ---------------------------------------------------------------------------
# stage text (no secrets, no returns)


def cmd_text(spec: dict, shard: int, of: int, ed=None, data: Path = DATA, raw: dict | None = None) -> pd.DataFrame:
    t = spec["data"]["text"]
    raw = raw or load_raw(data)
    ciks = ever_eligible(spec, raw)[shard::of]
    ed = ed or E.Edgar(rps=t["rps_per_shard"])
    tenk = raw["tenk"]
    tenk = tenk[(tenk["form"].isin(t["forms"])) & (tenk["filing_date"] >= t["since"])]
    parts, errs, t0 = [], 0, time.time()
    for n, cik in enumerate(ciks):
        sub = tenk[tenk["cik"] == cik].sort_values(["report_date", "accepted"]).reset_index(drop=True)
        if sub.empty:
            continue
        stats = {}
        for i, r in sub.iterrows():
            if not isinstance(r.primary_doc, str) or not r.primary_doc:
                continue
            url = f"https://www.sec.gov/Archives/edgar/data/{cik}/{r.accession.replace('-', '')}/{r.primary_doc}"
            try:
                b = ed.get(url).content
                if len(b) <= t["max_doc_mb"] * 1e6:
                    stats[i] = SC.doc_features(b, spec["going_concern"])
            except Exception as e:  # noqa: BLE001 — one unreadable filing must not stop the pull
                errs += 1
                log(f"{cik} {r.accession}: {type(e).__name__}: {e}"[:160])
        f = SC.tenk_features(sub, stats)
        read = {sub.at[i, "accession"] for i in stats}
        part = sub[["accession", "filing_date", "accepted", "report_date"]].merge(f, on="accession")
        parts.append(part.assign(cik=cik, read=part["accession"].isin(read)))
        if n % 50 == 0:
            log(f"text shard {shard}: {n}/{len(ciks)} issuers, {sum(len(p) for p in parts)} 10-Ks, {errs} errors, "
                f"{time.time() - t0:.0f}s")
    out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if len(out):
        out = out.astype({"gc": "object", "gc_prior": "object"})
        out["gc"] = out["gc"].map(lambda x: None if x is None or (isinstance(x, float) and np.isnan(x)) else bool(x))
        out["gc_prior"] = out["gc_prior"].map(lambda x: None if x is None or (isinstance(x, float) and np.isnan(x))
                                              else bool(x))
    data.mkdir(parents=True, exist_ok=True)
    out.to_parquet(data / f"text_{shard}.parquet", index=False)
    log(f"text shard {shard}: {len(out)} 10-Ks from {len(ciks)} issuers ({errs} errors)")
    return out


# ---------------------------------------------------------------------------
# check (no returns, not a trial)


def cmd_check(spec: dict, raw: dict | None = None, out_dir: Path = OUT) -> dict:
    raw = raw or load_raw()
    p = prepare(spec, raw)
    days, elig = p["days"], p["elig"]
    yr = days.year
    hs = SC.half_spread_bps(p["advp"], spec["costs"]["hs_buckets"], spec["costs"]["hs_floor_bps"])
    hsv = hs.where(elig).stack()
    ev_years = {k: {str(y): int(n) for y, n in pd.Series(days[v["day"].values].year).value_counts().sort_index().items()}
                for k, v in p["ev"].items()}
    # PIT checks: every event is decided at a close strictly after the information it uses
    def after(ev: pd.DataFrame, intraday: bool) -> bool | None:
        if not len(ev):
            return None
        dec = days[ev["day"].values] + (pd.Timedelta(hours=16) if intraday else pd.Timedelta(0))
        return bool((dec > pd.DatetimeIndex(ev["info"])).all())
    pit = {k: after(v, k in ("GC_GONE", "LAZY_S")) for k, v in p["ev"].items()}
    text = p["text"]
    chk = {"stage": "check", "spec_sha256": spec["_sha256"], "git_sha": git_sha(),
           "days": [str(days[0].date()), str(days[-1].date())],
           "issuers_with_bars": p["n_issuers_all"], "issuers_kept": int(elig.shape[1]),
           "eligible_per_year_mean": {str(y): float(elig[yr == y].sum(axis=1).mean()) for y in sorted(set(yr))},
           "eligible_ever": int(elig.any().sum()),
           "half_spread_bps_of_eligible": {"p10": float(hsv.quantile(0.1)), "median": float(hsv.median()),
                                           "p90": float(hsv.quantile(0.9))} if len(hsv) else {},
           "cap_weight_median_eligible": float(p["capw"].where(elig).stack().median()) if elig.values.any() else None,
           "delistings": {"n": len(p["delist"]), "at_minus_30pct": int(sum(r < 0 for _, r in p["delist"].values()))},
           "events_per_year": ev_years, "events_total": {k: int(len(v)) for k, v in p["ev"].items()},
           "text": None if text is None else {
               "tenk": int(len(text)), "read": int(text["read"].sum()), "with_sim_doc": int(text["sim_doc"].notna().sum()),
               "gc_true": int((text["gc"] == True).sum()), "gc_gone": int(((text["gc_prior"] == True)  # noqa: E712
                                                                           & (text["gc"] == False)).sum())},  # noqa: E712
           "pit_decided_after_information": pit, "dev_slice_before": spec["sample"]["holdout"][0],
           "price_repair": p["data_quality"],
           "text_coverage_of_eligible": float(elig.columns[elig.any()].isin(
               [] if text is None else list(text["asset"].unique())).mean())}
    write_json(out_dir / "check.json", chk)
    log(f"check: {json.dumps(chk['events_total'])}; eligible ever {chk['eligible_ever']}")
    return chk


# ---------------------------------------------------------------------------
# books and scores


def etf_book(name: str, eR: pd.DataFrame, start_i: int) -> dict:
    pn = TC.Panel(eR)
    univ = {"eq": "SPY", "bond": "AGG"}
    rules = {"SPY": {"kind": "hold", "w": {"SPY": 1.0}}, "IWM": {"kind": "hold", "w": {"IWM": 1.0}},
             "IJR": {"kind": "hold", "w": {"IJR": 1.0}}, "R6040": {"kind": "hold", "w": {"eq": 0.6, "bond": 0.4}},
             "R200": {"kind": "sma_daily", "asset": "eq", "days": 200}}
    r = rules.get(name, {"kind": "hold", "w": {name: 1.0}})
    tg = TC.rule_targets(r, pn, univ)
    return {d: w for d, w in tg.items() if d >= eR.index[start_i]}


def simulate(p: dict, tg: dict, spec: dict, mult: float = 1.0, stock_cost: bool = True) -> dict:
    c = spec["costs"]
    names = sorted({a for w in tg.values() for a in w})
    stocks = [a for a in names if a in p["R"].columns]
    etfs = sorted((set(names) - set(stocks)) | {"SPY", SC.CASH})
    R = pd.concat([p["R"][stocks], p["eR"][etfs]], axis=1)
    ec = SC.etf_costs(etfs, c, mult if stock_cost else 0.0)
    sc = pd.concat([p["cost"][stocks] * (mult if stock_cost else 0.0),
                    pd.DataFrame({e: ec[e] for e in etfs}, index=R.index)], axis=1)
    return LB.simulate(R, tg, sc, np.zeros(R.shape[1]), (c["sell_fee_bps"] / 1e4) * (1 if stock_cost else 0),
                       c["band"], c["lag"], start=p["days"][p["start_i"]], on_missing="cash")


def book_targets(name: str, b: dict, p: dict, spec: dict, rng: np.random.Generator | None = None,
                 wf_sel: dict | None = None) -> dict:
    c, start = spec["costs"], p["start_i"]
    pool = p["pool"] if rng is not None else None
    if b["kind"] == "event":
        evs = [p["ev"][k].assign(rank=p["ev"][k]["rank"].rank(pct=True) if len(p["ev"][k]) else 0.0)
               for k in b["events"]] if len(b["events"]) > 1 else [p["ev"][b["events"][0]]]
        ev = pd.concat(evs, ignore_index=True) if evs else pd.DataFrame(columns=["day", "asset", "rank"])
        return SC.slot_targets(ev, p["alive"], p["capw"], c, start, placebo=rng, pool=pool)[0]
    if b["kind"] == "wf_event":
        ev = pd.concat([p["ev"][k].assign(type=k, rank=p["ev"][k]["rank"].rank(pct=True) if len(p["ev"][k]) else 0.0)
                        for k in b["pool"]], ignore_index=True)
        days = p["days"]
        return SC.slot_targets(ev, p["alive"], p["capw"], c, start,
                               allow=lambda i, r: r.type in wf_sel.get(days[i].year, []))[0]
    if b["kind"] == "taxloss":
        return SC.taxloss_targets(p["close"], p["elig"], p["capw"], c, b["n"], b["lookback"], start, placebo=rng)
    if b["kind"] == "rotate":
        return SC.rotation_targets(p["days"], b["window"], b["risk"], b["base"], start)
    raise ValueError(b["kind"])


def wf_sel_for(spec: dict, p: dict) -> dict:
    b = spec["books"]["WF_EV"]
    L = SC.levels(p["R"])
    spy_l = SC.levels(p["eR"][["SPY"]])["SPY"]
    return SC.wf_selection({k: p["ev"][k] for k in b["pool"]}, L, spy_l, p["cost"], spec["costs"]["hold_days"],
                           p["start_i"], b["min_years"], b["t_min"])


def all_books(spec: dict, p: dict, variants: bool = False, seeds: int | None = None) -> dict:
    """{name: sim} for every phase-19 book and the benchmarks; with variants,
    also zero-cost (gross) and 2x-cost runs and the placebo Sharpes' runs."""
    sel = wf_sel_for(spec, p)
    out = {"sims": {}, "gross": {}, "x2": {}, "placebo": {}, "wf_sel": {str(k): v for k, v in sel.items()}, "tg": {}}
    for k in ETF_BENCH[:5]:
        out["sims"][k] = simulate(p, etf_book(k, p["eR"], p["start_i"]), spec)
    for k, b in spec["books"].items():
        tg = book_targets(k, b, p, spec, wf_sel=sel)
        out["tg"][k] = tg
        out["sims"][k] = simulate(p, tg, spec)
        log(f"book {k}: {sum(1 for w in tg.values() if len(w) > 1)} target days")
        if variants:
            out["gross"][k] = simulate(p, tg, spec, stock_cost=False)
            out["x2"][k] = simulate(p, tg, spec, mult=2.0)
            if b["kind"] in ("event", "taxloss"):
                n = seeds if seeds is not None else spec["placebo"]["seeds"]
                rng = np.random.default_rng(spec["placebo"]["seed"])
                out["placebo"][k] = [simulate(p, book_targets(k, b, p, spec, rng=np.random.default_rng(rng.integers(1 << 31))),
                                              spec)["daily"] for _ in range(n)]
    return out


def score_window(sims: dict, p: dict, a: str, b: str) -> dict[str, dict]:
    cash = p["eR"][SC.CASH].fillna(0.0)
    spy = LB.window(sims["SPY"]["daily"], a, b)
    return {k: LB.score(LB.window(s["daily"], a, b), cash, spy, s["cost"], s["turnover"]) for k, s in sims.items()}


def records(a: str, b: str) -> pd.DataFrame:
    d13 = pd.read_csv(REPO / "results/phase13/dev_daily.csv", index_col=0, parse_dates=True)
    out = pd.DataFrame({"QV50p": d13["QV50p"], "B50p": d13["B50p"]})
    return out[(out.index >= a) & (out.index <= b)]


def slim(m: dict) -> dict:
    return {k: v for k, v in m.items() if k != "by_year"} | {"by_year": {y: round(x, 4) for y, x in m.get("by_year", {}).items()}}


def event_table(spec: dict, p: dict) -> dict:
    L = SC.levels(p["R"])
    spy_l = SC.levels(p["eR"][["SPY"]])["SPY"]
    out = {}
    for k, ev in p["ev"].items():
        es = SC.event_study(ev[ev["day"] >= p["start_i"]], L, spy_l, p["cost"], spec["costs"]["hold_days"])
        mu, t, n = SC.monthly_t(es, p["days"])
        g, tg, _ = SC.monthly_t(es, p["days"], "gross")
        out[k] = {"n": n, "gross_mean": g, "gross_t": tg, "net_mean": mu, "net_t": t,
                  "cost_mean": float(es["cost"].mean()) if n else None,
                  "hit_net": float((es["net"] > 0).mean()) if n else None}
    return out


def cmd_dev(spec: dict, raw: dict | None = None, out_dir: Path = OUT, log_path: Path = LOG_PATH,
            seeds: int | None = None, stage: str = "dev") -> dict:
    """stage 'dev' (as predeclared) or 'dev2' (amendment 3: the same books on
    repaired prices, counted as new trials)."""
    once(out_dir / f"{stage}.json")
    if stage == "dev2" and not spec.get("clean"):
        sys.exit("dev2 needs the amendment-3 `clean` block in the spec")
    raw = raw or load_raw()
    a, b = spec["sample"]["dev"]
    p = prepare(spec, raw, before=spec["sample"]["holdout"][0])
    n = n_trials(stage, spec["trials"][stage], log_path)
    res = all_books(spec, p, variants=True, seeds=seeds)
    names = list(spec["books"])
    m = score_window(res["sims"], p, a, b)
    rec = records(a, b)
    cash = p["eR"][SC.CASH].fillna(0.0)
    spy_d = LB.window(res["sims"]["SPY"]["daily"], a, b)
    for k in rec:
        m[k] = LB.score(rec[k].dropna(), cash, spy_d)
    srs = [m[k]["sharpe"] for k in names]
    for k in names:
        m[k]["dsr"] = LB.dsr(LB.window(res["sims"][k]["daily"], a, b), cash, n, srs)
    g = score_window({**res["gross"], "SPY": res["sims"]["SPY"]}, p, a, b)
    x2 = score_window({**res["x2"], "SPY": res["sims"]["SPY"]}, p, a, b)
    plc = {}
    for k, runs in res["placebo"].items():
        sh = [LB.score(LB.window(r, a, b), cash)["sharpe"] for r in runs]
        plc[k] = {"median": float(np.median(sh)), "p95": float(np.percentile(sh, spec["bar"]["dev"]["placebo_pct"])),
                  "n": len(sh)}
    verdict = {k: SC.judge_dev(m[k], m["SPY"], g[k], x2[k], plc.get(k, {}).get("p95"),
                               spec["books"][k].get("literature", False), spec["bar"]) for k in names}
    for k in names:
        m[k]["gross_ar"] = g[k]["ar"]
        m[k]["ir_cost2x"] = x2[k]["ir"]
    out = {"stage": stage, "git_sha": git_sha(), "price_repair": p["data_quality"], "spec_sha256": spec["_sha256"], "n_trials": n, "window": [a, b],
           "metrics": {k: slim(v) for k, v in m.items()}, "placebo": plc, "verdict": verdict,
           "wf_selection": res["wf_sel"], "events": event_table(spec, p),
           "passed_dev": sorted(k for k, v in verdict.items() if v["pass"])}
    write_json(out_dir / f"{stage}.json", out)
    pd.DataFrame({k: LB.window(s["daily"], a, b) for k, s in res["sims"].items()}).to_csv(
        out_dir / f"{stage}_daily.csv", float_format="%.10g")
    write_log(stage, LB.trial_rows(stage, SPEC_TAG, out["git_sha"], {k: m[k] for k in names}, n,
                                   prefix="phase19" if stage == "dev" else "phase19:dev2"), log_path)
    log(f"{stage}: passed {out['passed_dev'] or 'none'}; n_trials {n}")
    return out


def cmd_holdout(spec: dict, raw: dict | None = None, out_dir: Path = OUT, log_path: Path = LOG_PATH) -> dict:
    once(out_dir / "holdout.json")
    dname = "dev2" if spec.get("clean") else "dev"        # amendment 3: the holdout is judged on dev2
    if not (out_dir / f"{dname}.json").exists():
        sys.exit(f"holdout needs results/phase19/{dname}.json (run {dname} first)")
    dev = json.loads((out_dir / f"{dname}.json").read_text())
    raw = raw or load_raw()
    p = prepare(spec, raw)
    a, b = spec["sample"]["holdout"]
    b = min(pd.Timestamp(b), p["days"][-1]).strftime("%Y-%m-%d")
    nh = n_trials("holdout", spec["trials"]["holdout"], log_path)
    res = all_books(spec, p)
    names = list(spec["books"])
    m = score_window(res["sims"], p, a, b)
    cash = p["eR"][SC.CASH].fillna(0.0)
    rec = records(a, b)
    spy_d = LB.window(res["sims"]["SPY"]["daily"], a, b)
    for k in rec:
        m[k] = LB.score(rec[k].dropna(), cash, spy_d)
    hv = {k: SC.judge_holdout(m[k], m["SPY"], spec["bar"]) for k in names}
    edge = sorted(k for k in names if dev["verdict"][k]["pass"] and hv[k]["pass"])
    # stream 3: the benchmark table on one window
    ba, bb = spec["sample"]["bench"]
    bench_sims = {k: res["sims"][k] for k in names + ETF_BENCH[:5]}
    for k in spec["bench"]["holds"]:
        if k not in bench_sims and k in p["eR"]:
            bench_sims[k] = simulate(p, etf_book(k, p["eR"], p["start_i"]), spec)
    gem = TC.rule_targets(spec["bench"]["gem"], TC.Panel(p["eR"]), {})
    bench_sims["GEM"] = simulate(p, {d: w for d, w in gem.items() if d >= p["days"][p["start_i"]]}, spec)
    bm = score_window(bench_sims, p, ba, bb)
    r18 = pd.read_csv(REPO / spec["bench"]["records18"], index_col=0, parse_dates=True)
    spy_b = LB.window(bench_sims["SPY"]["daily"], ba, bb)
    for k in spec["bench"]["from18"]:
        if k in r18:
            bm[f"{k} (p18)"] = LB.score(LB.window(r18[k].dropna(), ba, bb), cash, spy_b)
    nb = n_trials("bench", spec["trials"]["bench"], log_path)
    nb = max(nb, nh + spec["trials"]["bench"])
    out = {"stage": "holdout", "git_sha": git_sha(), "spec_sha256": spec["_sha256"], "n_trials": nb,
           "window": [a, b], "metrics": {k: slim(v) for k, v in m.items()}, "verdict": hv, "edge": edge,
           "dev_passed": dev["passed_dev"], "judged_on": dname, "wf_selection": res["wf_sel"],
           "price_repair": p["data_quality"], "taxloss_diag": taxloss_diag(p, res["tg"]["TAXLOSS"]),
           "bench": {"window": [ba, bb], "metrics": {k: slim(v) for k, v in bm.items()}},
           "events": event_table(spec, p)}
    write_json(out_dir / "holdout.json", out)
    pd.DataFrame({k: LB.window(s["daily"], a, b) for k, s in res["sims"].items()}).to_csv(
        out_dir / "holdout_daily.csv", float_format="%.10g")
    pd.DataFrame({k: LB.window(s["daily"], ba, bb) for k, s in bench_sims.items()}).to_csv(
        out_dir / "bench_daily.csv", float_format="%.10g")
    write_json(out_dir / "leaderboard.json", leaderboard(out))
    sha = out["git_sha"]
    rows = LB.trial_rows("holdout", SPEC_TAG, sha, {k: m[k] for k in names}, nh, prefix="phase19")
    rows += LB.trial_rows("bench", SPEC_TAG, sha, {k: bm[k] for k in names + ["GEM"]}, nb, prefix="phase19:bench")
    write_log("holdout", [r for r in rows if r["stage"] == "holdout"], log_path)
    write_log("bench", [r for r in rows if r["stage"] == "bench"], log_path)
    log(f"holdout: edge {edge or 'none'}; n_trials {nb}")
    return out


def taxloss_diag(p: dict, tg: dict) -> dict:
    """Diagnostic only (no trial): per December pick, the window return from
    the trade close to the exit close, its largest one-day return, price,
    ADV and cap at the decision — to see what drives TAXLOSS."""
    days, R = p["days"], p["R"]
    L = SC.levels(R)
    spy = SC.levels(p["eR"][["SPY", "IWM"]])
    dec = [d for d, w in tg.items() if len(w) > 1]
    out = {}
    for d in dec:
        i = days.get_loc(d)
        nxt = [x for x in tg if x > d]
        j = min(days.get_loc(nxt[0]) + 1, len(days) - 1) if nxt else len(days) - 1
        rows = []
        for a, w in tg[d].items():
            if a not in R:
                continue
            win = R[a].iloc[i + 2:j + 1]
            rows.append({"asset": a, "w": round(w, 4), "ret": float(L[a].iloc[j] / L[a].iloc[i + 1] - 1),
                         "max_day": float(win.max()) if win.notna().any() else None,
                         "raw": float(p["raw"][a].ffill().iloc[i]), "adv": float(p["advp"][a].iloc[i]),
                         "cap": float(p["cap"][a].iloc[i])})
        rows.sort(key=lambda r: -r["ret"])
        bk = sum(r["w"] * r["ret"] for r in rows)
        out[str(d.date())] = {"exit": str(days[j].date()), "picks": len(rows),
                              "book_stock_part": bk, "mean_pick": float(np.mean([r["ret"] for r in rows])) if rows else None,
                              "median_pick": float(np.median([r["ret"] for r in rows])) if rows else None,
                              "spy": float(spy["SPY"].iloc[j] / spy["SPY"].iloc[i + 1] - 1),
                              "iwm": float(spy["IWM"].iloc[j] / spy["IWM"].iloc[i + 1] - 1),
                              "top5": rows[:5], "bottom3": rows[-3:]}
    return out


def leaderboard(h: dict) -> dict:
    """The stream-3 table for the read-only API (after costs, unvalidated)."""
    rows = []
    for k, v in h["bench"]["metrics"].items():
        rows.append({"book": k, "cagr": v.get("ar"), "sharpe": v.get("sharpe"), "max_drawdown": v.get("mdd"),
                     "ir_vs_spy": v.get("ir"), "vol": v.get("vol"), "cost_per_year": v.get("cost_ann")})
    rows.sort(key=lambda r: -(r["sharpe"] if r["sharpe"] is not None else -9))
    return {"window": h["bench"]["window"], "n_trials": h["n_trials"], "basis": "after costs, one harness, same dates",
            "rows": rows}


# ---------------------------------------------------------------------------
# report


def _p(x, f="{:+.1%}"):
    return "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f.format(x)


def table(m: dict, keys: list[str], extra: bool = False) -> list[str]:
    hdr = "| book | CAGR | vol | Sharpe | max DD | IR vs SPY | cost / yr |" + (" DSR | gross CAGR | IR 2x cost |" if extra else "")
    out = [hdr, "|" + "---|" * (hdr.count("|") - 1)]
    for k in keys:
        if k not in m:
            continue
        v = m[k]
        row = f"| {k} | {_p(v.get('ar'))} | {_p(v.get('vol'), '{:.1%}')} | {_p(v.get('sharpe'), '{:.2f}')} | " \
              f"{_p(v.get('mdd'))} | {_p(v.get('ir'), '{:+.2f}')} | {_p(v.get('cost_ann'), '{:.2%}')} |"
        if extra:
            row += f" {_p((v.get('dsr') or {}).get('DSR'), '{:.2f}')} | {_p(v.get('gross_ar'))} | " \
                   f"{_p(v.get('ir_cost2x'), '{:+.2f}')} |"
        out.append(row)
    return out


def cmd_report(spec: dict, out_dir: Path = OUT) -> str:
    lines = []
    names = list(spec["books"])
    yes = lambda x: x is True or x == "True"  # noqa: E731 — dev.json (v1) stored numpy bools as strings
    for stage in ("dev", "dev2"):
        if not (out_dir / f"{stage}.json").exists():
            continue
        d = json.loads((out_dir / f"{stage}.json").read_text())
        lines += [f"## {stage} {d['window'][0]} .. {d['window'][1]} (n = {d['n_trials']})", ""]
        lines += table(d["metrics"], ETF_BENCH + names, extra=False)
        cols = ["ir", "mdd", "deflated", "haircut", "cost2x", "placebo", "pass", "dsr_095"]
        lines += ["", "| book | " + " | ".join(cols) + " |", "|" + "---|" * (len(cols) + 1)]
        for k, v in d["verdict"].items():
            lines.append(f"| {k} | " + " | ".join("—" if c not in v else "yes" if yes(v[c]) else "no" for c in cols) + " |")
        lines += ["", "| events | n | gross 63d vs SPY | t | net | t | cost (round trip) | hit |", "|---|---|---|---|---|---|---|---|"]
        for k, v in d["events"].items():
            lines.append(f"| {k} | {v['n']} | {_p(v['gross_mean'], '{:+.2%}')} | {_p(v['gross_t'], '{:.1f}')} | "
                         f"{_p(v['net_mean'], '{:+.2%}')} | {_p(v['net_t'], '{:.1f}')} | {_p(v['cost_mean'], '{:.2%}')} | "
                         f"{_p(v['hit_net'], '{:.0%}')} |")
        lines += ["", "placebo Sharpe (median / 95th): " + ", ".join(
            f"{k} {v['median']:.2f} / {v['p95']:.2f}" for k, v in d["placebo"].items()), ""]
    if (out_dir / "holdout.json").exists():
        h = json.loads((out_dir / "holdout.json").read_text())
        lines += [f"## Holdout {h['window'][0]} .. {h['window'][1]}", ""] + table(h["metrics"], ETF_BENCH + names)
        bw = h["bench"]["window"]
        lines += ["", f"edge: {h['edge'] or 'none'}", "", f"## Benchmark {bw[0]} .. {bw[1]} (n = {h['n_trials']})", ""]
        bm = h["bench"]["metrics"]
        lines += table(bm, sorted(bm, key=lambda k: -(bm[k].get("sharpe") or -9)))
    txt = "\n".join(lines) + "\n"
    if lines:
        (out_dir / "tables.md").write_text(txt)
    print(txt)
    return txt


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["sec", "bars", "text", "check", "dev", "dev2", "holdout", "report"])
    ap.add_argument("--shard", type=int, default=0)
    a = ap.parse_args()
    spec = load_spec()
    if a.cmd == "sec":
        cmd_sec(spec)
    elif a.cmd == "bars":
        cmd_bars(spec)
    elif a.cmd == "text":
        cmd_text(spec, a.shard, spec["data"]["text"]["shards"])
    elif a.cmd == "check":
        cmd_check(spec)
    elif a.cmd in ("dev", "dev2"):
        cmd_dev(spec, stage=a.cmd)
    elif a.cmd == "holdout":
        cmd_holdout(spec)
    else:
        cmd_report(spec)


if __name__ == "__main__":
    main()
