#!/usr/bin/env python3
"""Phase 17 — slow edges: a risk-off switch, a filing reader, a day-trading test.

    uv run python scripts/phase17_us.py trend              # the risk-off switch test, ONCE
    uv run python scripts/phase17_us.py filings --shard i --of k   # 10-K/10-Q text -> features (no returns)
    uv run python scripts/phase17_us.py filings-merge      # shards -> one table + coverage (no returns)
    uv run python scripts/phase17_us.py minute             # Alpaca 1-minute bars for the day-trade test (no returns)
    uv run python scripts/phase17_us.py check              # filing coverage, PIT targets, minute coverage; no returns
    uv run python scripts/phase17_us.py fdev               # the filing-reader books + ICs, ONCE
    uv run python scripts/phase17_us.py daytrade           # the day-trading test, ONCE
    uv run python scripts/phase17_us.py report             # markdown tables from the jsons (light)

Heavy stages run on GitHub Actions only (.github/workflows/phase17.yml).
Spec (predeclared, sha256 in docs/PHASE17_SLOW_EDGES.md):
configs/experiments/phase17_us.yaml; the day-trade rules are the live ones
in configs/meta_services.yaml (quant_research.daytrade).
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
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
import phase14_us as P14  # noqa: E402
from quant_research import attribution as AT  # noqa: E402
from quant_research import daytrade as DT  # noqa: E402
from quant_research import edgar as E  # noqa: E402
from quant_research import events as ev  # noqa: E402
from quant_research import filings as FI  # noqa: E402
from quant_research import fundamentals as F  # noqa: E402
from quant_research import live as LV  # noqa: E402
from quant_research import mlrank as ML  # noqa: E402
from quant_research import multiasset as MA  # noqa: E402
from quant_research import pit  # noqa: E402

SPEC_PATH = REPO / "configs" / "experiments" / "phase17_us.yaml"
OUT = REPO / "results" / "phase17"
DATA = REPO / "data" / "phase17"
SPEC_TAG = "phase17_us.yaml"
LOG_PATH = REPO / "results" / "holdout_log.jsonl"


def log(msg: str) -> None:
    print(f"[phase17 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_yaml(path: Path) -> dict:
    raw = Path(path).read_bytes()
    return {**yaml.safe_load(raw), "_sha256": hashlib.sha256(raw).hexdigest()}


def once(path: Path) -> None:
    if path.exists():
        sys.exit(f"{path} exists — phase 17 scores each test ONCE (predeclared)")


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=str))


# ---------------------------------------------------------------------------
# trial accounting: every scored stage adds its trials to the running total


def n_trials(stage: str, k: int) -> int:
    prior = max([int(r.get("n_trials") or 0) for r in P12._rows()
                 if isinstance(r, dict) and not (r.get("spec") == SPEC_TAG and r.get("stage") == stage)] or [0])
    return prior + k


def write_log(stage: str, rows: list[dict]) -> None:
    keep = [r for r in P12._rows() if not (r.get("spec") == SPEC_TAG and r.get("stage") == stage)]
    lines = [r["_raw"] if "_raw" in r else json.dumps(r, default=str) for r in keep]
    LOG_PATH.write_text("\n".join(lines + [json.dumps(r, default=str) for r in rows]) + "\n")


def log_rows(stage: str, summ: dict, n: int) -> list[dict]:
    ts = dt.datetime.now().isoformat()
    return [{"ts": ts, "market": "us", "git_sha": P12.git_sha(), "spec": SPEC_TAG, "stage": stage,
             "candidate": f"phase17:{k}", "re_viewed_holdout": True,
             **{kk: m.get(kk) for kk in ("ar", "sharpe", "mdd", "n_days")}, "n_trials": n} for k, m in summ.items()]


def yearly(r: pd.Series) -> dict[str, float]:
    r = r.dropna()
    return {str(y): float((1 + g).prod() - 1) for y, g in r.groupby(r.index.year)}


def metrics(r: pd.Series, rf: pd.Series, bench: pd.Series | None = None) -> dict:
    m = AT.risk_metrics(r.dropna(), rf, bench)
    m["by_year"] = yearly(r)
    return m


# ---------------------------------------------------------------------------
# 1. trend / risk-off switch


def ff_market(url: str) -> pd.DataFrame:
    """Ken French daily factors -> mkt (total market return) and rf."""
    r = requests.get(url, headers={"User-Agent": pit.UA}, timeout=120)
    r.raise_for_status()
    z = zipfile.ZipFile(io.BytesIO(r.content))
    ff = AT.parse_french_csv(z.read(z.namelist()[0]).decode("latin-1"))
    return pd.DataFrame({"mkt": ff["Mkt-RF"] + ff["RF"], "rf": ff["RF"]})


def exposure(off: pd.Series, frac: float) -> pd.Series:
    """State known at close t, traded at close t+1 -> exposure on return day t+2."""
    return 1.0 - frac * off.astype(float).shift(2).fillna(0.0)


def overlay(r: pd.Series, cash: pd.Series, e: pd.Series, c_book: float, c_cash: float) -> tuple[pd.Series, pd.Series]:
    """(after-cost daily return, cost) of a book scaled to exposure e, the rest in cash."""
    e = e.reindex(r.index).ffill().fillna(1.0)
    cost = e.diff().abs().fillna(0.0) * (c_book + c_cash)
    return e * r + (1 - e) * cash.reindex(r.index).fillna(0.0) - cost, cost


def calmar(r: pd.Series) -> float:
    m = MA.perf(r)
    return m["ar"] / abs(m["mdd"]) if m["mdd"] < 0 else 0.0


def wf_months(ov: dict[int, pd.Series], years: list[int], start: str, min_years: int = 5) -> dict[int, int]:
    """Each 1 January: the L with the best Calmar of its overlay from `start`
    to the day before (ties -> 10); 10 until min_years of history exist."""
    out = {}
    for y in years:
        lo, hi = pd.Timestamp(start), pd.Timestamp(f"{y}-01-01")
        if (hi - lo).days < 365 * min_years:
            out[y] = 10
            continue
        sc = {L: calmar(s[(s.index >= lo) & (s.index < hi)]) for L, s in ov.items()}
        out[y] = sorted(sc, key=lambda L: (-round(sc[L], 12), L != 10))[0]
    return out


def by_year(offs: dict[int, pd.Series], Ls: dict[int, int]) -> pd.Series:
    idx = next(iter(offs.values())).index
    return pd.Series([bool(offs[Ls[d.year]].loc[d]) for d in idx], index=idx)


def trend_stats(e: pd.Series, cost: pd.Series, idx: pd.DatetimeIndex) -> dict:
    e = e.reindex(idx).ffill().fillna(1.0)
    return {"share_days_derisked": float((e < 1).mean()), "switches": int((e.diff().abs() > 0).sum()),
            "cost_ann": float(cost.reindex(idx).fillna(0.0).mean() * 252)}


def judge(base: dict, ovl: dict, p: dict) -> dict:
    gain, loss = ovl["mdd"] - base["mdd"], base["ar"] - ovl["ar"]
    return {"mdd_gain": gain, "cagr_loss": loss, "pass": bool(gain >= p["mdd_gain"] and loss <= p["cagr_loss"])}


def trend_inputs(spec: dict) -> dict:
    """SPY adjusted close (phase-11 dump), BIL returns, committed book records."""
    spec14 = yaml.safe_load((REPO / spec["spec14"]).read_text())
    prov = REPO / spec14["provider"]
    cal = ev.load_calendar(prov)
    spy = pd.Series(ev.load_field(prov, "SPY", cal, "close"), index=cal).replace(0, np.nan).dropna()
    etf = pd.read_parquet(REPO / spec14["etf_bars"])
    etf["datetime"] = pd.to_datetime(etf["datetime"])
    bil = etf[etf["instrument"] == "BIL"].set_index("datetime")["close"].sort_index().reindex(spy.index).ffill()
    books = {}
    for k, b in spec["trend"]["books"].items():
        d = pd.read_csv(REPO / b["file"], index_col=0, parse_dates=True)[b["col"]]
        lo, hi = spec["trend"]["book_window"]
        books[k] = d[(d.index >= lo) & (d.index <= hi)].dropna()
    return {"spy": spy, "bil_r": bil.pct_change(), "books": books}


def cmd_trend(spec: dict, inputs: dict | None = None, ff: pd.DataFrame | None = None, out_dir: Path = OUT) -> dict:
    once(out_dir / "trend.json")
    t = spec["trend"]
    ff = ff_market(t["ff_url"]) if ff is None else ff
    inputs = trend_inputs(spec) if inputs is None else inputs
    c_cash, grid = t["cash_cost_bps"] / 1e4, t["grid"]
    log(f"FF market {ff.index[0].date()} .. {ff.index[-1].date()}")
    px = (1 + ff["mkt"]).cumprod()
    offs = {L: MA.month_end_trend_off(px, ff.index, L) for L in grid}
    ov50 = {L: overlay(ff["mkt"], ff["rf"], exposure(offs[L], 0.5), c_cash, c_cash)[0] for L in grid}
    years = list(range(ff.index[0].year, max(ff.index[-1].year, inputs["spy"].index[-1].year) + 1))
    Ls = wf_months(ov50, years, t["ff_windows"]["pre_publication"][0])
    ff_off = {"T10_50": offs[10], "T10_100": offs[10],
              "TWF_50": by_year(offs, {y: Ls.get(y, 10) for y in range(ff.index[0].year, ff.index[-1].year + 1)})}
    spy_off_L = {L: MA.month_end_trend_off(inputs["spy"], inputs["spy"].index, L) for L in grid}
    spy_off = {"T10_50": spy_off_L[10], "T10_100": spy_off_L[10],
               "TWF_50": by_year(spy_off_L, {y: Ls[y] for y in range(inputs["spy"].index[0].year,
                                                                     inputs["spy"].index[-1].year + 1)})}
    summ, daily, rows, verdict = {}, {}, {}, {}
    for w, (a, b) in t["ff_windows"].items():
        idx = ff.index[(ff.index >= a) & (ff.index <= b)]
        base = metrics(ff["mkt"].loc[idx], ff["rf"])
        rows[f"FF_{w}"] = {"base": base}
        for v, c in t["variants"].items():
            e = exposure(ff_off[v], c["frac"])
            r, cost = overlay(ff["mkt"], ff["rf"], e, c_cash, c_cash)
            m = metrics(r.loc[idx], ff["rf"], ff["mkt"].loc[idx])
            m.update(trend_stats(e, cost, idx), judge=judge(base, m, t["pass"]))
            rows[f"FF_{w}"][v] = m
            summ[f"FF_{w}_{v}"] = m
            if w == "post_publication":
                daily[f"FF_{v}"] = r.loc[idx]
        if w == "post_publication":
            daily["FF_mkt"] = ff["mkt"].loc[idx]
    spy_base = inputs["books"]["SPY"]
    for k, r0 in inputs["books"].items():
        c_book = t["books"][k]["cost_bps"] / 1e4
        base = metrics(r0, inputs["bil_r"], spy_base if k != "SPY" else None)
        rows[k] = {"base": base}
        daily[k] = r0
        for v, c in t["variants"].items():
            e = exposure(spy_off[v], c["frac"])
            r, cost = overlay(r0, inputs["bil_r"], e, c_book, c_cash)
            m = metrics(r, inputs["bil_r"], spy_base)
            m.update(trend_stats(e, cost, r0.index), judge=judge(base, m, t["pass"]))
            rows[k][v] = m
            summ[f"{k}_{v}"] = m
            daily[f"{k}_{v}"] = r
    for v in t["variants"]:
        books_ok = [k for k in inputs["books"] if rows[k][v]["judge"]["pass"]]
        ff_ok = rows["FF_post_publication"][v]["judge"]["pass"]
        verdict[v] = {"ff_post_2007_pass": ff_ok, "books_pass": books_ok,
                      "adopt_default_off": bool(ff_ok and len(books_ok) >= t["pass"]["min_books"])}
    n = n_trials("trend", t["trials"])
    res = {"stage": "phase17_trend", "git_sha": P12.git_sha(), "spec_sha256": spec["_sha256"], "n_trials": n,
           "wf_months": {str(y): L for y, L in Ls.items() if y >= 2007}, "ff_span": [str(ff.index[0].date()),
                                                                                  str(ff.index[-1].date())],
           "series": rows, "verdict": verdict, "primary": "T10_50"}
    write_json(out_dir / "trend.json", res)
    pd.DataFrame(daily).to_csv(out_dir / "trend_daily.csv", float_format="%.10g")
    write_log("trend", log_rows("trend", summ, n))
    log(f"trend verdict: {json.dumps(verdict)}")
    return res


# ---------------------------------------------------------------------------
# 2. filing reader: data


def sp500_ciks(spec14: dict) -> pd.DataFrame:
    c = pd.read_csv(REPO / spec14["ciks_csv"])
    return c[c["universe"] == "sp500"][["symbol", "cik"]].dropna().astype({"cik": int})


def issuer_rows(ed, cik: int, cfg: dict) -> tuple[pd.DataFrame, int]:
    subs = E.fetch_submissions(ed, cik, since=cfg["since"])
    if subs.empty:
        return pd.DataFrame(), 0
    subs = subs[subs["form"].isin(cfg["forms"])].sort_values(["report_date", "accepted"]).reset_index(drop=True)
    stats, errors = {}, 0
    for i, r in subs.iterrows():
        url = f"https://www.sec.gov/Archives/edgar/data/{cik}/{r.accession.replace('-', '')}/{r.primary_doc}"
        try:
            raw = ed.get(url).content
            if len(raw) <= cfg["max_doc_mb"] * 1e6:
                stats[i] = FI.doc_stats(FI.html_text(raw))
        except Exception as e:  # noqa: BLE001 — one unreadable filing must not stop the pull
            errors += 1
            log(f"{cik} {r.accession}: {type(e).__name__}: {e}"[:200])
    f = FI.issuer_features(subs, stats)
    meta = subs[["accession", "form", "filing_date", "accepted", "report_date", "primary_doc"]]
    return meta.merge(f, on="accession").assign(cik=cik, read=lambda d: d.index.isin(list(stats))), errors


def cmd_filings(spec: dict, shard: int, of: int, ed=None, out_dir: Path = DATA / "filings") -> pd.DataFrame:
    cfg = spec["filings"]
    spec14 = yaml.safe_load((REPO / spec["spec14"]).read_text())
    ciks = sorted(set(sp500_ciks(spec14)["cik"]))[shard::of]
    ed = ed or E.Edgar(rps=cfg["rps_per_shard"])
    parts, errs, t0 = [], 0, time.time()
    for i, cik in enumerate(ciks):
        try:
            df, e = issuer_rows(ed, cik, cfg)
        except Exception as ex:  # noqa: BLE001 — a missing issuer drops out, counted
            log(f"submissions {cik}: {ex}"[:200])
            errs += 1
            continue
        errs += e
        parts.append(df)
        if i % 20 == 0:
            log(f"shard {shard}: {i}/{len(ciks)} issuers, {sum(len(p) for p in parts)} filings, {errs} errors, "
                f"{time.time() - t0:.0f}s")
    out = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    out_dir.mkdir(parents=True, exist_ok=True)
    out.to_parquet(out_dir / f"features_{shard}.parquet", index=False)
    log(f"shard {shard}: {len(out)} filings from {len(ciks)} issuers ({errs} errors)")
    return out


def cmd_filings_merge(spec: dict, src: Path = DATA / "filings", out_dir: Path = OUT) -> dict:
    df = pd.concat([pd.read_parquet(p) for p in sorted(src.glob("features_*.parquet"))], ignore_index=True)
    df = df.drop_duplicates("accession")
    df.to_parquet(src / "features.parquet", index=False)
    yr = pd.to_datetime(df["accepted"], utc=True).dt.year
    cov = {"filings": int(len(df)), "issuers": int(df["cik"].nunique()), "read": int(df["read"].sum()),
           "with_sim_doc": int(df["sim_doc"].notna().sum()), "with_sim_rf": int(df["sim_rf"].notna().sum()),
           "by_form_year": {f"{f} {y}": int(n) for (f, y), n in df.groupby([df["form"], yr]).size().items()},
           "sim_doc_by_year": {str(y): int(n) for y, n in df[df["sim_doc"].notna()].groupby(yr).size().items()}}
    write_json(out_dir / "filings_coverage.json", cov)
    log(f"filings: {json.dumps({k: v for k, v in cov.items() if 'year' not in k})}")
    return cov


# ---------------------------------------------------------------------------
# 2. filing reader: books


def filing_panels(spec: dict, spec14: dict, core: dict, feats: pd.DataFrame | None = None) -> dict:
    feats = pd.read_parquet(DATA / "filings" / "features.parquet") if feats is None else feats
    sym = sp500_ciks(spec14).groupby("cik")["symbol"].apply(list)
    f = feats.assign(symbol=feats["cik"].astype(int).map(sym)).explode("symbol").dropna(subset=["symbol"])
    days, cols = core["days"], core["feed"]["close"].columns
    return {k: FI.panel(f, k, days, cols, spec["filings"]["valid_days"]) for k in FI.FEATURES}


def filing_comps(spec: dict, core: dict, P: dict, qv: pd.DataFrame) -> dict:
    m, out = core["member"], {}
    for k, b in spec["filings"]["books"].items():
        if b["comp"] == "qvp":
            c = qv
            if b.get("veto"):
                c = qv.where(~(ML.member_rank(P[b["veto"]], m) <= b["q"]))
        else:
            c = ML.member_rank(P[b["comp"]], m)
        out[k] = c
    return out


def fprepare(spec: dict, core: dict | None = None, feats: pd.DataFrame | None = None) -> dict:
    spec14 = yaml.safe_load((REPO / spec["spec14"]).read_text())
    core = P14.build_core(spec14, "main") if core is None else core
    days, close = core["days"], core["feed"]["close"]
    qvp = P11.fund_panels(spec14, {"days": days, "close": close}, F.qv_features, facts=core["facts"],
                          shr=core["shr"], price=core["price"])
    qv = P11.qv_comp({"member": core["member"], "qv_parts": qvp})
    P = filing_panels(spec, spec14, core, feats)
    comps = filing_comps(spec, core, P, qv)
    tg = {k: P12.sleeve_book(comps[k], close, days, b["n"], spec14["max_stock_weight"], core_w=b["core"])
          for k, b in spec["filings"]["books"].items()}
    P12.check_picks(tg, list(tg), core["win"])
    eps = P10.dev_episodes(days, spec["filings"]["episodes_from"])
    return {"spec14": spec14, "core": core, "P": P, "tg": tg, "eps": eps}


def filing_coverage(p: dict) -> dict:
    m = p["core"]["member"].loc[[d for ds in p["eps"].values() for d in ds]]
    yr = m.index.year
    return {k: {str(y): float(p["P"][k].loc[m.index[yr == y]].where(m[yr == y]).notna().sum().sum()
                              / max(1, m[yr == y].sum().sum())) for y in sorted(set(yr))} for k in FI.FEATURES} | {
        "targets_mean_names": {k: float(np.mean([len(x) - 1 for x in v.values()])) for k, v in p["tg"].items()}}


def monthly_ic(panel: pd.DataFrame, open_: pd.DataFrame, member: pd.DataFrame, days: pd.DatetimeIndex,
               sign: int, h: int, min_names: int) -> dict:
    """Spearman IC of sign x feature at each month's last session vs the
    next h sessions' open-to-open return (entry the next open)."""
    me = days[np.r_[days[1:].to_period("M") != days[:-1].to_period("M"), False]]
    pos = days.get_indexer(me)
    O = open_.reindex(index=days)
    ics = {}
    for d, i in zip(me, pos):
        if i + 1 + h >= len(days):
            continue
        fwd = O.iloc[i + 1 + h] / O.iloc[i + 1] - 1
        x = (sign * panel.loc[d]).where(member.loc[d])
        ok = x.notna() & fwd.reindex(x.index).notna()
        if ok.sum() >= min_names:
            ics[d] = float(x[ok].rank().corr(fwd.reindex(x.index)[ok].rank()))
    s = pd.Series(list(ics.values()), index=pd.DatetimeIndex(list(ics)), dtype=float)
    t = float(s.mean() / (s.std(ddof=1) / np.sqrt(len(s)))) if len(s) > 2 and s.std(ddof=1) > 0 else None
    return {"months": int(len(s)), "mean_ic": float(s.mean()) if len(s) else None, "t": t,
            "by_year": {str(y): float(g.mean()) for y, g in s.groupby(s.index.year)}}


def cmd_check(spec: dict, p: dict | None = None, out_dir: Path = OUT) -> dict:
    """Coverage of the filing features and the minute bars, PIT-checked
    targets. Computes no returns and no ICs, so it is not a trial."""
    out = {"stage": "phase17_check", "git_sha": P12.git_sha(), "spec_sha256": spec["_sha256"]}
    if p is not None or (DATA / "filings" / "features.parquet").exists():
        p = fprepare(spec) if p is None else p
        out["filings"] = {"member_day_coverage": filing_coverage(p), "episodes": list(p["eps"])}
    mc = out_dir / "minute_coverage.json"
    if mc.exists():
        out["minute"] = json.loads(mc.read_text())["by_year"]
    write_json(out_dir / "check.json", out)
    log(f"check ok: {json.dumps(out, default=str)[:2000]}")
    return out


def cmd_fdev(spec: dict, p: dict | None = None, out_dir: Path = OUT) -> dict:
    once(out_dir / "fdev.json")
    cfg = spec["filings"]
    p = fprepare(spec) if p is None else p
    core, tg, eps, spec14 = p["core"], p["tg"], p["eps"], p["spec14"]
    res = {"QV50p": P12.run_book(spec14, core, tg["QV50p"], eps)}
    rp = cfg["reproduce"]
    old = pd.read_csv(REPO / rp["file"], index_col=0, parse_dates=True)[rp["col"]]
    new = res["QV50p"]["daily"]
    new_y, old_y = yearly(new), yearly(old)
    diff = max(abs(new_y[y] - old_y[y]) for y in new_y if y in old_y)
    if diff > rp["tol"]:
        both = pd.concat([new.rename("new"), old.dropna().rename("old")], axis=1)
        d = (both["new"] - both["old"]).abs().sort_values(ascending=False)
        log(f"yearly diffs: { {y: f'{new_y[y] - old_y.get(y, np.nan):+.2e}' for y in new_y} }")
        log(f"worst days: { {f'{k:%Y-%m-%d}': f'{v:.2e}' for k, v in d.head(8).items()} }")
        log(f"days only in one: new {list(both.index[both['old'].isna()].strftime('%Y-%m-%d'))[:10]}, "
            f"old {list(both.index[both['new'].isna()].strftime('%Y-%m-%d'))[:10]}")
        sys.exit(f"QV50p does not reproduce {rp['file']} (max |yearly total diff| {diff:.2e} > {rp['tol']}) — "
                 "stopping before any filing book is scored")
    log(f"QV50p reproduces (max |yearly diff| {diff:.1e})")
    for k in cfg["books"]:
        if k not in res:
            res[k] = P12.run_book(spec14, core, tg[k], eps)
    n = n_trials("fdev", cfg["trials"])
    summ = P14.summarise_all(spec14, core, res, list(res), n)
    days = core["days"][core["days"].isin([d for ds in eps.values() for d in ds])]
    ic = {k: monthly_ic(p["P"][k], core["open"], core["member"], days, s, cfg["ic"]["horizon"], cfg["ic"]["min_names"])
          for k, s in cfg["ic"]["signs"].items()}
    a, b, pp = summ["QV50p_LP"], summ["QV50p"], cfg["pass"]
    wins = [y for y in a["by_episode"] if a["by_episode"][y]["total"] > b["by_episode"][y]["total"]]
    verdict = {"cagr": a["ar"] > b["ar"], "sharpe": a["sharpe"] > b["sharpe"], "mdd": a["mdd"] >= b["mdd"] - pp["mdd_tol"],
               "years_won": wins, "ic_t": ic["sim_doc"]["t"]}
    verdict["pass"] = bool(verdict["cagr"] and verdict["sharpe"] and verdict["mdd"] and len(wins) >= pp["min_years"]
                           and (ic["sim_doc"]["t"] or 0) > pp["ic_t"])
    out = {"stage": "phase17_fdev", "git_sha": P12.git_sha(), "spec_sha256": spec["_sha256"], "n_trials": n,
           "reproduce_max_yearly_diff": diff, "summary": summ, "ic": ic, "verdict": verdict,
           "coverage": filing_coverage(p)}
    write_json(out_dir / "fdev.json", out)
    pd.DataFrame({k: r["daily"] for k, r in res.items()}).to_csv(out_dir / "fdev_daily.csv", float_format="%.10g")
    write_log("fdev", log_rows("fdev", {k: summ[k] for k in cfg["books"] if k != "QV50p"}, n))
    log(f"fdev verdict: {json.dumps(verdict, default=str)}")
    return out


# ---------------------------------------------------------------------------
# 3. day trading: data


def daily_dollar_volume(spec14: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    feed = P8.load_feed(REPO / spec14["provider"])
    close = feed["close"]
    vol = feed["bars"]["volume"]["volume"].unstack("instrument").reindex(index=close.index, columns=close.columns)
    member = pit.member_mask(P11.load_membership(REPO / spec14["membership_csv"]), close.index, close.columns)
    return close * vol, member


def cmd_minute(spec: dict, services: dict, fetch=None, dv=None, out_dir: Path = OUT, data: Path = DATA / "minute") -> dict:
    """Alpaca 1-minute bars (regular hours) of each year's picks, plus the
    last sessions of the year before (prior close / dollar volume)."""
    d_cfg, (a, b) = services["daytrade"], spec["daytrade"]["window"]
    spec14 = yaml.safe_load((REPO / spec["spec14"]).read_text())
    dv, member = daily_dollar_volume(spec14) if dv is None else dv
    if fetch is None:
        key, sec = os.environ["ALPACA_API_KEY"], os.environ["ALPACA_API_SECRET"]
        fetch = lambda s, t0, t1: LV.alpaca_minutes(key, sec, [s], t0, t1, batch=1)  # noqa: E731
    data.mkdir(parents=True, exist_ok=True)
    cov = {}
    for y in range(pd.Timestamp(a).year, pd.Timestamp(b).year + 1):
        picks = DT.pick_symbols(dv, member, y, d_cfg)
        t0 = max(pd.Timestamp(f"{y}-01-01"), pd.Timestamp(a)) - pd.Timedelta(days=10)
        t1 = min(pd.Timestamp(f"{y}-12-31"), pd.Timestamp(b)) + pd.Timedelta(days=1)
        parts = []
        for s in picks:
            df = fetch(s, t0.tz_localize("UTC"), t1.tz_localize("UTC"))
            et = pd.to_datetime(df["t"], utc=True).dt.tz_convert(DT.ETZ)
            m = et.dt.hour * 60 + et.dt.minute
            parts.append(df[(m >= DT.OPEN_M) & (m <= DT.LAST_M)])
            log(f"{y} {s}: {len(parts[-1])} regular-hours bars")
        out = pd.concat(parts, ignore_index=True)
        out.to_parquet(data / f"{y}.parquet", index=False)
        sess = pd.to_datetime(out["t"], utc=True).dt.tz_convert(DT.ETZ).dt.date
        cov[str(y)] = {"picks": picks, "bars": int(len(out)),
                       "sessions_by_symbol": {s: int(n) for s, n in sess.groupby(out["symbol"]).nunique().items()}}
    res = {"stage": "phase17_minute", "git_sha": P12.git_sha(), "by_year": cov}
    write_json(out_dir / "minute_coverage.json", res)
    return res


# ---------------------------------------------------------------------------
# 3. day trading: the test


def year_trades(df: pd.DataFrame, picks: list[str], year: int, window: tuple, cfg: dict) -> pd.DataFrame:
    lo, hi = pd.Timestamp(window[0]), pd.Timestamp(window[1])
    return pd.DataFrame(DT.run_sessions(df, picks, cfg, lambda d: d.year == year and lo <= d <= hi),
                        columns=DT.TRADE_COLS)


def cmd_daytrade(spec: dict, services: dict, data: Path = DATA / "minute", ref: pd.DataFrame | None = None,
                 out_dir: Path = OUT) -> dict:
    once(out_dir / "daytrade.json")
    cfg, s17 = services["daytrade"], spec["daytrade"]
    cov = json.loads((out_dir / "minute_coverage.json").read_text())["by_year"]
    ref = pd.read_csv(REPO / "results/phase15/replay_daily.csv", index_col=0, parse_dates=True) if ref is None else ref
    a, b = s17["window"]
    days = ref.index[(ref.index >= a) & (ref.index <= b)]
    spy, bil = ref["x_SPY"].reindex(days).fillna(0.0), ref["x_CASH"].reindex(days).fillna(0.0)
    hi = {**cfg, "costs": {**cfg["costs"], "slip_bps": s17["stress_slip_bps"]}}
    parts, parts_hi, slots = [], [], {k: {} for k in cfg["setups"]}
    for y, c in cov.items():
        df = pd.read_parquet(data / f"{y}.parquet")
        parts.append(year_trades(df, c["picks"], int(y), (a, b), cfg))
        parts_hi.append(year_trades(df, c["picks"], int(y), (a, b), hi))
        for k, v in DT.setup_symbols(c["picks"], cfg).items():
            slots[k][pd.Timestamp(f"{y}-01-01")] = len(v)
        log(f"{y}: {len(parts[-1])} trades")
    T, Th = pd.concat(parts, ignore_index=True), pd.concat(parts_hi, ignore_index=True)
    n = n_trials("daytrade", s17["trials"])
    rows, daily, summ = {}, {"SPY": spy, "BIL": bil}, {}
    spy_m = metrics(spy, bil)
    for k in cfg["setups"]:
        t, th = T[T["setup"] == k], Th[Th["setup"] == k]
        sl = pd.Series(slots[k]).sort_index().reindex(days.union(pd.DatetimeIndex(list(slots[k])))).ffill().reindex(days)
        acc = DT.account_daily(t, days, sl)
        acc_hi = DT.account_daily(th, days, sl)
        yr = pd.to_datetime(t["session"]).dt.year
        by_year = {str(y): {"n": int(len(g)), "mean_net": float(g["net"].mean()), "mean_gross": float(g["gross"].mean())}
                   for y, g in t.groupby(yr)}
        m = metrics(acc, bil, spy)
        pos_years = [y for y, v in by_year.items() if v["mean_net"] > 0]
        st = DT.day_t(t)
        verdict = {"t_day": st["t_day"], "positive_years": pos_years, "beats_spy_cagr": m["ar"] > spy_m["ar"]}
        verdict["pass"] = bool((st["mean"] or 0) > 0 and (st["t_day"] or 0) > s17["pass"]["t"]
                               and len(pos_years) >= s17["pass"]["min_years"] and verdict["beats_spy_cagr"])
        rows[k] = {"trades_net": st, "trades_gross": DT.day_t(t, "gross"), "trades_net_stress": DT.day_t(th),
                   "mean_cost_round_trip": float(t["cost"].mean()) if len(t) else None,
                   "exit_reasons": t["reason"].value_counts().to_dict(), "by_year": by_year, "account": m,
                   "account_stress": metrics(acc_hi, bil, spy), "verdict": verdict}
        summ[k] = m
        daily[k], daily[f"{k}_stress"] = acc, acc_hi
    out = {"stage": "phase17_daytrade", "git_sha": P12.git_sha(), "spec_sha256": spec["_sha256"],
           "services_sha256": services["_sha256"], "n_trials": n, "window": [a, b], "SPY": spy_m,
           "BIL": metrics(bil, bil), "setups": rows}
    write_json(out_dir / "daytrade.json", out)
    pd.DataFrame(daily).to_csv(out_dir / "daytrade_daily.csv", float_format="%.10g")
    DATA.mkdir(parents=True, exist_ok=True)
    T.to_csv(DATA / "daytrade_trades.csv.gz", index=False)
    write_log("daytrade", log_rows("daytrade", summ, n))
    log(f"daytrade: {json.dumps({k: v['verdict'] for k, v in rows.items()}, default=str)}")
    return out


# ---------------------------------------------------------------------------
# report


def _p(x, f="{:+.1%}") -> str:
    return "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f.format(x)


def _row(name: str, m: dict) -> str:
    return (f"| {name} | {_p(m['ar'])} | {_p(m['sharpe'], '{:.2f}')} | {_p(m['mdd'])} | "
            f"{_p(m.get('xs_ar'))} / {_p(m.get('ir'), '{:+.2f}')} |")


def cmd_report(src: Path = OUT) -> str:
    L = ["# Phase 17 results (generated by scripts/phase17_us.py report)", ""]
    if (src / "trend.json").exists():
        t = json.loads((src / "trend.json").read_text())
        L += ["## Risk-off switch (after costs)", "", f"n = {t['n_trials']} trials.", "",
              "| series | CAGR | Sharpe | max DD | vs SPY / FF market (excess / IR) | de-risked days | switches | passes |",
              "|---|---|---|---|---|---|---|---|"]
        for k, v in t["series"].items():
            L.append(_row(f"{k} (no switch)", v["base"]) + " — | — | — |")
            for vv, m in v.items():
                if vv != "base":
                    L.append(_row(f"{k} {vv}", m) + f" {_p(m['share_days_derisked'], '{:.0%}')} | {m['switches']} | "
                             f"{'yes' if m['judge']['pass'] else 'no'} |")
        L += ["", f"Verdict: `{json.dumps(t['verdict'])}`", ""]
    if (src / "fdev.json").exists():
        f = json.loads((src / "fdev.json").read_text())
        s = f["summary"]
        L += ["## Filing reader (Lazy Prices) on the QV50p sleeve, 2017-2026, after costs", "",
              f"n = {f['n_trials']} trials. QV50p reproduces phase 13 (max |yearly diff| "
              f"{f['reproduce_max_yearly_diff']:.1e}).", "",
              "| book | CAGR | Sharpe | max DD | vs SPY (excess / IR) |", "|---|---|---|---|---|"]
        L += [_row(k, m) for k, m in s.items()]
        years = list(next(iter(s.values()))["by_episode"])
        L += ["", "| year | " + " | ".join(s) + " |", "|---" * (len(s) + 1) + "|"]
        L += [f"| {y} | " + " | ".join(_p(s[k]["by_episode"][y]["total"]) for k in s) + " |" for y in years]
        L += ["", "| feature | months | mean IC | t |", "|---|---|---|---|"]
        L += [f"| {k} | {v['months']} | {_p(v['mean_ic'], '{:+.4f}')} | {_p(v['t'], '{:+.2f}')} |"
              for k, v in f["ic"].items()]
        L += ["", f"Verdict: `{json.dumps(f['verdict'], default=str)}`", ""]
    if (src / "daytrade.json").exists():
        d = json.loads((src / "daytrade.json").read_text())
        L += [f"## Day trading (record only), {d['window'][0]} .. {d['window'][1]}", "", f"n = {d['n_trials']} trials.",
              "", "| setup | trades | gross / trade | net / trade | net, 5 bp slip | hit | day t (net) | account CAGR | "
              "Sharpe | max DD | stressed CAGR | passes |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for k, v in d["setups"].items():
            g, nn, h, a = v["trades_gross"], v["trades_net"], v["trades_net_stress"], v["account"]
            L.append(f"| {k} | {nn['n']} | {_p(g['mean'], '{:+.3%}')} | {_p(nn['mean'], '{:+.3%}')} | "
                     f"{_p(h['mean'], '{:+.3%}')} | {_p(nn['hit'], '{:.0%}')} | {_p(nn['t_day'], '{:+.2f}')} | "
                     f"{_p(a['ar'])} | {_p(a['sharpe'], '{:.2f}')} | {_p(a['mdd'])} | {_p(v['account_stress']['ar'])} | "
                     f"{'yes' if v['verdict']['pass'] else 'no'} |")
        L.append(f"| SPY (buy and hold) | | | | | | | {_p(d['SPY']['ar'])} | {_p(d['SPY']['sharpe'], '{:.2f}')} | "
                 f"{_p(d['SPY']['mdd'])} | | |")
        L.append("")
    txt = "\n".join(L) + "\n"
    (src / "tables.md").write_text(txt)
    return txt


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["trend", "filings", "filings-merge", "minute", "check", "fdev", "daytrade", "report"])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--of", type=int, default=1)
    a = ap.parse_args()
    spec, services = load_yaml(SPEC_PATH), load_yaml(REPO / "configs" / "meta_services.yaml")
    if a.cmd == "trend":
        cmd_trend(spec)
    elif a.cmd == "filings":
        cmd_filings(spec, a.shard, a.of)
    elif a.cmd == "filings-merge":
        cmd_filings_merge(spec)
    elif a.cmd == "minute":
        cmd_minute(spec, services)
    elif a.cmd == "check":
        cmd_check(spec)
    elif a.cmd == "fdev":
        cmd_fdev(spec)
    elif a.cmd == "daytrade":
        cmd_daytrade(spec, services)
    else:
        print(cmd_report())


if __name__ == "__main__":
    main()
