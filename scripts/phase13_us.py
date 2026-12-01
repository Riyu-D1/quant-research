#!/usr/bin/env python3
"""Phase-13 US — push the benchmark higher, honestly.

    uv run python scripts/phase13_us.py data    # SEC companyfacts for the lever-1 tags (no key)
    uv run python scripts/phase13_us.py check   # build every book's targets + PIT checks, no returns
    uv run python scripts/phase13_us.py dev     # every book 2017-2026 + the nested walk-forward, ONCE
    uv run python scripts/phase13_us.py report  # markdown tables from the committed json (light)

Heavy commands run on GitHub Actions only (.github/workflows/phase13.yml).
Spec (predeclared, hash in docs/PHASE13_PUSH.md): configs/experiments/phase13_us.yaml.
No untouched window exists (see the spec), so the selection-adjusted
record is a strict nested walk-forward over the yearly episodes. The books
are built through the phase-11/12 code path; the "p" books replace the
look-ahead market cap (dei shares x adjusted close) with a point-in-time one.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import phase10_us as P10  # noqa: E402
import phase11_us as P11  # noqa: E402
import phase12_us as P12  # noqa: E402
from quant_research import attribution as AT  # noqa: E402
from quant_research import edgar as E  # noqa: E402
from quant_research import events as ev  # noqa: E402
from quant_research import fundamentals as F  # noqa: E402
from quant_research import multiasset as MA  # noqa: E402

SPEC_PATH = REPO / "configs" / "experiments" / "phase13_us.yaml"
OUT = REPO / "results" / "phase13"
DEV_OUT = OUT / "dev.json"
DEV_DAILY = OUT / "dev_daily.csv"
SEC_COV = OUT / "sec_coverage.json"
TABLES = OUT / "tables.md"
CAND_DIR = REPO / "configs" / "candidates"
LOG_PATH = P12.LOG_PATH
SPEC_TAG = "phase13_us.yaml"
WF = "WF_procedure"
BURNED = ("2025-11-24", "2026-11-23")      # the phase 10-12 holdout, now dev data


def log(msg: str) -> None:
    print(f"[phase13 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_spec() -> dict:
    return yaml.safe_load(SPEC_PATH.read_text())


# ---------------------------------------------------------------------------
# data: the lever-1 SEC tags


def cmd_data(spec: dict) -> dict:
    ed = E.Edgar()
    cmap = P11.universe_ciks(spec, ed)
    order = spec["sec_p13"]["groups"]
    groups = [(g, [t]) for g, tags in order.items() for t in tags]
    rows, failed = [], []
    for i, r in enumerate(cmap.itertuples()):
        try:
            d = ed.get(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{int(r.cik):010d}.json").json()
        except Exception as e:  # noqa: BLE001 — one bad issuer must not stop the pull
            failed.append(r.symbol)
            log(f"companyfacts {r.symbol}: {e}")
            continue
        f = F.parse_companyfacts(d, groups)
        if not f.empty:
            rows.append(f.assign(symbol=r.symbol, cik=int(r.cik)))
        if i % 100 == 0:
            log(f"companyfacts {i}/{len(cmap)}")
    facts = F.merge_tags(pd.concat(rows, ignore_index=True), order)
    p = REPO / spec["fundamentals_p13"]
    p.parent.mkdir(parents=True, exist_ok=True)
    facts.to_parquet(p, index=False)
    cov = {"issuers": len(cmap), "with_facts": len(rows), "failed": failed,
           "symbols_by_group": facts.groupby("group")["symbol"].nunique().to_dict(),
           "rows_by_tag": {f"{g}:{t}": int(n) for (g, t), n in
                           facts.groupby(["group", "tag"]).size().items()}}
    OUT.mkdir(parents=True, exist_ok=True)
    SEC_COV.write_text(json.dumps(cov, indent=1))
    log(f"sec: {cov['with_facts']} issuers, {len(failed)} failed, groups {cov['symbols_by_group']}")
    return cov


# ---------------------------------------------------------------------------
# point-in-time market cap


def factor_panel(spec: dict, feed: dict) -> pd.DataFrame:
    """days x symbols qlib factor (adjusted / raw close), as dumped."""
    provider, cal, days = REPO / spec["provider"], feed["cal"], feed["days"]
    return pd.DataFrame({s: pd.Series(ev.load_field(provider, s, cal, "factor"), index=cal)
                         .reindex(days).values for s in feed["close"].columns}, index=days)


def pit_caps(spec: dict, feed: dict, fac: pd.DataFrame) -> tuple[pd.DataFrame, dict, dict]:
    """(split-consistent price raw x K, split-adjusted share rows, split
    days per symbol). Their product is the market cap at d using only the
    splits between the share count's period end and d."""
    days, close = feed["days"], feed["close"]
    price, K, splits = {}, {}, {}
    for s in close.columns:
        f = fac[s].ffill().bfill()
        K[s] = F.split_index(f.values, **spec["split_index"])
        price[s] = close[s].values / f.fillna(1.0).values * K[s]
        jumps = np.flatnonzero(np.diff(K[s]) != 0) + 1
        if len(jumps):
            splits[s] = [f"{days[i].date()} x{K[s][i] / K[s][i - 1]:.3g}" for i in jumps]
    shr = {s: F.split_adjust_shares(g, days, K[s]) for s, g in P11.read_shares(spec).items() if s in K}
    return pd.DataFrame(price, index=days), shr, splits


# ---------------------------------------------------------------------------
# composites + books


def qvx_comp(member: pd.DataFrame, qv_parts: dict, qual: dict, legs: list[str]) -> pd.DataFrame:
    """rank(0.5 rank(EBIT/TEV) + 0.5 NaN-skipping mean rank of the quality
    legs); a neg_ prefix flips a leg's sign. legs = [gpa, roa] is P11.qv_comp."""
    src = {**qv_parts, **qual, **{f"neg_{k}": -v for k, v in qual.items()}}
    v = P11.member_rank(qv_parts["ebit_tev"], member)
    q = P11.mean_rank([src[k] for k in legs], member)
    return P11.member_rank((v + q) / 2, member)


def build_comps(spec: dict, core: dict, price: pd.DataFrame, shr: dict) -> tuple[dict, dict]:
    feed, m = core["feed"], core["member"]
    f11 = P11.read_facts(REPO / spec["fundamentals"])
    log("qv parts: as built and point-in-time cap")
    core["qv_parts"] = P11.fund_panels(spec, feed, F.qv_features, facts=f11)
    qvp = P11.fund_panels(spec, feed, F.qv_features, facts=f11, shr=shr, price=price)
    vqp = P11.fund_panels(spec, feed, F.vq_features, facts=f11, shr=shr, price=price)
    log("quality legs (phase-11 facts + phase-13 rev/cfo/ca/cl)")
    f13 = P11.read_facts(REPO / spec["fundamentals_p13"])
    fq = pd.concat([f11[f11["group"] != "rev"], f13], ignore_index=True)
    c = spec["qvx"]
    qual = P11.fund_panels(
        spec, feed, lambda fs, sh, _px, d: F.quality_legs(
            fs, sh, d, c["lag"], c["fscore_min"], c["ni_vol"]["quarters"], c["ni_vol"]["min"]),
        facts=fq, shr=shr)
    comps = {"b50": P11.b50_honest(core), "qv": P11.qv_comp(core),
             "qvp": P11.qv_comp({**core, "qv_parts": qvp}),
             "b50p": P11.b50_honest({**core, "vq_parts": vqp}),
             "qvx": qvx_comp(m, qvp, qual, c["quality_legs"])}
    return comps, qual


def trend_core(targets: dict, off: pd.Series, core: str, cash: str) -> dict:
    """On risk-off days the core's weight moves to the cash ETF."""
    out = {}
    for d, b in targets.items():
        if bool(off.get(d, False)) and core in b:
            b = {**{s: v for s, v in b.items() if s != core}, cash: b.get(cash, 0.0) + b[core]}
        out[d] = b
    return out


def book_targets(spec: dict, core: dict, comps: dict, mom_rank: pd.DataFrame,
                 off: pd.Series) -> dict:
    days, close, cap = core["days"], core["feed"]["close"], spec["max_stock_weight"]
    tg = {}
    for c in spec["candidates"]:
        if c["kind"] == "hold":
            tg[c["name"]] = P11.hold_targets(c["weights"], days)
        elif c["kind"] == "sleeve":
            comp = comps[c["comp"]]
            if c.get("mom"):
                comp = comp.where(mom_rank >= spec["mom_filter"])
            log(f"targets {c['name']}")
            t = P12.sleeve_book(comp, close, days, c["n"], cap, core_w=c["core"], keep=c.get("keep"))
            if c.get("trend"):
                t = trend_core(t, off, spec["core_symbol"], spec["cash_symbol"])
            tg[c["name"]] = t
    return tg


def erb_result(res: dict, parts: list[str], eps: dict, win: int, min_obs: int) -> dict:
    """Equal-risk sub-accounts: at each episode start the capital is split
    in proportion to 1 / std of each part's realised daily returns over
    the `win` days before the start (equal with < min_obs days)."""
    by_ep, dailies, costs, tov, weights, n_tr = {}, [], [], [], {}, 0
    for ep, days in eps.items():
        past = {p: res[p]["daily"][res[p]["daily"].index < days[0]].tail(win) for p in parts}
        ok = all(len(x) >= min_obs and x.std() > 0 for x in past.values())
        inv = {p: (1 / past[p].std() if ok else 1.0) for p in parts}
        w = {p: float(v / sum(inv.values())) for p, v in inv.items()}
        r = P12.mix_result(res, w, {ep: days})
        by_ep[ep], weights[ep] = r["by_episode"][ep], w
        dailies.append(r["daily"])
        costs.append(r["cost"])
        tov.append(r["turnover"])
        n_tr += r["n_trades"]
    return {"by_episode": by_ep, "daily": pd.concat(dailies).sort_index(),
            "cost": pd.concat(costs).sort_index(), "turnover": float(np.mean(tov)),
            "n_trades": n_tr, "weights": weights}


# ---------------------------------------------------------------------------
# nested walk-forward + promotion


def years_of(d: pd.Series, years: list[str]) -> pd.Series:
    return d[d.index.year.astype(str).isin(years)]


def pick(res: dict, pool: list[str], years: list[str], rf: pd.Series, cfg: dict) -> tuple[str, dict]:
    """The predeclared rule: highest Sharpe over `years` among books whose
    MDD over `years` is >= the fallback's - mdd_tol."""
    m = {k: MA.perf(years_of(res[k]["daily"], years), rf) for k in pool}
    floor = m[cfg["fallback"]]["mdd"] - cfg["mdd_tol"]
    ok = [k for k in pool if m[k]["mdd"] >= floor]
    best = max(ok, key=lambda k: m[k]["sharpe"]) if ok else cfg["fallback"]
    return best, {k: {"sharpe": m[k]["sharpe"], "ar": m[k]["ar"], "mdd": m[k]["mdd"],
                      "eligible": k in ok} for k in pool}


def nested_wf(res: dict, pool: list[str], years: list[str], rf: pd.Series, cfg: dict) -> dict:
    """Outer test years >= first_test_year; each picked from the years
    strictly before it. The final pick uses every year."""
    folds, oos = [], []
    for y in [y for y in years if int(y) >= cfg["first_test_year"]]:
        train = [x for x in years if x < y]
        k, tab = pick(res, pool, train, rf, cfg)
        r = years_of(res[k]["daily"], [y])
        oos.append(r)
        folds.append({"test": y, "train": [train[0], train[-1]], "pick": k,
                      "test_perf": MA.perf(r, rf), "train_table": tab})
    final, tab = pick(res, pool, years, rf, cfg)
    return {"folds": folds, "daily": pd.concat(oos).sort_index(), "final_pick": final,
            "final_table": tab, "test_years": [f["test"] for f in folds]}


def promotion(spec: dict, full: dict, wfc: dict, final: str) -> dict:
    cfg, b, tol = spec["promotion"], spec["nested_wf"]["fallback"], spec["promotion"]["mdd_tol"]
    dsr = {k: (full[k]["dsr"] or {}).get("DSR", float("nan")) for k in full if full[k].get("dsr")}
    out = {"final_pick": final, "baseline": b, "dsr_bar": max(cfg["min_dsr_floor"], dsr[b])}
    if final == b:
        return {**out, "promoted": None, "reason": f"the final pick is {b} itself"}
    p, q, x = wfc[WF], wfc[b], full[final]
    c = {"wf_sharpe_gt_base": p["sharpe"] > q["sharpe"], "wf_cagr_gt_base": p["ar"] > q["ar"],
         "wf_mdd_ok": p["mdd"] >= q["mdd"] - tol,
         "full_sharpe_gt_base_and_spy": x["sharpe"] > max(full[b]["sharpe"], full["A_spy"]["sharpe"]),
         "full_cagr_gt_base_and_spy": x["ar"] > max(full[b]["ar"], full["A_spy"]["ar"]),
         "full_mdd_ok": x["mdd"] >= full[b]["mdd"] - tol,
         "full_dsr_gt_bar": dsr[final] > out["dsr_bar"]}
    shadow = all(c.values())
    info = {"full_dsr": dsr[final], "beats_qv50_as_built_full_sharpe": x["sharpe"] > full["QV50"]["sharpe"],
            "beats_qv50_as_built_full_cagr": x["ar"] > full["QV50"]["ar"],
            "beats_qv50_phase12_reported": x["sharpe"] > 0.85 and x["ar"] > 0.177,
            "validated": shadow and dsr[final] >= cfg["validate_dsr"]}
    return {**out, "checks": c, "info": info, "promoted": final if shadow else None}


def write_candidate(spec: dict, name: str, promo: dict, full: dict, wfc: dict, run_id: str) -> Path:
    c = next(x for x in spec["candidates"] if x["name"] == name)
    body = {"strategy": name, "status": "paper_shadow_candidate", "validated": False,
            "live_trading": False, "source": f"configs/experiments/{SPEC_TAG}",
            "definition": c,
            "qvx": spec["qvx"] if c.get("comp") == "qvx" else None,
            "mom_filter": spec["mom_filter"] if c.get("mom") else None,
            "trend": spec["trend"] if c.get("trend") else None,
            "market_cap": "point-in-time: split-adjusted dei shares x split-adjusted raw close",
            "core": {"symbol": spec["core_symbol"], "weight": c.get("core")},
            "cash_symbol": spec["cash_symbol"], "rebalance_band": spec["rebalance_band"],
            "risk": {"max_position_weight": spec["max_stock_weight"]},
            "membership_csv": spec["membership_csv"],
            "evidence": {"full_sharpe": full[name]["sharpe"], "full_cagr": full[name]["ar"],
                         "full_mdd": full[name]["mdd"], "full_dsr": promo["info"]["full_dsr"],
                         "nested_wf_sharpe": wfc[WF]["sharpe"], "run": run_id}}
    CAND_DIR.mkdir(parents=True, exist_ok=True)
    p = CAND_DIR / f"{name.lower()}.yaml"
    p.write_text("# Phase-13 paper-shadow candidate. NOT validated; not read by any paper/live job.\n"
                 + yaml.safe_dump(body, sort_keys=False))
    return p


# ---------------------------------------------------------------------------
# trial accounting


def prior_trials() -> int:
    return max([int(r.get("n_trials") or 0) for r in P12._rows() if r.get("spec") != SPEC_TAG] or [0])


def write_log(rows: list[dict]) -> None:
    keep = [r for r in P12._rows() if r.get("spec") != SPEC_TAG]
    lines = [r["_raw"] if "_raw" in r else json.dumps(r, default=str) for r in keep]
    LOG_PATH.write_text("\n".join(lines + [json.dumps(r, default=str) for r in rows]) + "\n")


# ---------------------------------------------------------------------------
# diagnostics


def pick_sets(targets: dict, days) -> dict:
    return {d: {s for s in targets[d] if s not in P12.NON_STOCK} for d in days}


def diagnostics(core, tg, fac, splits, qual, off, eps) -> dict:
    days = pd.DatetimeIndex([d for ds in eps.values() for d in ds])
    f = fac.ffill().bfill()
    under = f.iloc[-1] / f                         # how much shares x adjusted close understates cap
    out = {"symbols_with_splits": len(splits), "splits": splits}
    for k in ("B50_honest", "QV50"):
        ps = pick_sets(tg[k], days)
        u = [float(under.at[d, s]) for d, ss in ps.items() for s in ss if s in under.columns]
        out[f"{k}_pick_days_cap_understated_gt_1_5x"] = float(np.mean(np.array(u) > 1.5))
    for a, b in (("QV50", "QV50p"), ("B50_honest", "B50p"), ("QV50p", "QVX50"), ("QVX50", "QVXM50")):
        pa, pb = pick_sets(tg[a], days), pick_sets(tg[b], days)
        out[f"overlap_{a}_{b}"] = float(np.mean([len(pa[d] & pb[d]) / max(len(pa[d]), 1) for d in days]))
    m = core["member"].loc[days]
    out["quality_leg_coverage"] = {k: float(v.loc[days].where(m).notna().sum().sum() / m.sum().sum())
                                   for k, v in qual.items()}
    o = off.loc[days]
    out["trend_off_share"] = float(o.mean())
    out["trend_switches"] = [f"{d.date()} {'off' if v else 'on'}" for d, v in o[o != o.shift()].items()][1:]
    return out


def reproduction(spec: dict, res: dict) -> dict:
    cfg = spec["reproduce"]
    old = json.loads((REPO / cfg["file"]).read_text())["summary"]
    diff = {k: max(abs(res[k]["by_episode"][y]["total"] - old[k]["by_episode"][y]["total"])
                   for y in cfg["years"]) for k in cfg["books"]}
    return {"max_abs_yearly_total_diff": diff, "ok": all(v <= cfg["tol"] for v in diff.values())}


# ---------------------------------------------------------------------------
# dev: every book, once


def prepare(spec: dict) -> dict:
    """Inputs, composites and every book's daily targets (no returns);
    asserts every pick was a PIT member on its signal day."""
    core = P11.build_core(spec, end_excl=None)
    days = core["days"]
    assert days[-1] <= pd.Timestamp(spec["sample_end"])
    fac = factor_panel(spec, core["feed"])
    price, shr, splits = pit_caps(spec, core["feed"], fac)
    log(f"{len(splits)} symbols with splits")
    comps, qual = build_comps(spec, core, price, shr)
    mom_rank = P11.member_rank(core["mom"], core["member"])
    off = MA.month_end_trend_off(core["feed"]["spy"], days, spec["trend"]["months"])
    eps = P10.dev_episodes(days, spec["dev_start_year"])
    tg = book_targets(spec, core, comps, mom_rank, off)
    P12.check_picks(tg, [c["name"] for c in spec["candidates"] if c["kind"] == "sleeve"], core["win"])
    return {"core": core, "tg": tg, "eps": eps,
            "diag": diagnostics(core, tg, fac, splits, qual, off, eps)}


def cmd_check(spec: dict) -> dict:
    """prepare() only — a crash check before the one scoring run. Writes
    no returns, so it is not a trial."""
    p = prepare(spec)
    OUT.mkdir(parents=True, exist_ok=True)
    out = {"stage": "phase13_check", "git_sha": P12.git_sha(), "episodes": list(p["eps"]),
           "diagnostics": p["diag"]}
    (OUT / "check.json").write_text(json.dumps(out, indent=1, default=str))
    log(f"check ok: {json.dumps({k: v for k, v in p['diag'].items() if k != 'splits'}, default=str)}")
    return out


def cmd_dev(spec: dict) -> dict:
    if DEV_OUT.exists():
        sys.exit(f"{DEV_OUT} exists — phase 13 scores its books ONCE (predeclared)")
    t0 = time.time()
    p = prepare(spec)
    core, tg, eps = p["core"], p["tg"], p["eps"]
    days = core["days"]

    res = {}
    for c in spec["candidates"]:
        log(c["name"])
        res[c["name"]] = erb_result(res, c["parts"], eps, **spec["erb"]) if c["kind"] == "mix" \
            else P12.run_book(spec, core, tg[c["name"]], eps)
    pres = P11.score_proxies(spec, core, eps)

    prior = prior_trials()
    assert prior == spec["prior_trials"], f"log total {prior} != spec {spec['prior_trials']}"
    names = [c["name"] for c in spec["candidates"]]
    n_win = sum(len(res[k]["by_episode"]) for k in names)
    n = prior + n_win
    sets = P12.frozen_sharpes(core["spy_r"])
    ff, lags = P12.load_factors(spec), spec["factors"]["nw_lags"]
    rf, spy_r = core["rf"], core["spy_r"]
    full = {k: P12.summarise(k, res[k], core, ff, lags, n, sets) for k in names}
    full.update({k: P12.summarise(k, r, core, ff, lags, None, None) for k, r in pres.items()})

    pool = [c["name"] for c in spec["candidates"] if not c.get("ref")]
    years = list(eps)
    wf = nested_wf(res, pool, years, rf, spec["nested_wf"])
    wf_days = {**{k: years_of(r["daily"], wf["test_years"]) for k, r in {**res, **pres}.items()},
               WF: wf["daily"]}
    wfc = {k: AT.risk_metrics(d, rf, spy_r) for k, d in wf_days.items() if len(d)}
    burned = {k: AT.risk_metrics(r["daily"].loc[BURNED[0]:BURNED[1]], rf, spy_r)
              for k, r in {**res, **pres}.items() if len(r["daily"].loc[BURNED[0]:BURNED[1]])}
    promo = promotion(spec, full, wfc, wf["final_pick"])
    run_id = os.environ.get("GITHUB_RUN_ID", "local")
    if promo["promoted"]:
        promo["config"] = str(write_candidate(spec, promo["promoted"], promo, full, wfc, run_id)
                              .relative_to(REPO))

    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({**{k: r["daily"] for k, r in {**res, **pres}.items()}, WF: wf["daily"]}) \
        .to_csv(DEV_DAILY, float_format="%.10g")
    ts = dt.datetime.now().isoformat()
    write_log([{"ts": ts, "market": "us", "git_sha": P12.git_sha(), "spec": SPEC_TAG,
                "stage": "dev", "candidate": f"phase13:{k}", "re_viewed_holdout": True,
                **{kk: full[k][kk] for kk in ("ar", "sharpe", "mdd", "n_days")},
                "dsr": full[k]["dsr"], "n_trials": n} for k in names])
    out = {"stage": "phase13_dev", "git_sha": P12.git_sha(), "ts": ts, "run": run_id,
           "window": [str(days[days >= eps[years[0]][0]][0].date()), str(days[-1].date())],
           "episodes": years, "prior_trials": prior, "n_windows": n_win, "n_trials": n,
           "trial_sharpe_sd": {"total": float(np.std(sets[0], ddof=1)),
                               "xs_spy": float(np.std(sets[1], ddof=1))},
           "reproduction": reproduction(spec, res), "summary": full,
           "nested_wf": {k: v for k, v in wf.items() if k != "daily"}, "wf_compare": wfc,
           "burned_window": {"window": list(BURNED), "metrics": burned,
                             "note": "episodes reset on 2026-01-02; phase-12 holdout ran one span"},
           "erb_weights": res["ERB"]["weights"], "promotion": promo,
           "diagnostics": p["diag"],
           "proxy_windows": P10.proxy_windows(spec, {**res, **pres}, rf, ["QV50", "QV50p", wf["final_pick"]]),
           "runtime_s": round(time.time() - t0, 1)}
    DEV_OUT.write_text(json.dumps(out, indent=1, default=str))
    log(f"n_trials = {prior} + {n_win} = {n}; final pick {wf['final_pick']}; "
        f"promoted {promo['promoted']}; wrote {DEV_OUT} ({out['runtime_s']}s)")
    return out


# ---------------------------------------------------------------------------
# report


def _p(x, f="{:+.1%}"):
    return P12._p(x, f)


def _dsr(m: dict, k: str = "dsr") -> str:
    return _p((m.get(k) or {}).get("DSR"), "{:.2f}")


def cmd_report() -> str:
    d = json.loads(DEV_OUT.read_text())
    S, W, B = d["summary"], d["wf_compare"], d["burned_window"]["metrics"]
    books = [k for k in S if not k.startswith("X_")]
    L = [(f"## Phase 13 dev ({d['window'][0]} .. {d['window'][1]}, yearly episodes, "
          f"n_trials = {d['n_trials']})"), "",
         ("| book | CAGR | Sharpe | Sortino | MDD | Calmar | xs-SPY | FF alpha (t) | mkt β | cost/yr "
          "| DSR | DSR xs-SPY | WF yrs CAGR | WF yrs Sharpe | WF yrs MDD | burned CAGR | burned Sharpe "
          "| burned MDD |"), "|---" * 18 + "|"]
    for k, m in S.items():
        w, b, f = W.get(k, {}), B.get(k, {}), m["ff"]
        L.append(f"| {k} | {_p(m['ar'])} | {_p(m['sharpe'], '{:.2f}')} | {_p(m['sortino'], '{:.2f}')} "
                 f"| {_p(m['mdd'])} | {_p(m['calmar'], '{:.2f}')} | {_p(m['xs_ar'])} "
                 f"| {_p(f['alpha_ann'])} ({f['t_alpha']:+.1f}) | {f['beta']['Mkt-RF']:.2f} "
                 f"| {_p(m.get('cost_paid_ann'), '{:.2%}')} | {_dsr(m)} | {_dsr(m, 'dsr_xs_spy')} "
                 f"| {_p(w.get('ar'))} | {_p(w.get('sharpe'), '{:.2f}')} | {_p(w.get('mdd'))} "
                 f"| {_p(b.get('ar'))} | {_p(b.get('sharpe'), '{:.2f}')} | {_p(b.get('mdd'))} |")
    w = W[WF]
    ty = d["nested_wf"]["test_years"]
    L += [(f"| **{WF}** (nested WF, {ty[0]}-{ty[-1]}) | | | | | | | | | | | "
           f"| {_p(w['ar'])} | {_p(w['sharpe'], '{:.2f}')} | {_p(w['mdd'])} | | | |")]
    L += ["", "### Per-year total return", "", "| year | " + " | ".join(books) + " |",
          "|---" * (len(books) + 1) + "|"]
    for y in d["episodes"]:
        L.append(f"| {y} | " + " | ".join(_p(S[k]["by_episode"][y]["total"]) for k in books) + " |")
    L += ["", "### Nested walk-forward folds", "",
          "| test year | trained on | pick | pick's test return | pick's test Sharpe |", "|---|---|---|---|---|"]
    for f in d["nested_wf"]["folds"]:
        L.append(f"| {f['test']} | {f['train'][0]}-{f['train'][1]} | {f['pick']} "
                 f"| {_p(f['test_perf']['total'])} | {f['test_perf']['sharpe']:.2f} |")
    L += ["", f"Final pick (all years): **{d['nested_wf']['final_pick']}**", "",
          "### Promotion", "", "```", json.dumps(d["promotion"], indent=1, default=str), "```",
          "", "### Diagnostics", "", "```",
          json.dumps({k: v for k, v in d["diagnostics"].items() if k != "splits"}, indent=1), "```",
          "", f"Reproduction of phase-12 dev (2017-2024): {d['reproduction']}",
          f"ERB weights: {d['erb_weights']}"]
    txt = "\n".join(L) + "\n"
    TABLES.write_text(txt)
    print(txt)
    return txt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["data", "check", "dev", "report"])
    args = ap.parse_args()
    spec = load_spec()
    {"data": lambda: cmd_data(spec), "check": lambda: cmd_check(spec), "dev": lambda: cmd_dev(spec),
     "report": cmd_report}[args.cmd]()


if __name__ == "__main__":
    main()
