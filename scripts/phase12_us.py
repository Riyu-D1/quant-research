#!/usr/bin/env python3
"""Phase-12 US — where B50_honest and QV50 fall short of the quant products.

    uv run python scripts/phase12_us.py data     # Ken French factors + GICS sector history (free, no key)
    uv run python scripts/phase12_us.py gaps     # part B diagnostics, dev window, holdout sealed
    uv run python scripts/phase12_us.py dev      # part C candidates, dev window, holdout sealed
    uv run python scripts/phase12_us.py holdout  # the frozen finalists, ONCE
    uv run python scripts/phase12_us.py report   # markdown tables from the committed jsons (light)

Heavy commands run on GitHub Actions only (.github/workflows/phase12.yml).
Spec (predeclared): configs/experiments/phase12_us.yaml. Inputs are the
phase-11 artifact; the books are rebuilt through the phase-11 code path.
"""
from __future__ import annotations

import argparse
import datetime as dt
import io
import json
import os
import subprocess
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
import phase9_us as P9  # noqa: E402
import phase10_us as P10  # noqa: E402
import phase11_us as P11  # noqa: E402
from quant_research import attribution as AT  # noqa: E402
from quant_research import coresat as CS  # noqa: E402
from quant_research import fundamentals as F  # noqa: E402
from quant_research import multiasset as MA  # noqa: E402
from quant_research import pit  # noqa: E402

SPEC_PATH = REPO / "configs" / "experiments" / "phase12_us.yaml"
OUT = REPO / "results" / "phase12"
GAPS_OUT = OUT / "gaps.json"
GAPS_DAILY = OUT / "gaps_daily.csv"
DEV_OUT = OUT / "dev.json"
DEV_DAILY = OUT / "dev_daily.csv"
HOLD_OUT = OUT / "holdout.json"
CAND_DIR = REPO / "configs" / "candidates"
TABLES = OUT / "tables.md"
LOG_PATH = REPO / "results" / "holdout_log.jsonl"
SPEC_TAG = "phase12_us.yaml"
NON_STOCK = {"SPY", "BIL"}
FACTORS = ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "MOM"]


def log(msg: str) -> None:
    print(f"[phase12 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def git_sha() -> str:
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"], check=False,
                          cwd=REPO, capture_output=True, text=True).stdout.strip()


def load_spec() -> dict:
    return yaml.safe_load(SPEC_PATH.read_text())


# ---------------------------------------------------------------------------
# data: Ken French factors + GICS sector history


def cmd_data(spec: dict) -> None:
    s = requests.Session()
    s.headers["User-Agent"] = pit.UA
    parts = []
    for key in ("ff5", "mom"):
        r = s.get(spec["factors"][key], timeout=120)
        r.raise_for_status()
        z = zipfile.ZipFile(io.BytesIO(r.content))
        parts.append(AT.parse_french_csv(z.read(z.namelist()[0]).decode("latin-1")))
    ff = pd.concat(parts, axis=1, join="inner")
    ff = ff.rename(columns={c: "MOM" for c in ff.columns if c.lower().startswith("mom")})
    ff = ff[ff.index >= pd.Timestamp(spec["data_start"])]
    OUT.mkdir(parents=True, exist_ok=True)
    ff.to_csv(REPO / spec["factors"]["out"], float_format="%.6f", index_label="date")
    log(f"factors {list(ff.columns)} {ff.index[0].date()} .. {ff.index[-1].date()}")

    cfg = spec["sectors"]
    revs = pit.wiki_daily_revisions(cfg["wiki_from"], spec["sample_end"], s)
    latest, read = {}, 0
    for d in sorted(revs):
        if d.day == 1 and d.month in (1, 4, 7, 10):
            try:
                t = pit.wiki_sectors(revs[d], s)
            except Exception as e:  # noqa: BLE001 — one unreadable revision must not stop the pull
                log(f"revision {revs[d]} ({d.date()}): {e}")
                continue
            latest.update(dict(zip(t["symbol"], t["sector"])))
            read += 1
    cur = {k: v for k, v in P8.load_sector_map(spec).items() if not v.startswith("UNK:")}
    merged = {**latest, **cur}
    pd.DataFrame(sorted(merged.items()), columns=["symbol", "sector"]) \
        .to_csv(REPO / cfg["out"], index=False)
    log(f"sectors: {read} quarterly revisions, {len(latest)} symbols seen, "
        f"{len(cur)} from the current map, {len(merged)} total")


def load_factors(spec: dict) -> pd.DataFrame:
    return pd.read_csv(REPO / spec["factors"]["out"], index_col=0, parse_dates=True)


def load_sectors(spec: dict) -> pd.Series:
    return pd.read_csv(REPO / spec["sectors"]["out"]).set_index("symbol")["sector"]


# ---------------------------------------------------------------------------
# books


def sleeve_book(comp: pd.DataFrame, close: pd.DataFrame, days: pd.DatetimeIndex, n: int,
                cap: float, core_w: float = 0.5, refresh: pd.Series | None = None,
                keep: int | None = None, core_sym: str = "SPY") -> dict:
    """P8.daily_targets for an equal-weight top-n sleeve (same ranking, same
    priced-today rule, same coresat targets), with two options:
      refresh  bool per day: the pick list is recomputed only on True days
               and frozen in between (rebalance schedule);
      keep     hold buffer: a held name stays while it ranks in the day's
               top `keep`; free slots are filled from the top of the ranking."""
    out, picks = {}, []
    for d in days:
        if refresh is None or refresh.get(d, False) or not picks:
            row = comp.loc[d].dropna()
            row = row[close.loc[d].reindex(row.index).notna().values]
            desc = row.sort_values(ascending=False).index
            if keep:
                top = set(desc[:keep])
                held = [s for s in desc[:keep] if s in picks and s in top]
                picks = held + [s for s in desc if s not in held][:n - len(held)]
            else:
                picks = list(desc[:n])
        out[d] = CS.build_targets(picks, core_w, core_sym=core_sym, cap=cap)
    return out


def run_book(spec: dict, core: dict, targets: dict, episodes: dict,
             costless: bool = False) -> dict:
    """Each yearly episode starts flat; returns daily returns, daily cost
    paid (fraction of equity), turnover and the trade count."""
    by_ep, dailies, costs, tov, n_tr = {}, [], [], [], 0
    for ep, days in episodes.items():
        tg = {d: targets[d] for d in days if d in targets}
        met = P8.run_candidate(core["sfeed"], tg, days, P10.s8(spec),
                               None if costless else core["cmap"], None,
                               0.0 if costless else None)
        r = met["daily_excess"].dropna()
        m = MA.perf(r, core["rf"])
        m["turnover"] = met["turnover"]
        by_ep[ep] = m
        dailies.append(r)
        costs.append(met["daily_cost"])
        tov.append(met["turnover"])
        n_tr += len(met["trades"])
        log(f"    {ep}: ar={m['ar']:+.3f} sh={m['sharpe']:+.2f} mdd={m['mdd']:+.3f}")
    return {"by_episode": by_ep, "daily": pd.concat(dailies).sort_index(),
            "cost": pd.concat(costs).sort_index(), "turnover": float(np.mean(tov)),
            "n_trades": n_tr}


# ---------------------------------------------------------------------------
# trial accounting


def _rows() -> list[dict]:
    if not LOG_PATH.exists():
        return []
    out = []
    for ln in LOG_PATH.read_text().splitlines():
        try:
            out.append(json.loads(ln))
        except json.JSONDecodeError:
            out.append({"_raw": ln})
    return out


def prior_trials() -> int:
    """Running total before phase 12 (max n_trials of non-phase-12 rows)."""
    best = 0
    for r in _rows():
        if r.get("spec") != SPEC_TAG:
            try:
                best = max(best, int(r.get("n_trials") or 0))
            except (TypeError, ValueError):
                continue
    return best


def stage_trials(stage: str) -> int:
    return max([int(r.get("n_trials") or 0) for r in _rows()
                if r.get("spec") == SPEC_TAG and r.get("stage") == stage] or [0])


def write_log(rows: list[dict], stage: str) -> None:
    """Replace this stage's phase-12 rows (a re-run never double-counts)."""
    keep = [r for r in _rows() if not (r.get("spec") == SPEC_TAG and r.get("stage") == stage)]
    lines = [r["_raw"] if "_raw" in r else json.dumps(r, default=str) for r in keep]
    LOG_PATH.write_text("\n".join(lines + [json.dumps(r, default=str) for r in rows]) + "\n")


def frozen_sharpes(spy_r: pd.Series) -> tuple[list[float], list[float], list[float]]:
    """Trial-Sharpe sets for the DSR, frozen to the phase-10 + phase-11 dev
    candidates: Sharpe vs BIL (as committed) and Sharpe vs SPY (from their
    committed dev daily returns, plus 0 for SPY itself). The third set
    (phase-11 candidates only, the narrower phase-11 convention) is a
    reported sensitivity, not the predeclared statistic."""
    tot = P11.phase10_dev_sharpes()
    d11 = json.loads((REPO / "results/phase11/dev.json").read_text())["summary"]
    c11 = [c["name"] for c in yaml.safe_load(
        (REPO / "configs/experiments/phase11_us.yaml").read_text())["candidates"]]
    tot += [d11[k]["sharpe"] for k in c11]
    xs = {}
    for daily, spec in (("results/phase10/dev_daily.csv", "phase10_us.yaml"),
                        ("results/phase11/dev_daily.csv", "phase11_us.yaml")):
        dd = pd.read_csv(REPO / daily, index_col=0, parse_dates=True)
        names = [c["name"] for c in yaml.safe_load(
            (REPO / "configs/experiments" / spec).read_text())["candidates"]]
        xs[spec] = [MA.perf(dd[k].dropna(), spy_r)["sharpe"] for k in names
                    if k in dd.columns and k != "A_spy"]
    return tot, [0.0] + xs["phase10_us.yaml"] + xs["phase11_us.yaml"], [0.0] + xs["phase11_us.yaml"]


def log_rows(stage: str, summ: dict, names: list[str], n: int, re_viewed=()) -> list[dict]:
    ts = dt.datetime.now().isoformat()
    return [{"ts": ts, "market": "us", "git_sha": git_sha(), "spec": SPEC_TAG,
             "stage": stage, "candidate": f"phase12:{k}", "re_viewed_holdout": k in re_viewed,
             **{kk: summ[k][kk] for kk in ("ar", "sharpe", "mdd", "n_days")},
             "dsr": summ[k]["dsr"], "n_trials": n} for k in names]


# ---------------------------------------------------------------------------
# part B: gaps


def dd_anatomy(k: str, res: dict, pres: dict, W: pd.DataFrame, close: pd.DataFrame,
               ff: pd.DataFrame, attr: dict, smap: pd.Series, n_dd: int) -> list[dict]:
    """Deepest drawdowns of book k: what the same window did to SPY, the
    other books and every proxy; the factor split of the book's excess
    return in the window; and the names that lost most."""
    r = res[k]["daily"]
    out = []
    for e in AT.drawdown_episodes(r, n_dd):
        a, b = e["peak"], e["trough"]
        win = (r.index > a) & (r.index <= b)
        x = (r - ff["RF"].reindex(r.index))[win]
        fw = ff.reindex(x.index)
        beta = attr[k]["beta"]
        parts = {f: float(beta[f] * fw[f].sum()) for f in FACTORS}
        parts["alpha"] = float(attr[k]["alpha_ann"] / 252 * len(x))
        parts["residual"] = float(x.sum() - sum(parts.values()))
        nc = AT.name_contrib(W, close, a, b)
        sleeve = nc.drop([c for c in nc.index if c in NON_STOCK])
        worst = sleeve.nsmallest(3)
        out.append({**e, "book": AT.window_return(r, a, b),
                    "same_window": {n: AT.window_return(v["daily"], a, b)
                                    for n, v in {**res, **pres}.items() if n != k},
                    "excess_split": parts,
                    "core_contrib": float(nc.get("SPY", 0.0)),
                    "sleeve_contrib": float(sleeve.sum()),
                    "worst_names": [{"symbol": s, "contrib": float(v),
                                     "sector": smap.get(s, "Unknown")}
                                    for s, v in worst.items()]})
    return out


def concentration(k: str, tg: dict, W: pd.DataFrame, close: pd.DataFrame,
                  eps: dict, attr: dict) -> dict:
    S = W.drop(columns=[c for c in W.columns if c in NON_STOCK])
    S = S.loc[S.index >= eps[next(iter(eps))][0]]
    tot = S.sum(axis=1)
    sh = S.div(tot.where(tot > 0), axis=0)
    by_year = {ep: P9.concentration({d: tg[d] for d in days}, close, "SPY")
               for ep, days in eps.items()}
    return {"mean_names": float((S > 0).sum(axis=1).mean()),
            "effective_n": float((1 / (sh ** 2).sum(axis=1)).replace(np.inf, np.nan).mean()),
            "max_name_weight": float(S.max(axis=1).max()),
            "distinct_names": int((S > 0).any().sum()),
            "top3_share_by_year": {ep: v["top3_share"] for ep, v in by_year.items()},
            "top3_by_year": {ep: v["top3"] for ep, v in by_year.items()},
            "idio_var_share": float(1 - attr[k]["r2"]),
            "resid_vol_ann": attr[k]["resid_vol_ann"], "resid_ir": attr[k]["resid_ir"]}


def cmd_gaps(spec: dict) -> dict:
    t0 = time.time()
    hstart = pd.Timestamp(spec["holdout"]["start"])
    core = P11.build_core(spec, end_excl=hstart)
    assert core["days"][-1] < hstart, "holdout leaked into the gap diagnostics"
    core["qv_parts"] = P11.fund_panels(spec, core["feed"], F.qv_features)
    days, close, sclose = core["days"], core["feed"]["close"], core["sfeed"]["close"]
    eps = P10.dev_episodes(days, spec["dev_start_year"])
    comps = {"b50": P11.b50_honest(core), "qv": P11.qv_comp(core)}
    cap = spec["max_stock_weight"]
    books = spec["gaps"]["books"]
    sleeves = [b for b in books if b.get("kind") != "hold"]

    tg = {b["name"]: P11.hold_targets(b["weights"], days) if b.get("kind") == "hold"
          else P11.sleeve_targets(spec, core, comps[b["comp"]], b["name"], b["n"])
          for b in books}
    for b in sleeves:
        assert sleeve_book(comps[b["comp"]], close, days, b["n"], cap) == tg[b["name"]], \
            f"sleeve_book drifted from the phase-11 path for {b['name']}"
        bad = pit.non_member_picks(P11.picks_frame(tg[b["name"]]), core["win"])
        assert bad.empty, f"{b['name']} picked non-members:\n{bad.head()}"
    res = {k: run_book(spec, core, t, eps) for k, t in tg.items()}
    gross = {b["name"]: run_book(spec, core, tg[b["name"]], eps, costless=True) for b in sleeves}

    sched, sched_tg = {}, {}
    for b in sleeves:
        for s in spec["gaps"]["schedules"]:
            name = f"{b['name']}@{s['name']}"
            mask = AT.refresh_mask(days, s.get("weekly"), s.get("monthly"))
            log(f"schedule {name}")
            sched_tg[name] = sleeve_book(comps[b["comp"]], close, days, b["n"], cap, refresh=mask)
            on = {d: sched_tg[name][d] for d in days[mask.values]}
            assert pit.non_member_picks(P11.picks_frame(on), core["win"]).empty
            sched[name] = run_book(spec, core, sched_tg[name], eps)
    pres = P11.score_proxies(spec, core, eps)

    prior = prior_trials()
    assert prior == spec["prior_trials"], f"log total {prior} != spec {spec['prior_trials']}"
    n_win = sum(len(r["by_episode"]) for r in {**res, **sched}.values())
    n = prior + n_win
    srs, srs_xs, _ = frozen_sharpes(core["spy_r"])
    rf, spy_r = core["rf"], core["spy_r"]
    table = {}
    for k, r in {**res, **sched, **pres}.items():
        m = AT.risk_metrics(r["daily"], rf, spy_r)
        m["turnover"] = r["turnover"]
        trial = k in res or k in sched
        m["dsr"] = P10.dsr(r["daily"], rf, n, srs) if trial else None
        m["dsr_xs_spy"] = P10.dsr(r["daily"], spy_r, n, srs_xs) if trial and k != "A_spy" else None
        m["by_episode"] = r.get("by_episode")
        table[k] = m

    ff = load_factors(spec)
    smap = load_sectors(spec)
    lags = spec["factors"]["nw_lags"]
    attr, attr_year = {}, {}
    for k, r in {**res, **pres}.items():
        y = (r["daily"] - ff["RF"].reindex(r["daily"].index)).dropna()
        attr[k] = AT.factor_attribution(y, ff[FACTORS], lags)
        if k in res:
            attr_year[k] = {str(yr): AT.factor_attribution(y[y.index.year == yr], ff[FACTORS], lags)
                            for yr in sorted(set(y.index.year))}

    W = {b["name"]: AT.weights_frame(tg[b["name"]], days) for b in sleeves}
    mcap = P11.fund_panels(spec, core["feed"],
                           lambda fs, sh, c, d: {"mcap": F.vq_mcap(sh, c, d)})["mcap"]
    bench = mcap.where(core["member"])
    bench = bench.div(bench.sum(axis=1), axis=0).fillna(0.0)
    d0 = eps[next(iter(eps))][0]
    bench = bench.loc[bench.index >= d0]
    rets = close.pct_change(fill_method=None)
    bench_r = AT.book_returns(bench, close)
    sector, conc, dds, costs = {}, {}, {}, {}
    for b in sleeves:
        k = b["name"]
        S = W[k].drop(columns=[c for c in W[k].columns if c in NON_STOCK]).loc[bench.index]
        sector[k] = AT.sector_brinson(S, rets, bench, smap)
        sector[k]["known_sector_weight"] = float(
            S[[c for c in S.columns if c in smap.index]].sum().sum() / S.sum().sum())
        conc[k] = concentration(k, tg[k], W[k], sclose, eps, attr)
        dds[k] = dd_anatomy(k, res, pres, W[k], sclose, ff, attr, smap, spec["gaps"]["drawdowns"])
        g, net = MA.perf(gross[k]["daily"], rf), MA.perf(res[k]["daily"], rf)
        costs[k] = {"ar_net": net["ar"], "ar_gross": g["ar"],
                    "drag_ar": g["ar"] - net["ar"], "sharpe_net": net["sharpe"],
                    "sharpe_gross": g["sharpe"],
                    "cost_paid_ann": float(res[k]["cost"].mean() * 252),
                    "turnover_day": res[k]["turnover"],
                    "turnover_ann": res[k]["turnover"] * 252,
                    "trades_per_year": res[k]["n_trades"] / len(eps)}
    timing = {}
    for b in sleeves:
        k = b["name"]
        names = [k] + [f"{k}@{s['name']}" for s in spec["gaps"]["schedules"]]
        ars = [table[x]["ar"] for x in names]
        timing[k] = {"rows": {x: {kk: table[x][kk] for kk in ("ar", "sharpe", "mdd", "turnover")}
                              for x in names},
                     "ar_range": float(max(ars) - min(ars)), "ar_std": float(np.std(ars, ddof=1))}
    known = smap.reindex(bench.columns).notna()
    dd11 = pd.read_csv(REPO / "results/phase11/dev_daily.csv", index_col=0, parse_dates=True)
    repro = {k: float((res[k]["daily"] - dd11[k].reindex(res[k]["daily"].index)).abs().max())
             for k in res if k in dd11.columns}

    pd.DataFrame({**{k: r["daily"] for k, r in {**res, **sched, **pres}.items()},
                  **{f"{k}!gross": r["daily"] for k, r in gross.items()},
                  "bench_capw": bench_r}).to_csv(GAPS_DAILY, float_format="%.10g")
    write_log(log_rows("gaps", table, list(res) + list(sched), n), "gaps")
    out = {"stage": "phase12_gaps", "git_sha": git_sha(), "ts": dt.datetime.now().isoformat(),
           "dev_window": [str(days[0].date()), str(days[-1].date())],
           "holdout_sealed_from": spec["holdout"]["start"], "episodes": list(eps),
           "prior_trials": prior, "n_windows": n_win, "n_trials": n,
           "trial_sharpe_sd": {"total": float(np.std(srs, ddof=1)),
                               "xs_spy": float(np.std(srs_xs, ddof=1))},
           "reproduction_vs_phase11_max_abs_daily_diff": repro,
           "factors_window": [str(ff.index[0].date()), str(ff.index[-1].date())],
           "table": table, "proxy_windows": P10.proxy_windows(
               spec, {**res, **pres}, rf, [b["name"] for b in sleeves]),
           "attribution": attr, "attribution_by_year": attr_year,
           "drawdowns": dds, "costs": costs, "concentration": conc,
           "sector": sector, "timing": timing,
           "benchmark_check": {"corr_spy": float(bench_r.corr(spy_r.reindex(bench_r.index))),
                               "te_vs_spy": float((bench_r - spy_r.reindex(bench_r.index))
                                                  .std() * np.sqrt(252)),
                               "known_sector_cap_share": float(
                                   bench.loc[:, known.values].sum(axis=1).mean())},
           "runtime_s": round(time.time() - t0, 1)}
    GAPS_OUT.write_text(json.dumps(out, indent=1, default=str))
    log(f"n_trials = {prior} + {n_win} = {n}; wrote {GAPS_OUT} ({out['runtime_s']}s)")
    return out


# ---------------------------------------------------------------------------
# part C: candidates


def mf_comp(spec: dict, core: dict, shares: pd.DataFrame) -> pd.DataFrame:
    """The integrated multi-signal composite: equal-weight mean of the
    member-ranked legs in spec.mf, re-ranked among the day's members.
    shares: days x symbols visible (filed < D) shares outstanding."""
    cfg, m = spec["mf"], core["member"]
    q, v, close = core["qv_parts"], core["vq_parts"], core["feed"]["close"]
    ranks = {"mom": P11.member_rank(core["mom"], m),
             "value": P11.member_rank(P11.mean_rank([q["ebit_tev"], v["vq_bm"], v["vq_ep"]], m), m),
             "quality": P11.member_rank(P11.mean_rank([q["gpa"], q["roa"], v["vq_roe"]], m), m),
             "lowrisk": P11.member_rank(-MA.realised_vol(close, cfg["vol_days"]), m),
             "issuance": P11.member_rank(-F.net_issuance(shares, cfg["issuance_lag"]), m)}
    W = pd.DataFrame(1.0, index=core["days"], columns=cfg["legs"])
    comp = P9.weighted_blend({k: ranks[k] for k in cfg["legs"]}, W, cfg["required"])
    return P11.member_rank(comp, m)


def vt_book(spec: dict, core: dict, targets: dict) -> tuple[dict, pd.Series]:
    """Scale the whole book by the conditional vol-target exposure of its
    own cost-free return; the freed share goes to the cash ETF."""
    days = core["days"]
    r = AT.book_returns(AT.weights_frame(targets, days), core["sfeed"]["close"])
    e = MA.cond_vol_exposure(r, **spec["vol_target"]).reindex(days).fillna(1.0)
    return MA.scale_book(targets, e, spec["cash_symbol"]), e


def candidate_targets(spec: dict, core: dict) -> tuple[dict, dict]:
    """{name: {day: book}} for every candidate over all of core's days, and
    the vol-target exposure series of the vt candidates."""
    days, close, cap = core["days"], core["feed"]["close"], spec["max_stock_weight"]
    log("composites: b50, qv, mf")
    shares = P11.fund_panels(spec, core["feed"],
                             lambda fs, sh, c, d: {"shares": F.shares_visible(sh, d)})["shares"]
    comps = {"b50": P11.b50_honest(core), "qv": P11.qv_comp(core),
             "mf": mf_comp(spec, core, shares.reindex(columns=close.columns))}
    tg, expo = {}, {}
    for c in spec["candidates"]:
        if c["kind"] == "hold":
            t = P11.hold_targets(c["weights"], days)
        elif c["kind"] == "sleeve":
            t = sleeve_book(comps[c["comp"]], close, days, c["n"], cap, keep=c.get("keep"))
        else:
            continue                     # mixes are sub-accounts (mix_result), not one book
        if c.get("vt"):
            t, expo[c["name"]] = vt_book(spec, core, t)
        tg[c["name"]] = t
    return tg, expo


def mix_result(res: dict, parts: dict, eps: dict) -> dict:
    """Separate sub-accounts, one per part: capital split by `parts` at each
    episode start, each part traded by the sim on its own, never rebalanced
    against the other inside the episode. Turnover and cost are the
    capital-weighted means of the parts'."""
    by_ep, dailies, costs = {}, [], []
    w = pd.Series(parts)
    for ep, days in eps.items():
        R = pd.DataFrame({p: res[p]["daily"] for p in parts})
        R = R[(R.index >= days[0]) & (R.index <= days[-1])].fillna(0.0)
        E = (1 + R).cumprod() @ w
        r = E / E.shift(1, fill_value=float(w.sum())) - 1
        by_ep[ep] = MA.perf(r)
        dailies.append(r)
        costs.append(sum(wt * res[p]["cost"].reindex(r.index).fillna(0.0) for p, wt in parts.items()))
    return {"by_episode": by_ep, "daily": pd.concat(dailies).sort_index(),
            "cost": pd.concat(costs).sort_index(),
            "turnover": float(sum(wt * res[p]["turnover"] for p, wt in parts.items())),
            "n_trades": sum(res[p]["n_trades"] for p in parts)}


def run_candidates(spec: dict, core: dict, tg: dict, names: list[str], eps: dict) -> dict:
    by = {c["name"]: c for c in spec["candidates"]}
    res = {}
    for k in names:
        log(k)
        c = by[k]
        if c["kind"] == "mix":
            for p in c["parts"]:
                res.setdefault(p, run_book(spec, core, tg[p], eps))
            res[k] = mix_result(res, c["parts"], eps)
        else:
            res[k] = res.get(k) or run_book(spec, core, tg[k], eps)
    return {k: res[k] for k in names}


def summarise(k: str, r: dict, core: dict, ff: pd.DataFrame, lags: int, n: int | None,
              sets: tuple | None) -> dict:
    """Risk table row + FF5/MOM attribution; DSRs when n/sets are given."""
    d = r["daily"]
    m = AT.risk_metrics(d, core["rf"], core["spy_r"])
    m["turnover"] = r["turnover"]
    if "cost" in r:
        m["cost_paid_ann"] = float(r["cost"].mean() * 252)
    y = (d - ff["RF"].reindex(d.index)).dropna()
    a = AT.factor_attribution(y, ff[FACTORS], lags)
    m["ff"] = {k: a[k] for k in ("alpha_ann", "t_alpha", "beta", "r2", "resid_vol_ann", "resid_ir")}
    if sets is not None:
        srs, srs_xs, srs_xs11 = sets
        m["dsr"] = P10.dsr(d, core["rf"], n, srs)
        xs = k != "A_spy"
        m["dsr_xs_spy"] = P10.dsr(d, core["spy_r"], n, srs_xs) if xs else None
        m["dsr_xs_spy_p11conv"] = P10.dsr(d, core["spy_r"], n, srs_xs11) if xs else None
    else:
        m["dsr"] = m["dsr_xs_spy"] = m["dsr_xs_spy_p11conv"] = None
    m["by_episode"] = r["by_episode"]
    return m


def pick_finalists(spec: dict, summ: dict) -> dict:
    cfg, base = spec["finalists"], spec["promotion"]["baseline"]
    pool = [c["name"] for c in spec["candidates"] if c["name"] not in ("A_spy", base, "QV50")]
    ok = [k for k in pool if summ[k]["mdd"] >= summ[base]["mdd"] - cfg["mdd_tol"]]
    ranked = sorted(ok, key=lambda k: -summ[k]["sharpe"])
    fins = ranked[:cfg["k"]] + [k for k in cfg["always"] if k not in ranked[:cfg["k"]]]
    return {"rule": f"top {cfg['k']} by dev Sharpe with dev MDD >= {base} - {cfg['mdd_tol']}, "
                    f"plus {cfg['always']}",
            "eligible_ranked": ranked, "excluded_mdd": sorted(set(pool) - set(ok)),
            "finalists": fins}


def check_picks(tg: dict, names: list[str], win: pd.DataFrame, days=None) -> None:
    for k in names:
        t = tg[k] if days is None else {d: tg[k][d] for d in days}
        bad = pit.non_member_picks(P11.picks_frame(t), win)
        assert bad.empty, f"{k} picked non-members:\n{bad.head()}"


def expo_summary(expo: dict, eps: dict) -> dict:
    return {k: {ep: {"mean": float(e.reindex(d).mean()), "min": float(e.reindex(d).min()),
                     "days_below_1": float((e.reindex(d) < 1).mean())} for ep, d in eps.items()}
            for k, e in expo.items()}


def cmd_dev(spec: dict) -> dict:
    t0 = time.time()
    hstart = pd.Timestamp(spec["holdout"]["start"])
    core = P11.build_core(spec, end_excl=hstart)
    assert core["days"][-1] < hstart, "holdout leaked into dev"
    core["qv_parts"] = P11.fund_panels(spec, core["feed"], F.qv_features)
    eps = P10.dev_episodes(core["days"], spec["dev_start_year"])
    tg, expo = candidate_targets(spec, core)
    names = [c["name"] for c in spec["candidates"]]
    check_picks(tg, [k for k in names if k in tg and k != "A_spy"], core["win"])
    res = run_candidates(spec, core, tg, names, eps)
    pres = P11.score_proxies(spec, core, eps)
    assert stage_trials("gaps") > 0, "run the gaps stage first"
    prior = stage_trials("gaps") + spec["amendment"]["extra_trials"]
    n_win = sum(len(r["by_episode"]) for r in res.values())
    n = prior + n_win
    sets = frozen_sharpes(core["spy_r"])
    ff, lags = load_factors(spec), spec["factors"]["nw_lags"]
    summ = {k: summarise(k, r, core, ff, lags, n, sets) for k, r in res.items()}
    summ.update({k: summarise(k, r, core, ff, lags, None, None) for k, r in pres.items()})
    fin = pick_finalists(spec, summ)
    pd.DataFrame({k: r["daily"] for k, r in {**res, **pres}.items()}).to_csv(
        DEV_DAILY, float_format="%.10g")
    write_log(log_rows("dev", summ, names, n), "dev")
    out = {"stage": "phase12_dev", "git_sha": git_sha(), "ts": dt.datetime.now().isoformat(),
           "dev_window": [str(core["days"][0].date()), str(core["days"][-1].date())],
           "holdout": spec["holdout"], "episodes": list(eps), "prior_trials": prior,
           "n_dev_windows": n_win, "n_trials": n, "summary": summ, "finalists": fin,
           "vol_target_exposure": expo_summary(expo, eps),
           "proxy_windows": P10.proxy_windows(spec, {**res, **pres}, core["rf"],
                                              ["B50_honest", "QV50"] + fin["finalists"]),
           "runtime_s": round(time.time() - t0, 1)}
    DEV_OUT.write_text(json.dumps(out, indent=1, default=str))
    log(f"n_trials = {prior} + {n_win} = {n}; finalists {fin['finalists']}; wrote {DEV_OUT}")
    return out


def promotion(spec: dict, dev: dict, hs: dict, full: dict, fins: list[str]) -> dict:
    cfg = spec["promotion"]
    base = cfg["baseline"]
    bx = full[base]["dsr_xs_spy"]["DSR"]
    checks = {}
    for k in fins:
        d, h, f = dev["summary"][k], hs[k], full[k]
        c = {"dev_sharpe_gt_base": d["sharpe"] > dev["summary"][base]["sharpe"],
             "dev_mdd_ge_base": d["mdd"] >= dev["summary"][base]["mdd"],
             "holdout_sharpe_gt_base": h["sharpe"] > hs[base]["sharpe"],
             "holdout_mdd_ok": h["mdd"] >= hs[base]["mdd"] - cfg["mdd_tol"],
             "full_dsr_xs_ge_base": f["dsr_xs_spy"]["DSR"] >= bx,
             "full_dsr": f["dsr"]["DSR"], "full_dsr_xs_spy": f["dsr_xs_spy"]["DSR"],
             "beats_qv50_holdout_sharpe": h["sharpe"] > hs["QV50"]["sharpe"],
             "proxies_beaten_holdout_sharpe": [p for p in hs if p.startswith("X_")
                                               and h["sharpe"] > hs[p]["sharpe"]]}
        c["shadow"] = all(c[x] for x in ("dev_sharpe_gt_base", "dev_mdd_ge_base",
                                         "holdout_sharpe_gt_base", "holdout_mdd_ok",
                                         "full_dsr_xs_ge_base"))
        c["validated"] = c["shadow"] and c["full_dsr"] >= cfg["min_dsr"]
        checks[k] = c
    win = [k for k, c in checks.items() if c["shadow"]]
    return {"baseline": base, "baseline_full_dsr_xs_spy": bx, "checks": checks,
            "promoted": max(win, key=lambda k: checks[k]["full_dsr_xs_spy"]) if win else None}


def write_candidate(spec: dict, name: str, chk: dict, hs: dict, full: dict, run_id: str) -> Path:
    c = next(x for x in spec["candidates"] if x["name"] == name)
    body = {"strategy": name, "status": "paper_shadow_candidate", "validated": False,
            "live_trading": False, "source": f"configs/experiments/{SPEC_TAG}",
            "definition": c, "mf": spec["mf"] if c.get("comp") == "mf" else None,
            "vol_target": spec["vol_target"] if c.get("vt") else None,
            "core": {"symbol": spec["core_symbol"], "weight": 0.5}, "cash_symbol": spec["cash_symbol"],
            "rebalance_band": spec["rebalance_band"],
            "risk": {"max_position_weight": spec["max_stock_weight"]},
            "membership_csv": spec["membership_csv"],
            "evidence": {"holdout_sharpe": hs[name]["sharpe"], "holdout_mdd": hs[name]["mdd"],
                         "full_dsr": chk["full_dsr"], "full_dsr_xs_spy": chk["full_dsr_xs_spy"],
                         "full_sharpe": full[name]["sharpe"], "run": run_id}}
    CAND_DIR.mkdir(parents=True, exist_ok=True)
    p = CAND_DIR / f"{name.lower()}.yaml"
    p.write_text("# Phase-12 paper-shadow candidate. NOT validated; not read by any paper/live job.\n"
                 + yaml.safe_dump(body, sort_keys=False))
    return p


def cmd_holdout(spec: dict) -> dict:
    if HOLD_OUT.exists():
        sys.exit(f"{HOLD_OUT} exists — the holdout is scored ONCE (predeclared)")
    dev = json.loads(DEV_OUT.read_text())
    fins = dev["finalists"]["finalists"]
    base = spec["promotion"]["baseline"]
    t0 = time.time()
    core = P11.build_core(spec, end_excl=None)
    core["qv_parts"] = P11.fund_panels(spec, core["feed"], F.qv_features)
    h0, h1 = pd.Timestamp(spec["holdout"]["start"]), pd.Timestamp(spec["holdout"]["end"])
    hd = core["days"][(core["days"] >= h0) & (core["days"] <= h1)]
    eps = {"holdout": hd}
    tg, expo = candidate_targets(spec, core)
    names = list(dict.fromkeys(["A_spy", base, "QV50"] + fins))
    check_picks(tg, [k for k in names if k in tg and k != "A_spy"], core["win"], hd)
    res = run_candidates(spec, core, tg, names, eps)
    pres = P11.score_proxies(spec, core, eps)
    n = dev["n_trials"] + sum(len(r["by_episode"]) for r in res.values())
    sets = frozen_sharpes(core["spy_r"])
    ff, lags = load_factors(spec), spec["factors"]["nw_lags"]
    hs = {k: summarise(k, r, core, ff, lags, None, None) for k, r in {**res, **pres}.items()}
    dd = pd.read_csv(DEV_DAILY, index_col=0, parse_dates=True)
    full = {}
    for k, r in {**res, **pres}.items():
        d = pd.concat([dd[k].dropna(), r["daily"]]).sort_index()
        full[k] = summarise(k, {"daily": d, "turnover": None, "by_episode": None}, core, ff, lags,
                            n if k in res else None, sets if k in res else None)
    promo = promotion(spec, dev, hs, full, fins)
    run_id = os.environ.get("GITHUB_RUN_ID", "local")
    if promo["promoted"]:
        k = promo["promoted"]
        promo["config"] = str(write_candidate(spec, k, promo["checks"][k], hs, full, run_id)
                              .relative_to(REPO))
    rows = log_rows("holdout", hs, names, n, re_viewed=("A_spy", base, "QV50"))
    for r in rows:
        r["dsr"] = full[r["candidate"].split(":", 1)[1]]["dsr"]
        r["design_saw_holdout_benchmarks"] = True
    write_log(rows, "holdout")
    out = {"stage": "phase12_holdout", "git_sha": git_sha(), "ts": dt.datetime.now().isoformat(),
           "holdout_window": [str(hd[0].date()), str(hd[-1].date())], "finalists": fins,
           "n_trials": n, "holdout": hs, "full_sample": full, "promotion": promo,
           "vol_target_exposure": expo_summary({k: e for k, e in expo.items() if k in names}, eps),
           "runtime_s": round(time.time() - t0, 1)}
    HOLD_OUT.write_text(json.dumps(out, indent=1, default=str))
    log(f"wrote {HOLD_OUT}: promoted={promo['promoted']} ({out['runtime_s']}s)")
    return out


# ---------------------------------------------------------------------------
# report


def _p(x, f="{:+.1%}"):
    return "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f.format(x)


def gaps_tables(g: dict) -> list[str]:
    T = g["table"]
    L = [f"## Part B (dev {g['dev_window'][0]} .. {g['dev_window'][1]}, "
         f"n_trials after gaps = {g['n_trials']})", "",
         "| book | CAGR | Sharpe | Sortino | MDD | Calmar | xs-SPY AR | IR vs SPY | turnover/day "
         "| DSR | DSR xs-SPY |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, m in T.items():
        if "@" in k:
            continue
        L.append(f"| {k} | {_p(m['ar'])} | {_p(m['sharpe'], '{:.2f}')} | {_p(m['sortino'], '{:.2f}')} "
                 f"| {_p(m['mdd'])} | {_p(m['calmar'], '{:.2f}')} | {_p(m['xs_ar'])} "
                 f"| {_p(m['ir'], '{:.2f}')} | {_p(m['turnover'], '{:.3f}')} "
                 f"| {_p((m['dsr'] or {}).get('DSR'), '{:.2f}')} "
                 f"| {_p((m['dsr_xs_spy'] or {}).get('DSR'), '{:.2f}')} |")
    L += ["", "### FF5 + MOM attribution (daily excess of RF, Newey-West t)", "",
          "| book | mean xs RF | alpha/yr (t) | Mkt | SMB | HML | RMW | CMA | MOM | R² | resid vol | resid IR |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, a in g["attribution"].items():
        bt = " | ".join(f"{a['beta'][f]:+.2f} ({a['t'][f]:+.1f})" for f in FACTORS)
        L.append(f"| {k} | {_p(a['mean_ann'])} | {_p(a['alpha_ann'])} ({a['t_alpha']:+.1f}) | {bt} "
                 f"| {a['r2']:.2f} | {_p(a['resid_vol_ann'])} | {a['resid_ir']:+.2f} |")
    L += ["", "### Where the excess return came from (annualised contributions)", "",
          "| book | alpha | " + " | ".join(FACTORS) + " |", "|---|---|" + "---|" * len(FACTORS)]
    for k, a in g["attribution"].items():
        L.append(f"| {k} | {_p(a['alpha_ann'])} | "
                 + " | ".join(_p(a["contrib_ann"][f]) for f in FACTORS) + " |")
    for k, eps in g["drawdowns"].items():
        prox = [n for n in eps[0]["same_window"]]
        L += ["", f"### {k}: deepest drawdowns", "",
              "| peak | trough | recovered | depth | " + " | ".join(prox)
              + " | mkt part | MOM part | HML part | residual | worst names |",
              "|---|---|---|---|" + "---|" * len(prox) + "---|---|---|---|---|"]
        for e in eps:
            sw = " | ".join(_p(e["same_window"][n]) for n in prox)
            sp = e["excess_split"]
            names = ", ".join(f"{w['symbol']} ({w['sector']}, {w['contrib']:+.1%})"
                              for w in e["worst_names"])
            L.append(f"| {str(e['peak'])[:10]} | {str(e['trough'])[:10]} | "
                     f"{str(e['recovery'])[:10] if e['recovery'] else 'no'} | {_p(e['depth'])} | {sw} "
                     f"| {_p(sp['Mkt-RF'])} | {_p(sp['MOM'])} | {_p(sp['HML'])} | {_p(sp['residual'])} "
                     f"| {names} |")
    L += ["", "### Costs, turnover, concentration", "",
          "| book | AR gross | AR net | cost drag | turnover/yr | trades/yr | mean names | eff. N "
          "| idio var share | resid IR | sector alloc/yr | selection/yr |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, c in g["costs"].items():
        q, s = g["concentration"][k], g["sector"][k]
        L.append(f"| {k} | {_p(c['ar_gross'])} | {_p(c['ar_net'])} | {_p(c['drag_ar'])} "
                 f"| {c['turnover_ann']:.1f}x | {c['trades_per_year']:.0f} | {q['mean_names']:.1f} "
                 f"| {q['effective_n']:.1f} | {q['idio_var_share']:.0%} | {q['resid_ir']:+.2f} "
                 f"| {_p(s['alloc_total'])} | {_p(s['sel_total'])} |")
    for k, s in g["sector"].items():
        act = sorted(s["active_weight"].items(), key=lambda kv: -abs(kv[1]))[:6]
        L += ["", f"{k} largest active sector weights vs cap-weighted members: "
              + ", ".join(f"{a} {v:+.0%}" for a, v in act)]
    L += ["", "### Rebalance-day sensitivity (dev)", "",
          "| book | schedule | AR | Sharpe | MDD | turnover/day |", "|---|---|---|---|---|---|"]
    for k, t in g["timing"].items():
        for name, m in t["rows"].items():
            L.append(f"| {k} | {name.split('@')[1] if '@' in name else 'daily'} | {_p(m['ar'])} "
                     f"| {m['sharpe']:.2f} | {_p(m['mdd'])} | {m['turnover']:.3f} |")
        L.append(f"| {k} | **range / sd** | {_p(t['ar_range'])} / {_p(t['ar_std'])} | | | |")
    return L


def _row(k: str, m: dict) -> str:
    f = m["ff"]
    return (f"| {k} | {_p(m['ar'])} | {_p(m['sharpe'], '{:.2f}')} | {_p(m['sortino'], '{:.2f}')} "
            f"| {_p(m['mdd'])} | {_p(m['calmar'], '{:.2f}')} | {_p(m['xs_ar'])} | {_p(m['ir'], '{:.2f}')} "
            f"| {_p(f['alpha_ann'])} ({f['t_alpha']:+.1f}) | {f['beta']['Mkt-RF']:.2f} "
            f"| {_p(m['turnover'], '{:.3f}')} | {_p((m['dsr'] or {}).get('DSR'), '{:.2f}')} "
            f"| {_p((m['dsr_xs_spy'] or {}).get('DSR'), '{:.2f}')} |")


HEAD = ["| book | CAGR | Sharpe | Sortino | MDD | Calmar | xs-SPY AR | IR vs SPY | FF alpha (t) "
        "| mkt beta | turnover/day | DSR | DSR xs-SPY |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]


def dev_tables(d: dict) -> list[str]:
    S = d["summary"]
    L = ["", f"## Part C dev ({d['episodes'][0]} .. {d['episodes'][-1]}, n_trials = {d['n_trials']})",
         "", *HEAD]
    L += [_row(k, m) for k, m in S.items()]
    yrs = d["episodes"]
    L += ["", "| year | " + " | ".join(k for k in S if not k.startswith("X_")) + " |",
          "|---|" + "---|" * sum(1 for k in S if not k.startswith("X_"))]
    for y in yrs:
        L.append(f"| {y} | " + " | ".join(_p(S[k]["by_episode"][y]["total"])
                                         for k in S if not k.startswith("X_")) + " |")
    L += ["", f"Finalists: {d['finalists']['finalists']} ({d['finalists']['rule']})"]
    return L


def holdout_tables(h: dict) -> list[str]:
    L = ["", f"## Holdout {h['holdout_window'][0]} .. {h['holdout_window'][1]} (scored once, "
         f"n_trials = {h['n_trials']})", "", *HEAD]
    L += [_row(k, m) for k, m in h["holdout"].items()]
    L += ["", "### Full sample (dev + holdout)", "", *HEAD]
    L += [_row(k, m) for k, m in h["full_sample"].items()]
    L += ["", "### Promotion checks", "", "```", json.dumps(h["promotion"], indent=1, default=str), "```"]
    return L


def cmd_report() -> str:
    lines = gaps_tables(json.loads(GAPS_OUT.read_text())) if GAPS_OUT.exists() else []
    if DEV_OUT.exists():
        lines += dev_tables(json.loads(DEV_OUT.read_text()))
    if HOLD_OUT.exists():
        lines += holdout_tables(json.loads(HOLD_OUT.read_text()))
    txt = "\n".join(lines) + "\n"
    TABLES.write_text(txt)
    print(txt)
    return txt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["data", "gaps", "dev", "holdout", "report"])
    args = ap.parse_args()
    spec = load_spec()
    if args.cmd == "data":
        cmd_data(spec)
    elif args.cmd == "gaps":
        cmd_gaps(spec)
    elif args.cmd == "dev":
        cmd_dev(spec)
    elif args.cmd == "holdout":
        cmd_holdout(spec)
    else:
        cmd_report()


if __name__ == "__main__":
    main()
