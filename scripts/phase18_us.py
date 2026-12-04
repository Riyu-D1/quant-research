#!/usr/bin/env python3
"""Phase 18 — edge hunt: a fair leaderboard, a multi-asset trend core with
cash, memory that adapts, an LLM proposer plan, two literature paths.

    uv run python scripts/phase18_us.py data      # free index proxies (FF, FRED) + coverage + QA; no strategy returns
    uv run python scripts/phase18_us.py dev       # era A dev 2007-2023, every stream, ONCE
    uv run python scripts/phase18_us.py mem2      # amendment 2: the memory with a count support, era A dev, ONCE
    uv run python scripts/phase18_us.py holdout   # era A holdout 2024-2026 + era B (real ETFs, books), ONCE
    uv run python scripts/phase18_us.py report    # markdown tables from the jsons (light)

Heavy stages run on GitHub Actions only (.github/workflows/phase18.yml).
Spec (predeclared, sha256 in docs/PHASE18_EDGE_HUNT.md):
configs/experiments/phase18_us.yaml.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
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

from quant_research import attribution as AT  # noqa: E402
from quant_research import brain as BR  # noqa: E402
from quant_research import leaderboard as LB  # noqa: E402
from quant_research import trendcore as TC  # noqa: E402
from quant_research import webdata as W  # noqa: E402

SPEC_PATH = REPO / "configs" / "experiments" / "phase18_us.yaml"
OUT = REPO / "results" / "phase18"
DATA = REPO / "data" / "phase18"
LOG_PATH = REPO / "results" / "holdout_log.jsonl"
SPEC_TAG = "phase18_us.yaml"
UA = "quant-research/1.0 (research; github.com/Riyu-D1/quant-research)"
ERA_A = ["US", "INTL", "UST10", "UST20", "GOLDM", "CASH"]
ARMS = ["MA_A", "MA_B", "MA_C", "MA_D"]


def log(msg: str) -> None:
    print(f"[phase18 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_spec(path: Path = SPEC_PATH) -> dict:
    raw = Path(path).read_bytes()
    return {**yaml.safe_load(raw), "_sha256": hashlib.sha256(raw).hexdigest()}


def once(path: Path) -> None:
    if path.exists():
        sys.exit(f"{path} exists — phase 18 scores each stage ONCE (predeclared)")


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=str))


def git_sha() -> str:
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"], check=False, cwd=REPO,
                          capture_output=True, text=True).stdout.strip()


# ---------------------------------------------------------------------------
# trial accounting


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


def trial_names(spec: dict, stage: str = "holdout") -> list[str]:
    base = [k for k, r in spec["rules"].items() if r.get("trial", True)] + ARMS
    m2 = ["MA_B2", "MA_C2"] if "memory2" in spec else []
    return {"dev": base, "mem2": m2}.get(stage, base + m2)


def memory_cfg2(spec: dict) -> dict:
    """Amendment 2: the memory config with spec['memory2'] merged in."""
    mc = json.loads(json.dumps(spec["memory"]))
    for k, v in spec.get("memory2", {}).items():
        mc[k] = {**mc[k], **v}
    return mc


# ---------------------------------------------------------------------------
# data (no strategy returns)


def get(url: str) -> bytes:
    for i in range(4):
        try:
            r = requests.get(url, headers={"User-Agent": UA}, timeout=120)
            r.raise_for_status()
            return r.content
        except requests.RequestException:
            if i == 3:
                raise
            time.sleep(5 * (i + 1))
    raise RuntimeError(url)


def french(url: str, fetch=get) -> pd.DataFrame:
    z = zipfile.ZipFile(io.BytesIO(fetch(url)))
    df = AT.parse_french_csv(z.read(z.namelist()[0]).decode("latin-1"))
    return df.where(df > -0.99)          # -99.99 = missing


def proxies(spec: dict, fetch=get, sleep=time.sleep) -> pd.DataFrame:
    """Era-A daily total returns on the US trading calendar (FF dates) +
    the raw DGS10 yield (column Y10) for the rates regime."""
    d = spec["data"]
    us, intl, ind = french(d["ff_us"], fetch), french(d["ff_intl"], fetch), french(d["ff_ind49"], fetch)
    days = us.index
    R = pd.DataFrame(index=days)
    R["US"] = us["Mkt-RF"] + us["RF"]
    lv = (1 + (intl["Mkt-RF"] + intl["RF"]).dropna()).cumprod()
    lv = lv.reindex(lv.index.union(days)).ffill().reindex(days)
    R["INTL"] = lv / lv.shift(1) - 1
    R["GOLDM"] = ind["Gold"].reindex(days)
    ys = {}
    for k, b in d["bonds"].items():
        sleep(1.0)                            # FRED robots.txt: Crawl-delay 1
        ys[b["series"]] = W.parse_fred(fetch(d["fred"].format(sid=b["series"])).decode())
        R[k] = TC.bond_tr(ys[b["series"]], b["maturity"], days)
    R["CASH"] = us["RF"]
    R["Y10"] = ys[d["rates_series"]].reindex(days).ffill() if d["rates_series"] in ys else np.nan
    return R[ERA_A + ["Y10"]]


def coverage(R: pd.DataFrame) -> dict:
    out = {}
    for c in R.columns:
        s = R[c]
        v = s.dropna()
        if v.empty:
            out[c] = {"first": None}
            continue
        inner = s.loc[v.index[0]:v.index[-1]]
        out[c] = {"first": str(v.index[0].date()), "last": str(v.index[-1].date()), "n": len(v),
                  "missing_inside": int(inner.isna().sum())}
    return out


def etf_qa(R: pd.DataFrame, etf: pd.DataFrame) -> dict:
    """Proxy vs the real ETF (Alpaca, 2016+): daily return correlation and
    the annualised mean gap. Data quality only — no strategy is scored."""
    pairs = {"INTL": "EFA", "UST10": "IEF", "UST20": "TLT"}
    out = {}
    for p, e in pairs.items():
        if e not in etf:
            continue
        x = pd.concat([R[p], etf[e]], axis=1, keys=["p", "e"]).dropna()
        if len(x) < 250:
            continue
        mx = x.rolling(5).sum().dropna()          # weekly sums absorb the async close of foreign markets
        out[p] = {"etf": e, "days": len(x), "corr_daily": float(x["p"].corr(x["e"])),
                  "corr_5d": float(mx["p"].corr(mx["e"])), "mean_gap_ann": float((x["p"] - x["e"]).mean() * 252)}
    return out


def load_etf_returns(spec14_path: Path = REPO / "configs/experiments/phase14.yaml") -> pd.DataFrame:
    """Era-B real ETFs: SPY from the phase-11 dump, the rest from the
    phase-11 ETF bars (Alpaca SIP, adjustment=all); BIL -> CASH."""
    from quant_research import events as ev
    s14 = yaml.safe_load(spec14_path.read_text())
    prov = REPO / s14["provider"]
    cal = ev.load_calendar(prov)
    spy = pd.Series(ev.load_field(prov, "SPY", cal, "close"), index=cal).replace(0, np.nan)
    etf = pd.read_parquet(REPO / s14["etf_bars"])
    etf["datetime"] = pd.to_datetime(etf["datetime"])
    C = etf.pivot_table(index="datetime", columns="instrument", values="close", aggfunc="last").reindex(cal)
    C["SPY"] = spy
    C = C.ffill()                         # a missing session inside a fund's history = a 0 return (no NaN while held)
    return C.pct_change(fill_method=None).iloc[1:].rename(columns={"BIL": "CASH"})


def cmd_data(spec: dict, fetch=get, etf_returns=None, out_dir: Path = OUT, data_dir: Path = DATA) -> dict:
    R = proxies(spec, fetch)
    data_dir.mkdir(parents=True, exist_ok=True)
    R.to_parquet(data_dir / "proxies.parquet")
    cov = coverage(R)
    end = min(pd.Timestamp(v["last"]) for k, v in cov.items() if k in ERA_A)
    qa = {}
    try:
        er = load_etf_returns() if etf_returns is None else etf_returns
        qa = etf_qa(R, er)
    except (FileNotFoundError, OSError, KeyError) as e:
        qa = {"skipped": f"{type(e).__name__}: {e}"[:200]}
    res = {"stage": "phase18_data", "git_sha": git_sha(), "spec_sha256": spec["_sha256"], "coverage": cov,
           "era_a_common_end": str(end.date()), "etf_qa": qa,
           "note": "no strategy returns; QA compares proxies with the real ETFs (data quality only)"}
    write_json(out_dir / "data.json", res)
    log(json.dumps(res)[:3000])
    return res


# ---------------------------------------------------------------------------
# books


def assets_for(spec: dict, era: str) -> dict:
    return spec["assets_a"] if era == "a" else spec["assets_b"]


def build_books(spec: dict, R: pd.DataFrame, era: str, start: str) -> dict[str, dict]:
    """Every rule of the spec on one era's returns, after costs."""
    univ, costs, assets = spec["universe"][era], spec["costs"], assets_for(spec, era)
    R = R[[c for c in R.columns if c in set(assets) | {"CASH"}]]
    pn = TC.Panel(R)
    c, er = LB.cost_vectors(list(R.columns), assets, costs)
    fee = costs["sell_fee_bps"] / 1e4
    sims = {}
    for k, rule in spec["rules"].items():
        if rule["kind"] == "wf":
            continue
        tg = TC.rule_targets(rule, pn, univ)
        sims[k] = {**LB.simulate(R, tg, c, er, fee, costs["band"], costs["lag"], start=start), "targets": tg}
        log(f"era {era}: {k} built")
    for k, rule in spec["rules"].items():
        if rule["kind"] != "wf":
            continue
        tg, picks = TC.wf_targets(rule, {p: sims[p]["targets"] for p in rule["pool"]},
                                  {p: sims[p]["daily"] for p in rule["pool"]}, R["CASH"], R.index, pd.Timestamp(start))
        sims[k] = {**LB.simulate(R, tg, c, er, fee, costs["band"], costs["lag"], start=start), "targets": tg,
                   "picks": picks}
    return sims


def memory_arms(spec: dict, sleeves: pd.DataFrame, regs: pd.DataFrame, era: str, cash: pd.Series,
                seeds: int | None = None, mc: dict | None = None, arms: tuple = ("A", "B", "D"),
                suffix: str = "") -> dict:
    """The four-way ablation: targets over sleeves -> after-cost books."""
    mc = spec["memory"] if mc is None else mc
    sc = mc["sleeves"][era]
    eq, tc, cs = sc["equity"], "TC", sc["cash"]
    base = {**{s: 1 / (len(eq) + 1) for s in eq}, tc: 1 / (len(eq) + 1)}
    S = list(sleeves.columns)
    Rs = sleeves.copy()
    if "CASH" not in Rs:
        Rs["CASH"] = cash.reindex(Rs.index).fillna(0.0)
    sa = {s: {"hs_bps": spec["sleeve_cost_bps"]["equity_book" if s in ("QV50p", "B50p") else "etf"]
              - spec["costs"]["slip_bps"]} for s in Rs.columns}
    c, er = LB.cost_vectors(list(Rs.columns), sa, spec["costs"])
    fee = spec["costs"]["sell_fee_bps"] / 1e4

    def sim(tg):
        return LB.simulate(Rs, tg, c, er * 0, fee, spec["costs"]["band"], spec["costs"]["lag"], start=Rs.index[0])
    out = {}
    for code in arms:
        arm = f"MA_{code}" + (suffix if code in "BC" else "")
        a = BR.run_arm(code, sleeves[S], regs, mc, base, eq, tc, cs)
        out[arm] = {**sim(a["targets"]), **{k: v for k, v in a.items() if k != "targets"}}
        log(f"era {era}: memory arm {arm} built")
    n = mc["shuffles"] if seeds is None else seeds
    out[f"MA_C{suffix}_runs"] = []
    for i in range(n):
        a = BR.run_arm("C", sleeves[S], regs, mc, base, eq, tc, cs, seed=mc["seed"] * 1000 + i)
        out[f"MA_C{suffix}_runs"].append(sim(a["targets"])["daily"])
    log(f"era {era}: {n} shuffled-memory runs built")
    return out


def sleeves_a(sims: dict, R: pd.DataFrame, spec: dict) -> pd.DataFrame:
    er = spec["assets_a"]["CASH"]["er"] / 252
    return pd.DataFrame({"US": sims["SPY"]["daily"], "TC": sims[spec["memory"]["sleeves"]["a"]["tc"]]["daily"],
                         "CASH": R["CASH"].reindex(sims["SPY"]["daily"].index) - er})


def regs_for(level: pd.Series, rates: pd.Series, days: pd.DatetimeIndex, spec: dict) -> pd.DataFrame:
    return TC.regimes(level, rates, TC.month_ends(days), spec["memory"]["regime"])


def score_all(sims: dict, cash: pd.Series, a: str, b: str, bench: str = "SPY") -> dict[str, dict]:
    sp = LB.window(sims[bench]["daily"], a, b)
    out = {}
    for k, s in sims.items():
        if not isinstance(s, dict) or "daily" not in s:
            continue
        r = LB.window(s["daily"], a, b)
        out[k] = LB.score(r, cash, sp if k != bench else None, s.get("cost"), s.get("turnover"))
    return out


def shuffle_stats(runs: list[pd.Series], cash: pd.Series, a: str, b: str) -> tuple[dict, int]:
    sh = np.array([LB.score(LB.window(r, a, b), cash)["sharpe"] for r in runs])
    med = int(np.argsort(sh)[len(sh) // 2])
    return {"n": len(sh), "mean": float(sh.mean()), "p05": float(np.quantile(sh, 0.05)),
            "p50": float(np.median(sh)), "p95": float(np.quantile(sh, 0.95))}, med


def era_a(spec: dict, R: pd.DataFrame, seeds: int | None = None, base_arms: bool = True,
          mem2: bool = False) -> tuple[dict, dict]:
    start = spec["sample"]["a_sim_start"]
    R = R[R.index >= pd.Timestamp(start) - pd.Timedelta(days=800)]
    sims = build_books(spec, R[ERA_A], "a", start)
    sl = sleeves_a(sims, R, spec)
    lvl = TC.levels(R[["US"]])["US"]
    regs = regs_for(lvl, R["Y10"], sl.index, spec)
    mem = memory_arms(spec, sl, regs, "a", R["CASH"], seeds) if base_arms else {}
    if mem2:
        mem.update(memory_arms(spec, sl, regs, "a", R["CASH"], seeds, memory_cfg2(spec), ("B",), "2"))
    return sims, mem


def add_memory(sims: dict, mem: dict, cash: pd.Series, a: str, b: str) -> dict:
    """Shuffled-control stats per control (MA_C, MA_C2); its median-seed run
    stands in for the arm on the leaderboard."""
    stats = {}
    for key in [k for k in mem if k.endswith("_runs")]:
        arm = key[:-5]
        stats[arm], med = shuffle_stats(mem[key], cash, a, b)
        sims[arm] = {"daily": mem[key][med]}
    sims.update({k: v for k, v in mem.items() if not k.endswith("_runs")})
    return stats


def dsr_all(m: dict[str, dict], daily: dict[str, pd.Series], cash: pd.Series, names: list[str], n: int) -> None:
    srs = [m[k]["sharpe"] for k in names if k in m]
    for k in m:
        m[k]["dsr"] = LB.dsr(daily[k], cash, n, srs)


def memory_verdict(m: dict, shuf: dict, s: str = "") -> dict:
    b, a, d, c = m[f"MA_B{s}"]["sharpe"], m["MA_A"]["sharpe"], m["MA_D"]["sharpe"], shuf[f"MA_C{s}"]["p95"]
    return {"B_gt_A": b > a, "B_gt_D": b > d, "B_gt_C95": b > c, "dev_pass": bool(b > a and b > d and b > c)}


def slim(m: dict) -> dict:
    return {k: v for k, v in m.items() if k not in ("start", "end")}


def cmd_dev(spec: dict, R: pd.DataFrame | None = None, out_dir: Path = OUT, log_path: Path = LOG_PATH,
            seeds: int | None = None) -> dict:
    once(out_dir / "dev.json")
    R = pd.read_parquet(DATA / "proxies.parquet") if R is None else R
    h0 = pd.Timestamp(spec["sample"]["holdout"][0])
    R = R[R.index < h0]                                 # the holdout is never read in dev
    a, b = spec["sample"]["dev"]
    log(f"era A {R.index[0].date()} .. {R.index[-1].date()} (dev slice)")
    sims, mem = era_a(spec, R, seeds)
    cash = R["CASH"]
    shuf = add_memory(sims, mem, cash, a, b)
    m = score_all(sims, cash, a, b)
    names = trial_names(spec, "dev")
    n = n_trials("dev", spec["trials"]["dev"], log_path)
    dsr_all(m, {k: LB.window(sims[k]["daily"], a, b) for k in m}, cash, names, n)
    spy = m["SPY"]
    judged = {k: {"edge_dev": LB.judge_edge(m[k], spy, spec["bar"]),
                  "shadow_dev": LB.judge_shadow(m[k], spy, m["R6040"], m["R200"], spec["bar"])} for k in names}
    res = {"stage": "phase18_dev", "git_sha": git_sha(), "spec_sha256": spec["_sha256"], "n_trials": n,
           "window": [a, b], "metrics": {k: slim(v) for k, v in m.items()}, "judged": judged,
           "memory": {"shuffled_sharpe": shuf["MA_C"], "verdict": memory_verdict(m, shuf),
                      "brier_B": mem["MA_B"].get("brier"), "rules_archived_B": mem["MA_B"].get("archive"),
                      "active_rule_months_B": int((mem["MA_B"]["stats"]["rule"] != "").sum())},
           "wf_picks": {str(k): v for k, v in sims["WF"]["picks"].items() if k >= 2007}}
    write_json(out_dir / "dev.json", res)
    pd.DataFrame({k: LB.window(sims[k]["daily"], a, b) for k in m}).to_csv(out_dir / "dev_daily.csv",
                                                                           float_format="%.10g")
    write_log("dev", LB.trial_rows("dev", SPEC_TAG, git_sha(), {k: m[k] for k in names}, n), log_path)
    log(f"dev: n_trials {n}; edge passes on dev parts: "
        f"{[k for k, j in judged.items() if all(v for kk, v in j['edge_dev'].items() if kk != 'pass')]}")
    return res


def cmd_mem2(spec: dict, R: pd.DataFrame | None = None, out_dir: Path = OUT, log_path: Path = LOG_PATH,
             seeds: int | None = None) -> dict:
    """Amendment 2, once: MA_B2 / MA_C2 on era-A dev, judged against the
    dev stage's MA_A and MA_D (rebuilt here; they must reproduce dev.json)."""
    once(out_dir / "mem2.json")
    dev = json.loads((out_dir / "dev.json").read_text())
    R = pd.read_parquet(DATA / "proxies.parquet") if R is None else R
    R = R[R.index < pd.Timestamp(spec["sample"]["holdout"][0])]
    a, b = spec["sample"]["dev"]
    sims, mem = era_a(spec, R, seeds, base_arms=False, mem2=True)
    cash = R["CASH"]
    shuf = add_memory(sims, mem, cash, a, b)
    m = score_all(sims, cash, a, b)
    names = trial_names(spec, "mem2")
    for k in ("SPY", "RGTAA"):
        if abs(m[k]["sharpe"] - dev["metrics"][k]["sharpe"]) > 1e-9:
            sys.exit(f"{k} does not reproduce dev.json — stopping before any memory score")
    n = n_trials("mem2", spec["trials"]["mem2"], log_path)
    srs = [dev["metrics"][k]["sharpe"] for k in dev["judged"]] + [m[k]["sharpe"] for k in names]
    for k in names:
        m[k]["dsr"] = LB.dsr(LB.window(sims[k]["daily"], a, b), cash, n, srs)
    both = {**dev["metrics"], **m}
    spy = dev["metrics"]["SPY"]
    res = {"stage": "phase18_mem2", "git_sha": git_sha(), "spec_sha256": spec["_sha256"], "n_trials": n,
           "window": [a, b], "metrics": {k: slim(m[k]) for k in names},
           "judged": {k: {"edge_dev": LB.judge_edge(m[k], spy, spec["bar"]),
                          "shadow_dev": LB.judge_shadow(m[k], spy, both["R6040"], both["R200"], spec["bar"])}
                      for k in names},
           "memory": {"shuffled_sharpe": shuf["MA_C2"], "verdict": memory_verdict(both, shuf, "2"),
                      "brier_B2": mem["MA_B2"].get("brier"), "rules_archived_B2": mem["MA_B2"].get("archive"),
                      "active_rule_months_B2": int((mem["MA_B2"]["stats"]["rule"] != "").sum()),
                      "rules_used_B2": mem["MA_B2"]["stats"]["rule"].value_counts().to_dict()}}
    write_json(out_dir / "mem2.json", res)
    write_log("mem2", LB.trial_rows("mem2", SPEC_TAG, git_sha(), {k: m[k] for k in names}, n), log_path)
    log(f"mem2: n_trials {n}; verdict {res['memory']['verdict']}")
    return res


# ---------------------------------------------------------------------------
# holdout: era A 2024-2026 once, then era B on real ETFs and the books


def book_records(spec: dict) -> pd.DataFrame:
    d13 = pd.read_csv(REPO / "results/phase13/dev_daily.csv", index_col=0, parse_dates=True)
    d15 = pd.read_csv(REPO / "results/phase15/replay_daily.csv", index_col=0, parse_dates=True)
    return pd.DataFrame({"SPY_rec": d13["A_spy"], "B50p": d13["B50p"], "QV50p": d13["QV50p"], "META": d15["META"]})


def era_b(spec: dict, Rb: pd.DataFrame, books: pd.DataFrame, rates: pd.Series, seeds: int | None = None) -> tuple:
    start = spec["sample"]["b_sim_start"]
    sims = build_books(spec, Rb, "b", start)
    days = sims["SPY"]["daily"].index
    bk = books.reindex(days)
    sl = pd.DataFrame({"SPY": bk["SPY_rec"], "QV50p": bk["QV50p"], "B50p": bk["B50p"],
                       "TC": sims[spec["memory"]["sleeves"]["b"]["tc"]]["daily"]})
    sl = sl[sl.notna().all(axis=1)]
    lvl = TC.levels(Rb[["SPY"]])["SPY"]
    regs = regs_for(lvl, rates, sl.index, spec)
    regs = regs[regs.index >= sl.index[0]]
    mem = memory_arms(spec, sl, regs, "b", Rb["CASH"], seeds)
    if "memory2" in spec:
        mem.update(memory_arms(spec, sl, regs, "b", Rb["CASH"], seeds, memory_cfg2(spec), ("B",), "2"))
    for k in ("B50p", "QV50p", "META", "SPY_rec"):
        sims[k] = {"daily": books[k].dropna()}
    return sims, mem


def cmd_holdout(spec: dict, R: pd.DataFrame | None = None, Rb: pd.DataFrame | None = None,
                books: pd.DataFrame | None = None, out_dir: Path = OUT, log_path: Path = LOG_PATH,
                seeds: int | None = None) -> dict:
    once(out_dir / "holdout.json")
    if not (out_dir / "dev.json").exists():
        sys.exit("dev.json missing — the holdout runs only after the dev stage")
    dev = json.loads((out_dir / "dev.json").read_text())
    m2 = "memory2" in spec
    if m2:
        if not (out_dir / "mem2.json").exists():
            sys.exit("mem2.json missing — amendment 2 is scored on dev before the holdout")
        mm = json.loads((out_dir / "mem2.json").read_text())
        dev["metrics"].update(mm["metrics"])
        dev["memory"]["verdict2"] = mm["memory"]["verdict"]
    R = pd.read_parquet(DATA / "proxies.parquet") if R is None else R
    a, b = spec["sample"]["holdout"]
    end = min(pd.Timestamp(b), R[ERA_A].dropna().index[-1])
    R = R[R.index <= end]
    sims, mem = era_a(spec, R, seeds, mem2=m2)
    cash = R["CASH"]
    shuf = add_memory(sims, mem, cash, a, str(end.date()))
    m = score_all(sims, cash, a, str(end.date()))
    full = score_all(sims, cash, spec["sample"]["dev"][0], str(end.date()))
    names = trial_names(spec)
    n = n_trials("holdout", spec["trials"]["holdout"], log_path)
    dsr_all(full, {k: LB.window(sims[k]["daily"], spec["sample"]["dev"][0], str(end.date())) for k in full},
            cash, names, n)
    log("era B: real ETFs + committed books")
    Rb = load_etf_returns() if Rb is None else Rb
    books = book_records(spec) if books is None else books
    ba, bb = spec["sample"]["era_b"]
    bb = str(min(pd.Timestamp(bb), Rb.dropna(how="all").index[-1], books.dropna().index[-1]).date())
    simb, memb = era_b(spec, Rb, books, R["Y10"] if "Y10" in R else pd.Series(dtype=float), seeds)
    shufb = add_memory(simb, memb, Rb["CASH"], ba, bb)
    mb = score_all(simb, Rb["CASH"], ba, bb)
    dm, spy_d = dev["metrics"], dev["metrics"]["SPY"]
    final = {}
    for k in names:
        final[k] = {"edge": LB.judge_edge(dm[k] | {"dsr": dm[k].get("dsr")}, spy_d, spec["bar"], m[k], m["SPY"],
                                          mb[k], mb),
                    "shadow": LB.judge_shadow(dm[k], spy_d, dm["R6040"], dm["R200"], spec["bar"], m[k], m["SPY"])}
    mv = dev["memory"]["verdict"]
    mem_count = bool(mv["dev_pass"] and m["MA_B"]["sharpe"] > m["MA_A"]["sharpe"])
    mem_count2 = bool(m2 and dev["memory"]["verdict2"]["dev_pass"] and m["MA_B2"]["sharpe"] > m["MA_A"]["sharpe"])
    res = {"stage": "phase18_holdout", "git_sha": git_sha(), "spec_sha256": spec["_sha256"], "n_trials": n,
           "window": [a, str(end.date())], "metrics": {k: slim(v) for k, v in m.items()},
           "full_2007": {k: slim(v) for k, v in full.items()},
           "era_b": {"window": [ba, bb], "metrics": {k: slim(v) for k, v in mb.items()},
                     "memory": {"shuffled_sharpe": shufb, "verdict": memory_verdict(mb, shufb),
                                "verdict2": memory_verdict(mb, shufb, "2") if m2 else None,
                                "brier_B": memb["MA_B"].get("brier"),
                                "brier_B2": memb["MA_B2"].get("brier") if m2 else None},
                     "wf_picks": {str(k): v for k, v in simb["WF"]["picks"].items()}},
           "memory": {"shuffled_sharpe": shuf, "counts": mem_count, "counts_amended": mem_count2,
                      "brier_B": mem["MA_B"].get("brier"), "brier_B2": mem["MA_B2"].get("brier") if m2 else None},
           "final": final, "passed_edge": [k for k, v in final.items() if v["edge"]["pass"]],
           "passed_shadow": [k for k, v in final.items() if v["shadow"]["pass"]]}
    write_json(out_dir / "holdout.json", res)
    pd.DataFrame({k: LB.window(sims[k]["daily"], a, str(end.date())) for k in m}).to_csv(
        out_dir / "holdout_daily.csv", float_format="%.10g")
    pd.DataFrame({k: LB.window(simb[k]["daily"], ba, bb) for k in mb}).to_csv(out_dir / "era_b_daily.csv",
                                                                             float_format="%.10g")
    rows = LB.trial_rows("holdout", SPEC_TAG, git_sha(), {f"A:{k}": m[k] for k in names}, n) + \
        LB.trial_rows("holdout", SPEC_TAG, git_sha(), {f"B:{k}": mb[k] for k in names}, n)
    write_log("holdout", rows, log_path)
    log(f"holdout: n_trials {n}; edge {res['passed_edge']}; shadow {res['passed_shadow']}; memory counts {mem_count}")
    return res


# ---------------------------------------------------------------------------
# report


def _p(x, f="{:+.1%}"):
    return "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f.format(x)


def table(m: dict, keys: list[str], dsr: bool = False) -> list[str]:
    h = "| book | CAGR | vol | Sharpe | max DD | IR vs SPY | cost/yr | turnover/yr |" + (" DSR |" if dsr else "")
    out = [h, "|" + "---|" * (h.count("|") - 1)]
    for k in keys:
        if k not in m:
            continue
        x = m[k]
        out.append(f"| {k} | {_p(x['ar'])} | {_p(x.get('vol'), '{:.1%}')} | {_p(x['sharpe'], '{:.2f}')} | "
                   f"{_p(x['mdd'])} | {_p(x.get('ir'), '{:+.2f}')} | {_p(x.get('cost_ann'), '{:.2%}')} | "
                   f"{_p(x.get('turnover_ann'), '{:.2f}')} |" + (f" {_p((x.get('dsr') or {}).get('DSR'), '{:.2f}')} |"
                                                               if dsr else ""))
    return out


def cmd_report(spec: dict, out_dir: Path = OUT) -> str:
    keys = ["SPY"] + trial_names(spec, "holdout")
    L = ["# Phase 18 tables (generated by scripts/phase18_us.py report)", ""]
    if (out_dir / "dev.json").exists():
        d = json.loads((out_dir / "dev.json").read_text())
        L += [f"## Era A dev {d['window'][0]} .. {d['window'][1]} (index proxies, after costs; n = {d['n_trials']})",
              ""] + table(d["metrics"], keys, True)
        L += ["", f"Memory: {json.dumps(d['memory'], default=str)}", ""]
    if (out_dir / "mem2.json").exists():
        d2 = json.loads((out_dir / "mem2.json").read_text())
        L += [f"## Amendment 2: memory with a count support (era A dev; n = {d2['n_trials']})", ""] + \
            table(d2["metrics"], list(d2["metrics"]), True)
        L += ["", f"Memory (amended): {json.dumps(d2['memory'], default=str)}", ""]
    if (out_dir / "holdout.json").exists():
        h = json.loads((out_dir / "holdout.json").read_text())
        L += [f"## Era A holdout {h['window'][0]} .. {h['window'][1]} (once; n = {h['n_trials']})", ""] + \
            table(h["metrics"], keys)
        L += ["", f"## Era A 2007 .. {h['window'][1]} (dev + holdout)", ""] + table(h["full_2007"], keys, True)
        eb = h["era_b"]
        L += ["", f"## Era B {eb['window'][0]} .. {eb['window'][1]} (real ETFs + committed books)", ""] + \
            table(eb["metrics"], keys + ["SPY_rec", "B50p", "QV50p", "META"])
        L += ["", f"Era B memory: {json.dumps(eb['memory'], default=str)}"]
        L += ["", f"Edge passes: {h['passed_edge']}; shadow-worthy: {h['passed_shadow']}; "
                  f"memory counts: {h['memory']['counts']}; amended memory counts: {h['memory'].get('counts_amended')}", ""]
    text = "\n".join(L) + "\n"
    (out_dir / "tables.md").write_text(text)
    return text


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["data", "dev", "mem2", "holdout", "report"])
    a = ap.parse_args()
    spec = load_spec()
    {"data": cmd_data, "dev": cmd_dev, "mem2": cmd_mem2, "holdout": cmd_holdout, "report": cmd_report}[a.cmd](spec)


if __name__ == "__main__":
    main()
