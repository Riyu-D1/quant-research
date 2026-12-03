#!/usr/bin/env python3
"""Phase 16 — event flags for the META paper bot: what works, and does it help?

    uv run python scripts/phase16_us.py probe    # which free sources + LLM routes answer from here (light)
    uv run python scripts/phase16_us.py check    # history -> flags, coverage, sub-book targets; no returns
    uv run python scripts/phase16_us.py dev      # event study + overlays + META, ONCE (Actions only)
    uv run python scripts/phase16_us.py report   # markdown tables from results/phase16/dev.json (light)

Spec (predeclared, sha256 in docs/PHASE16_EVENT_MONITOR.md):
configs/experiments/phase16_us.yaml; the rules under test are the live
ones in configs/meta_events.yaml (quant_research.eventflags).
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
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

import live_holdout as LH  # noqa: E402
import meta_bot as MB  # noqa: E402
import phase8_us as P8  # noqa: E402
import phase10_us as P10  # noqa: E402
import phase11_us as P11  # noqa: E402
import phase12_us as P12  # noqa: E402
import phase14_us as P14  # noqa: E402
from quant_research import attribution as AT  # noqa: E402
from quant_research import eventflags as EF  # noqa: E402
from quant_research import events as ev  # noqa: E402
from quant_research import experts as EX  # noqa: E402
from quant_research import fundamentals as F  # noqa: E402
from quant_research import meta as MT  # noqa: E402
from quant_research import multiasset as MA  # noqa: E402
from quant_research import webdata as W  # noqa: E402

SPEC_PATH = REPO / "configs" / "experiments" / "phase16_us.yaml"
OUT = REPO / "results" / "phase16"
SPEC_TAG = "phase16_us.yaml"
ET = "America/New_York"
HZ = {"1d": 1, "5d": 5}


def log(msg: str) -> None:
    print(f"[phase16 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_spec(path: Path = SPEC_PATH) -> dict:
    raw = Path(path).read_bytes()
    spec = yaml.safe_load(raw)
    spec["_sha256"] = hashlib.sha256(raw).hexdigest()
    return spec


# ---------------------------------------------------------------------------
# probe: which free sources and LLM routes answer from this machine


def cmd_probe(mcfg: dict, out_dir: Path = OUT, fx: W.Fetcher | None = None, post=requests.post) -> dict:
    ev_cfg, now = mcfg["events"], pd.Timestamp.now(tz="UTC")
    fx = fx or W.Fetcher(mcfg["web"], REPO / "build" / "p16_cache")
    res: dict = {"stage": "phase16_probe", "git_sha": P12.git_sha(), "now": str(now),
                 "run": os.environ.get("GITHUB_RUN_ID", "local"), "sources": {}, "llm": {}}
    ctx: dict = {}

    def rec(group: str, name: str, fn) -> None:
        t0 = time.time()
        try:
            r = fn()
        except W.Blocked as e:
            r = {"ok": False, "skipped": str(e)}
        except Exception as e:  # noqa: BLE001 — a dead source is the finding, not a crash
            r = {"ok": False, "error": f"{type(e).__name__}: {e}"[:300]}
        r["seconds"] = round(time.time() - t0, 2)
        res[group][name] = r
        log(f"{group}/{name}: {json.dumps(r, default=str)[:300]}")

    def sec_index():
        for k in range(1, 8):
            d = (now.tz_convert(ET) - pd.Timedelta(days=k)).tz_localize(None).normalize()
            if d.weekday() >= 5:
                continue
            url = f"https://www.sec.gov/Archives/edgar/daily-index/{d.year}/QTR{(d.month - 1) // 3 + 1}/form.{d:%Y%m%d}.idx"
            try:
                ctx["idx"] = W.parse_daily_index(fx.get(url, ttl_s=3600).text, mcfg["web"]["sec_forms"])
            except requests.HTTPError:
                continue
            return {"ok": True, "day": f"{d:%Y-%m-%d}", "rows": len(ctx["idx"]),
                    "by_form": ctx["idx"]["form"].value_counts().to_dict()}
        return {"ok": False, "error": "no daily index in the last week"}

    def sec_8k():
        r = ctx["idx"][ctx["idx"]["form"] == "8-K"].iloc[0]
        h = W.parse_header(fx.get(f"https://www.sec.gov/Archives/edgar/data/{r.cik}/{r.accession.replace('-', '')}/"
                                  f"{r.accession}.hdr.sgml").text)
        return {"ok": bool(h["accepted"]), "items": h["items"], "accepted_utc": h["accepted"]}

    def sec_form4():
        r = ctx["idx"][ctx["idx"]["form"] == "4"].iloc[0]
        tx = W.parse_form4(fx.get(f"https://www.sec.gov/Archives/{r.path}").text)
        return {"ok": True, "rows": len(tx), "codes": sorted(set(tx["code"]))}

    def submissions():
        sub = W.parse_submissions(fx.get("https://data.sec.gov/submissions/CIK0000320193.json").json())
        return {"ok": len(sub) > 0, "filings": len(sub), "latest_accepted": sub["accepted"].max()}

    def rss(url):
        def f():
            items = W.parse_rss(fx.get(url).text)
            tk = (items["title"] + " " + items["summary"]).map(W.tickers_in)
            return {"ok": len(items) > 0, "items": len(items), "with_ticker": int(tk.map(len).gt(0).sum())}
        return f

    def gdelt():
        q = requests.utils.quote('"Apple" sourcelang:english')
        txt = fx.get(f"https://api.gdeltproject.org/api/v2/doc/doc?query={q}&mode=artlist&maxrecords=20"
                     f"&timespan=1d&format=json").text
        art = W.parse_gdelt_articles(txt)
        return {"ok": len(art) > 0, "articles": len(art), "note": "" if len(art) else txt[:120]}

    def fred():
        s = W.parse_fred(fx.get("https://fred.stlouisfed.org/graph/fredgraph.csv?id=VIXCLS", ttl_s=3600).text)
        return {"ok": len(s) > 0, "rows": len(s), "last": f"{s.index[-1]:%Y-%m-%d}"}

    def page(url, needle):
        def f():
            t = fx.get(url, ttl_s=3600).text
            return {"ok": needle.lower() in t.lower(), "bytes": len(t)}
        return f

    def fred_api():
        try:
            return {"ok": True, "body": fx.get("https://api.stlouisfed.org/fred/releases/dates?file_type=json").text[:160]}
        except requests.HTTPError as e:
            return {"ok": False, "status": e.response.status_code, "body": e.response.text[:160]}

    def alpaca():
        key = os.environ.get("ALPACA_API_KEY", "")
        sec = os.environ.get("ALPACA_API_SECRET") or os.environ.get("ALPACA_SECRET_KEY", "")
        if not key or not sec:
            return {"ok": False, "skipped": "no ALPACA_API_KEY / ALPACA_API_SECRET in this job"}
        df = EF.fetch_alpaca_news(key, sec, now - pd.Timedelta(hours=24), now, ev_cfg)
        uni = set(MB.universe(mcfg))
        df = df[df["symbols"].str.split(" ").map(lambda x: bool(set(x) & uni))]
        ctx["news"] = df
        lag = (now - pd.to_datetime(df["created_at"], utc=True).max()).total_seconds() / 60 if len(df) else None
        return {"ok": len(df) > 0, "universe_articles_24h": len(df),
                "minutes_since_newest": round(lag, 1) if lag is not None else None}

    for name, fn in (("sec_daily_index", sec_index), ("sec_8k_header", sec_8k), ("sec_form4", sec_form4),
                     ("sec_submissions_json", submissions),
                     ("prnewswire_rss", rss(mcfg["web"]["rss"][0])), ("globenewswire_rss", rss(mcfg["web"]["rss"][1])),
                     ("gdelt_doc_artlist", gdelt), ("fred_series_csv", fred),
                     ("fred_release_calendar_page", page("https://fred.stlouisfed.org/releases/calendar", "release")),
                     ("fred_api_release_dates_keyless", fred_api),
                     ("fomc_calendar_page", page("https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm", "FOMC")),
                     ("bls_release_schedule_page", page("https://www.bls.gov/schedule/news_release/cpi.htm", "Consumer Price")),
                     ("alpaca_news", alpaca)):
        rec("sources", name, fn)

    def github_models():
        tok = os.environ.get("GITHUB_TOKEN", "")
        if not tok:
            return {"ok": False, "skipped": "no GITHUB_TOKEN in this job"}
        r = post("https://models.github.ai/inference/chat/completions", timeout=60,
                 headers={"Authorization": f"Bearer {tok}", "Accept": "application/vnd.github+json"},
                 json={"model": "openai/gpt-4o-mini", "messages": [{"role": "user", "content": "Say OK."}],
                       "max_tokens": 5})
        return {"ok": r.ok and '"choices"' in r.text, "status": r.status_code,
                "content_type": r.headers.get("content-type", ""), "body": r.text[:200]}

    def items():
        news = ctx.get("news", pd.DataFrame())
        if news.empty:
            return pd.DataFrame(columns=["item_id", "symbol", "available_at", "text", "url"])
        it = news.assign(symbol=news["symbols"].str.split(" ")).explode("symbol")
        it = it[it["symbol"].isin(set(MB.universe(mcfg)))].drop_duplicates("id").head(40)
        return pd.DataFrame({"item_id": "alpaca:" + it["id"] + ":" + it["symbol"], "symbol": it["symbol"],
                             "available_at": it["created_at"], "text": it["headline"], "url": it["url"]})

    def label(llm: dict, token: str, n: int = 40):
        def f():
            it = items().head(n)
            if it.empty:
                return {"ok": False, "note": "no news to label"}
            c = {**ev_cfg, "llm": {**ev_cfg["llm"], **llm, "max_items_per_run": len(it)}}
            lf, st = EF.llm_flags(it, c, post, token=token)
            ctx[f"lf:{llm['model']}"] = lf
            rf = EF.rule_flags(it, pd.DataFrame(), pd.DataFrame(), ev_cfg)
            both = rf.merge(lf, on="item_id", suffixes=("_rule", "_llm"))
            return {"ok": st["valid"] > 0, **st, "seconds_per_item": round(st["seconds"] / max(st["asked"], 1), 2),
                    "rule_flags": len(rf), "both_labelled": len(both),
                    "llm_direction_counts": lf["direction"].value_counts().to_dict(),
                    "same_category_as_rule": float((both["category_rule"] == both["category_llm"]).mean()) if len(both) else None,
                    "same_direction_as_rule": float((both["direction_rule"] == both["direction_llm"]).mean()) if len(both) else None,
                    "examples": lf.head(10)[["symbol", "text", "category", "direction", "confidence", "proposal"]]
                    .to_dict("records")}
        return f

    rec("llm", "github_models", github_models)
    rec("llm", "github_models_labels", label({"base_url": "https://models.github.ai/inference",
                                              "model": "openai/gpt-4o-mini", "min_interval_s": 4.5},
                                             os.environ.get("GITHUB_TOKEN", ""), n=5))
    rec("llm", "local_llama_cpp_labels", label({k: ev_cfg["llm"][k] for k in ("base_url", "model", "min_interval_s")}, ""))
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "probe.json").write_text(json.dumps(res, indent=1, default=str))
    return res


# ---------------------------------------------------------------------------
# history -> normalised items (the rule extractor's input)


def close_ns(days: pd.DatetimeIndex) -> np.ndarray:
    return EF.utc_ns([MB.close_utc(d) for d in days])


def decision_index(avail: pd.Series, days: pd.DatetimeIndex) -> np.ndarray:
    """Index of the first decision close (16:00 ET) at or after each time."""
    return np.searchsorted(close_ns(days), EF.utc_ns(avail), side="left")


def members_only(df: pd.DataFrame, core: dict) -> pd.DataFrame:
    """Items on stocks that were S&P 500 members on their decision day."""
    m, days = core["member"], core["days"]
    i = decision_index(df["available_at"], days)
    j = m.columns.get_indexer(df["symbol"])
    ok = (i < len(days)) & (j >= 0)
    keep = np.zeros(len(df), dtype=bool)
    keep[ok] = m.values[i[ok], j[ok]]
    return df[keep]


def history_items(spec: dict, spec14: dict, core: dict) -> dict[str, pd.DataFrame]:
    lo = pd.Timestamp(spec["flags_from"], tz="UTC")
    iso = lambda s: pd.to_datetime(s, utc=True).dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    ciks = pd.read_csv(REPO / spec14["ciks_csv"])
    ciks = ciks[ciks["universe"] == "sp500"][["symbol", "cik"]].dropna().astype({"cik": int})
    nw = pd.read_parquet(REPO / spec["news"], columns=["article_id", "published_at", "headline", "symbol"])
    nw["symbol"] = nw["symbol"].map(ev.canon)
    nw = nw[pd.to_datetime(nw["published_at"], utc=True) >= lo]
    news = pd.DataFrame({"item_id": "alpaca:" + nw["article_id"].astype(str) + ":" + nw["symbol"],
                         "symbol": nw["symbol"].values, "available_at": iso(nw["published_at"]).values,
                         "text": nw["headline"].fillna("").values,
                         "url": "alpaca-news:" + nw["article_id"].astype(str).values})
    fl = pd.read_parquet(REPO / spec14["filings_8k"])
    fl = fl[(fl["form"] == "8-K") & (pd.to_datetime(fl["accepted"], utc=True) >= lo)].merge(ciks, on="cik")
    filings = pd.DataFrame({"item_id": "8k:" + fl["accession"] + ":" + fl["symbol"], "symbol": fl["symbol"].values,
                            "available_at": iso(fl["accepted"]).values, "items": fl["items"].fillna("").values,
                            "url": [f"https://www.sec.gov/Archives/edgar/data/{c}/{a.replace('-', '')}/"
                                    for c, a in zip(fl["cik"], fl["accession"])]})
    ins = pd.read_parquet(REPO / spec["insider"], columns=["accession", "symbol", "issuer_cik", "filing_date", "code",
                                                           "shares", "price", "role"])
    sym = dict(zip(ciks["cik"], ciks["symbol"]))
    ins["symbol"] = pd.to_numeric(ins["issuer_cik"], errors="coerce").map(sym).fillna(ins["symbol"].map(ev.canon))
    # a Form 4 carries only its filing DATE: known at 23:59 ET that day at the earliest
    t = pd.to_datetime(ins["filing_date"], errors="coerce") + pd.Timedelta(hours=23, minutes=59)
    ins = ins.assign(t=t.dt.tz_localize(ET, ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC")).dropna(subset=["t"])
    ins = ins[ins["t"] >= lo]
    insider = pd.DataFrame({"item_id": "form4:" + ins["accession"].astype(str), "symbol": ins["symbol"].values,
                            "available_at": ins["t"].dt.strftime("%Y-%m-%dT%H:%M:%SZ").values,
                            "code": ins["code"].values,
                            "usd": (pd.to_numeric(ins["shares"], errors="coerce")
                                    * pd.to_numeric(ins["price"], errors="coerce")).fillna(0.0).values,
                            "insider": ins["role"].fillna("").str.contains("officer|director", case=False).values,
                            "url": "sec-form4:" + ins["accession"].astype(str).values})
    return {k: members_only(v, core) for k, v in (("news", news), ("filings", filings), ("insider", insider))}


# ---------------------------------------------------------------------------
# sub-books


def sub_targets(spec: dict, spec14: dict, mcfg: dict, core: dict) -> dict[str, dict]:
    """Daily targets of the overlaid sub-books, by the phase-13/14 code."""
    close, days, cap = core["feed"]["close"], core["days"], spec14["max_stock_weight"]
    b = spec["books"]
    C = P14.Comps(spec14, core)
    tg = {"QV50p": P12.sleeve_book(C.get(b["QV50p"]["comp"]), close, days, b["QV50p"]["n"], cap,
                                   core_w=b["QV50p"]["core"])}
    log("B50p composite (mom + vq on the PIT cap)")
    vqp = P11.fund_panels(spec14, core["feed"], F.vq_features, facts=core["facts"], shr=core["shr"], price=core["price"])
    mom = LH.bars_score(close, "mom").unstack("instrument").reindex(index=days, columns=close.columns)
    comp = P11.b50_honest({"member": core["member"], "mom": mom, "vq_parts": vqp, "days": days})
    tg["B50p"] = P12.sleeve_book(comp, close, days, b["B50p"]["n"], cap, core_w=b["B50p"]["core"])
    log("STR_LT targets")
    tg["STR_LT"] = EX.str_lt_book(close, core["open"], core["volume"], core["member"], core["sector"], days,
                                  mcfg["str_lt"], mcfg["costs"]["flat_bps"], core=mcfg["core_symbol"],
                                  cap=mcfg["max_stock_weight"], cost_map=core["cmap"])
    P12.check_picks(tg, list(tg), core["win"])
    return tg


def prepare(spec: dict, mcfg: dict) -> dict:
    spec14 = yaml.safe_load((REPO / spec["spec14"]).read_text())
    core = P14.build_core(spec14, "main")
    items = history_items(spec, spec14, core)
    flags = EF.rule_flags(items["news"], items["filings"], items["insider"], mcfg["events"])
    log(f"flags: {len(flags)} ({flags.groupby('category').size().to_dict()})")
    tg = sub_targets(spec, spec14, mcfg, core)
    return {"spec14": spec14, "core": core, "items": items, "flags": flags, "tg": tg}


def coverage(p: dict) -> dict:
    f = p["flags"]
    yr = pd.to_datetime(f["available_at"], utc=True).dt.year
    return {"items": {k: int(len(v)) for k, v in p["items"].items()},
            "item_span": {k: [str(v["available_at"].min()), str(v["available_at"].max())] for k, v in p["items"].items()
                          if len(v)},
            "flags": int(len(f)),
            "flags_by_category_direction": {f"{c} {d:+d}": int(n) for (c, d), n in
                                            f.groupby(["category", "direction"]).size().items()},
            "flags_by_source_year": {f"{s} {y}": int(n) for (s, y), n in f.groupby([f["source"], yr]).size().items()},
            "targets": {k: {"days": len(v), "mean_names": float(np.mean([len(x) - 1 for x in v.values()]))}
                        for k, v in p["tg"].items()}}


def cmd_check(spec: dict, mcfg: dict, out_dir: Path = OUT) -> dict:
    """History -> flags, coverage, sub-book targets with the PIT assert.
    Computes no returns and no outcomes, so it is not a trial."""
    p = prepare(spec, mcfg)
    out = {"stage": "phase16_check", "git_sha": P12.git_sha(), "spec_sha256": spec["_sha256"],
           "events_sha256": mcfg["events"]["_sha256"], "coverage": coverage(p)}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "check.json").write_text(json.dumps(out, indent=1, default=str))
    log(f"check ok: {json.dumps(out['coverage'], default=str)[:2000]}")
    return out


# ---------------------------------------------------------------------------
# held books: the simulator's own positions


def run_held(spec14: dict, core: dict, targets: dict, eps: dict) -> dict:
    """P12.run_book per episode, keeping the share ledger: daily returns,
    and per episode the end-of-day quantities and equity."""
    s8 = P10.s8(spec14)
    cash = s8["account"]["cash_gbp"] * s8["account"]["gbpusd"]
    daily, eps_out = [], {}
    for y, days in eps.items():
        met = P8.run_candidate(core["sfeed"], {d: targets[d] for d in days if d in targets}, days, s8, core["cmap"], None)
        r = met["daily_excess"].dropna()
        tr = pd.DataFrame(met["trades"])
        q = (tr.assign(q=np.where(tr["side"] == "buy", tr["qty"], -tr["qty"]))
             .pivot_table(index="date", columns="sym", values="q", aggfunc="sum")
             .reindex(days).fillna(0.0).cumsum()) if len(tr) else pd.DataFrame(index=days)
        q = q.where(q.abs() > 1e-9, 0.0)
        eq = pd.concat([pd.Series([cash], index=days[:1]), cash * (1 + r).cumprod()]).reindex(days).ffill()
        daily.append(r)
        eps_out[y] = {"q": q, "eq": eq}
    return {"daily": pd.concat(daily).sort_index(), "eps": eps_out}


def yearly(r: pd.Series) -> dict[str, float]:
    return {str(y): float((1 + g).prod() - 1) for y, g in r.groupby(r.index.year)}


# ---------------------------------------------------------------------------
# overlay


def trust_path(G: pd.DataFrame, ev_cfg: dict, mondays: pd.DatetimeIndex) -> pd.DataFrame:
    """Monday x category: trust from weeks strictly before that Monday."""
    rows = {}
    for wk in mondays:
        t = EF.trust_from_weekly(G[G.index < wk], ev_cfg) if len(G) and (G.index < wk).any() else pd.DataFrame()
        rows[wk] = t.set_index("category")["trust"] if len(t) else pd.Series(dtype=float)
    return pd.DataFrame(rows).T.reindex(mondays).fillna(0.0)


def meta_net(books: dict, shares: pd.DataFrame, px: pd.DataFrame, days: pd.DatetimeIndex, mix: dict) -> pd.DataFrame:
    """days x stocks: META's net weight from the rebuilt sub-books
    (replay shares; MIX_QVXA's QV50p part at its declared split)."""
    sh = shares.reindex(days, method="ffill").fillna(0.0)
    for m, parts in mix.items():
        for k, w in parts.items():
            if k in books:
                sh[k] = sh.get(k, 0.0) + sh.get(m, 0.0) * w
    out = pd.DataFrame(0.0, index=days, columns=px.columns)
    for k, b in books.items():
        for e in b["eps"].values():
            q = e["q"].reindex(index=days).fillna(0.0)
            w = (q * px.reindex(index=days, columns=q.columns)).div(e["eq"].reindex(days), axis=0).fillna(0.0)
            out = out.add(w.mul(sh[k], axis=0), fill_value=0.0)
    return out


def decisions(flags: pd.DataFrame, days: pd.DatetimeIndex, net: pd.DataFrame, T: pd.DataFrame | None,
              ev_cfg: dict, mcfg: dict, protected: set[str]) -> list[dict]:
    """The live event_acts rule at every decision close: negative flags on
    stocks META holds -> trims / vetoes (+ name caps) through EF.limit.
    T = trust path (None -> trust 1 everywhere: the ALWAYS variant)."""
    f = flags[flags["direction"].astype(int) < 0].copy()
    f["di"] = decision_index(f["available_at"], days)
    age_h = (close_ns(days)[np.minimum(f["di"].values, len(days) - 1)] - EF.utc_ns(f["available_at"])) / 3.6e12
    f = f[(f["di"].values < len(days)) & (age_h <= ev_cfg["policy"]["max_age_hours"])].sort_values("available_at")
    room, out = mcfg["monitor"]["max_actions_per_day"], []
    for di, g in f.groupby("di"):
        d = days[di]
        w = {s: float(x) for s, x in net.loc[d].items() if x > 0 and s not in protected}
        g = g[g["symbol"].isin(w)]
        trims, vetoes = {}, set()
        wk = d - pd.Timedelta(days=d.weekday())
        for r in g.to_dict("records"):
            tr = 1.0 if T is None else float(T.loc[wk].get(r["category"], 0.0)) if wk in T.index else 0.0
            a, frac, _ = EF.decide(r, tr, ev_cfg)
            if a == "veto":
                vetoes.add(r["symbol"])
            elif a == "trim" and frac > trims.get(r["symbol"], {}).get("frac", 0.0):
                trims[r["symbol"]] = {"sym": r["symbol"], "frac": frac, "category": r["category"]}
        caps = EF.name_caps(w, protected, ev_cfg)
        kept, _ = EF.limit(caps + list(trims.values()), w, ev_cfg, room, 0.0)
        out += [{"t": int(di), "sym": a["sym"], "kind": "trim", "frac": a["frac"], "category": a.get("category", "cap")}
                for a in kept]
        out += [{"t": int(di), "sym": s, "kind": "veto", "frac": 0.0} for s in sorted(vetoes - {a["sym"] for a in kept})]
    return out


def overlay_book(book: dict, acts: list[dict], days: pd.DatetimeIndex, O: pd.DataFrame, Cl: pd.DataFrame,
                 CP: pd.DataFrame, core_sym: str, band: float, cool: int, cost_mult: float = 1.0
                 ) -> tuple[pd.Series, pd.Series]:
    """Return-space overlay of one sub-book (see the spec): per day, the
    overlay minus the base book, and the extra cost paid (both fractions of
    the base equity at the prior close)."""
    pnl, cst = np.zeros(len(days)), np.zeros(len(days))
    pos = {d: i for i, d in enumerate(days)}
    jm = O.columns.get_loc(core_sym)
    Ov, Cv, CPv = O.reindex(index=days).values, Cl.reindex(index=days, columns=O.columns).values, \
        CP.reindex(index=days, columns=O.columns).values * cost_mult
    by: dict[str, dict[int, list]] = {}
    for a in acts:
        by.setdefault(a["sym"], {}).setdefault(a["t"] + 1, []).append(a)
    for e in book["eps"].values():
        q, eq = e["q"], e["eq"]
        ix = np.array([pos[d] for d in q.index])
        a0, a1 = ix[0], ix[-1]
        eqv = eq.values
        for s, at in by.items():
            if s not in q.columns or s not in O.columns:
                continue
            js = O.columns.get_loc(s)
            qs = q[s].values
            starts = sorted(j for j in at if a0 < j <= a1)
            if not starts:
                continue
            tb = {"dq": 0.0, "dm": 0.0, "since": -1}
            vb = {"dq": 0.0, "dm": 0.0, "until": -1}
            for j in range(starts[0], a1 + 1):
                if not (tb["dq"] or tb["dm"] or vb["dq"] or vb["dm"]) and j not in at and j > vb["until"]:
                    continue                                       # nothing open on this name today
                k, p = j - a0, j - 1 - a0                          # episode-local today / yesterday
                os_, cs0, cs1 = Ov[j, js], Cv[j - 1, js], Cv[j, js]
                om, cm0, cm1 = Ov[j, jm], Cv[j - 1, jm], Cv[j, jm]
                cps, cpm = CPv[j - 1, js], CPv[j - 1, jm]
                if not all(np.isfinite([os_, cs0, cs1, om, cm0, cm1])):
                    continue
                day, cost = 0.0, 0.0
                base_cut = 1.0 - qs[k] / qs[p] if qs[p] > 0 and qs[k] < qs[p] else 0.0
                for b, done in ((tb, j - tb["since"] >= cool and tb["dq"] * cs0 / eqv[p] >= band),
                                (vb, j > vb["until"])):
                    if not (b["dq"] or b["dm"]):
                        continue
                    u = 1.0 if done else base_cut                  # unwound share at today's open
                    day += -b["dq"] * (os_ - cs0) + b["dm"] * (om - cm0)
                    if u > 0:
                        cost += u * (b["dq"] * os_ * cps + b["dm"] * om * cpm)
                        b["dq"], b["dm"] = b["dq"] * (1 - u), b["dm"] * (1 - u)
                for a in at.get(j, []):                            # decided at yesterday's close, filled at this open
                    if a["kind"] == "trim":
                        add = a["frac"] * max(min(qs[k], qs[p]) - tb["dq"] - vb["dq"], 0.0)   # held at the decision
                        if add > 0:
                            tb["dq"] += add
                            tb["dm"] += add * os_ / om
                            tb["since"] = j
                            cost += add * os_ * cps + add * os_ * cpm
                    else:
                        vb["until"] = max(vb["until"], j + cool - 1)
                if j <= vb["until"] and qs[k] > qs[p]:             # a vetoed buy: hold SPY instead
                    inc = qs[k] - qs[p]
                    vb["dq"] += inc
                    vb["dm"] += inc * os_ / om
                    cost += inc * os_ * cpm
                for b in (tb, vb):
                    day += -b["dq"] * (cs1 - os_) + b["dm"] * (cm1 - om)
                pnl[j] += (day - cost) / eqv[p]
                cst[j] += cost / eqv[p]
    return pd.Series(pnl, index=days), pd.Series(cst, index=days)


def meta_states(mcfg: dict, fx: W.Fetcher, days: pd.DatetimeIndex) -> pd.DataFrame:
    """The replay's regime states (curve, credit, vix from FRED)."""
    series = {sid: W.parse_fred(fx.get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}").text)
              for sid in {c["series"] for c in mcfg["regime"]["families"].values() if c["source"] == "fred"}}
    fams = {k: v for k, v in mcfg["regime"]["families"].items() if v["series"] in series}
    return MT.regime_states(series, days, fams)


def summary_row(k: str, d: pd.Series, core: dict, ff: pd.DataFrame, lags: int, n: int, sets, meta: pd.Series) -> dict:
    by = {str(y): MA.perf(g, core["rf"]) for y, g in d.groupby(d.index.year)}
    m = P12.summarise(k, {"daily": d, "turnover": float("nan"), "by_episode": by}, core, ff, lags, n, sets)
    vs = AT.risk_metrics(d, core["rf"], meta)
    m["vs_meta"] = {kk: vs[kk] for kk in ("xs_ar", "te", "ir")}
    return m


def cmd_dev(spec: dict, mcfg: dict, out_dir: Path = OUT, fx: W.Fetcher | None = None,
            log_path: Path | None = None) -> dict:
    out = out_dir / "dev.json"
    if out.exists():
        sys.exit(f"{out} exists — phase 16 scores its backtest ONCE (predeclared)")
    t0 = time.time()
    ev_cfg = mcfg["events"]
    p = prepare(spec, mcfg)
    core, flags, tg, spec14 = p["core"], p["flags"], p["tg"], p["spec14"]
    days = core["days"]
    lo, hi = (pd.Timestamp(x) for x in spec["window"])
    eps = {y: d for y, d in P10.dev_episodes(days, lo.year).items() if d[0] <= hi}
    win = days[(days >= lo) & (days <= hi)]

    # -- 1. the rebuilt sub-books must reproduce the replay's expert streams
    rd = pd.read_csv(REPO / spec["replay_daily"], index_col=0, parse_dates=True)
    books = {k: run_held(spec14, core, tg[k], eps) for k in tg}
    rep = {}
    for k, b in books.items():
        a, x = yearly(b["daily"].loc[lo:hi]), yearly(rd[f"x_{k}"].dropna().loc[lo:hi])
        rep[k] = max(abs(a[y] - x[y]) for y in x)
    log(f"reproduction (max |yearly total diff|): {rep}")
    if max(rep.values()) > spec["reproduce"]["tol"]:
        sys.exit(f"sub-books do not reproduce the replay ({rep}) — stopping before any overlay is scored")

    # -- 2. event study: every member flag, after costs
    sb = core["sfeed"]["bars"]
    O = sb["open"]["open"].unstack("instrument").reindex(days)
    Cl = core["sfeed"]["close"].reindex(days)
    V = sb["volume"]["volume"].unstack("instrument").reindex(index=days, columns=Cl.columns)
    CP = EF.cost_panel(Cl, V, spec14["costs"]["flat_bps"])
    core_sym = mcfg["core_symbol"]
    oc = EF.forward(flags, O, CP, core_sym, HZ)
    log(f"outcomes: {len(oc)}")
    G = EF.weekly_gains(oc, flags, ev_cfg["trust"]["horizon"])
    mondays = pd.DatetimeIndex(sorted({d - pd.Timedelta(days=d.weekday()) for d in days if d >= G.index.min()})) \
        if len(G) else pd.DatetimeIndex([])
    T = trust_path(G.loc[:, G.columns.get_level_values(0) == "rule"] if len(G) else G, ev_cfg, mondays)
    T = T.reindex(columns=ev_cfg["categories"]).fillna(0.0) if len(T) else T

    # -- 3. overlays on the sub-books, then META
    shares = pd.read_csv(REPO / spec["replay_weights"], index_col=0, parse_dates=True)
    net = meta_net(books, shares, Cl, days, spec["mix"])
    protected = set(mcfg["etf_universe"]) | {mcfg["cash_symbol"]} | set(mcfg["monitor"]["exempt"])
    fw = flags[pd.to_datetime(flags["available_at"], utc=True) <= MB.close_utc(hi)]
    acts = {"LEARN": decisions(fw, days, net, T, ev_cfg, mcfg, protected),
            "ALWAYS": decisions(fw, days, net, None, ev_cfg, mcfg, protected)}
    acts = {k: [a for a in v if lo <= days[a["t"]] < hi] for k, v in acts.items()}
    names = [e["name"] for e in mcfg["experts"] if e["kind"] != "llm"]
    Rx = pd.DataFrame({k: rd[f"x_{k}"] for k in names}).dropna(how="all")
    wx = Rx.index[(Rx.index >= lo) & (Rx.index <= hi)]
    for k, b in books.items():                    # the base is built from the holdings the overlay trims
        Rx.loc[wx, k] = b["daily"].reindex(wx).values
    fx = fx or W.Fetcher(mcfg["web"], REPO / "build" / "web_cache")
    states = meta_states(mcfg, fx, Rx.index)
    base = MT.run(Rx, mcfg, states, core_sym)
    meta_rep = float((base["daily"] - rd["META"].reindex(base["daily"].index)).abs().max())
    log(f"META recomputed vs the committed replay (max |daily diff|): {meta_rep:.2e}")
    daily = {"SPY": Rx["SPY"], "META": base["daily"], "META_replay": rd["META"].reindex(Rx.index), "QV50p": Rx["QV50p"]}
    extra: dict = {}
    for mult, tag in ((1.0, ""), (spec["cost_stress"], "_2x")):
        for v, a in acts.items():
            R = Rx.copy()
            ocost = pd.Series(0.0, index=Rx.index)
            for k, b in books.items():
                dlt, cst = overlay_book(b, a, days, O, Cl, CP, core_sym, spec14["rebalance_band"],
                                        ev_cfg["policy"]["cooloff_sessions"], mult)
                R[k] = Rx[k] + dlt.reindex(Rx.index).fillna(0.0)
                ocost = ocost.add(cst.reindex(Rx.index).fillna(0.0) * shares.reindex(Rx.index, method="ffill")
                                  .get(k, 0.0), fill_value=0.0)
            for m, parts in spec["mix"].items():
                R[m] = Rx[m] + MT.mix(R[list(parts)], parts)[0] - MT.mix(Rx[list(parts)], parts)[0]
            res = MT.run(R, mcfg, states, core_sym)
            daily[f"META_OVL_{v}{tag}"] = res["daily"]
            daily[f"QV50p_OVL_{v}{tag}"] = R["QV50p"]
            extra[f"{v}{tag}"] = {"overlay_cost_ann_meta_approx": float(ocost.loc[lo:hi].mean() * 252)}
    D = pd.DataFrame(daily).loc[lo:hi]

    # -- 4. scores, trials, tables
    rf, spy_r = core["rf"], core["spy_r"]
    ff, lags = P12.load_factors(spec14), spec14["factors"]["nw_lags"]
    sets = P12.frozen_sharpes(spy_r)
    prior = max([int(r.get("n_trials") or 0) for r in P12._rows() if r.get("spec") != SPEC_TAG] or [0])
    assert prior == spec["prior_trials"], f"log total {prior} != spec {spec['prior_trials']}"
    n = prior + spec["trials"]["books"] + spec["trials"]["categories"]
    scored = ["META_OVL_LEARN", "META_OVL_ALWAYS", "QV50p_OVL_LEARN", "QV50p_OVL_ALWAYS"]
    summ = {k: summary_row(k, D[k], core, ff, lags, n, sets, D["META"]) for k in scored}
    window = {k: {**AT.risk_metrics(D[k], rf, spy_r), **{f"vs_meta_{kk}": vv for kk, vv in
                                                         AT.risk_metrics(D[k], rf, D["META"]).items()
                                                         if kk in ("xs_ar", "te", "ir")}} for k in D.columns}
    yearly_tab = {k: yearly(D[k]) for k in D.columns}
    o = oc.merge(flags[["flag_id", "category", "direction", "source", "symbol", "available_at"]], on="flag_id")
    o["side"] = np.where(o["direction"].astype(int) < 0, "negative", "positive")
    o["year"] = pd.to_datetime(o["entry"]).dt.year
    di = decision_index(o["available_at"], days)
    jj = net.columns.get_indexer(o["symbol"])
    held = np.zeros(len(o), dtype=bool)
    okk = (di < len(days)) & (jj >= 0)
    held[okk] = net.values[di[okk], jj[okk]] > 0
    o["held"] = held

    def study(g: pd.DataFrame) -> dict:
        wk = pd.to_datetime(g["exit"])
        wm = g.groupby((wk - pd.to_timedelta(wk.dt.weekday, unit="D")).dt.normalize())["gain"].mean()
        return {"n": int(len(g)), "mean": float(g["gain"].mean()), "median": float(g["gain"].median()),
                "hit": float((g["gain"] > 0).mean()), "weeks": int(len(wm)),
                "t_weekly": float(wm.mean() / (wm.std() / np.sqrt(len(wm)))) if len(wm) > 2 and wm.std() > 0 else None,
                "mean_excess": float((g["direction"].astype(int) * g["excess"]).mean()),
                "mean_cost": float(g["cost"].mean())}
    es = {f"{c}|{s}|{h}": study(g) for (c, s, h), g in o.groupby(["category", "side", "horizon"])}
    es_held = {f"{c}|{s}|{h}": study(g) for (c, s, h), g in o[o["held"]].groupby(["category", "side", "horizon"])}
    es_src = {f"{c}|{src}": study(g) for (c, src), g in
              o[(o["side"] == "negative") & (o["horizon"] == "5d")].groupby(["category", "source"])}
    es_year = {f"{c}|{y}": float(g["gain"].mean()) for (c, y), g in
               o[(o["side"] == "negative") & (o["horizon"] == "5d")].groupby(["category", "year"])}
    tw = T.loc[(T.index >= lo) & (T.index <= hi)] if len(T) else T
    trust_sum = {c: {"weeks_trusted_in_window": int((tw[c] > 0).sum()) if len(tw) else 0,
                     "first_trusted": str(tw.index[tw[c] > 0][0].date()) if len(tw) and (tw[c] > 0).any() else None,
                     "max": float(tw[c].max()) if len(tw) else 0.0,
                     "end": float(T[c].iloc[-1]) if len(T) else 0.0} for c in ev_cfg["categories"]}
    n_acts = {k: {"trims": sum(a["kind"] == "trim" for a in v), "vetoes": sum(a["kind"] == "veto" for a in v),
                  "by_category": pd.Series([a.get("category") for a in v if a["kind"] == "trim"]).value_counts().to_dict()}
              for k, v in acts.items()}
    L, M = window["META_OVL_LEARN"], window["META"]
    yrs_beat = sum(yearly_tab["META_OVL_LEARN"][y] > yearly_tab["META"][y] for y in yearly_tab["META"])
    act_ok = L["ar"] > M["ar"] and L["sharpe"] > M["sharpe"] and L["mdd"] >= M["mdd"] \
        and yrs_beat >= spec["recommend"]["min_years"]
    ny = len(yearly_tab["META"])
    verdict = ("act: the learned rule beat the current META after costs on CAGR, Sharpe and drawdown in "
               f"{yrs_beat}/{ny} years" if act_ok else
               f"shadow: the learned rule did not beat the current META by the predeclared test "
               f"(CAGR {L['ar']:+.2%} vs {M['ar']:+.2%}, Sharpe {L['sharpe']:.2f} vs {M['sharpe']:.2f}, "
               f"MDD {L['mdd']:+.1%} vs {M['mdd']:+.1%}, better in {yrs_beat}/{ny} years)")

    ts = dt.datetime.now().isoformat()
    rows = [{"ts": ts, "market": "us", "git_sha": P12.git_sha(), "spec": SPEC_TAG, "stage": "dev",
             "candidate": f"phase16:{k}", "re_viewed_holdout": True,
             **{kk: summ[k][kk] for kk in ("ar", "sharpe", "mdd", "n_days")}, "dsr": summ[k]["dsr"], "n_trials": n}
            for k in scored]
    rows += [{"ts": ts, "market": "us", "git_sha": P12.git_sha(), "spec": SPEC_TAG, "stage": "dev",
              "candidate": f"phase16:EV_{c}", "re_viewed_holdout": True,
              "event_study_5d_negative": es.get(f"{c}|negative|5d"), "n_trials": n} for c in ev_cfg["categories"]]
    body = {"stage": "phase16_dev", "git_sha": P12.git_sha(), "ts": ts, "run": os.environ.get("GITHUB_RUN_ID", "local"),
            "spec_sha256": spec["_sha256"], "events_sha256": ev_cfg["_sha256"], "meta_sha256": mcfg["_sha256"],
            "window": [str(win[0].date()), str(win[-1].date())], "episodes": list(eps),
            "prior_trials": prior, "n_trials": n, "reproduction": {"sub_books": rep, "meta_max_abs_daily": meta_rep},
            "coverage": coverage(p), "summary": summ, "window_metrics": window, "yearly": yearly_tab,
            "actions": n_acts, "overlay_costs": extra, "event_study": es, "event_study_held": es_held,
            "event_study_by_source": es_src, "event_study_by_year": es_year, "trust": trust_sum,
            "verdict": verdict, "runtime_s": round(time.time() - t0, 1)}
    out_dir.mkdir(parents=True, exist_ok=True)
    D.to_csv(out_dir / "dev_daily.csv", float_format="%.10g")
    T.to_csv(out_dir / "trust_path.csv", float_format="%.4g")
    out.write_text(json.dumps(body, indent=1, default=str))
    lp = log_path or P12.LOG_PATH
    lp.write_text(lp.read_text() + "".join(json.dumps(r, default=str) + "\n" for r in rows))
    log(f"n_trials = {prior} + {n - prior} = {n}; {verdict}; wrote {out} ({body['runtime_s']}s)")
    return body


# ---------------------------------------------------------------------------
# report


def _p(x, f="{:+.1%}"):
    return "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f.format(x)


def cmd_report(src: Path = OUT / "dev.json") -> str:
    d = json.loads(src.read_text())
    w, y = d["window_metrics"], d["yearly"]
    order = ["SPY", "META_replay", "META", "META_OVL_LEARN", "META_OVL_ALWAYS", "META_OVL_LEARN_2x", "META_OVL_ALWAYS_2x",
             "QV50p", "QV50p_OVL_LEARN", "QV50p_OVL_ALWAYS"]
    L = [f"### Books, {d['window'][0]} to {d['window'][1]} (after costs)", "",
         "| book | CAGR | Sharpe | max DD | vs SPY excess / TE / IR | vs META excess / TE / IR |",
         "|---|---|---|---|---|---|"]
    for k in [k for k in order if k in w]:
        m = w[k]
        L.append(f"| {k} | {_p(m['ar'])} | {m['sharpe']:.2f} | {_p(m['mdd'])} | "
                 f"{_p(m.get('xs_ar'))} / {_p(m.get('te'))} / {_p(m.get('ir'), '{:+.2f}')} | "
                 f"{_p(m.get('vs_meta_xs_ar'))} / {_p(m.get('vs_meta_te'))} / {_p(m.get('vs_meta_ir'), '{:+.2f}')} |")
    yrs = sorted(y["META"])
    L += ["", "| year | " + " | ".join(k for k in order if k in y) + " |", "|---" * (1 + sum(k in y for k in order)) + "|"]
    L += [f"| {yr} | " + " | ".join(_p(y[k].get(yr)) for k in order if k in y) + " |" for yr in yrs]
    L += ["", "### Event study: every S&P 500 member flag, gain after costs (direction x (stock - SPY) - round trip)", "",
          "| category | side | n (5d) | mean 1d | mean 5d | hit 5d | weekly t (5d) | trust weeks in window | trust at end |",
          "|---|---|---|---|---|---|---|---|---|"]
    es, tr = d["event_study"], d["trust"]
    for c in tr:
        for s in ("negative", "positive"):
            a, b = es.get(f"{c}|{s}|1d"), es.get(f"{c}|{s}|5d")
            if not b:
                continue
            L.append(f"| {c} | {s} | {b['n']:,} | {_p(a and a['mean'], '{:+.2%}')} | {_p(b['mean'], '{:+.2%}')} | "
                     f"{_p(b['hit'], '{:.0%}')} | {_p(b['t_weekly'], '{:+.2f}')} | "
                     f"{tr[c]['weeks_trusted_in_window'] if s == 'negative' else ''} | "
                     f"{_p(tr[c]['end'], '{:.2f}') if s == 'negative' else ''} |")
    L += ["", f"Actions: {json.dumps(d['actions'])}", "", f"Verdict: {d['verdict']}"]
    txt = "\n".join(L) + "\n"
    (src.parent / "tables.md").write_text(txt)
    return txt


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["probe", "check", "dev", "report"])
    a = ap.parse_args()
    mcfg = MB.load_cfg()
    if a.cmd == "probe":
        cmd_probe(mcfg)
    elif a.cmd == "report":
        print(cmd_report())
    else:
        spec = load_spec()
        (cmd_check if a.cmd == "check" else cmd_dev)(spec, mcfg)


if __name__ == "__main__":
    main()
