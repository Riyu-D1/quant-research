"""Phase-14 end-to-end smoke test on a tiny synthetic dump (no network, no
real data): check -> dev -> sealed -> llm -> report, all in a temp dir.

The dev, sealed and llm stages may run only once on Actions, so a crash
after scoring would cost a second look at results; this test runs the
whole path on fake data first. Nothing it writes touches the repo.
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import phase12_us as P12  # noqa: E402
import phase14_us as P14  # noqa: E402

SPEC = yaml.safe_load((REPO / "configs/experiments/phase14.yaml").read_text())
CAL = pd.bdate_range("2016-01-04", "2018-12-31")
ETFS = sorted(set(SPEC["wide"] + SPEC["etfs_p14"] + ["BIL", "AGG", "MTUM", "QUAL", "USMV", "VLUE", "DBMF",
                                                     "KMLM", "QMOM", "QVAL"]) - {"SPY"})


def _walk(rng, n, drift=0.0004, sd=0.015, p0=50.0):
    return p0 * np.exp(np.cumsum(rng.normal(drift, sd, n)))


def _dump(root: Path, syms: list[str], universe: str, rng, ends: dict, split: dict) -> None:
    (root / "calendars").mkdir(parents=True)
    (root / "instruments").mkdir()
    (root / "calendars/day.txt").write_text("\n".join(f"{d:%Y-%m-%d}" for d in CAL) + "\n")
    rows = []
    for s in syms + ["SPY"]:
        n = len(CAL) if s not in ends else int(CAL.searchsorted(pd.Timestamp(ends[s])))
        raw = _walk(rng, n)
        factor = np.ones(n)
        if s in split:
            raw[split[s]:] /= 2.0
            factor[:split[s]] = 0.5
        adj = raw * factor
        op = np.r_[adj[0], adj[:-1]] * np.exp(rng.normal(0, 0.004, n))
        vol = rng.uniform(1e6, 3e6, n)
        d = root / "features" / s.lower()
        d.mkdir(parents=True)
        for f, v in (("close", adj), ("open", op), ("volume", vol), ("factor", factor)):
            np.r_[0.0, v].astype(np.float32).tofile(d / f"{f}.day.bin")
        if s != "SPY":
            rows.append(f"{s}\t{CAL[0]:%Y-%m-%d}\t{CAL[n - 1]:%Y-%m-%d}")
    (root / "instruments" / f"{universe}.txt").write_text("\n".join(rows) + "\n")


def _facts(syms, cik0):
    q = pd.date_range("2015-03-31", "2018-09-30", freq="QE")
    main, p13, sh, fl = [], [], [], []
    rng = np.random.default_rng(cik0)
    for i, s in enumerate(syms):
        cik = cik0 + i
        scale = rng.uniform(0.5, 2.0)
        for e in q:
            filed, st = e + pd.Timedelta(days=40), e - pd.Timedelta(days=90)
            for g, v, flow in (("book", 5e8, False), ("ni", 2e7, True), ("rev", 2e8, True), ("ebit", 3e7, True),
                               ("assets", 1e9, False), ("cash", 1e8, False), ("debt", 2e8, False),
                               ("gp", 8e7, True), ("cogs", 1.2e8, True)):
                main.append({"group": g, "tag": g, "unit": "USD", "start": st if flow else pd.NaT, "end": e,
                             "filed": filed, "fy": None, "fp": None, "form": "10-Q",
                             "val": v * scale * rng.uniform(0.8, 1.2), "symbol": s, "cik": cik})
            for g, v, flow in (("rev", 2e8, True), ("ca", 3e8, False), ("cl", 2e8, False), ("cfo", 3e7, True)):
                p13.append({"group": g, "tag": g, "unit": "USD", "start": st if flow else pd.NaT, "end": e,
                            "filed": filed, "fy": None, "fp": None, "form": "10-Q",
                            "val": v * scale * rng.uniform(0.8, 1.2), "symbol": s, "cik": cik})
            if e.month == 12:
                for g, v in (("cfo", 1.2e8), ("ni", 8e7)):
                    row = {"group": g, "tag": g, "unit": "USD", "start": e - pd.Timedelta(days=364), "end": e,
                           "filed": filed, "fy": None, "fp": "FY", "form": "10-K", "val": v * scale,
                           "symbol": s, "cik": cik}
                    (p13 if g == "cfo" else main).append(row)
            sh.append({"end": e, "val": 1e8 * (2 if s == "S01" and e > CAL[500] else 1), "filed": filed,
                       "fy": None, "form": "10-Q", "symbol": s, "cik": cik})
            fl.append({"form": "8-K", "accession": f"{cik}-{e:%Y%m%d}", "filing_date": f"{e + pd.Timedelta(days=30):%Y-%m-%d}",
                       "accepted": f"{e + pd.Timedelta(days=30):%Y-%m-%d}T21:05:00.000Z", "items": "2.02,9.01",
                       "primary_doc": "a.htm", "cik": cik, "name": f"{s} Inc."})
    return [pd.DataFrame(x) for x in (main, p13, sh, fl)]


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    return build_world(tmp_path_factory.mktemp("p14"))


def build_world(t: Path) -> dict:
    """The synthetic phase-14 inputs + spec under `t` (also used by the
    phase-15 replay smoke test)."""
    rng = np.random.default_rng(0)
    s500, s400 = [f"S{i:02d}" for i in range(24)], [f"M{i:02d}" for i in range(16)]
    _dump(t / "main", s500, "sp500", rng, {"S03": "2018-03-01"}, {"S01": 500})
    _dump(t / "mid", s400, "sp400", rng, {"M05": "2018-06-01"}, {})
    for p, frame in (("etf_bars", ETFS[:len(ETFS) // 2]), ("etf_bars_p14", ETFS[len(ETFS) // 2:])):
        pd.DataFrame([{"datetime": d, "instrument": e, "open": c, "close": c, "volume": 1e7}
                      for e in frame for d, c in zip(CAL, _walk(rng, len(CAL), 0.0002 if e != "BIL" else 0.00008,
                                                                0.01 if e != "BIL" else 0.0002))]
                     ).to_parquet(t / f"{p}.parquet")
    f5, f13, sh5, fl5 = _facts(s500, 1000)
    fm, fm13, shm, flm = _facts(s400, 5000)
    for name, df in (("fund", f5), ("f13", f13), ("shares", sh5), ("fund_mid", fm), ("fund_mid_p13", fm13),
                     ("shares_mid", shm)):
        df.to_parquet(t / f"{name}.parquet")
    pd.concat([fl5, flm]).to_parquet(t / "filings.parquet")
    pd.DataFrame({"symbol": s500 + s400, "cik": [1000 + i for i in range(len(s500))] + [5000 + i for i in range(len(s400))],
                  "how": "x", "universe": ["sp500"] * len(s500) + ["sp400"] * len(s400)}).to_csv(t / "ciks.csv", index=False)
    m5 = pd.DataFrame({"symbol": s500, "start": "2010-01-01", "end": None})
    m5.loc[m5["symbol"].isin(["S20", "S21", "S22", "S23"]), "start"] = "2017-06-01"
    m5.loc[m5["symbol"] == "S03", "end"] = "2018-03-01"
    m5.to_csv(t / "m500.csv", index=False)
    m4 = pd.DataFrame({"symbol": s400 + ["S23"], "start": "2015-12-04", "end": [None] * len(s400) + ["2017-06-01"]})
    m4.loc[m4["symbol"] == "M05", "end"] = "2018-06-01"
    m4.to_csv(t / "m400.csv", index=False)
    pd.DataFrame({"symbol": s500, "sector": [f"sec{i % 4}" for i in range(len(s500))]}).to_csv(t / "sec.csv", index=False)
    pd.DataFrame({"symbol": s400, "company": s400, "sector": [f"sec{i % 3}" for i in range(len(s400))]}
                 ).to_csv(t / "secmid.csv", index=False)
    ff = pd.DataFrame(rng.normal(0, 0.005, (len(CAL), 7)), index=CAL,
                      columns=["Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF", "MOM"])
    ff["RF"] = 0.0001
    ff.to_csv(t / "ff.csv", index_label="date")
    (t / "p13dev.json").write_text(json.dumps({"summary": {k: {"by_episode": {"2017": {"total": 0.1}}}
                                                           for k in ("A_spy", "QV50p")}}))
    spec = copy.deepcopy(SPEC)
    spec.update({"provider": str(t / "main"), "provider_mid": str(t / "mid"),
                 "etf_bars": str(t / "etf_bars.parquet"), "etf_bars_p14": str(t / "etf_bars_p14.parquet"),
                 "fundamentals": str(t / "fund.parquet"), "fundamentals_p13": str(t / "f13.parquet"),
                 "shares": str(t / "shares.parquet"), "fund_mid": str(t / "fund_mid.parquet"),
                 "fund_mid_p13": str(t / "fund_mid_p13.parquet"), "shares_mid": str(t / "shares_mid.parquet"),
                 "filings_8k": str(t / "filings.parquet"), "ciks_csv": str(t / "ciks.csv"),
                 "membership_csv": str(t / "m500.csv"), "membership_mid_csv": str(t / "m400.csv"),
                 "sector_pit": str(t / "sec.csv"), "sectors_mid_csv": str(t / "secmid.csv"),
                 "sample_end": "2018-12-31"})
    spec["factors"]["out"] = str(t / "ff.csv")
    spec["reproduce"]["file"] = str(t / "p13dev.json")
    spec["llm"]["window"] = ["2018-01-02", "2018-12-31"]
    spec["llm"]["model_release"] = "2017-12-01"
    spec["nested_wf"]["first_test_year"] = 2018
    spec["ml"]["gbm"]["rounds"], spec["ml"]["mlp"]["max_iter"] = 20, 20     # speed only
    out = t / "results"
    out.mkdir()
    log = t / "holdout_log.jsonl"
    lines = P12.LOG_PATH.read_text().splitlines()        # the log as phase 14 saw it (later phases raise the max)
    first = next((i for i, x in enumerate(lines) if '"phase14.yaml"' in x), len(lines))
    log.write_text("\n".join(lines[:first] + [x for x in lines[first:] if '"phase14.yaml"' in x]) + "\n")
    return {"spec": spec, "out": out, "log": log, "t": t}


@pytest.fixture()
def patched(world, monkeypatch):
    o = world["out"]
    for k, v in {"OUT": o, "DEV_OUT": o / "dev.json", "DEV_DAILY": o / "dev_daily.csv",
                 "SEALED_OUT": o / "sealed.json", "SEALED_DAILY": o / "sealed_daily.csv",
                 "LLM_DIR": o / "llm", "LLM_OUT": o / "llm" / "result.json", "TABLES": o / "tables.md",
                 "CAND_DIR": world["t"] / "candidates", "LOG_PATH": world["log"]}.items():
        monkeypatch.setattr(P14, k, v)
    monkeypatch.setattr(P12, "LOG_PATH", world["log"])
    return world


def test_end_to_end_on_synthetic_data(patched):
    spec, o = patched["spec"], patched["out"]
    chk = P14.cmd_check(spec)
    assert chk["diagnostics"]["cap_guard"]["split_names_checked"] == 1
    d = P14.cmd_dev(spec)
    assert d["n_trials"] == 1439 + 20 * 2 and len(d["nested_wf"]["folds"]) == 1
    assert set(d["summary"]) >= {c["name"] for c in spec["candidates"]}
    assert "cagr_cost_x2" in d["summary"]["G_STR50"] and "corr_QV50p" in d["summary"]["ML_GBM50"]
    with pytest.raises(SystemExit):
        P14.cmd_dev(spec)                                     # scored once
    s = P14.cmd_sealed(spec)
    assert s["n_trials"] == d["n_trials"] + 2 * len(s["books"])
    assert s["promotion"]["validated"] is False and "breadth_primary" in s["promotion"]
    with pytest.raises(SystemExit):
        P14.cmd_sealed(spec)
    inp = pd.read_parquet(spec["filings_8k"])
    inp = inp[inp["accepted"] >= "2018-01-02"].merge(pd.read_csv(spec["ciks_csv"])[["symbol", "cik"]], on="cik")
    (o / "llm").mkdir(exist_ok=True)
    inp.assign(score=np.linspace(-1, 1, len(inp)), tags="", reason="r", model="m")[
        ["accession", "symbol", "accepted", "score", "tags", "reason", "model"]].to_csv(o / "llm/scores.csv", index=False)
    lr = P14.cmd_llm(spec)
    assert lr["n_trials"] == s["n_trials"] + 4 and lr["agent_picks_last_day"] is not None
    txt = P14.cmd_report()
    assert "Main record" in txt and "Sealed midcap" in txt and "LLM 8-K" in txt
    rows = [json.loads(x) for x in patched["log"].read_text().splitlines() if '"phase14.yaml"' in x]
    assert {r["stage"] for r in rows} == {"dev", "sealed", "llm"}
