"""Phase 19 — niche edges: unit tests and every once-only stage end to end on
a synthetic world (fake SEC, fake Alpaca). No network, no secrets."""
from __future__ import annotations

import copy
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import requests

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import phase19_us as P19  # noqa: E402

from quant_research import leaderboard as LB  # noqa: E402
from quant_research import smallcap as SC  # noqa: E402
from quant_research import trendcore as TC  # noqa: E402

SPEC = P19.load_spec()


# ---------------------------------------------------------------------------
# units


def test_spec_is_predeclared_and_counts_trials():
    assert SPEC["prior_trials"] == 1866
    assert SPEC["trials"]["dev"] == len(SPEC["books"]) == 11
    assert SPEC["trials"]["holdout"] == 11 and SPEC["trials"]["bench"] == 12 and SPEC["trials"]["dev2"] == 11
    assert SPEC["bar"]["dev"]["ir"] == 0.30 and SPEC["bar"]["dev"]["haircut"] == 0.58
    assert all(b.get("literature") for b in SPEC["books"].values())
    assert SPEC["costs"]["max_adv_frac"] == 0.01 and SPEC["costs"]["capital_usd"] == 25000


def test_simulate_time_varying_costs_match_constant_and_missing_goes_to_cash():
    d = pd.bdate_range("2020-01-01", periods=60)
    rng = np.random.default_rng(1)
    R = pd.DataFrame(rng.normal(0.0005, 0.01, (60, 3)), index=d, columns=["A", "B", LB_CASH := "CASH"])
    tg = {d[0]: {"A": 0.5, "B": 0.5}, d[20]: {"A": 1.0}, d[40]: {"B": 0.6}}
    c = np.array([0.001, 0.002, 0.0001])
    a = LB.simulate(R, tg, c, np.zeros(3), 3e-5)
    b = LB.simulate(R, tg, pd.DataFrame(np.tile(c, (60, 1)), index=d, columns=R.columns), np.zeros(3), 3e-5)
    assert np.allclose(a["daily"], b["daily"])
    R2 = R.copy()
    R2.loc[d[30]:, "A"] = np.nan                              # A's bars end while held
    with pytest.raises(ValueError):
        LB.simulate(R2, tg, c, np.zeros(3), 3e-5)
    s = LB.simulate(R2, tg, c, np.zeros(3), 3e-5, on_missing="cash")
    assert s["weights"].loc[d[31], "A"] == 0 and s["weights"].loc[d[31], LB_CASH] > 0.99


def test_half_spread_buckets_costs_and_cap_weight():
    adv = pd.DataFrame({"x": [6e7, 2e7, 5e6, 1e6, 2e5, 5e4]})
    hs = SC.half_spread_bps(adv, SPEC["costs"]["hs_buckets"], SPEC["costs"]["hs_floor_bps"])
    assert hs["x"].tolist() == [3, 8, 20, 45, 90, 150]
    cw = SC.cap_weight(adv, SPEC["costs"])
    assert cw["x"].iloc[0] == 0.05 and cw["x"].iloc[5] == pytest.approx(0.01 * 5e4 / 25000)
    sc = SC.side_costs(adv, adv * 0 + 0.04, SPEC["costs"])
    assert sc["x"].iloc[1] == pytest.approx((3 + 10) / 1e4 + 0.04 * np.sqrt(1250 / 6e7))    # yesterday's ADV


def test_pit_cap_is_split_consistent_and_point_in_time():
    d = pd.bdate_range("2020-01-01", periods=10)
    adj = pd.DataFrame({"C1": [10.0] * 10}, index=d)
    raw = pd.DataFrame({"C1": [20.0] * 5 + [10.0] * 5}, index=d)      # 2:1 split on day 5
    sh = {"C1": pd.DataFrame({"filed": [str(d[1].date())], "val": [1e6]})}
    cap = SC.pit_cap(sh, adj, raw)
    assert np.isnan(cap["C1"].iloc[1])                                  # known only after the filing day
    assert cap["C1"].iloc[2] == pytest.approx(2e7) and cap["C1"].iloc[8] == pytest.approx(2e7)


def test_going_concern_rule():
    pats, neg = SPEC["going_concern"]["patterns"], SPEC["going_concern"]["not"]
    assert SC.gc_flag("These conditions raise substantial doubt about the Company's ability to continue as a "
                      "going concern.", pats, neg)
    assert SC.gc_flag("There is substantial doubt about our ability to continue as a going concern.", pats, neg)
    assert not SC.gc_flag("A failure to raise capital could raise substantial doubt about our ability to continue "
                          "as a going concern.", pats, neg)
    assert not SC.gc_flag("Management's plans alleviated the conditions that raise substantial doubt about the "
                          "Company's ability to continue as a going concern.", pats, neg)


def test_fetch_plan_bounds_a_recycled_ticker_and_buckets_asof():
    sp = pd.DataFrame({"cik": [1, 2, 3], "symbol": ["AAA", "AAA", "BBB"],
                       "start": pd.to_datetime(["2016-01-10", "2021-03-01", "2016-01-01"]),
                       "end": pd.to_datetime(["2019-05-20", "2026-11-01", "2026-11-20"]), "n": 5})
    pl = SC.fetch_plan(sp, pd.Timestamp("2026-11-30"), (400, 120), 120).set_index("cik")
    assert pl.loc[1, "asof"] == "2019-04-01" and not pl.loc[1, "current"]
    assert pl.loc[1, "hi"] == pd.Timestamp("2021-02-28")
    assert pl.loc[2, "asof"] is None and pl.loc[3, "hi"] == pd.Timestamp("2026-11-30")


def test_slot_targets_slots_hold_band_and_ended_names():
    d = pd.bdate_range("2020-01-01", periods=120)
    cols = [f"C{i}" for i in range(30)]
    close = pd.DataFrame(10.0, index=d, columns=cols)
    close.loc[d[30]:, "C0"] = np.nan                                    # C0 stops trading
    capw = pd.DataFrame(0.05, index=d, columns=cols)
    capw["C29"] = 0.01                                                 # below the 2% band: never opened
    ev = pd.DataFrame({"day": [5] * 25 + [6], "asset": cols[:25] + ["C29"], "rank": np.arange(26, 0, -1.0)})
    c = {**SPEC["costs"], "hold_days": 10}
    tg, ent = SC.slot_targets(ev, close.ffill(limit=5), capw, c, 0)
    assert len(ent) == 20 and all(a != "C29" for _, a in ent)
    w = tg[d[5]]
    assert len(w) == 21 and w["SPY"] == pytest.approx(0.0)
    assert tg[d[16]] == {"SPY": 1.0}                                   # all exits due at 5 + 1 + 10
    tg2, _ = SC.slot_targets(ev.iloc[:1].assign(day=25), close.ffill(limit=5), capw, c, 0)
    assert "C0" not in tg2[max(tg2)]


def test_rotation_calendar_and_taxloss_windows():
    d = pd.bdate_range("2020-11-02", "2021-03-01")
    tom = SC.rotation_targets(d, "tom", "IWM", "SPY", 0)
    nov_last = d[d.month == 11][-1]
    i = d.get_loc(nov_last)
    assert tom[d[i - 2]] == {"IWM": 1.0} and tom[d[i + 2]] == {"SPY": 1.0}
    jan = SC.rotation_targets(d, "dec15_jan", "IWM", "SPY", 0)
    assert jan[pd.Timestamp("2020-12-15")] == {"IWM": 1.0} and jan[pd.Timestamp("2021-01-29")] == {"SPY": 1.0}


def test_dualmom_rule():
    d = pd.bdate_range("2018-01-01", periods=400)
    R = pd.DataFrame({"SPY": 0.001, "EFA": 0.0005, "AGG": 0.0001, "CASH": 0.00005}, index=d)
    tg = TC.rule_targets(SPEC["bench"]["gem"], TC.Panel(R), {})
    assert list(tg.values())[-1] == {"SPY": 1.0}
    R["SPY"], R["EFA"] = -0.001, -0.002
    assert list(TC.rule_targets(SPEC["bench"]["gem"], TC.Panel(R), {}).values())[-1] == {"AGG": 1.0}


def test_judge_dev_requires_every_part():
    spy = {"ar": 0.10, "mdd": -0.30, "sharpe": 0.5}
    m = {"ar": 0.15, "mdd": -0.25, "sharpe": 0.9, "ir": 0.5, "cost_ann": 0.01,
         "dsr": {"SR_ann": 0.9, "SR_star": 0.6, "DSR": 0.97}}
    ok = SC.judge_dev(m, spy, {"ar": 0.17}, {"ir": 0.2}, 0.7, True, SPEC["bar"])
    assert ok["pass"] and ok["dsr_095"]
    assert not SC.judge_dev(m, spy, {"ar": 0.12}, {"ir": 0.2}, 0.7, True, SPEC["bar"])["pass"]   # haircut fails
    assert not SC.judge_dev(m, spy, {"ar": 0.17}, {"ir": 0.2}, 0.95, True, SPEC["bar"])["pass"]  # placebo
    assert not SC.judge_dev(m, spy, {"ar": 0.17}, {"ir": -0.1}, 0.7, True, SPEC["bar"])["pass"]  # 2x costs


# ---------------------------------------------------------------------------
# synthetic world: fake SEC + fake Alpaca


DAYS = pd.bdate_range("2015-12-01", "2026-11-30")
N = 150


class Resp:
    def __init__(self, obj=None, content: bytes = b"", status: int = 200):
        self._obj, self.content, self.status_code = obj, content, status

    def json(self):
        return self._obj


def http404(url):
    r = requests.Response()
    r.status_code = 404
    return requests.HTTPError(f"404 {url}", response=r)


def world(seed: int = 7):
    rng = np.random.default_rng(seed)
    iss = []
    for k in range(N):
        cik = 1000 + k
        sym = "Q" + "".join(chr(65 + (k // 26 ** j) % 26) for j in range(3))
        iss.append({"cik": cik, "symbol": sym, "start": DAYS[0], "end": DAYS[-1], "px0": rng.uniform(4, 40),
                    "shares": rng.uniform(2e6, 4e7), "vol": rng.uniform(3e4, 6e5), "sic": "3674"})
    iss.append({"cik": 9001, "symbol": "QZZZ", "start": DAYS[0], "end": pd.Timestamp("2019-06-28"), "px0": 8.0,
                "shares": 2e7, "vol": 2e5, "sic": "2834"})                       # dies (price < $3, 8-K 1.03)
    iss.append({"cik": 9002, "symbol": "QZZZ", "start": pd.Timestamp("2021-01-04"), "end": DAYS[-1], "px0": 20.0,
                "shares": 1e7, "vol": 3e5, "sic": "7372"})                       # the recycled ticker
    iss.append({"cik": 9003, "symbol": "QSPC", "start": DAYS[0], "end": DAYS[-1], "px0": 10.0,
                "shares": 2e7, "vol": 1e6, "sic": "6770"})                       # a SPAC: never eligible
    iss.append({"cik": 9004, "symbol": "QBIG", "start": DAYS[0], "end": DAYS[-1], "px0": 50.0,
                "shares": 2e7, "vol": 2e6, "sic": "3571"})                       # an S&P 500 member, deleted 2020
    px = {}
    for r in iss:
        d = DAYS[(DAYS >= r["start"]) & (DAYS <= r["end"])]
        drift = -0.002 if r["cik"] == 9001 else 0.0003
        p = r["px0"] * np.exp(np.cumsum(rng.normal(drift, 0.025, len(d))))
        px[r["cik"]] = pd.Series(p, index=d)
    etfs = {}
    for j, s in enumerate(SPEC["data"]["etfs"]):
        mu, sd = (0.00015, 0.0002) if s == "BIL" else (0.0004, 0.011)
        start = pd.Timestamp("2017-10-02") if s == "AIEQ" else DAYS[0]
        d = DAYS[DAYS >= start]
        etfs[s] = pd.Series(100 * np.exp(np.cumsum(np.random.default_rng(100 + j).normal(mu, sd, len(d)))), index=d)
    return iss, px, etfs, rng


def form345_zip(iss, y, q, rng) -> bytes:
    sub, own, tr = [], [], []
    m0 = 3 * q - 2
    for r in iss:
        for m in range(m0, m0 + 3):
            day = pd.Timestamp(year=y, month=m, day=10)
            if not (r["start"] <= day <= r["end"]):
                continue
            acc = f"{r['cik']}-{y}{m:02d}"
            buy = rng.random() < 0.08 or (r["cik"] < 1060 and rng.random() < 0.15)
            sub.append({"ACCESSION_NUMBER": acc, "FILING_DATE": day.strftime("%d-%b-%Y").upper(),
                        "DOCUMENT_TYPE": "4", "ISSUERCIK": f"{r['cik']:010d}", "ISSUERNAME": f"CO {r['cik']} INC",
                        "ISSUERTRADINGSYMBOL": r["symbol"] if rng.random() > 0.02 else f"NASDAQ: {r['symbol']}"})
            own.append({"ACCESSION_NUMBER": acc, "RPTOWNER_RELATIONSHIP": "Director" if buy else "TenPercentOwner"})
            tr.append({"ACCESSION_NUMBER": acc, "TRANS_CODE": "P" if buy else "S", "TRANS_ACQUIRED_DISP_CD":
                       "A" if buy else "D", "TRANS_SHARES": "5000", "TRANS_PRICEPERSHARE": "10.0",
                       "SHRS_OWND_FOLWNG_TRANS": "20000", "TRANS_DATE": (day - pd.Timedelta(days=2)).strftime("%d-%b-%Y")})
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        for name, rows in (("SUBMISSION", sub), ("REPORTINGOWNER", own), ("NONDERIV_TRANS", tr),
                           ("DERIV_TRANS", []), ("FOOTNOTES", [])):
            z.writestr(f"{name}.tsv", pd.DataFrame(rows).to_csv(sep="\t", index=False) if rows else "X\n")
    return b.getvalue()


def tenk_doc(cik, year, rng) -> bytes:
    base = [f"word{(cik * 7 + i) % 300}" for i in range(400)]
    churn = [f"new{year}x{i}" for i in range(int(rng.integers(0, 300)))]
    gc = ""
    if cik % 9 == 0 and year % 2 == 0:
        gc = " These conditions raise substantial doubt about the Company's ability to continue as a going concern."
    risk = " Item 1A. Risk Factors " + " ".join(["risk"] * 500) + " Item 1B. Unresolved Staff Comments "
    return f"<html><body>{' '.join(base + churn)}{gc}{risk}</body></html>".encode()


class FakeEdgar:
    def __init__(self, iss, rng, quarters_until=(2026, 3)):
        self.iss, self.rng, self.requests, self.qu = {r["cik"]: r for r in iss}, rng, 0, quarters_until

    def get(self, url):
        self.requests += 1
        if "form345.zip" in url:
            tag = url.rsplit("/", 1)[1].split("_")[0]
            y, q = int(tag[:4]), int(tag[5])
            if (y, q) > self.qu or "datastandards" in url:
                raise http404(url)
            return Resp(content=form345_zip(list(self.iss.values()), y, q, self.rng))
        if "/submissions/CIK" in url:
            cik = int(url.split("CIK")[1][:10])
            r = self.iss[cik]
            rows = []
            for y in range(2015, 2027):
                for qm in (2, 5, 8, 11):
                    t = pd.Timestamp(year=y, month=qm, day=5, hour=21, minute=5)
                    if r["start"] <= t <= r["end"]:
                        rows.append(("8-K", f"{cik}-8k-{y}{qm}", t, "2.02,9.01", "pr.htm", ""))
                t = pd.Timestamp(year=y, month=3, day=1, hour=15, minute=0)
                if r["start"] <= t <= r["end"]:
                    rows.append(("10-K", f"{cik}-10k-{y}", t, "", "tenk.htm", f"{y - 1}-12-31"))
            if cik == 9001:
                rows.append(("8-K", "9001-bk", pd.Timestamp("2019-05-01 13:00"), "1.03", "bk.htm", ""))
            rec = {"form": [x[0] for x in rows], "accessionNumber": [x[1] for x in rows],
                   "filingDate": [x[2].strftime("%Y-%m-%d") for x in rows],
                   "acceptanceDateTime": [x[2].strftime("%Y-%m-%dT%H:%M:%S.000Z") for x in rows],
                   "items": [x[3] for x in rows], "primaryDocument": [x[4] for x in rows],
                   "reportDate": [x[5] for x in rows]}
            return Resp({"sic": r["sic"], "name": f"CO {cik} INC", "filings": {"recent": rec, "files": []}})
        if "companyconcept" in url:
            cik = int(url.split("CIK")[1][:10])
            if cik == 1003:
                raise http404(url)
            r = self.iss[cik]
            facts = [{"filed": f"{y}-03-01", "end": f"{y}-02-15", "val": r["shares"], "form": "10-K"}
                     for y in range(2015, 2027)]
            return Resp({"units": {"shares": facts}})
        if "/Archives/edgar/data/" in url:
            parts = url.split("/")
            cik, acc = int(parts[-3]), parts[-2]
            return Resp(content=tenk_doc(cik, int(acc[-4:]), self.rng))
        raise http404(url)


class FakeAlpaca:
    requests = 0

    def __init__(self, iss, px, etfs):
        self.iss, self.px, self.etfs = iss, px, etfs

    def entity(self, sym, asof):
        cands = [r for r in self.iss if r["symbol"] == sym]
        if asof is None:
            return cands[-1]
        a = pd.Timestamp(asof)
        return [r for r in cands if r["start"] <= a][-1]

    def bars(self, symbols, start, end, adjustment, asof=None):
        self.requests += 1
        out = {}
        for s in symbols:
            if s in self.etfs:
                p = self.etfs[s]
            else:
                r = self.entity(s, asof)
                p = self.px[r["cik"]]
                if adjustment == "raw" and r["cik"] == 1001:           # a 2:1 split in 2020
                    p = p * np.where(p.index < "2020-06-01", 2.0, 1.0)
            p = p[(p.index >= start) & (p.index <= end)]
            vol = 1e6 if s in self.etfs else next(r["vol"] for r in self.iss if r["symbol"] == s)
            out[s] = [{"t": f"{d:%Y-%m-%d}T05:00:00Z", "c": float(v), "v": vol} for d, v in p.items()]
        return out


@pytest.fixture(scope="module")
def staged(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("p19")
    data, out = tmp / "data", tmp / "out"
    iss, px, etfs, rng = world()
    ed = FakeEdgar(iss, rng)
    cov = P19.cmd_sec(SPEC, ed=ed, data=data, out_dir=out, today=pd.Timestamp("2026-12-01"))
    bc = P19.cmd_bars(SPEC, client=FakeAlpaca(iss, px, etfs), data=data, out_dir=out, end="2026-11-30")
    raw = P19.load_raw(data)
    raw["memb"] = pd.DataFrame({"symbol": ["QBIG"], "start": pd.to_datetime(["2010-01-01"]),
                                "end": pd.to_datetime(["2020-03-20"])})
    for s in range(3):
        P19.cmd_text(SPEC, s, 3, ed=ed, data=data, raw=raw)
    raw = P19.load_raw(data)
    raw["memb"] = pd.DataFrame({"symbol": ["QBIG"], "start": pd.to_datetime(["2010-01-01"]),
                                "end": pd.to_datetime(["2020-03-20"])})
    return {"tmp": tmp, "data": data, "out": out, "raw": raw, "sec": cov, "bars": bc}


def test_data_stages(staged):
    cov, bc, raw = staged["sec"], staged["bars"], staged["raw"]
    assert cov["issuers"] == N + 4 and cov["errors"] == 0 and "2026q3" in cov["form345_quarters"]
    assert cov["issuers_with_shares"] == N + 3                              # one issuer 404s
    assert bc["issuers_with_bars"] == N + 4 and bc["etfs"]["AIEQ"][0] == "2017-10-02"
    c = raw["close"]
    assert c["C9001"].last_valid_index() == pd.Timestamp("2019-06-28")      # the dead issuer stops
    assert c["C9002"].first_valid_index() == pd.Timestamp("2021-01-04")     # the recycled ticker starts fresh
    assert (raw["raw"]["C1001"].iloc[0] / c["C1001"].iloc[0]) == pytest.approx(2.0)
    t = raw["text"]
    assert len(t) and t["read"].all() and t["sim_doc"].notna().sum() > 0
    assert set(t["gc"].dropna().unique()) == {True, False}


def test_check_has_no_returns_and_pit_holds(staged):
    chk = P19.cmd_check(SPEC, raw=staged["raw"], out_dir=staged["out"])
    assert all(v in (True, None) for v in chk["pit_decided_after_information"].values())
    assert chk["events_total"]["INS_BUY"] > 0 and chk["events_total"]["PEAD_S"] > 0
    assert chk["events_total"]["GC_GONE"] > 0 and chk["events_total"]["IDX_DEL"] == 1
    assert chk["delistings"]["at_minus_30pct"] >= 1
    def keys(o):
        return set(o) | {x for v in o.values() if isinstance(v, dict) for x in keys(v)} if isinstance(o, dict) else set()
    assert not keys(chk) & {"sharpe", "ir", "ar", "mdd", "gross_mean", "net_mean", "daily"}


def test_prepare_excludes_spac_and_member_and_is_causal(staged):
    raw = staged["raw"]
    p = P19.prepare(SPEC, raw, before="2024-01-02")
    assert "C9003" not in p["elig"].columns or not p["elig"]["C9003"].any()
    if "C9004" in p["elig"].columns:
        assert not p["elig"].loc[:"2020-03-20", "C9004"].any()
    assert p["days"][-1] < pd.Timestamp("2024-01-02")
    poisoned = copy.deepcopy(raw)
    for k in ("close", "raw"):
        poisoned[k].loc["2024-01-02":] *= 5.0                                # the holdout cannot leak into dev
    q = P19.prepare(SPEC, poisoned, before="2024-01-02")
    for k in p["ev"]:
        assert p["ev"][k][["day", "asset"]].equals(q["ev"][k][["day", "asset"]])
    assert np.allclose(p["R"].fillna(0).values, q["R"].fillna(0).values)


def test_dev_holdout_once_and_trial_log(staged):
    out, log = staged["out"], staged["tmp"] / "log.jsonl"
    log.write_text(json.dumps({"spec": "phase18_us.yaml", "stage": "holdout", "n_trials": 1866}) + "\n")
    dev = P19.cmd_dev(SPEC, raw=staged["raw"], out_dir=out, log_path=log, seeds=3)
    assert dev["n_trials"] == 1866 + 11 and set(dev["verdict"]) == set(SPEC["books"])
    assert set(dev["placebo"]) == {"INS_BUY", "INS_52L", "PEAD_S", "GC_GONE", "LAZY_S", "EV_ALL", "IDX_DEL", "TAXLOSS"}
    assert dev["window"] == SPEC["sample"]["dev"] and "SPY" in dev["metrics"] and "QV50p" in dev["metrics"]
    for k, v in dev["metrics"].items():
        if k in SPEC["books"]:
            assert v["dsr"] is not None and "gross_ar" in v and "ir_cost2x" in v
    with pytest.raises(SystemExit):
        P19.cmd_dev(SPEC, raw=staged["raw"], out_dir=out, log_path=log)
    with pytest.raises(SystemExit):                                         # amendment 3: judged on dev2
        P19.cmd_holdout(SPEC, raw=staged["raw"], out_dir=out, log_path=log)
    d2 = P19.cmd_dev(SPEC, raw=staged["raw"], out_dir=out, log_path=log, seeds=3, stage="dev2")
    assert d2["n_trials"] == 1866 + 22 and d2["stage"] == "dev2" and "repaired_days" in d2["price_repair"]
    assert all(isinstance(x, bool) for v in d2["verdict"].values() for x in v.values())
    h = P19.cmd_holdout(SPEC, raw=staged["raw"], out_dir=out, log_path=log)
    assert h["n_trials"] == 1866 + 11 + 11 + 11 + 12 and h["judged_on"] == "dev2" and h["taxloss_diag"]
    bm = h["bench"]["metrics"]
    assert {"GEM", "AIEQ", "MTUM", "IWM", "QV50p (p18)", "META (p18)", "INS_BUY"} <= set(bm)
    with pytest.raises(SystemExit):
        P19.cmd_holdout(SPEC, raw=staged["raw"], out_dir=out, log_path=log)
    rows = [json.loads(x) for x in log.read_text().splitlines()]
    p19 = [r for r in rows if r.get("spec") == "phase19_us.yaml"]
    assert len(p19) == 11 + 11 + 11 + 12 and max(r["n_trials"] for r in rows) == 1911
    lb = json.loads((out / "leaderboard.json").read_text())
    assert lb["rows"] and lb["window"] == SPEC["sample"]["bench"]
    assert "Benchmark" in P19.cmd_report(SPEC, out_dir=out)


def test_fetch_group_isolates_a_rejected_symbol():
    class C:
        def bars(self, symbols, start, end, adjustment, asof=None):
            if "BAD" in symbols:
                r = requests.Response()
                r.status_code = 400
                raise requests.HTTPError("400 invalid symbol", response=r)
            return {s: [{"t": "2020-01-02T05:00:00Z", "c": 1.0, "v": 10}] for s in symbols}
    out = P19.fetch_group(C(), ["AAA", "BAD", "CCC", "DDD"], "2020-01-01", "2020-01-03", None, chunk=4)
    assert set(out) == {("AAA", None), ("CCC", None), ("DDD", None)}


def test_delisting_return_reads_distress_filings_up_to_90_days_after_the_last_bar():
    d = pd.bdate_range("2020-01-01", periods=40)
    close = pd.DataFrame({"C1": [10.0] * 20 + [np.nan] * 20, "C2": [10.0] * 20 + [np.nan] * 20,
                          "C3": [2.0] * 20 + [np.nan] * 20, "C4": [10.0] * 40}, index=d)
    dd = {"C1": np.array([np.datetime64((d[19] + pd.Timedelta(days=30)).date())]),       # bankruptcy after the halt
          "C2": np.array([np.datetime64((d[19] + pd.Timedelta(days=120)).date())])}      # too late to count
    R, info = SC.returns_with_delistings(close, close, dd, SPEC["costs"])
    assert info["C1"][1] == -0.30 and info["C2"][1] == 0.0 and info["C3"][1] == -0.30 and "C4" not in info
    assert R["C1"].iloc[20] == -0.30 and np.isnan(R["C1"].iloc[21])


def test_merger_8k_with_item_301_is_not_distress():
    ek = pd.DataFrame({"items": ["2.01,3.01,3.03,5.01,5.02,9.01", "3.01", "1.03,9.01", "2.02,9.01", None]})
    assert SC.distress_rows(ek, SPEC["costs"]["delist"]).tolist() == [False, True, True, False, False]


def test_clean_close_repairs_factor_jumps_spikes_gaps_and_fake_tenbaggers():
    d = pd.bdate_range("2020-01-01", periods=80)
    raw = pd.DataFrame({"A": 10.0, "B": 10.0, "C": 10.0, "D": 1.0}, index=d)
    adj = raw.copy()
    adj.loc[d[30]:, "A"] *= 5.76e6                                   # an adjustment-factor break
    raw.loc[d[20], "B"] = adj.loc[d[20], "B"] = 0.0001                # a one-day bad tick
    raw.loc[d[40]:d[70], "C"] = adj.loc[d[40]:d[70], "C"] = np.nan    # dark for 31 sessions, back at $2
    raw.loc[d[71]:, "C"] = adj.loc[d[71]:, "C"] = 2.0
    raw.loc[d[50]:, "D"] = adj.loc[d[50]:, "D"] = 10.0                # a x10 jump in both (unadjusted reverse split)
    dv = raw * 0 + 1e6
    cc, dq = SC.clean_close(adj, raw, dv, SPEC["clean"])
    R = SC.fill_inside(cc).pct_change(fill_method=None)
    assert R["A"].abs().max() < 1e-9 and R["B"].abs().max() < 1e-9 and R["D"].abs().max() < 1e-9
    assert dq["repaired_days"] >= 1 and dq["spikes"] == 1 and dq["capped_rises"] == 1
    assert R["C"].iloc[41:72].isna().all()                            # no return across the gap
    Rd, info = SC.returns_with_delistings(cc, raw, {}, SPEC["costs"])
    assert Rd["C"].iloc[40] == 0.0 and info["C"][0] == d[39]          # the segment end gets a delisting return
