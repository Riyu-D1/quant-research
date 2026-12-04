"""Phase 17 — synthetic and offline (no network, no keys, no real data).

Memory that forgets (exact trust across pruning, crash safety, size
emergency, the collect-job services), the record-only day-trade setups,
the filing reader's text features and timing, and every once-only
phase-17 stage end to end on fake data (a crash after scoring would cost
a second look at results).
"""
from __future__ import annotations

import copy
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import meta_bot as MB  # noqa: E402
import phase12_us as P12  # noqa: E402
import phase17_us as P17  # noqa: E402

from quant_research import daytrade as DT  # noqa: E402
from quant_research import eventflags as EF  # noqa: E402
from quant_research import filings as FI  # noqa: E402
from quant_research import memory as MEM  # noqa: E402
from quant_research import webdata as W  # noqa: E402

EV = yaml.safe_load((REPO / "configs/meta_events.yaml").read_text())
SV = yaml.safe_load((REPO / "configs/meta_services.yaml").read_text())
MCFG = {"raw_ttl_days": 180, "min_ttl_days": 30, "max_mb": 50, "vault_dir": ""}


# ---------------------------------------------------------------------------
# memory


def _rows(seed: int = 0, weeks: int = 70, end: str = "2026-11-27"):
    """Negative flags over `weeks` weeks: `legal` with a planted edge, `analyst` noise."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(end=end, periods=weeks * 5)
    fl, oc, act = [], [], []
    for i, d in enumerate(days[:-6]):
        for cat, mu in (("legal", 0.01), ("analyst", 0.0)):
            fid = f"{cat}{i}"
            fl.append({"flag_id": fid, "item_id": f"x:{fid}", "source": "news", "symbol": "AAA",
                       "available_at": f"{d:%Y-%m-%d}T14:00:00Z", "category": cat, "direction": -1, "confidence": 1.0,
                       "proposal": "trim", "extractor": "rule", "url": "u", "text": "t"})
            for h, k in (("1d", 1), ("5d", 5)):
                oc.append({"flag_id": fid, "horizon": h, "entry": f"{days[i + 1]:%Y-%m-%d}",
                           "exit": f"{days[i + 1 + k]:%Y-%m-%d}", "r_sym": 0.0, "r_spy": 0.0, "excess": 0.0,
                           "cost": 0.002, "gain": float(rng.normal(mu, 0.004))})
            if i % 7 == 0:
                act.append({"flag_id": fid, "session": f"{d:%Y-%m-%d}", "time": "t", "symbol": "AAA", "category": cat,
                            "extractor": "rule", "trust": 0.0, "action": "veto", "frac": 0.0, "applied": True,
                            "reason": "r"})
    return pd.DataFrame(fl), pd.DataFrame(oc), pd.DataFrame(act)


def _mem(root: Path, rows, now) -> MEM.Memory:
    m = MEM.Memory(W.Store(root))
    fl, oc, act = rows
    m.add("flags", fl, now)
    m.add("outcomes", oc, now)
    m.add("actions", act, now)
    return m


def _trust(m, now):
    return EF.trust_now(m, EV, now).set_index(["extractor", "category"]).sort_index()


def test_pruning_forgets_raw_rows_but_never_changes_trust(tmp_path):
    now = pd.Timestamp("2026-12-01T10:40:00Z")
    rows = _rows()
    truth = _mem(tmp_path / "truth", rows, now)
    m = _mem(tmp_path / "m", rows, now)
    before = _trust(truth, now)
    assert before.loc[("rule", "legal"), "trust"] > 0 and before.loc[("rule", "analyst"), "trust"] == 0
    out = m.prune(now, MCFG)
    assert out[0]["level"] == "ttl" and out[0]["removed"]["flags"] > 0 and out[0]["lessons_added"] > 0
    assert m.counts()["flags"] < truth.counts()["flags"] and m.counts()["lessons"] > 0
    pd.testing.assert_frame_equal(_trust(m, now), before, check_exact=False, rtol=1e-12)
    cut = m.cut()
    assert cut == MEM.monday(now - pd.Timedelta(days=180))
    av = pd.to_datetime(m.get("flags")["available_at"], utc=True)
    assert (av >= MEM._utc(cut)).all()                                     # nothing older than the cut is raw
    assert m.prune(now, MCFG)[0]["skipped"]                                # deterministic, idempotent
    assert m.add("flags", rows[0].iloc[:5], now) == 0                      # an expired flag never comes back
    L = MEM.lesson_table(m)
    leg = L[(L["category"] == "legal") & (L["horizon"] == "5d")]
    assert leg["n"].sum() == out[0]["removed"]["outcomes"] // 4 and (leg["mean"] > 0.005).all()
    assert set(L["acted"]) == {0, 1}                                       # what was acted on is kept apart


def test_a_crash_at_any_prune_step_keeps_trust_exact(tmp_path, monkeypatch):
    now, later = pd.Timestamp("2026-12-01T10:40:00Z"), pd.Timestamp("2026-12-15T10:40:00Z")
    rows = _rows()
    truth = _mem(tmp_path / "truth", rows, now)
    for step in ("commit", "rewrite"):
        m = _mem(tmp_path / step, rows, now)
        orig_append, orig_replace = m.store.append, m.store.replace

        def boom_append(table, *a, **k):
            if table == "prune_log":
                raise OSError("disk full")
            return orig_append(table, *a, **k)

        def boom_replace(*a, **k):
            raise OSError("disk full")
        monkeypatch.setattr(m.store, "append" if step == "commit" else "replace",
                            boom_append if step == "commit" else boom_replace)
        with pytest.raises(OSError):
            m.prune(now, MCFG)
        monkeypatch.setattr(m.store, "append", orig_append)
        monkeypatch.setattr(m.store, "replace", orig_replace)
        pd.testing.assert_frame_equal(_trust(m, now), _trust(truth, now), check_exact=False, rtol=1e-12)
        m.prune(now, MCFG)
        m.prune(later, MCFG)                                               # leftovers go, nothing counted twice
        pd.testing.assert_frame_equal(_trust(m, later), _trust(truth, later), check_exact=False, rtol=1e-12)


def test_size_cap_shortens_the_ttl_then_fails_loudly_in_an_emergency(tmp_path):
    now = pd.Timestamp("2026-12-01T10:40:00Z")
    m = _mem(tmp_path / "m", _rows(), now)
    size = m.store.nbytes()
    out = m.prune(now, {**MCFG, "max_mb": size * 0.5 / 1e6})
    assert [o["level"] for o in out][:2] == ["ttl", "size"] and out[-1]["level"] != "emergency"
    assert m.store.nbytes() <= size * 0.5 and out[-1]["ttl_days"] < 180
    n_l = m.counts()["lessons"]
    out = m.prune(now, {**MCFG, "max_mb": 1e-4})
    assert out[-1]["level"] == "emergency" and out[-1]["lessons_weeks_dropped"]
    assert m.counts()["lessons"] < n_l
    log = m.get("prune_log")
    assert "emergency" in set(log["level"]) and m.cut() is not None        # the emergency row is not a cut


def test_memory_verify_and_markdown_export(tmp_path):
    now = pd.Timestamp("2026-12-01T10:40:00Z")
    m = _mem(tmp_path / "m", _rows(), now)
    m.prune(now, MCFG)
    m.log_trust(EF.trust_now(m, EV, now), now)
    assert m.log_trust(EF.trust_now(m, EV, now), now) == 0                 # only changes are kept
    rows = m.counts()
    m.verify(rows)
    p = MEM.export_markdown(m, tmp_path / "vault", now)
    txt = p.read_text()
    assert txt.startswith("---\ntitle:") and "| event | rule | legal | 5d | -1 |" in txt and "## Trust" in txt
    (tmp_path / "m" / "lessons.csv").unlink()
    with pytest.raises(RuntimeError, match="memory is missing rows"):
        m.verify(rows)


# ---------------------------------------------------------------------------
# day-trade setups (record only)


def _bars(price=100.0) -> pd.DataFrame:
    m = np.arange(DT.OPEN_M, DT.LAST_M + 1)
    return pd.DataFrame({"o": price, "h": price, "l": price, "c": price, "v": 1000.0}, index=m)


def test_opening_range_breakout_entry_stop_and_close():
    b = _bars()
    b.loc[575, ["h"]], b.loc[580, ["l"]] = 101.0, 99.0                      # range 99 .. 101
    b.loc[605, ["c", "h"]] = 101.5                                          # 10:05 breakout
    b.loc[606:, ["o", "h", "l", "c"]] = 102.0
    assert DT.orb(b, SV["daytrade"]["setups"]["ORB30"]) == (606, 102.0, DT.LAST_M, 102.0, "close")
    b.loc[700, ["o", "l"]] = [98.5, 98.0]                                   # gaps through the stop
    assert DT.orb(b, SV["daytrade"]["setups"]["ORB30"])[2:] == (700, 98.5, "stop")
    late = _bars()
    late.loc[575, "h"] = 101.0
    late.loc[905, ["c", "h"]] = 102.0                                       # 15:05: too late to enter
    assert DT.orb(late, SV["daytrade"]["setups"]["ORB30"]) is None


def test_vwap_reclaim_and_intraday_momentum():
    b = _bars()
    b.loc[600:620, ["o", "h", "l", "c"]] = 99.0                             # 21 closes below VWAP
    b.loc[621, ["c", "h"]] = 101.0                                          # reclaim
    b.loc[622:, ["o", "h", "l", "c"]] = 101.0
    b.loc[660, ["c", "l"]] = 98.0                                           # back below
    b.loc[661, "o"] = 98.2
    assert DT.vwap_reclaim(b, SV["daytrade"]["setups"]["VWAP_RC"]) == (622, 101.0, 661, 98.2, "below vwap")
    b2 = _bars()
    p = SV["daytrade"]["setups"]["IMOM"]
    assert DT.imom(b2, 99.0, p) == (930, 100.0, DT.LAST_M, 100.0, "close")
    assert DT.imom(b2, 101.0, p) is None


def test_costs_and_early_close_sessions():
    cfg = SV["daytrade"]
    b = _bars()
    b.loc[930:, ["o", "c"]] = [100.0, 101.0]
    rows = DT.session_trades(pd.Timestamp("2026-12-01"), {"SPY": b}, {"SPY": 99.0}, {"SPY": 2e9},
                             {"IMOM": ["SPY"]}, cfg)
    c, fee = (1.0 + 1.0) / 1e4, 0.3 / 1e4                                   # 1 bp half-spread + 1 bp slip; fees
    assert rows[0]["net"] == pytest.approx(101 * (1 - c - fee) / (100 * (1 + c)) - 1)
    assert rows[0]["gross"] == pytest.approx(0.01) and rows[0]["cost"] > 4e-4
    short = b.loc[:13 * 60]                                                  # a 13:00 close
    assert DT.session_trades(pd.Timestamp("2026-11-27"), {"SPY": short}, {"SPY": 99.0}, {"SPY": 2e9},
                             {"IMOM": ["SPY"]}, cfg) == []


def test_symbols_are_picked_point_in_time():
    days = pd.bdate_range("2025-09-01", "2026-01-10")
    dv = pd.DataFrame({"A": 1e9, "B": 2e9, "C": 5e8, "OUT": 9e9}, index=days)
    dv.loc["2026-01-02":, "C"] = 1e12                                       # after 1 January: must not count
    member = pd.DataFrame(True, index=days, columns=dv.columns)
    member["OUT"] = False
    cfg = {"universe": {"fixed": ["SPY", "QQQ"], "n_stocks": 2, "lookback": 63}}
    assert DT.pick_symbols(dv, member, 2026, cfg) == ["SPY", "QQQ", "B", "A"]


# ---------------------------------------------------------------------------
# filing reader


def test_text_features_and_year_over_year_pairs():
    rf = "Item 1A. Risk Factors " + "competition may harm our business " * 100
    doc = f"<html><ix:header>hidden 123</ix:header><p>Table</p><p>{rf}</p><p>Item 1B. Unresolved staff</p></html>"
    s = FI.doc_stats(FI.html_text(doc.encode()))
    assert s["rf"] and "hidden" not in s["tf"] and s["unc"] > 0
    same = FI.pair_features(s, s)
    assert same["sim_doc"] == pytest.approx(1.0) and same["sim_rf"] == pytest.approx(1.0) and same["d_neg"] == 0
    other = FI.doc_stats("lawsuit litigation impairment fraud default " * 50)
    assert FI.cosine(s["tf"], other["tf"]) < 0.05 and FI.pair_features(other, s)["d_neg"] > 0
    f = pd.DataFrame({"form": ["10-K", "10-Q", "10-K", "10-Q", "10-Q"], "accession": list("abcde"),
                      "report_date": ["2016-12-31", "2017-03-31", "2017-12-31", "2018-03-31", "2018-06-30"]})
    assert FI.prior_of(f).tolist() == [None, None, 0, 1, None]
    out = FI.issuer_features(f, {0: s, 1: s, 2: other, 3: s})
    assert out.set_index("accession").loc["c", "prior"] == "a" and np.isnan(out.set_index("accession").loc["e", "sim_doc"])


def test_filing_features_are_known_only_after_acceptance():
    days = pd.bdate_range("2026-11-30", "2027-07-30")
    i = FI.decision_days(pd.Series(["2026-12-01T20:59:00Z", "2026-12-01T21:00:00Z", "2026-12-01T21:30:00Z"]), days)
    assert [days[k] for k in i] == [pd.Timestamp("2026-12-01"), pd.Timestamp("2026-12-02"), pd.Timestamp("2026-12-02")]
    feats = pd.DataFrame({"symbol": ["AAA", "AAA"], "accepted": ["2026-12-01T21:00:00Z", "2027-03-01T15:00:00Z"],
                          "sim_doc": [0.9, np.nan]})
    p = FI.panel(feats, "sim_doc", days, ["AAA", "BBB"], 200)
    assert np.isnan(p.loc["2026-12-01", "AAA"]) and p.loc["2026-12-02", "AAA"] == 0.9
    assert p.loc["2027-03-02", "AAA"] == 0.9                               # a NaN filing keeps the last value ...
    assert np.isnan(p.loc["2027-06-30", "AAA"]) and p["BBB"].isna().all()  # ... for at most 200 days


# ---------------------------------------------------------------------------
# the collect-job services


def _minutes(symbols, days, seed=0) -> pd.DataFrame:
    rng, rows = np.random.default_rng(seed), []
    for s in symbols:
        px = 100.0
        for d in days:
            t0 = pd.Timestamp(f"{d:%Y-%m-%d} 09:30", tz=DT.ETZ).tz_convert("UTC")
            r = rng.normal(0, 0.0015, 390)
            c = px * np.exp(np.cumsum(r))
            o = np.r_[px, c[:-1]]
            for k in range(390):
                rows.append({"symbol": s, "t": f"{t0 + pd.Timedelta(minutes=k):%Y-%m-%dT%H:%M:%SZ}", "o": o[k],
                             "h": max(o[k], c[k]) * 1.0005, "l": min(o[k], c[k]) * 0.9995, "c": c[k],
                             "v": float(rng.uniform(1e4, 5e4))})
            px = c[-1]
    return pd.DataFrame(rows)


def test_collect_services_record_day_trades_and_prune(tmp_path):
    cfg = MB.load_cfg()
    cfg["services"] = copy.deepcopy(cfg["services"])
    cfg["services"]["daytrade"]["enabled"] = True
    cfg["services"]["shadow_book"]["enabled"] = cfg["services"]["llm_shadow"]["enabled"] = False   # phase 19 services
    cfg["events"] = {**cfg["events"], "mode": "shadow"}
    led = MB.Ledger(tmp_path / "meta")
    assert MB.run_services(cfg, led, W.Store(tmp_path / "web"), pd.Timestamp("2026-12-03T10:40:00Z")) == \
        {"skipped": "no META state yet"}
    led.save({"books": {}})
    syms = ["AAPL", "MSFT", "NVDA", "SPY", "QQQ"]

    def daily(symbols, start, now):
        d = pd.bdate_range(start, pd.Timestamp(now).tz_convert(None).normalize() - pd.Timedelta(days=1))
        px = pd.DataFrame({s: 100.0 for s in syms if s in symbols}, index=d)
        return {"close": px, "open": px, "volume": px * 0 + 1e7}
    asked = []

    def minutes(picks, a, b):
        asked.append(list(picks))
        return _minutes(picks, pd.bdate_range(pd.Timestamp(a).tz_convert(None).normalize(),
                                              pd.Timestamp(b).tz_convert(DT.ETZ).tz_localize(None).normalize()))
    now = pd.Timestamp("2026-12-03T10:40:00Z")
    out = MB.run_services(cfg, led, W.Store(tmp_path / "web"), now, daily, minutes)
    assert set(asked[0]) == set(syms) and asked[0][:2] == ["SPY", "QQQ"]
    dtr = MEM.Memory(W.Store(tmp_path / "meta" / "memory")).get("daytrade")
    assert out["daytrade"]["new_trades"] == len(dtr) > 0 and dtr["session"].max() == "2026-12-02"
    assert dtr["session"].min() > "2026-11-26"                             # the window's first session has no prior
    st = led.state
    assert st["memory"]["rows"]["daytrade"] == len(dtr) and st["daytrade_picks"]["year"] == 2026
    assert "prune" in out and not led.table("orders").shape[0]            # record only: no order table at all
    again = MB.run_services(cfg, led, W.Store(tmp_path / "web"), now, daily, minutes)
    assert again["daytrade"]["new_trades"] == 0                            # each session recorded once
    shutil.rmtree(tmp_path / "meta" / "memory")
    with pytest.raises(RuntimeError, match="memory is missing rows"):
        MB.run_services(cfg, led, W.Store(tmp_path / "web"), now, daily, minutes)


def test_defaults_keep_paper_trading_unchanged():
    assert SV["daytrade"]["enabled"] is False and SV["memory"]["vault_dir"] == ""
    assert EV["mode"] == "off"
    wf = (REPO / ".github/workflows/phase17.yml").read_text()
    assert "ALPACA_META" not in wf and "NOTION" not in wf and "live_trading" not in wf
    assert "[p17:" in wf and "phase17/slow-edges" in wf


# ---------------------------------------------------------------------------
# the once-only stages, end to end on synthetic data


def test_trend_stage_end_to_end(tmp_path, monkeypatch):
    log = tmp_path / "log.jsonl"
    log.write_text(json.dumps({"spec": "x", "n_trials": 1742}) + "\n")
    monkeypatch.setattr(P12, "LOG_PATH", log)
    monkeypatch.setattr(P17, "LOG_PATH", log)
    rng = np.random.default_rng(3)
    fd = pd.bdate_range("1960-01-04", "2026-09-30")
    ff = pd.DataFrame({"mkt": rng.normal(4e-4, 0.01, len(fd)), "rf": 1e-4}, index=fd)
    ff.loc["2008-01-01":"2009-03-01", "mkt"] -= 0.004                      # a slow bear market the switch can see
    sd = pd.bdate_range("2016-01-04", "2026-11-23")
    spy_r = pd.Series(rng.normal(5e-4, 0.01, len(sd)), index=sd)
    inputs = {"spy": 100 * (1 + spy_r).cumprod(), "bil_r": pd.Series(1e-4, index=sd),
              "books": {k: (spy_r + rng.normal(0, 0.003, len(sd))).loc["2017-01-03" if k != "META" else "2019-01-02":]
                        for k in ("SPY", "B50p", "QV50p", "META")}}
    inputs["books"]["SPY"] = spy_r.loc["2017-01-03":]
    spec = P17.load_yaml(P17.SPEC_PATH)
    spec["trend"]["ff_windows"] = {"pre_publication": ["1961-01-01", "2006-12-31"],
                                   "post_publication": ["2007-01-01", "2026-09-30"]}
    out = P17.cmd_trend(spec, inputs, ff, tmp_path)
    assert out["n_trials"] == 1742 + 18
    assert set(out["series"]) == {"FF_pre_publication", "FF_post_publication", "SPY", "B50p", "QV50p", "META"}
    s = out["series"]["FF_post_publication"]
    assert s["T10_100"]["share_days_derisked"] > 0 and s["T10_100"]["mdd"] > s["base"]["mdd"]
    assert set(out["wf_months"].values()) <= set(spec["trend"]["grid"])
    assert out["series"]["SPY"]["T10_50"]["cost_ann"] > 0
    with pytest.raises(SystemExit):
        P17.cmd_trend(spec, inputs, ff, tmp_path)
    rows = [json.loads(x) for x in log.read_text().splitlines()]
    assert sum(r.get("stage") == "trend" for r in rows) == 18
    assert "Risk-off switch" in P17.cmd_report(tmp_path)


class FakeEdgar:
    """Submissions JSON + primary documents for two issuers."""

    def __init__(self):
        self.docs = {}

    def get(self, url):
        class R:
            def __init__(self, j=None, c=b""):
                self._j, self.content = j, c

            def json(self):
                return self._j
        if "submissions" in url:
            cik = int(url.split("CIK")[1][:10])
            dates = ["2015-03-31", "2015-12-31", "2016-03-31", "2016-12-31", "2017-03-31"]
            forms = ["10-Q", "10-K", "10-Q", "10-K", "10-Q"]
            rec = {"accessionNumber": [f"{cik}-{i}" for i in range(5)], "form": forms,
                   "filingDate": [f"{pd.Timestamp(d) + pd.Timedelta(days=40):%Y-%m-%d}" for d in dates],
                   "acceptanceDateTime": [f"{pd.Timestamp(d) + pd.Timedelta(days=40):%Y-%m-%d}T21:30:00.000Z"
                                          for d in dates],
                   "primaryDocument": ["d.htm"] * 5, "reportDate": dates}
            return R({"filings": {"recent": rec, "files": []}})
        if url.endswith("/1001/10014/d.htm"):
            raise OSError("404")
        words = "revenue growth customers products " * 300 + ("risk " * int(10 + 5 * (hash(url) % 3)))
        return R(c=f"<p>{words}</p>".encode())


def test_filing_fetch_and_merge_have_no_returns(tmp_path, monkeypatch):
    spec = P17.load_yaml(P17.SPEC_PATH)
    t = tmp_path / "spec14.yaml"
    s14 = yaml.safe_load((REPO / spec["spec14"]).read_text())
    pd.DataFrame({"symbol": ["AAA", "AAB", "BBB"], "cik": [1000, 1000, 1001], "how": "x",
                  "universe": "sp500"}).to_csv(tmp_path / "ciks.csv", index=False)
    s14["ciks_csv"] = str(tmp_path / "ciks.csv")
    t.write_text(yaml.safe_dump(s14))
    spec["spec14"] = str(t)
    out = P17.cmd_filings(spec, 0, 1, FakeEdgar(), tmp_path / "f")
    assert len(out) == 10 and out["sim_doc"].notna().sum() >= 4 and (~out["read"]).sum() == 1
    k = out[(out["cik"] == 1000) & (out["form"] == "10-K")].sort_values("report_date")
    assert k["prior"].iloc[1] == k["accession"].iloc[0]
    cov = P17.cmd_filings_merge(spec, tmp_path / "f", tmp_path)
    assert cov["filings"] == 10 and "gain" not in json.dumps(cov) and "ret" not in json.dumps(cov)


@pytest.fixture(scope="module")
def p17world(tmp_path_factory):
    import phase14_us as P14
    from test_phase14_e2e import build_world
    t = tmp_path_factory.mktemp("p17")
    w = build_world(t)
    s14 = w["spec"]
    (t / "spec14.yaml").write_text(yaml.safe_dump(s14))
    core = P14.build_core(s14, "main")
    rng = np.random.default_rng(17)
    rows = []
    for i in range(24):
        for q in pd.date_range("2015-03-31", "2018-09-30", freq="QE"):
            rows.append({"cik": 1000 + i, "accession": f"{i}-{q:%Y%m}", "form": "10-K" if q.month == 12 else "10-Q",
                         "accepted": f"{q + pd.Timedelta(days=35):%Y-%m-%d}T20:00:00Z", "report_date": f"{q:%Y-%m-%d}",
                         **{f: rng.uniform(0.5, 1.0) if f.startswith("sim") else rng.normal(0, 0.01)
                            for f in FI.FEATURES}})
    feats = pd.DataFrame(rows)
    spec = P17.load_yaml(P17.SPEC_PATH)
    spec["spec14"] = str(t / "spec14.yaml")
    p = P17.fprepare(spec, core, feats)
    base = P12.run_book(s14, core, p["tg"]["QV50p"], p["eps"])["daily"]
    base.rename("QV50p").to_frame().to_csv(t / "repro.csv")
    spec["filings"]["reproduce"]["file"] = str(t / "repro.csv")
    return {"spec": spec, "p": p, "log": w["log"], "t": t}


def test_filing_check_and_dev_end_to_end(p17world, monkeypatch, tmp_path):
    w = p17world
    monkeypatch.setattr(P12, "LOG_PATH", w["log"])
    monkeypatch.setattr(P17, "LOG_PATH", w["log"])
    chk = P17.cmd_check(w["spec"], w["p"], tmp_path)
    cov = chk["filings"]["member_day_coverage"]
    assert cov["sim_doc"]["2017"] > 0.5 and "ic" not in json.dumps(chk) and "sharpe" not in json.dumps(chk)
    bad = copy.deepcopy(w["spec"])
    pd.read_csv(w["t"] / "repro.csv", index_col=0).mul(1.01).to_csv(tmp_path / "bad.csv")
    bad["filings"]["reproduce"]["file"] = str(tmp_path / "bad.csv")
    with pytest.raises(SystemExit, match="does not reproduce"):
        P17.cmd_fdev(bad, w["p"], tmp_path)
    assert not (tmp_path / "fdev.json").exists()
    prior = max(int(json.loads(x).get("n_trials") or 0) for x in w["log"].read_text().splitlines() if x.strip())
    out = P17.cmd_fdev(w["spec"], w["p"], tmp_path)
    assert out["n_trials"] == prior + 25 and out["reproduce_max_yearly_diff"] < 1e-12
    assert set(out["summary"]) == {"QV50p", "QV50p_LP", "LP50"} and out["ic"]["sim_doc"]["months"] > 12
    assert isinstance(out["verdict"]["pass"], bool)
    D = pd.read_csv(tmp_path / "fdev_daily.csv", index_col=0)
    assert (D["QV50p_LP"] != D["QV50p"]).any()
    with pytest.raises(SystemExit):
        P17.cmd_fdev(w["spec"], w["p"], tmp_path)
    assert "Filing reader" in P17.cmd_report(tmp_path)


def test_minute_and_daytrade_end_to_end(tmp_path, monkeypatch):
    log = tmp_path / "log.jsonl"
    log.write_text(json.dumps({"spec": "x", "n_trials": 1785}) + "\n")
    monkeypatch.setattr(P12, "LOG_PATH", log)
    monkeypatch.setattr(P17, "LOG_PATH", log)
    monkeypatch.setattr(P17, "DATA", tmp_path / "data")
    spec = P17.load_yaml(P17.SPEC_PATH)
    spec["daytrade"]["window"] = ["2025-01-02", "2026-02-27"]
    services = {**SV, "_sha256": "x"}
    services["daytrade"] = {**SV["daytrade"], "universe": {"fixed": ["SPY", "QQQ"], "n_stocks": 2, "lookback": 20}}
    dd = pd.bdate_range("2024-09-02", "2026-02-27")
    dv = pd.DataFrame({"SPY": 3e10, "QQQ": 2e10, "A": 1e9, "B": 2e9, "C": 3e8}, index=dd)
    member = pd.DataFrame(True, index=dd, columns=dv.columns)
    full = _minutes(["SPY", "QQQ", "A", "B", "C"], pd.bdate_range("2024-12-16", "2026-02-27"), seed=5)

    def fetch(s, a, b):
        t = pd.to_datetime(full["t"], utc=True)
        return full[(full["symbol"] == s) & (t >= a) & (t < b)]
    cov = P17.cmd_minute(spec, services, fetch, (dv, member), tmp_path, tmp_path / "data" / "minute")
    assert cov["by_year"]["2025"]["picks"] == ["SPY", "QQQ", "B", "A"]
    assert "net" not in json.dumps(cov) and "gross" not in json.dumps(cov)
    days = pd.bdate_range("2025-01-02", "2026-02-27")
    ref = pd.DataFrame({"x_SPY": np.random.default_rng(1).normal(5e-4, 0.01, len(days)), "x_CASH": 1e-4},
                       index=days)
    out = P17.cmd_daytrade(spec, services, tmp_path / "data" / "minute", ref, tmp_path)
    assert out["n_trials"] == 1785 + 24 and set(out["setups"]) == {"ORB30", "VWAP_RC", "IMOM"}
    o = out["setups"]["ORB30"]
    assert o["trades_net"]["n"] > 50 and o["trades_net"]["mean"] < o["trades_gross"]["mean"]
    assert o["trades_net_stress"]["mean"] < o["trades_net"]["mean"] and set(o["by_year"]) == {"2025", "2026"}
    assert out["setups"]["IMOM"]["trades_net"]["n"] <= 2 * len(days)
    T = pd.read_csv(tmp_path / "data" / "daytrade_trades.csv.gz")
    assert T["session"].min() >= "2025-01-02" and set(T.loc[T["setup"] == "IMOM", "symbol"]) <= {"SPY", "QQQ"}
    with pytest.raises(SystemExit):
        P17.cmd_daytrade(spec, services, tmp_path / "data" / "minute", ref, tmp_path)
    assert "Day trading" in P17.cmd_report(tmp_path)
