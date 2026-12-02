"""Phase-15 META bot tests — synthetic and offline (no network, no keys).

Covers the brief's list: the meta-learner uses no future data, the drawdown
brake works, shadow fills match next-open prices, no orders are sent
without the META secrets, no double trade after a missed session, the web
parsers on saved fixtures, point-in-time timestamps, the monitoring rules on
mocked shocks, the paper-book experts equal the paper bot, the STR_LT
bounce estimate is causal, the one-shot replay, and a mocked full day
(tick -> monitor -> daily -> dashboard).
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

import meta_bot as MB
import meta_dashboard as MD
import paper_trade as PT

from quant_research import experts as EX
from quant_research import meta as MT
from quant_research import monitor as MON
from quant_research import webdata as W

FX = REPO / "tests" / "fixtures" / "meta"
CFG = MB.load_cfg()


def small_cfg(tmp: Path, n: int = 30) -> dict:
    cfg = copy.deepcopy(CFG)
    uni = tmp / "universe.txt"
    uni.write_text("\n".join(MB.universe(CFG)[:n]))
    cfg["universe"] = str(uni)
    cfg["ml"]["gbm"]["rounds"] = 20                      # speed only
    return cfg


@pytest.fixture(scope="module")
def world():
    syms = MB.universe(CFG)[:30] + CFG["etf_universe"] + [CFG["cash_symbol"]]
    return MB.synthetic_bars(sorted(set(syms)), pd.Timestamp("2026-12-31"))


def make_ctx(tmp: Path, world: dict, now: str, broker=None, shock: dict | None = None, journal=None) -> MB.Ctx:
    cfg = small_cfg(tmp)
    now = pd.Timestamp(now)

    def bars(symbols, start, nw):
        cut = MB.et(nw).tz_localize(None).normalize()
        out = {k: v.loc[(v.index >= start) & (v.index <= cut), [s for s in v.columns if s in set(symbols)]].copy()
               for k, v in world.items()}
        for (sym, day), f in (shock or {}).items():
            if day in out["close"].index and sym in out["close"]:
                out["close"].loc[day, sym] *= f
        return out
    return MB.Ctx(cfg, MB.Ledger(tmp / "meta"), W.Store(tmp / "web"), bars, None, broker,
                  journal if journal is not None else PT.FakeJournal(strategy="META"), now, REPO / "state" / "live")


def fake_broker(now: str):
    fb = PT.FakeBroker()
    fb.acct = {"portfolio_value": "100000", "cash": "100000"}
    fb.now = pd.Timestamp(now)
    return fb


# ---------------------------------------------------------------------------
# meta-learner


def _returns(n=400, seed=0):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2021-01-04", periods=n)
    R = pd.DataFrame({"SPY": rng.normal(4e-4, 0.01, n)}, index=days)
    R["A"] = R["SPY"] + rng.normal(2e-4, 0.004, n)
    R["B"] = R["SPY"] + rng.normal(-2e-4, 0.006, n)
    R["CASH"] = 1e-4
    return R


def test_meta_learner_uses_no_future_data():
    R = _returns()
    base = MT.run(R, CFG)
    k = 250
    R2 = R.copy()
    R2.iloc[k:] = R2.iloc[k:] * -3 + 0.05                 # rewrite the future after day k
    alt = MT.run(R2, CFG)
    cut = f"{R.index[k - 1]:%Y-%m-%d}"
    for d in [d for d in base["log"] if d <= cut]:
        assert base["log"][d] == alt["log"][d], d          # every decision up to day k-1 is identical
    pd.testing.assert_series_equal(base["daily"].iloc[:k], alt["daily"].iloc[:k])
    assert base["daily"].iloc[k:].ne(alt["daily"].iloc[k:]).any()


def test_meta_weights_move_only_on_evidence_and_respect_caps():
    R = _returns(600)
    res = MT.run(R, CFG)
    first, last = res["log"][list(res["log"])[0]]["applied"], res["log"][list(res["log"])[-1]]["applied"]
    assert first["SPY"] == pytest.approx(0.5 + 0.5 / 4)   # shrink 0.5 toward SPY over a uniform prior
    assert all(v <= CFG["meta"]["max_weight"] + 1e-9 for k, v in last.items() if k != "SPY")
    assert last["A"] > first["A"] > last["B"]               # the steady winner gains, the loser loses
    upd = [d for d, x in res["log"].items() if x["update"]][1:]
    assert len({MT.week(pd.Timestamp(d)) for d in upd}) == len(upd)   # at most one update per week


def test_drawdown_brake_moves_to_spy_and_releases():
    cfg = copy.deepcopy(CFG)
    cfg["meta"].update({"shrink_to_spy": 0.0, "max_weight": 1.0, "min_weeks": 0})
    days = pd.bdate_range("2022-01-03", periods=420)
    R = pd.DataFrame({"SPY": 0.0005, "X": 0.0005, "CASH": 0.0001}, index=days)
    R.iloc[150:190, R.columns.get_loc("X")] = -0.01       # X falls 33% vs SPY over 40 sessions
    res = MT.run(R, cfg)
    on = [d for d, x in res["log"].items() if x["brake"]]
    assert on, "brake never fired"
    first_on = min(on)
    assert res["log"][first_on]["applied"] == {"SPY": 1.0, "X": 0.0, "CASH": 0.0}
    lag = (1 + res["daily"]).rolling(126).apply(np.prod, raw=True) - (1 + R["SPY"]).rolling(126).apply(np.prod, raw=True)
    assert lag.loc[:first_on].iloc[-1] < -cfg["meta"]["brake"]["lag"]
    assert not res["brake"], "brake should release once the 126-session gap is back inside 2.5 points"
    # while SPY itself is falling the brake parks half in T-bills
    R2 = R.copy()
    R2.iloc[150:260, R2.columns.get_loc("SPY")] = -0.002
    R2.iloc[150:190, R2.columns.get_loc("X")] = -0.012
    res2 = MT.run(R2, cfg)
    assert any(x["brake"] and x["applied"]["CASH"] == 0.5 for x in res2["log"].values())


def test_regime_family_without_skill_loses_weight():
    R = _returns(700, seed=3)
    rng = np.random.default_rng(9)
    states = pd.DataFrame({"noise": rng.integers(0, 2, len(R)).astype(float)}, index=R.index)
    res = MT.run(R, CFG, states)
    w = res["family_weights"]
    assert set(w.index) == {"base", "noise"} and w.sum() == pytest.approx(1.0)
    assert res["log"][list(res["log"])[0]]["families"]["noise"] == pytest.approx(0.5)


def test_regime_states_use_only_values_dated_before_the_day():
    s = pd.Series([1.0, -1.0, 1.0], index=pd.to_datetime(["2026-11-24", "2026-11-25", "2026-11-26"]))
    st = MT.regime_states({"T10Y3M": s}, pd.to_datetime(["2026-11-25", "2026-11-26", "2026-11-27"]),
                          {"curve": {"series": "T10Y3M", "rule": "below", "threshold": 0.0}})
    assert st["curve"].tolist() == [0.0, 1.0, 0.0]          # day d sees the value of d-1, never d


def test_overlay_weights_downweight_families_without_ic():
    ic = pd.DataFrame({"insider": [0.05] * 30, "events": [-0.05] * 30, "news": [np.nan] * 30, "holders": [0.0] * 30})
    a = MT.overlay_weights(ic, CFG["overlay"], CFG["meta"]["halflife_weeks"])
    assert a["insider"] > CFG["overlay"]["base_prior"] / 16 > a["events"]
    assert a["news"] == pytest.approx(a["holders"])


# ---------------------------------------------------------------------------
# experts


def test_str_lt_beta_is_causal_and_swaps_only_past_cost():
    rng = np.random.default_rng(1)
    days = pd.bdate_range("2024-01-01", periods=300)
    syms = [f"S{i}" for i in range(30)]
    op = pd.DataFrame(50 * np.exp(np.cumsum(rng.normal(0, 0.02, (300, 30)), axis=0)), index=days, columns=syms)
    x = pd.DataFrame(rng.normal(0, 0.05, (300, 30)), index=days, columns=syms)
    mem = pd.DataFrame(True, index=days, columns=syms)
    sec = {s: f"g{i % 3}" for i, s in enumerate(syms)}
    c = CFG["str_lt"]
    b = EX.bounce_beta(x, op, mem, sec, c)
    op2 = op.copy()
    op2.iloc[200:] *= 3.0
    b2 = EX.bounce_beta(x, op2, mem, sec, c)
    t = 200 + c["horizon"] + c["embargo"]                 # future opens enter only after their label ends
    assert np.allclose(b.iloc[:t], b2.iloc[:t]) and not np.allclose(b.iloc[t + 5:], b2.iloc[t + 5:])
    xs = pd.Series({"A": 0.20, "B": 0.005, "C": -0.25})
    cost = {"A": 6e-4, "B": 6e-4, "C": 6e-4}
    assert EX.str_lt_picks([], xs, 0.1, cost, 1e-4, {**c, "n": 2}) == ["A"]       # B's bounce < its cost
    assert EX.str_lt_picks(["C"], xs, 0.1, cost, 1e-4, {**c, "n": 2}) == ["A"]    # C expected to fall: exit
    assert EX.str_lt_picks(["B"], xs, 0.1, cost, 1e-4, {**c, "n": 1}) == ["A"]    # swap pays its two costs
    assert EX.str_lt_picks(["B"], xs, 0.005, cost, 1e-4, {**c, "n": 1}) == ["B"]   # ... and not when it doesn't


def test_paper_book_expert_equals_the_paper_bots_targets(tmp_path):
    import test_paper_trade as TP
    syms = [f"M{i}" for i in range(8)] + [f"F{i}" for i in range(12)]
    TP.write_universe(tmp_path, syms)
    cfg_p = TP.write_cfg(tmp_path, signals=["mom"], regime="none", core={"symbol": "SPY", "weight": 0.5},
                         sleeve={"n": 4, "weighting": "equal", "risk_off": "to_core"}, rebalance_band=0.02,
                         n_positions=4, risk={"max_position_weight": 0.2})
    closes = TP.fixture_closes(syms)
    fx = tmp_path / "closes.parquet"
    closes.to_parquet(fx)
    args = PT.parse_args(["--dry-run", "--fixture", str(fx), "--date", TP.DAY, "--config", str(cfg_p),
                          "--state-dir", str(tmp_path / "state"), "--rec-dir", str(tmp_path / "rec")])
    PT.run_day(args)
    rec = json.loads((tmp_path / "rec" / f"{TP.DAY}.json").read_text())
    pc = yaml.safe_load(cfg_p.read_text())
    mkt = EX.Market(closes, closes, closes, pd.DataFrame(True, index=closes.index, columns=syms), {},
                    tmp_path / "state")
    got = MB.paper_book(pc, mkt, pd.Timestamp(TP.DAY))
    assert got == pytest.approx(rec["targets"])


# ---------------------------------------------------------------------------
# daily cycle: fills, missed sessions, secrets


def test_shadow_fills_match_next_open_prices(tmp_path, world):
    ctx = make_ctx(tmp_path, world, "2026-11-27T22:30:00Z")
    MB.run_daily(ctx)
    ctx.now = pd.Timestamp("2026-11-30T22:30:00Z")
    MB.run_daily(ctx)
    tr = ctx.ledger.table("trades")
    assert len(tr) and set(tr["session"]) == {"2026-11-30"}
    d = pd.Timestamp("2026-11-30")
    cost = EX.cost_rates(world["close"], world["volume"], pd.Timestamp("2026-11-27"), CFG["costs"]["flat_bps"])
    for r in tr.itertuples():
        assert r.open == pytest.approx(world["open"].loc[d, r.sym], rel=1e-6)
        side = 1 if r.side == "buy" else -1
        assert r.price == pytest.approx(r.open * (1 + side * cost[r.sym]), rel=1e-5)


def test_no_orders_without_the_meta_secrets(tmp_path, world, monkeypatch):
    for k in ("ALPACA_META_KEY", "ALPACA_META_SECRET"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("ALPACA_API_KEY", "b50-key-must-not-be-used")
    monkeypatch.setenv("ALPACA_SECRET_KEY", "b50-secret-must-not-be-used")
    assert MB.meta_broker(False) is None
    import quant_research.alpaca_bot as AB
    built = []
    monkeypatch.setattr(AB, "PaperClient", lambda *a, **k: built.append(a))
    monkeypatch.setenv("ALPACA_META_KEY", "k")
    assert MB.meta_broker(False) is None                     # half a key pair is no key pair
    monkeypatch.setenv("ALPACA_META_SECRET", "s")
    MB.meta_broker(False)
    assert built == [("k", "s", AB.PAPER_URL)]               # only ever the META pair, paper URL
    ctx = make_ctx(tmp_path, world, "2026-11-27T22:30:00Z", broker=None)
    rec = MB.run_daily(ctx)
    assert "shadow only" in rec["real"]["skipped"]
    assert ctx.ledger.table("real_orders").empty


def test_no_double_trade_after_a_missed_session(tmp_path, world):
    fb = fake_broker("2026-11-27T22:30:00Z")
    ctx = make_ctx(tmp_path, world, "2026-11-27T22:30:00Z", broker=fb)
    MB.run_daily(ctx)
    n_orders = len(fb.orders)
    assert n_orders > 0 and {o["day"] for o in fb.orders} == {pd.Timestamp("2026-11-30")}
    MB.run_daily(ctx)                                         # same-close rerun: nothing new
    assert len(fb.orders) == n_orders
    # the 11-30 and 12-01 runs are missed; the next run lands in session on 12-02
    ctx.now = fb.now = pd.Timestamp("2026-12-02T16:00:00Z")
    out = MB.run_daily(ctx)
    assert "skipped" in out.get("decision", "")
    tr = ctx.ledger.table("trades")
    assert set(tr["session"]) == {"2026-11-30"}               # one fill, at the session it was queued for
    ctx.now = fb.now = pd.Timestamp("2026-12-02T22:30:00Z")
    MB.run_daily(ctx)
    MB.run_daily(ctx)                                         # backup slot
    tr = ctx.ledger.table("trades")
    assert set(tr["session"]) == {"2026-11-30"}               # no decision for 11-30/12-01 was made later
    sessions = {o["day"] for o in fb.orders}
    assert sessions == {pd.Timestamp("2026-11-30"), pd.Timestamp("2026-12-03")}
    per = pd.Series([(o["day"], o["sym"], o["side"]) for o in fb.orders])
    assert not per.duplicated().any()
    r = ctx.ledger.table("expert_returns")
    assert not r.duplicated(["date", "expert"]).any()
    assert sorted(r["date"].unique()) == ["2026-11-30", "2026-12-01", "2026-12-02"]


def test_mocked_full_day_tick_monitor_daily_dashboard(tmp_path, world):
    j = PT.FakeJournal(strategy="META")
    fb = fake_broker("2026-11-27T22:30:00Z")
    ctx = make_ctx(tmp_path, world, "2026-11-27T22:30:00Z", broker=fb, journal=j)
    MB.run_daily(ctx)
    ctx.now = fb.now = pd.Timestamp("2026-11-30T15:30:00Z")
    out = MB.run_monitor(ctx)
    assert out["open_fills"] > 0
    ctx.now = fb.now = pd.Timestamp("2026-11-30T22:30:00Z")
    rec = MB.run_daily(ctx)
    assert rec["marked"] == ["2026-11-30"] and rec["fills"] == 0           # the monitor already filled
    md = ctx.ledger.table("meta_daily")
    assert len(md) == 1 and md["equity"].iloc[-1] == pytest.approx(rec["meta_equity"], rel=1e-6)
    assert all(p["strategy"] == "META" for p in j.pages)
    assert any(p["entry_type"] == "trade" for p in j.pages) and j.day_logged(pd.Timestamp("2026-11-30"))
    pos = ctx.ledger.table("positions")
    assert pos["weight"].sum() == pytest.approx(1.0, abs=0.02)
    page = MD.build(ctx.ledger.root, tmp_path / "site", tmp_path / "noreplay")
    txt = page.read_text()
    for s in ("Growth of 100", "Who the bot trusts now", "What it holds", "Recent trades", "What trading cost",
              "UNVALIDATED"):
        assert s in txt


def test_monitor_trims_on_adverse_move_with_negative_news(tmp_path, world):
    ctx = make_ctx(tmp_path, world, "2026-11-27T22:30:00Z")
    MB.run_daily(ctx)
    ctx.now = pd.Timestamp("2026-11-30T22:30:00Z")
    MB.run_daily(ctx)
    st = ctx.ledger.state
    held = sorted({s for n, b in st["books"].items() for s in b["held"] if s not in CFG["etf_universe"] + ["BIL"]})
    sym = held[0]
    D = pd.Timestamp("2026-12-01")
    ctx.store.append("press", pd.DataFrame([{"link": "https://x/1", "title": f"{sym} warns, cuts outlook; probe",
                                             "published": "2026-12-01T14:00:00Z", "tickers": sym,
                                             "sentiment": W.sentiment("warns cuts probe")}]),
                     ["link"], pd.Timestamp("2026-12-01T14:05:00Z"))
    ctx2 = make_ctx(tmp_path, world, "2026-12-01T16:00:00Z", shock={(sym, D): 0.85})
    q0 = {n: b["held"].get(sym, 0.0) for n, b in st["books"].items()}
    out = MB.run_monitor(ctx2)
    acts = [e for e in out["events"] if e["sym"] == sym and e["action"] != "flag"]
    assert acts and acts[0]["rule"] == "adverse" and acts[0]["action"] == "trim"
    st2 = ctx2.ledger.state
    for n, q in q0.items():
        if q:
            assert st2["books"][n]["held"].get(sym, 0.0) == pytest.approx(q * 0.5)
    assert sym in st2["cooloff"]
    assert ctx2.ledger.table("trades")["reason"].str.startswith("monitor adverse").any()
    again = MB.run_monitor(ctx2)                               # same day: never repeats the action
    assert not [e for e in again["events"] if e["sym"] == sym and e["action"] != "flag"]


def test_monitor_rules_fire_on_mocked_shocks():
    m = CFG["monitor"]
    now = pd.Timestamp("2026-12-01T17:00:00Z")
    pos = pd.DataFrame({"qty": [10, 10, 10, 10, 10, 10], "cost": [100, 100, 100, 100, 100, 100]},
                       index=["DROP", "QUIET", "GONE", "STOP", "SPY", "HALT"])
    q = {"DROP": {"prev_close": 100, "open": 90, "last": 88, "last_trade": now},
         "QUIET": {"prev_close": 100, "open": 99, "last": 88, "last_trade": now},
         "GONE": {"prev_close": 100, "open": 100, "last": 100, "last_trade": now},
         "STOP": {"prev_close": 70, "open": 69, "last": 68, "last_trade": now},
         "SPY": {"prev_close": 100, "open": 92, "last": 88, "last_trade": now},
         "HALT": {"prev_close": 100, "open": 100, "last": 100, "last_trade": now - pd.Timedelta(minutes=45)}}
    news = {"DROP": {"sentiment": -0.6, "items": ""}, "QUIET": {"sentiment": None, "items": ""}}
    members = {"DROP", "QUIET", "STOP", "HALT"}
    out = MON.evaluate(pos, q, news, members, {"SPY", "BIL"}, now, True, m, set(), 0)
    by = {(o["sym"], o["rule"]): o["action"] for o in out}
    assert by[("DROP", "adverse")] == "trim" and by[("DROP", "gap")] == "flag"
    assert by[("QUIET", "adverse")] == "flag"
    assert by[("GONE", "universe")] == "sell"
    assert by[("STOP", "stop")] == "sell"
    assert by[("SPY", "adverse")] == "flag" and ("SPY", "universe") not in by     # the index core is protected
    assert by[("HALT", "halt")] == "flag"
    capped = MON.evaluate(pos, q, news, members, {"SPY", "BIL"}, now, True, m, set(), m["max_actions_per_day"] - 1)
    assert sum(o["action"] != "flag" for o in capped) == 1                         # daily action cap
    again = MON.evaluate(pos, q, news, members, {"SPY", "BIL"}, now, True, m, {("DROP", "adverse"), ("DROP", "gap")}, 0)
    assert all(o["sym"] != "DROP" for o in again)                                 # once per (symbol, rule) a day


# ---------------------------------------------------------------------------
# web data: parsers, robots, point in time


def test_parsers_on_saved_fixtures():
    idx = W.parse_daily_index((FX / "form.20261130.idx").read_text(), CFG["web"]["sec_forms"])
    assert {"4", "8-K", "13F-HR"} <= set(idx["form"])
    hon = idx[idx["cik"] == 773840].iloc[0]
    assert hon["accession"] == "0000773840-26-000146" and hon["filed"] == "2026-11-30"
    h = W.parse_header((FX / "hon8k.hdr.sgml").read_text())
    assert h["items"] == "5.02,7.01,9.01" and h["accepted"] == "2026-11-30T12:09:40Z"   # 07:09:40 ET
    sub = W.parse_submissions(json.loads((FX / "hon_submissions.json").read_text()))
    assert sub.iloc[0]["accepted"].startswith("2026-11-30T12:09:40")                    # the JSON is UTC: agrees
    f4 = W.parse_form4((FX / "aapl_form4.txt").read_text())
    assert f4["ticker"].eq("AAPL").all() and (f4["code"] == "S").any() and f4.iloc[0]["officer"]
    buy = W.parse_form4((FX / "aapl_form4_buy.txt").read_text())
    assert (buy["code"] == "P").any()
    rss = W.parse_rss((FX / "prn.rss").read_text())
    assert len(rss) >= 4 and rss["published"].str.endswith("Z").all()
    tk = rss.assign(t=(rss["title"] + " " + rss["summary"]).map(W.tickers_in))
    assert tk["t"].map(len).gt(0).sum() >= 3
    assert W.tickers_in("Conagra Brands (NYSE: CAG) today said") == ["CAG"]
    tone = W.parse_gdelt_tone((FX / "gdelt_tone.json").read_text())
    assert len(tone) == 5 and tone.loc["2026-11-27"] == pytest.approx(-2.10)
    assert W.parse_gdelt_tone("Please limit requests to one every 5 seconds").empty
    art = W.parse_gdelt_articles((FX / "gdelt_articles.json").read_text())
    assert art.iloc[0]["seen"] == "2026-11-30T15:30:00Z"
    fred = W.parse_fred((FX / "fred_T10Y3M.csv").read_text())
    assert len(fred) == 4 and fred.iloc[-1] == pytest.approx(0.61)
    assert W.sentiment("Company beats estimates, raises dividend") > 0 > W.sentiment("Company misses, cuts outlook")
    assert W.item_score("1.03,9.01") == -1.0 and W.item_score("2.02") == 0.0


def test_robots_rules_are_honoured():
    ua = CFG["web"]["user_agent"]
    sec = (FX / "robots_sec.txt").read_text()
    assert W.robots_allows(sec, ua, "https://www.sec.gov/Archives/edgar/daily-index/2026/QTR4/form.20261130.idx")
    assert not W.robots_allows(sec, ua, "https://www.sec.gov/cgi-bin/browse-edgar?action=getcurrent")
    assert W.robots_allows(sec, ua, "https://www.sec.gov/core/misc/x.css") and \
        not W.robots_allows(sec, ua, "https://www.sec.gov/core/misc/x.js.map")
    assert not W.robots_allows((FX / "robots_reddit.txt").read_text(), ua, CFG["web"]["reddit"]["url"])
    fx = W.Fetcher(CFG["web"], offline={"https://www.reddit.com/robots.txt": (FX / "robots_reddit.txt").read_text(),
                                        CFG["web"]["reddit"]["url"]: "{}"})
    with pytest.raises(W.Blocked):
        fx.get(CFG["web"]["reddit"]["url"])
    fx = W.Fetcher(CFG["web"], offline={"https://blocked.example/robots.txt": W.Resp(b"denied", 403),
                                        "https://blocked.example/feed": "x"})
    assert not fx.allowed("https://blocked.example/feed")        # unreadable robots.txt -> not fetched


def test_store_is_point_in_time_and_never_revised_in_place(tmp_path):
    s = W.Store(tmp_path)
    t1, t2 = pd.Timestamp("2026-11-30T15:00:00Z"), pd.Timestamp("2026-12-01T15:00:00Z")
    assert s.append("fred", pd.DataFrame({"series": ["X"], "date": ["2026-11-27"], "value": [1.0]}), ["series", "date"], t1) == 1
    assert s.append("fred", pd.DataFrame({"series": ["X"], "date": ["2026-11-27"], "value": [1.0]}), ["series", "date"], t2) == 0
    assert s.append("fred", pd.DataFrame({"series": ["X"], "date": ["2026-11-27"], "value": [1.5]}), ["series", "date"], t2) == 1
    raw = s.load("fred")
    assert raw["value"].tolist() == ["1.0", "1.5"] and raw["first_seen"].tolist() == ["2026-11-30T15:00:00Z",
                                                                                     "2026-12-01T15:00:00Z"]
    assert s.asof("fred", t1, ["series", "date"])["value"].tolist() == ["1.0"]
    assert s.asof("fred", t2, ["series", "date"])["value"].tolist() == ["1.5"]
    ser = W.market_series(s, t2)["X"]
    assert ser.iloc[0] == 1.0                                   # regimes read the first vintage, not a revision
    s.append("sec_8k", pd.DataFrame([{"accession": "a1", "symbol": "AAA", "accepted": "2026-11-30T21:05:00Z",
                                      "items": "4.02"}]), ["accession"], t2)
    assert "events" not in W.family_signals(s, t1, CFG)          # first seen after t1 -> invisible at t1
    assert W.family_signals(s, t2, CFG)["events"]["AAA"] == -1.0


def test_collect_offline_fills_tables_with_first_seen(tmp_path):
    now = pd.Timestamp("2026-12-01T11:30:00Z")
    sec = (FX / "robots_sec.txt").read_text()
    wiki_rows = "".join(f"<tr><td>{s}</td><td>{s} Inc</td><td>Tech</td></tr>" for s in
                        ["AAPL", "CAT", "HON", "SHW"] + [f"Z{chr(65 + i // 26)}{chr(65 + i % 26)}" for i in range(490)])
    off = {"https://www.sec.gov/robots.txt": sec,
           "https://www.prnewswire.com/robots.txt": (FX / "robots_prnewswire.txt").read_text(),
           "https://www.reddit.com/robots.txt": (FX / "robots_reddit.txt").read_text(),
           "https://www.globenewswire.com/robots.txt": W.Resp(b"Access Denied", 403),
           "https://www.prnewswire.com/rss/news-releases-list.rss": (FX / "prn.rss").read_text(),
           "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies":
               f"<table><tr><th>Symbol</th><th>Security</th><th>GICS Sector</th></tr>{wiki_rows}</table>",
           "https://www.sec.gov/Archives/edgar/daily-index/2026/QTR4/form.20261130.idx":
               (FX / "form.20261130.idx").read_text(),
           "https://www.sec.gov/Archives/edgar/data/773840/000077384026000146/0000773840-26-000146.hdr.sgml":
               (FX / "hon8k.hdr.sgml").read_text(),
           "https://www.sec.gov/Archives/edgar/data/89800/000119312526481490/0001193125-26-481490.hdr.sgml":
               (FX / "shw8k.hdr.sgml").read_text(),
           "https://www.sec.gov/Archives/edgar/data/320193/0001140361-26-046128.txt": (FX / "aapl_form4_buy.txt").read_text(),
           "https://www.sec.gov/Archives/edgar/data/1067983/000095012326011111/index.json": (FX / "13f_index.json").read_text(),
           "https://www.sec.gov/Archives/edgar/data/1067983/000095012326011111/infotable.xml":
               (FX / "13f_infotable.xml").read_text(),
           "https://fred.stlouisfed.org/graph/fredgraph.csv?id=T10Y3M": (FX / "fred_T10Y3M.csv").read_text(),
           "https://api.gdeltproject.org/api/v2/doc/doc?query=%22stock%20market%22%20sourcelang%3Aenglish"
           "&mode=timelinetone&timespan=7d&format=json": (FX / "gdelt_tone.json").read_text()}
    for c in ("0001104659-26-132717", "0001104659-26-132718", "0001104659-26-132719"):
        off[f"https://www.sec.gov/Archives/edgar/data/18230/{c}.txt"] = (FX / "aapl_form4.txt").read_text()
    cfg = copy.deepcopy(CFG)
    cfg["web"]["fred_series"] = ["T10Y3M"]
    fx = W.Fetcher(cfg["web"], offline=off)
    tmap = pd.DataFrame({"symbol": ["AAPL", "CAT", "HON", "SHW"], "cik": [320193, 18230, 773840, 89800],
                         "title": ["Apple Inc.", "CATERPILLAR INC", "HONEYWELL INTERNATIONAL INC", "SHERWIN WILLIAMS CO"]})
    store = W.Store(tmp_path)
    summ = W.collect(cfg, store, fx, tmap, {"AAPL", "CAT", "HON", "SHW", "CAG", "JELD"}, now)
    assert summ["sec_daily_index"]["8k"] == 2 and summ["sec_daily_index"]["form4"] >= 1
    assert summ["sec_daily_index"]["13f"] == 1 and "skipped" in summ["reddit"]
    assert "robots.txt" in summ["reddit"]["skipped"]
    assert any("globenewswire" in u for u in summ["press_rss"]["skipped"])
    assert summ["sp500_members"]["members"] == 494
    e8 = store.load("sec_8k").set_index("symbol")
    assert e8.loc["SHW", "items"] == "2.02,9.01" and e8.loc["SHW", "accepted"] == "2026-11-30T21:30:05Z"
    assert (store.load("insider")["code"] == "P").any()
    h = store.load("holders13f")
    assert h["symbol"].tolist() == ["AAPL"]                     # name-matched; the put row is dropped
    assert store.load("fred")["first_seen"].eq("2026-12-01T11:30:00Z").all()
    assert store.load("gdelt_tone")["date"].max() == "2026-11-30"   # today's partial day is not stored
    again = W.collect(cfg, store, fx, tmap, {"AAPL", "CAT", "HON", "SHW"}, now + pd.Timedelta(hours=1))
    assert again["sec_daily_index"]["days"] == 0                 # each index day is read once
    assert len(store.load("sec_8k")) == 2


def test_workflow_meta_bot_is_separate_and_paper_only():
    wf = yaml.safe_load((REPO / ".github" / "workflows" / "meta_bot.yml").read_text())
    on = wf.get("on", wf.get(True))
    assert "paper-tick" in on["repository_dispatch"]["types"]
    assert wf["concurrency"]["group"].startswith("meta-bot") and wf["concurrency"]["cancel-in-progress"] is False
    env = wf["jobs"]["tick"]["env"]
    for k in ("ALPACA_META_KEY", "ALPACA_META_SECRET", "NOTION_TOKEN"):      # trading + journal: master only
        assert f"secrets.{k}" in env[k] and "github.ref == 'refs/heads/master'" in env[k]
    assert "ALPACA_API_KEY" not in env and "ALPACA_SECRET_KEY" not in env and "ALPACA_QV50_KEY" not in str(wf)
    assert "secrets.ALPACA_API_KEY" in env["ALPACA_DATA_KEY"]       # data-only fallback
    text = (REPO / "scripts" / "meta_bot.py").read_text()
    assert text.count("AB.PaperClient(") == 1 and "ALPACA_META_KEY" in text
    assert "allow_live=False" in text


def test_replay_runs_once_on_a_synthetic_dump(tmp_path, monkeypatch):
    import phase12_us as P12
    from test_phase14_e2e import build_world
    (tmp_path / "w").mkdir()
    w = build_world(tmp_path / "w")
    spec = w["spec"]
    cfg = copy.deepcopy(CFG)
    days = pd.bdate_range("2017-01-02", "2018-12-31")
    rng = np.random.default_rng(5)
    dd = pd.DataFrame({k: rng.normal(4e-4, 0.01, len(days)) for k in
                       ("A_spy", "QV50p", "XA_DM", "MIX_QVXA", "ML_GBM50f", "B50p")}, index=days)
    dd.to_csv(tmp_path / "dd.csv")
    cfg["replay"].update({"start": "2018-01-02", "end": "2018-12-31",
                          "sources": {str(tmp_path / "dd.csv"): {"SPY": "A_spy", "QV50p": "QV50p", "XA_DM": "XA_DM",
                                                                 "MIX_QVXA": "MIX_QVXA", "ML": "ML_GBM50f",
                                                                 "B50p": "B50p"}}})
    lines = "observation_date,X\n" + "".join(f"{d:%Y-%m-%d},{v:.3f}\n" for d, v in
                                             zip(pd.bdate_range("2016-01-01", "2018-12-31"), rng.normal(1, 1, 800)))
    fx = W.Fetcher(cfg["web"], offline={f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={s}": lines
                                        for s in ("T10Y3M", "BAA10Y", "VIXCLS")})
    monkeypatch.setattr(P12, "LOG_PATH", w["log"])
    out = MB.cmd_replay(cfg, spec, fx, tmp_path / "p15", w["log"])
    assert set(out["window_metrics"]) >= {"META", "SPY", "EQB"} and out["n_trials"] == out["prior_trials"] + 18
    assert set(out["regime_families"]) == {"curve", "credit", "vix"}
    rows = [json.loads(x) for x in w["log"].read_text().splitlines() if '"meta_bot.yaml"' in x]
    assert {r["candidate"] for r in rows} == {"phase15:META_replay", "phase15:STR_LT"}
    with pytest.raises(SystemExit):
        MB.cmd_replay(cfg, spec, fx, tmp_path / "p15", w["log"])



# ---------------------------------------------------------------------------
# state save/restore + blind-start guard + account sync


def sp_run(cmd):
    import subprocess as sp
    return sp.run(cmd, shell=True, capture_output=True, text=True).returncode


def sp_out(cmd):
    import subprocess as sp
    return sp.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()


def _step_body(job_step_name: str) -> str:
    """The `run:` body of a tick-job step, with GitHub expressions substituted."""
    import re
    wf = yaml.safe_load((REPO / ".github" / "workflows" / "meta_bot.yml").read_text())
    for s in wf["jobs"]["tick"]["steps"]:
        if str(s.get("name", "")).startswith(job_step_name):
            return re.sub(r"\$\{\{[^}]*\}\}", "12345", s["run"])
    raise AssertionError(f"step {job_step_name} not found")


def _git_scratch(tmp: Path):
    """A bare origin + clone carrying the repo's real .gitignore — the exact
    ignore rules that hid the first live day's state."""
    origin, work = tmp / "origin.git", tmp / "work"
    assert sp_run(f"git init -q --bare {origin}") == 0
    assert sp_run(f"git clone -q {origin} {work}") == 0
    (work / ".gitignore").write_text((REPO / ".gitignore").read_text())
    (work / "README.md").write_text("x")
    assert sp_run(f"git -C {work} config user.email t@t && git -C {work} config user.name t") == 0
    assert sp_run(f"git -C {work} add -A && git -C {work} commit -qm init && git -C {work} push -q origin HEAD:master") == 0
    return work


def _run_step(body: str, work: Path):
    """Run a workflow step body the way Actions does (bash -e, pipefail),
    then drop the /tmp/st worktree the save step leaves behind (in CI each
    run is a fresh runner; in tests the next step would collide with it)."""
    import os
    import subprocess as sp
    r = sp.run(["bash", "-e", "-o", "pipefail"], input=body, cwd=work, capture_output=True, text=True,
               env={**os.environ, "CMD": "tick"})
    for line in sp_out(f"git -C {work} worktree list --porcelain").splitlines():
        wt = line.split(None, 1)[1] if line.startswith("worktree ") else str(work)
        if line.startswith("worktree ") and Path(wt) != work:
            sp.run(["git", "worktree", "remove", "--force", wt], cwd=work, capture_output=True)
    return r


def test_state_save_and_restore_roundtrip_through_the_workflow_steps(tmp_path):
    work = _git_scratch(tmp_path)
    (work / "results/meta").mkdir(parents=True)
    (work / "data/web").mkdir(parents=True)
    (work / "results/meta/state.json").write_text(json.dumps({"books": {}, "last_decision": "2026-12-01"}))
    (work / "results/meta/real_orders.csv").write_text("session,sym\n2026-12-02,SPY\n")
    (work / "data/web/insider.csv").write_text("x\n1\n")
    save, restore = _step_body("Save META state"), _step_body("Restore META state")

    r = _run_step(save, work)                                   # first ever save: the orphan-branch case
    assert r.returncode == 0, r.stderr + r.stdout
    assert sp_run(f"git -C {work} fetch -q origin meta-state") == 0
    ls = sp_out(f"git -C {work} ls-tree -r --name-only origin/meta-state").split()
    assert "results/meta/state.json" in ls and "results/meta/real_orders.csv" in ls and "data/web/insider.csv" in ls, ls
    assert ".gitignore" not in ls and "README.md" not in ls     # the orphan carries state only, never master's tree

    assert sp_run(f"rm -rf {work}/results/meta {work}/data/web") == 0
    r = _run_step(restore, work)
    assert r.returncode == 0, r.stderr + r.stdout
    assert (work / "results/meta/state.json").exists() and (work / "data/web/insider.csv").exists()

    (work / "results/meta/expert_returns.csv").write_text("date,expert,ret,cost,equity\n2026-12-02,SPY,0,0,1\n")
    r = _run_step(save, work)                                   # second save: a NEW ledger file must not be dropped
    assert r.returncode == 0, r.stderr + r.stdout
    assert sp_run(f"git -C {work} fetch -q origin meta-state") == 0
    assert "results/meta/expert_returns.csv" in sp_out(f"git -C {work} ls-tree -r --name-only origin/meta-state").split()

    tip = sp_out(f"git -C {work} rev-parse origin/meta-state")
    assert sp_run(f"rm -rf {work}/results/meta {work}/data/web") == 0
    r = _run_step(save, work)                                   # nothing to save: the branch must not be erased
    assert r.returncode == 0
    assert "leaving the state branch untouched" in r.stdout
    assert sp_out(f"git -C {work} rev-parse origin/meta-state") == tip


def test_restore_fails_loudly_when_the_state_branch_has_no_ledger(tmp_path):
    work = _git_scratch(tmp_path)
    assert sp_run(f"git -C {work} checkout -q --orphan meta-state && git -C {work} read-tree --empty") == 0
    (work / "junk.txt").write_text("the first-live-commit shape: no results/meta at all")
    assert sp_run(f"git -C {work} add junk.txt && git -C {work} commit -qm junk && git -C {work} push -q origin meta-state") == 0
    r = _run_step(_step_body("Restore META state"), work)
    assert r.returncode != 0, r.stdout
    assert "results/meta/state.json" in r.stdout + r.stderr
    assert not (work / "results/meta").exists()                 # nothing half-restored


def test_blind_start_refused_when_meta_account_active(tmp_path, world):
    fb = fake_broker("2026-11-27T22:30:00Z")
    fb.api_orders.append({"client_order_id": "qr-20261127-SPY-buy", "status": "filled",
                          "submitted_at": "2026-11-26T14:00:00Z", "symbol": "SPY"})
    ctx = make_ctx(tmp_path, world, "2026-11-27T22:30:00Z", broker=fb)
    with pytest.raises(RuntimeError, match="blind second book"):
        MB.run_daily(ctx)
    assert not fb.orders                                        # nothing submitted
    assert not (tmp_path / "meta" / "state.json").exists()      # no parallel book started

    (tmp_path / "p2").mkdir()
    fb2 = fake_broker("2026-11-27T22:30:00Z")
    fb2.pos = {"SPY": {"qty": 95.9, "market_value": 70800.0, "avg_entry_price": 738.3}}
    ctx2 = make_ctx(tmp_path / "p2", world, "2026-11-27T22:30:00Z", broker=fb2)
    with pytest.raises(RuntimeError, match="blind second book"):
        MB.run_daily(ctx2)

    (tmp_path / "p3").mkdir()
    fb3 = fake_broker("2026-11-27T22:30:00Z")                   # clean account: the first live day may start
    ctx3 = make_ctx(tmp_path / "p3", world, "2026-11-27T22:30:00Z", broker=fb3)
    MB.run_daily(ctx3)
    assert "books" in ctx3.ledger.state and fb3.orders


def test_real_rebalance_skips_session_orders_alpaca_already_has(tmp_path):
    fb = fake_broker("2026-12-02T22:30:00Z")
    fb.api_orders.append({"client_order_id": "qr-20261203-SPY-buy", "status": "filled",
                          "submitted_at": "2026-12-02T21:00:00Z", "symbol": "SPY"})
    out = MB.real_rebalance(CFG, fb, {"SPY": 1.0}, {"SPY": 100.0},
                            pd.Timestamp("2026-12-02T22:30:00Z"), MB.Ledger(tmp_path / "m"))
    assert "skipped" in out and "idempotent" in out["skipped"]
    assert not fb.orders


def test_account_sync_is_read_only_and_writes_the_real_book(tmp_path, world):
    fb = fake_broker("2026-11-27T22:30:00Z")
    ctx = make_ctx(tmp_path, world, "2026-11-27T22:30:00Z", broker=fb)
    MB.run_daily(ctx)
    fb.api_orders.extend({"client_order_id": o["client_order_id"], "symbol": o["sym"], "side": "buy",
                          "notional": str(o["notional"]), "time_in_force": "day", "status": "filled",
                          "filled_qty": "12.5", "filled_avg_price": "101.25",
                          "submitted_at": "2026-11-27T22:30:00Z", "filled_at": "2026-11-30T14:31:00Z"}
                         for o in fb.orders)
    fb.pos = {"SPY": {"qty": 12.5, "market_value": 1270.0, "avg_entry_price": 101.25}}
    n_orders, statuses = len(fb.orders), [o["status"] for o in fb.api_orders]
    MB.sync_account(ctx)
    assert len(fb.orders) == n_orders                           # read-only: nothing submitted
    assert [o["status"] for o in fb.api_orders] == statuses     # nothing cancelled
    ostat = ctx.ledger.table("order_status")
    assert len(ostat) == n_orders and set(ostat["status"]) == {"filled"}
    assert ostat["filled_avg_price"].astype(float).iloc[0] == pytest.approx(101.25)
    ap = ctx.ledger.table("account_positions")
    assert list(ap["sym"]) == ["SPY"] and ap["qty"].iloc[0] == pytest.approx(12.5)
    eq = ctx.ledger.table("real_equity")
    assert not eq.empty and float(eq["equity"].iloc[-1]) == pytest.approx(100000.0)

    page = MD.build(ctx.ledger.root, tmp_path / "site", tmp_path / "noreplay")
    txt = page.read_text()
    for s in ("The real META paper account", "filled", "Who the bot trusts now", "Config sha256"):
        assert s in txt


def test_dashboard_shows_missing_state_loudly(tmp_path):
    page = MD.build(tmp_path / "nostate", tmp_path / "site", tmp_path / "noreplay")
    txt = page.read_text()
    assert "state.json is missing" in txt and "not visible" in txt
