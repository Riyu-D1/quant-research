"""Phase-14 tests — feature builders, point-in-time / no-look-ahead checks
for every new data source (S&P 400 snapshots, 8-K timing, ML labels, LLM
scores), the market-cap guard, the books and the predeclared spec.
Synthetic except the committed-results checks, which skip until the
Actions runs have committed results/phase14/.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import phase14_llm as LL  # noqa: E402
import phase14_us as P14  # noqa: E402
from quant_research import fundamentals as F  # noqa: E402
from quant_research import mlrank as ML  # noqa: E402
from quant_research import pitsources as PS  # noqa: E402
from quant_research import xsfeat as X  # noqa: E402

SPEC_FILE = REPO / "configs/experiments/phase14.yaml"
SPEC = yaml.safe_load(SPEC_FILE.read_text())
T = pd.Timestamp


def _px(n=320, k=6, seed=0):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2020-01-01", periods=n)
    r = rng.normal(0.0005, 0.02, (n, k))
    close = pd.DataFrame(100 * np.exp(np.cumsum(r, axis=0)), index=days, columns=list("ABCDEF")[:k])
    open_ = close.shift(1) * np.exp(rng.normal(0, 0.005, (n, k)))
    open_.iloc[0] = close.iloc[0]
    vol = pd.DataFrame(rng.uniform(1e5, 2e5, (n, k)), index=days, columns=close.columns)
    return close, open_, vol


# ---------------------------------------------------------------------------
# feature builders


def test_builders_match_hand_calculations():
    close, open_, vol = _px()
    t = 300
    c = close["A"].values
    assert X.ret(close, 252, 21)["A"].iloc[t] == pytest.approx(c[t - 21] / c[t - 252] - 1)
    r = np.diff(c) / c[:-1]
    assert X.vol(close, 63)["A"].iloc[t] == pytest.approx(np.std(r[t - 63:t], ddof=1))
    assert X.max_ret(close, 21, 5)["A"].iloc[t] == pytest.approx(np.sort(r[t - 21:t])[-5:].mean())
    assert X.hi52(close, 252)["A"].iloc[t] == pytest.approx(c[t] / c[t - 251:t + 1].max())
    o = open_["A"].values
    assert X.overnight(open_, close, 5)["A"].iloc[t] == pytest.approx(np.log(o[t - 4:t + 1] / c[t - 5:t]).sum())
    assert X.intraday(open_, close, 5)["A"].iloc[t] == pytest.approx(np.log(c[t - 4:t + 1] / o[t - 4:t + 1]).sum())
    dv = c * vol["A"].values
    assert X.dvol_shock(close, vol, 5, 63)["A"].iloc[t] == pytest.approx(
        np.log(dv[t - 4:t + 1].mean() / dv[t - 62:t + 1].mean()))


def test_beta_of_a_levered_copy_is_the_leverage():
    close, _, _ = _px()
    mkt = close["A"]
    lev = (1 + 2 * mkt.pct_change().fillna(0)).cumprod() * 100
    b = X.beta(pd.DataFrame({"L": lev}), mkt, 60)["L"]
    assert b.iloc[-1] == pytest.approx(2.0, rel=1e-6)


def test_group_demean_subtracts_the_sector_median():
    x = pd.DataFrame({"A": [1.0], "B": [3.0], "C": [10.0], "D": [5.0]})
    out = X.group_demean(x, {"A": "s1", "B": "s1", "C": "s2"})
    assert out.iloc[0].tolist()[:3] == [-1.0, 1.0, 0.0] and np.isnan(out.iloc[0]["D"])


def test_every_price_builder_is_causal():
    """Changing prices after day t never changes any builder's row t."""
    close, open_, vol = _px()
    t = 280
    c2, o2, v2 = close.copy(), open_.copy(), vol.copy()
    c2.iloc[t + 1:] *= 3.0
    o2.iloc[t + 1:] *= 0.3
    v2.iloc[t + 1:] *= 9.0
    sec = {"A": "s", "B": "s", "C": "t", "D": "t"}
    builds = [lambda c, o, v: X.ret(c, 252, 21), lambda c, o, v: X.vol(c, 63),
              lambda c, o, v: X.beta(c, c["A"], 60), lambda c, o, v: X.max_ret(c),
              lambda c, o, v: X.hi52(c), lambda c, o, v: X.overnight(o, c, 21),
              lambda c, o, v: X.intraday(o, c, 21), lambda c, o, v: X.dvol_shock(c, v),
              lambda c, o, v: X.group_demean(X.ret(c, 5), sec)]
    for b in builds:
        a, z = b(close, open_, vol).iloc[t], b(c2, o2, v2).iloc[t]
        pd.testing.assert_series_equal(a, z)


# ---------------------------------------------------------------------------
# point-in-time market cap (the phase-13 look-ahead must not come back)


def _split_name():
    days = pd.bdate_range("2020-01-01", periods=40)
    raw = pd.Series(np.r_[np.full(20, 100.0), np.full(20, 25.0)], index=days)   # 4-for-1 on day 20
    factor = pd.Series(np.r_[np.full(20, 0.25), np.ones(20)], index=days)      # adjusted / raw
    adj = raw * factor
    shares = pd.DataFrame({"end": [days[0] - pd.Timedelta(days=30)], "filed": [days[0] - pd.Timedelta(days=5)],
                           "shares": [1e6]})
    return days, raw, adj, factor, shares


def test_pit_cap_uses_raw_close_and_consistent_shares():
    days, raw, adj, factor, shares = _split_name()
    cap = X.pit_cap(adj, factor, shares, days)
    assert cap[5] == pytest.approx(1e6 * 100.0)            # pre-split: raw close x shares as filed
    assert cap[25] == pytest.approx(1e6 * 100.0)           # post-split: x4 shares at a quarter of the price
    assert cap[5] != pytest.approx(1e6 * adj.iloc[5])      # the adjusted-close cap is 4x too small


def test_cap_guard_fails_when_caps_use_adjusted_closes():
    days, raw, adj, factor, shares = _split_name()
    price, K = X.pit_price(adj, factor)
    sh = {"S": F.split_adjust_shares(shares, days, K)}
    core = {"days": days, "feed": {"close": pd.DataFrame({"S": adj})}, "fac": pd.DataFrame({"S": factor}),
            "raw_sh": {"S": shares}, "K": {"S": K}, "shr": sh, "price": pd.DataFrame({"S": price})}
    assert P14.cap_guard(core)["split_names_checked"] == 1
    bad = {**core, "price": pd.DataFrame({"S": adj.values}, index=days),
           "shr": {"S": shares}}                                    # shares x adjusted close
    with pytest.raises(AssertionError):
        P14.cap_guard(bad)


def test_features_builds_caps_from_the_pit_price():
    src = Path(P14.__file__).read_text()
    body = src[src.index("def features("):src.index("def ear(")]
    assert 'F.shares_visible(shr.get(s), days) * price[s].values' in body
    assert "shr=shr, price=price" in body and "close[s]" not in body.split("cap = ")[1].split("\n")[0]


# ---------------------------------------------------------------------------
# 8-K timing + EAR (new source: EDGAR submissions)


def test_announcement_day_respects_the_close():
    cal = pd.bdate_range("2024-01-01", "2024-01-31")
    acc = pd.Series(["2024-01-10T14:00:00.000Z",    # 09:00 ET, before the open -> same day
                     "2024-01-10T21:05:00.000Z",    # 16:05 ET -> next session
                     "2024-01-12T22:00:00.000Z",    # Friday after close -> Monday
                     "2024-01-13T15:00:00.000Z"])   # Saturday -> Monday
    d = X.announcement_day(acc, cal)
    assert list(d) == [T("2024-01-10"), T("2024-01-11"), T("2024-01-15"), T("2024-01-15")]


def test_ear_is_known_only_after_day0_plus_one():
    close, _, _ = _px(60, 2)
    mkt = close["B"]
    d0 = close.index[30]
    e = X.ear_panel({"A": pd.DatetimeIndex([d0])}, close, mkt, 10)["A"]
    assert e.iloc[:31].isna().all() and e.iloc[31:42].notna().all() and e.iloc[42:].isna().all()
    c = close["A"].values
    m = mkt.values
    assert e.iloc[31] == pytest.approx(c[31] / c[29] - m[31] / m[29])
    c2 = close.copy()
    c2.iloc[32:] *= 2
    assert X.ear_panel({"A": pd.DatetimeIndex([d0])}, c2, mkt, 10)["A"].iloc[31] == e.iloc[31]


def test_filing_rows_and_earnings_items():
    blk = {"form": ["8-K", "10-Q", "8-K"], "accessionNumber": ["a", "b", "c"],
           "filingDate": ["2024-01-02"] * 3, "acceptanceDateTime": ["x", "y", "z"],
           "items": ["2.02,9.01", "", "5.02"], "primaryDocument": ["p", "q", "r"]}
    f = PS.filing_rows(blk)
    assert list(f["accession"]) == ["a", "c"]
    assert list(PS.is_earnings(f["items"])) == [True, False]


# ---------------------------------------------------------------------------
# S&P 400 snapshots (new source: Wikipedia revisions)


def test_spells_never_start_before_the_evidence_and_debounce():
    days = list(pd.date_range("2020-01-03", periods=6, freq="W-FRI"))
    snaps = {days[0]: {"A"}, days[1]: {"A", "B"}, days[2]: {"A"}, days[3]: {"A", "C"},
             days[4]: {"C"}, days[5]: {"C"}}
    sp = PS.spells(snaps, persist=2)
    a = sp[sp["symbol"] == "A"].iloc[0]
    assert a["start"] == days[0] and a["end"] == days[4]
    assert "B" not in set(sp["symbol"])                  # one-snapshot blip filtered
    c = sp[sp["symbol"] == "C"].iloc[0]
    assert c["start"] == days[3] and pd.isna(c["end"])  # starts on its first snapshot, not earlier


def test_last_per_week_takes_the_last_revision_by_friday():
    revs = pd.Series({T("2020-01-01 10:00"): 1, T("2020-01-03 23:00"): 2, T("2020-01-04 01:00"): 3,
                      T("2020-01-09"): 4})
    w = PS.last_per_week(revs, "2020-01-01", "2020-01-17")
    assert w == {T("2020-01-03"): 2, T("2020-01-10"): 4, T("2020-01-17"): 4}


def test_constituents_table_parses_old_and_new_headers():
    old = ("<table><tr><th>Ticker Symbol</th><th>Company</th><th>GICS Economic Sector</th></tr>"
           "<tr><td>BRK.B</td><td>Berkshire</td><td>Financials</td></tr></table>"
           "<table><tr><th>x</th></tr><tr><td>1</td></tr></table>")
    new = ("<table><tr><th>Symbol</th><th>Security</th><th>GICS Sector</th></tr>"
           "<tr><td>AA</td><td>Alcoa</td><td>Materials</td></tr><tr><td>ACM</td><td>AECOM</td>"
           "<td>Industrials</td></tr></table>")
    new = new.replace("</table>", "<tr><td>TEMPLATE:INVESTORS EXCHANGE LINK</td><td>x</td><td>y</td></tr>"
                                  "<tr><td>ACI[3]</td><td>Albertsons</td><td>Staples</td></tr></table>")
    a, b = PS.constituents_table(old), PS.constituents_table(new)
    assert a.iloc[0].tolist() == ["BRK-B", "Berkshire", "Financials"]
    assert b["symbol"].tolist() == ["AA", "ACM", "ACI"] and b["sector"].tolist()[:2] == ["Materials", "Industrials"]


def test_cik_matching_order_and_name_keys():
    assert PS.name_key("Aaron's, Inc.") == "aarons"
    assert PS.name_key("The Hain Celestial Group, Inc.") == "hain celestial"
    assert PS.name_key("Curtiss-Wright Corp") == PS.name_key("CURTISS WRIGHT CORP") == "curtiss wright"
    assert PS.name_key("TEXAS CAPITAL BANCSHARES INC/TX") == "texas capital bancshares"
    lk = PS.parse_cik_lookup("AARONS INC:0000706688:\nDUP CO:1:\nDUP CORP:2:\n")
    assert lk == {"aarons": {706688}, "dup": {1, 2}}
    names = pd.DataFrame({"symbol": ["OLD", "CUR", "NEW", "AAN", "LIVE", "DUP"],
                          "company": ["Old Co", "Current Corp", "Other Name", "Aaron's Inc", "Renamed", "Dup Co"]})
    known = pd.DataFrame({"symbol": ["OLD"], "cik": [11]})
    tick = pd.DataFrame({"ticker": ["CUR", "NEW", "LIVE"], "cik": [22, 33, 44],
                         "title": ["CURRENT CORP", "RECYCLED TICKER INC", "LIVE NAME INC"]})
    m = PS.match_ciks(names, known, tick, lk, current={"LIVE"}).set_index("symbol")
    assert m.loc["OLD", "cik"] == 11 and m.loc["CUR", "cik"] == 22 and m.loc["AAN", "how"] == "name"
    assert m.loc["LIVE", "cik"] == 44                      # a current member trusts today's ticker file
    assert "NEW" not in m.index and "DUP" not in m.index  # recycled ticker refused; ambiguous name left open


def test_pick_cik_needs_periodic_reports_inside_the_spell():
    per = {1: ["2010-02-01", "2011-05-01"], 2: ["2017-03-01", "2017-08-01", "2018-03-01"], 3: []}
    assert PS.pick_cik(per, T("2017-01-01"), T("2018-06-01")) == 2
    assert PS.pick_cik({1: ["2010-02-01"]}, T("2017-01-01"), T("2018-06-01")) is None


# ---------------------------------------------------------------------------
# ML ranking: purging, embargo, no look-ahead


def test_usable_samples_purges_label_overlap_and_embargo():
    s = np.arange(0, 100, 5)
    use = ML.usable_samples(s, 60, h=21, embargo=5)
    assert use.max() + 1 + 21 + 5 <= 60 and (use + 27 <= 60).all() and 35 not in use


def _ml_toy(T_=220, N=40, seed=1):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2018-01-01", periods=T_)
    f = rng.normal(size=(T_, N))
    open_ = pd.DataFrame(100 * np.exp(np.cumsum(0.01 * np.roll(f, 2, axis=0) + rng.normal(0, 0.01, (T_, N)),
                                                axis=0)), index=days)
    m = pd.DataFrame(True, index=days, columns=open_.columns)
    Xa = ML.member_rank(pd.DataFrame(f, index=days), m).values[..., None].astype(np.float32)
    return days, open_, m, Xa


def test_walk_forward_scores_do_not_see_future_labels():
    days, open_, m, Xa = _ml_toy()
    h = 5
    Y = ML.fwd_open_label(open_, m, h).values
    fit_pos = ML.month_starts(days)
    fb = np.zeros(m.shape)
    fit = ML.gbm({"objective": "regression", "num_leaves": 4, "min_data_in_leaf": 20, "seed": 0,
                  "deterministic": True, "num_threads": 1}, 20)
    S = ML.walk_forward(Xa, m.values, Y, fit_pos, np.arange(len(days)), h, 2, fit, 10, fb)
    p = fit_pos[5]
    Y2 = Y.copy()
    Y2[p - h - 2:] = np.random.default_rng(9).permutation(Y2[p - h - 2:].ravel()).reshape(Y2[p - h - 2:].shape)
    S2 = ML.walk_forward(Xa, m.values, Y2, fit_pos, np.arange(len(days)), h, 2, fit, 10, fb)
    np.testing.assert_allclose(S[:p], S2[:p])                 # labels ending after p never reach day < p
    assert (S[:fit_pos[1]] == 0).all()                        # too little history -> the fallback


def test_signed_mean_rank_and_rank_ic():
    days = pd.bdate_range("2020-01-01", periods=3)
    m = pd.DataFrame(True, index=days, columns=list("ABCD"))
    a = pd.DataFrame([[1, 2, 3, 4]] * 3, index=days, columns=m.columns, dtype=float)
    lin = ML.signed_mean_rank({"a": a, "b": -a, "z": a * 0}, {"a": 1, "b": -1, "z": 0}, m)
    assert lin.iloc[0].tolist() == [0.25, 0.5, 0.75, 1.0]
    S = np.tile(np.arange(30.0), (2, 1))
    Y = ML.member_rank(pd.DataFrame(S), pd.DataFrame(True, index=range(2), columns=range(30))).values
    assert np.allclose(ML.rank_ic(S, Y, np.ones_like(S, dtype=bool)), 1.0)


def test_drift_fallback_uses_only_realised_history():
    n, N = 600, 30
    rng = np.random.default_rng(3)
    Y = rng.uniform(size=(n, N))
    good = Y + rng.normal(0, 0.1, (n, N))
    R1 = (Y - 0.5) * 0.01
    M = np.ones((n, N), dtype=bool)
    days = pd.bdate_range("2019-01-01", periods=n)
    fits = ML.month_starts(days)
    alt = rng.uniform(size=(n, N))
    assert not ML.drift_fallback(good, alt, Y, R1, M, fits, 21, 252, 0.0, -0.05, 5).any()
    assert ML.drift_fallback(-good, alt, Y, R1, M, fits, 21, 252, 0.0, -0.05, 5)[300:].all()
    # future reversal after day p cannot switch the month starting at p
    p = fits[fits > 400][0]
    Yb, Rb = Y.copy(), R1.copy()
    Yb[p - 21:], Rb[p:] = 1 - Yb[p - 21:], -Rb[p:]
    a = ML.drift_fallback(good, alt, Y, R1, M, fits, 21, 252, 0.0, -0.05, 5)
    b = ML.drift_fallback(good, alt, Yb, Rb, M, fits, 21, 252, 0.0, -0.05, 5)
    assert a[p] == b[p]


# ---------------------------------------------------------------------------
# books


def test_adaptive_equal_split_of_identical_parts_is_the_part():
    days = pd.bdate_range("2020-01-01", periods=60)
    r = pd.Series(np.random.default_rng(0).normal(0, 0.01, 60), index=days)
    res = {p: {"daily": r, "cost": r * 0, "turnover": 0.01, "n_trades": 1} for p in ("a", "b")}
    out = P14.adaptive_result(res, ["a", "b"], {"2020": days}, r * 0, "equal", 20, 10, 10.0)
    np.testing.assert_allclose(out["daily"].values, r.values, atol=1e-12)


def test_adaptive_oos_weights_use_only_past_returns():
    days = pd.bdate_range("2019-01-01", periods=400)
    rng = np.random.default_rng(1)
    up, dn = pd.Series(0.001 + rng.normal(0, 0.005, 400), index=days), pd.Series(-0.001 + rng.normal(0, 0.005, 400), index=days)
    res = {"u": {"daily": up, "cost": up * 0, "turnover": 0, "n_trades": 0},
           "d": {"daily": dn, "cost": dn * 0, "turnover": 0, "n_trades": 0}}
    ep = {"2020": days[days.year == 2020]}
    out = P14.adaptive_result(res, ["u", "d"], ep, up * 0, "oos_sharpe", 252, 126, 10.0)
    w = out["weights"]
    first = sorted(w)[0]
    assert w[first]["u"] == 1.0 and w[first]["d"] == 0.0
    dn2 = dn.copy()
    dn2[dn2.index >= T(first)] += 0.05                       # a future boom does not move that day's weights
    res["d"]["daily"] = dn2
    assert P14.adaptive_result(res, ["u", "d"], ep, up * 0, "oos_sharpe", 252, 126, 10.0)["weights"][first] == w[first]


def test_sealed_books_resolve_pick_and_drop_duplicates():
    books, picks = P14.sealed_books(SPEC, {"comp": "gbm", "keep": None, "from": "ML_GBM50"})
    names = [b["name"] for b in books]
    assert "MID_PICK50" not in names and "S900_PICK50" not in names
    assert picks == {"mid": "MID_GBM50", "s900": "S900_GBM50"}
    books, picks = P14.sealed_books(SPEC, {"comp": "gcombo", "keep": 40, "from": "G_COMBO50b"})
    assert picks == {"mid": "MID_PICK50", "s900": "S900_PICK50"} and len(books) == 7
    assert P14.pick_recipe(SPEC, "XA_DM") == {"comp": "qvp", "keep": None, "from": "QV50p"}


def _m(sh, ar, mdd=-0.3, dsr=0.5):
    return {"sharpe": sh, "ar": ar, "mdd": mdd, "dsr": {"DSR": dsr}, "dsr_final": {"DSR": dsr}}


def test_promotion_rule():
    base = {"QV50p": _m(0.68, 0.14, -0.35, 0.25), "A_spy": _m(0.70, 0.143), "LIN50": _m(0.7, 0.15)}
    dev = {"nested_wf": {"final_pick": "ML_GBM50"},
           "summary": {**base, "ML_GBM50": _m(0.9, 0.18, -0.33, 0.6)},
           "wf_compare": {**base, "ML_GBM50": _m(0.9, 0.18), P14.WF: _m(0.85, 0.17, -0.34)}}
    sealed = {"summary": {"MID_QV50": _m(0.5, 0.1), "X_IJH": _m(0.5, 0.1), "MID_GBM50": _m(0.6, 0.12),
                          "S900_GBM50": _m(0.6, 0.12)},
              "wf_years": {"S900_GBM50": _m(0.6, 0.12)},
              "recipe": {"from": "ML_GBM50"}, "picks": {"mid": "MID_GBM50", "s900": "S900_GBM50"}}
    p = P14.promotion(SPEC, dev, sealed, 1700)
    assert p["promoted"] == "ML_GBM50" and p["dsr_bar"] == 0.46 and p["validated"] is False
    assert p["breadth_primary"]["promoted"] is False
    sealed["summary"]["MID_GBM50"] = _m(0.4, 0.08)                          # the sealed midcaps disagree
    assert P14.promotion(SPEC, dev, sealed, 1700)["promoted"] is None
    dev["nested_wf"]["final_pick"] = "QV50p"
    assert P14.promotion(SPEC, dev, sealed, 1700)["promoted"] is None


# ---------------------------------------------------------------------------
# LLM agent (new source: 8-K text; scores visible from their announcement day)


def test_llm_text_helpers():
    assert LL.strip_html("<p>Q3 <b>record</b>&nbsp;sales</p><script>x()</script>") == "Q3 record sales"
    t = LL.anonymise("Apple Inc. reported results. Apple shares (AAPL) rose.", "Apple Inc.", "AAPL")
    assert "Apple" not in t and "AAPL" not in t
    assert LL.parse_reply('ok {"score": 1.7, "tags": ["guidance_up", "bogus"], "reason": "r"}') == (1.0, ["guidance_up"], "r")
    assert LL.parse_reply("no json") is None


def test_llm_scores_are_used_from_their_announcement_day_only():
    days = pd.bdate_range("2025-01-01", periods=30)
    m = pd.DataFrame(True, index=days, columns=list("ABC"))
    core = {"days": days, "member": m}
    sc = pd.DataFrame({"symbol": ["A", "B"], "score": [0.8, -0.9], "day0": [days[10], days[12]]})
    qvp = pd.DataFrame(0.5, index=days, columns=m.columns)
    agent, veto = P14.llm_comps(SPEC, core, sc, qvp)
    assert agent["A"].iloc[:10].isna().all() and agent["A"].iloc[10:15].notna().all() and agent["A"].iloc[15:].isna().all()
    assert veto["B"].iloc[:12].notna().all() and veto["B"].iloc[12:].isna().all()


# ---------------------------------------------------------------------------
# spec


def test_spec_is_self_consistent():
    names = [c["name"] for c in SPEC["candidates"]]
    assert len(names) == len(set(names)) == 20
    comps = {c["comp"] for c in SPEC["candidates"] if c["kind"] == "sleeve"}
    methods = {m[1:] for m in dir(P14.Comps) if m.startswith("_") and not m.startswith("__")}
    assert comps <= methods | set(SPEC["features"]) | set(SPEC["short"])
    assert set(SPEC["adaptive"]["parts"]) <= set(names)
    assert set(SPEC["promotion"]["ml_books"]) <= set(names)
    assert {b["comp"] for b in SPEC["sealed"]["books"]} <= methods | {"pick"}
    assert pd.Timestamp(SPEC["llm"]["window"][0]) > pd.Timestamp(SPEC["llm"]["model_release"])
    assert not any(k in SPEC for k in ("live_trading", "validated"))


def test_spec_prior_trials_is_the_pre_phase14_log_total():
    rows = P14.P12._rows()
    first = next((i for i, r in enumerate(rows) if r.get("spec") == P14.SPEC_TAG), len(rows))
    assert max(int(r.get("n_trials") or 0) for r in rows[:first]) == SPEC["prior_trials"]


def test_spec_hash_is_recorded_in_the_doc():
    doc = (REPO / "docs/PHASE14_RESEARCH.md").read_text()
    h = hashlib.sha256(SPEC_FILE.read_bytes()).hexdigest()
    m = re.search(r"sha256 `([0-9a-f]{64})`", doc)
    if m is None:
        pytest.skip("declaration not written yet")
    assert m.group(1) == h or "Amendment" in doc


def test_committed_results_count_trials_and_never_validate():
    if not P14.DEV_OUT.exists():
        pytest.skip("phase-14 dev not run yet")
    d = json.loads(P14.DEV_OUT.read_text())
    assert d["n_trials"] == SPEC["prior_trials"] + 20 * len(d["episodes"])
    assert d["reproduction"]["ok"]
    rows = [r for r in P14.P12._rows() if r.get("spec") == P14.SPEC_TAG and r.get("stage") == "dev"]
    assert len(rows) == 20 and {r["n_trials"] for r in rows} == {d["n_trials"]}
    if P14.SEALED_OUT.exists():
        s = json.loads(P14.SEALED_OUT.read_text())
        assert s["n_trials"] == d["n_trials"] + 10 * len(s["books"])
        for c in (s["promotion"].get("config"), s["promotion"]["breadth_primary"].get("config")):
            if c:
                cfg = yaml.safe_load((REPO / c).read_text())
                assert cfg["validated"] is False and cfg["live_trading"] is False
