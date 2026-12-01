"""Phase-13 tests — the point-in-time market cap, the new quality legs,
the trend switch, the equal-risk blend, the nested walk-forward and the
predeclared spec. Synthetic except the committed-results checks, which
skip until the Actions run has committed results/phase13/.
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

import phase11_us as P11  # noqa: E402
import phase13_us as P13  # noqa: E402
from quant_research import fundamentals as F  # noqa: E402
from quant_research import multiasset as MA  # noqa: E402

SPEC_FILE = REPO / "configs/experiments/phase13_us.yaml"
SPEC = yaml.safe_load(SPEC_FILE.read_text())
T = pd.Timestamp


def _fact(group, start, end, filed, val, tag="T"):
    return {"group": group, "tag": tag, "unit": "USD", "start": T(start) if start else pd.NaT,
            "end": T(end), "filed": T(filed), "fy": None, "fp": None, "form": "10-Q", "val": float(val)}


# ---------------------------------------------------------------------------
# point-in-time market cap


def test_split_index_reads_splits_and_ignores_dividends_and_spinoffs():
    f = np.array([0.24, 0.2405, 0.2410,       # dividends nudge the factor
                  0.964, 0.965,               # 4-for-1 split: ratio 4
                  1.322,                      # x1.37 spin-off: not a clean ratio, ignored
                  0.16525, np.nan, 0.166])    # 1-for-8 reverse split, a missing day
    K = F.split_index(f, jump=1.25, max_den=4, tol=0.01)
    assert K == pytest.approx([1, 1, 1, 4, 4, 4, 0.5, 0.5, 0.5], rel=1e-3)
    assert (F.split_index(np.full(5, np.nan)) == 1).all()
    assert F.split_index(np.array([1.0, 1.5]))[-1] == pytest.approx(1.5)    # 3-for-2


def test_pit_caps_keep_market_cap_continuous_across_a_split(tmp_path):
    days = pd.bdate_range("2021-03-01", periods=6)
    raw = np.array([100, 100, 100, 25, 25, 26.0])
    fac = np.array([0.25, 0.25, 0.25, 1, 1, 1.0])              # adjusted = raw x factor
    close = pd.DataFrame({"X": raw * fac}, index=days)
    pd.DataFrame({"symbol": ["X", "X"], "end": [T("2021-02-26"), days[3]],
                  "filed": [T("2021-02-27"), days[4]], "val": [1000.0, 4000.0]}) \
        .to_parquet(tmp_path / "sh.parquet")
    spec = {"split_index": SPEC["split_index"], "shares": str(tmp_path / "sh.parquet")}
    price, shr, splits = P13.pit_caps(spec, {"days": days, "close": close},
                                      pd.DataFrame({"X": fac}, index=days))
    cap = F.vq_mcap(shr["X"], price["X"].values, days)
    assert cap == pytest.approx([1e5, 1e5, 1e5, 1e5, 1e5, 1.04e5])   # stale pre-split count too
    naive = F.vq_mcap(P11.read_shares(spec)["X"], close["X"].values, days)
    assert naive[0] == pytest.approx(2.5e4)                          # the look-ahead: 4x too small
    assert splits == {"X": [f"{days[3].date()} x4"]}


# ---------------------------------------------------------------------------
# SEC facts + quality legs


def test_quarter_matrix_and_ttm_are_point_in_time_per_period_end():
    days = pd.bdate_range("2021-05-03", periods=4)
    f = pd.DataFrame([_fact("ni", f"2020-{m:02d}-01", e, "2021-01-05", 10)
                      for m, e in ((1, "2020-03-31"), (4, "2020-06-30"), (7, "2020-09-30"))]
                     + [_fact("ni", "2020-10-01", "2020-12-31", "2021-05-04", 30),
                        _fact("ni", "2020-10-01", "2020-12-31", "2021-05-05", 50)])   # restated
    M = F._quarter_matrix(f, days)
    assert np.isnan(M[:2, 3]).all() and M[2, 3] == 30 and M[3, 3] == 50     # filed < D only
    assert F._ttm(f, days) == pytest.approx([40.0, 40.0, 60.0, 80.0])       # 3 quarters scaled, then 4


def test_merge_tags_keeps_the_highest_priority_tag_per_period():
    f = pd.DataFrame([_fact("rev", "2016-01-01", "2016-03-31", "2016-05-01", 1, "Revenues"),
                      _fact("rev", "2016-01-01", "2016-03-31", "2016-05-01", 2, "SalesRevenueNet"),
                      _fact("rev", "2016-04-01", "2016-06-30", "2016-08-01", 3, "SalesRevenueNet"),
                      _fact("ca", None, "2016-06-30", "2016-08-01", 4, "AssetsCurrent")])
    out = F.merge_tags(f, {"rev": ["Revenues", "SalesRevenueNet"], "ca": ["AssetsCurrent"]})
    assert sorted(out["val"]) == [1, 3, 4]


def _firm():
    """A firm whose nine Piotroski signals all improve with the filings of
    2021-07-05 (late quarter, lower debt, more current assets, buyback)."""
    q = [("2020-01-01", "2020-03-31"), ("2020-04-01", "2020-06-30"),
         ("2020-07-01", "2020-09-30"), ("2020-10-01", "2020-12-31")]
    early, late = "2021-01-05", "2021-07-05"
    rows = []
    for s, e in q:
        rows += [_fact("ni", s, e, early, 10), _fact("rev", s, e, early, 100), _fact("gp", s, e, early, 30)]
    rows += [_fact("ni", "2021-01-01", "2021-03-31", late, 20), _fact("rev", "2021-01-01", "2021-03-31", late, 120),
             _fact("gp", "2021-01-01", "2021-03-31", late, 40),
             _fact("ni", "2020-01-01", "2020-12-31", early, 40), _fact("cfo", "2020-01-01", "2020-12-31", early, 60)]
    for g, a, b in (("assets", 1000, 1000), ("debt", 500, 400), ("ca", 200, 220), ("cl", 100, 100)):
        rows += [_fact(g, None, "2020-12-31", early, a), _fact(g, None, "2021-06-30", late, b)]
    sh = pd.DataFrame({"end": [T("2020-12-31"), T("2021-06-30")], "filed": [T(early), T(late)],
                       "shares": [1000.0, 990.0]})
    return pd.DataFrame(rows), sh


def test_quality_legs_fscore_issuance_accruals_and_gm_trend():
    facts, sh = _firm()
    days = pd.bdate_range("2021-06-01", periods=40)
    q = F.quality_legs(facts, sh, days, lag=20, fscore_min=6, quarters=12, min_quarters=4)
    assert np.isnan(q["fscore"][19])                      # deltas not computable yet (< 6 signals)
    assert q["fscore"][39] == pytest.approx(1.0)          # all nine hold after the late filings
    assert q["issuance"][39] == pytest.approx(np.log(0.99))
    assert q["accruals"][39] == pytest.approx((40 - 60) / 1000)
    assert q["gm_trend"][39] == pytest.approx(130 / 420 - 120 / 400)
    assert q["ni_vol"][39] == pytest.approx(np.std([10, 10, 10, 10, 20], ddof=1) / 1000)
    assert np.isnan(F.quality_legs(facts, sh, days, lag=20, min_quarters=6)["ni_vol"][39])


def test_quality_legs_never_see_a_fact_before_its_filed_date():
    facts, sh = _firm()
    days = pd.bdate_range("2021-06-01", periods=40)
    late_day = int(np.searchsorted(days, T("2021-07-05"), side="right"))    # first day after filing
    q = F.quality_legs(facts, sh, days, lag=20)
    moved = F.quality_legs(facts.assign(filed=facts["filed"].where(facts["filed"] < T("2021-07-01"),
                                                                    T("2021-12-31"))),
                           sh.assign(filed=[T("2021-01-05"), T("2021-12-31")]), days, lag=20)
    for k in q:
        assert np.allclose(q[k][:late_day], moved[k][:late_day], equal_nan=True)


def test_qvx_with_only_the_qv_legs_is_the_phase11_qv_composite():
    rng = np.random.default_rng(3)
    days, cols = pd.bdate_range("2022-01-03", periods=5), [f"S{i}" for i in range(12)]
    m = pd.DataFrame(rng.random((5, 12)) > 0.2, index=days, columns=cols)
    parts = {k: pd.DataFrame(rng.normal(size=(5, 12)), index=days, columns=cols)
             for k in ("ebit_tev", "gpa", "roa")}
    parts["roa"].iloc[1, 2] = np.nan
    ref = P11.qv_comp({"member": m, "qv_parts": parts})
    pd.testing.assert_frame_equal(P13.qvx_comp(m, parts, {}, ["gpa", "roa"]), ref)
    qual = {"accruals": parts["gpa"] * 0 + np.arange(12)}
    up = P13.qvx_comp(m, parts, qual, ["gpa", "roa", "neg_accruals"])
    assert not up.equals(ref) and up.where(~m).isna().all().all()


# ---------------------------------------------------------------------------
# trend switch, books, blend


def test_month_end_trend_switch_changes_only_at_month_ends_and_is_causal():
    days = pd.bdate_range("2020-01-01", "2021-12-31")
    px = pd.Series(np.r_[np.linspace(100, 200, 300), np.linspace(200, 120, len(days) - 300)], index=days)
    off = MA.month_end_trend_off(px, days, 10)
    me = days[np.r_[days[1:].month != days[:-1].month, False]]
    assert not off.loc[:me[8]].any()                                 # < 10 month-ends: on
    flips = off[off != off.shift()].index[1:]
    assert set(flips) <= set(me)
    for d in me[9:]:
        closes = px.loc[me[me <= d]].tail(10)
        assert off[d] == (px[d] < closes.mean())
    cut = MA.month_end_trend_off(px.loc[:me[15]], days[days <= me[15]], 10)
    assert cut.equals(off.loc[:me[15]])                              # no future data used


def test_trend_core_moves_only_the_core_to_cash_on_risk_off_days():
    d0, d1 = T("2024-01-02"), T("2024-01-03")
    tg = {d0: {"SPY": 0.5, "A": 0.25, "B": 0.25}, d1: {"SPY": 0.5, "A": 0.5}}
    out = P13.trend_core(tg, pd.Series({d0: False, d1: True}), "SPY", "BIL")
    assert out[d0] == tg[d0] and out[d1] == {"A": 0.5, "BIL": 0.5}


def test_erb_weights_are_inverse_trailing_vol_and_equal_without_history():
    days = pd.bdate_range("2022-01-03", periods=400)
    rng = np.random.default_rng(0)
    eps = {"a": days[:300], "b": days[300:]}
    res = {"LO": {"daily": pd.Series(rng.normal(0, 0.01, 400), index=days)},
           "HI": {"daily": pd.Series(rng.normal(0, 0.02, 400), index=days)}}
    for r in res.values():
        r.update(cost=r["daily"] * 0, turnover=0.01, n_trades=1)
    out = P13.erb_result(res, ["LO", "HI"], eps, win=252, min_obs=126)
    assert out["weights"]["a"] == {"LO": 0.5, "HI": 0.5}
    sd = {k: res[k]["daily"].iloc[48:300].std() for k in res}
    assert out["weights"]["b"]["LO"] == pytest.approx((1 / sd["LO"]) / (1 / sd["LO"] + 1 / sd["HI"]))
    assert len(out["daily"]) == 400


# ---------------------------------------------------------------------------
# nested walk-forward + promotion


def _res(spec_years):
    days = pd.bdate_range("2017-01-02", "2022-12-30")
    out = {}
    for k, (mu, crash) in spec_years.items():
        r = pd.Series(mu, index=days) + np.random.default_rng(0).normal(0, 0.005, len(days))
        r[days.year == crash] -= 0.004
        out[k] = {"daily": r}
    return out


def test_pick_follows_the_mdd_screen_then_sharpe():
    res = _res({"QV50p": (0.0005, 0), "DEEP": (0.0012, 2018), "OK": (0.0007, 0)})
    cfg = SPEC["nested_wf"]
    zero = pd.Series(0.0, index=res["OK"]["daily"].index)
    k, tab = P13.pick(res, list(res), ["2017", "2018"], zero, cfg)
    assert k == "OK" and not tab["DEEP"]["eligible"] and tab["QV50p"]["eligible"]


def test_nested_wf_picks_only_from_earlier_years():
    res = _res({"QV50p": (0.0005, 0), "A": (0.0008, 0), "B": (0.0003, 0)})
    zero = pd.Series(0.0, index=res["A"]["daily"].index)
    years = [str(y) for y in range(2017, 2023)]
    wf = P13.nested_wf(res, list(res), years, zero, SPEC["nested_wf"])
    assert [f["test"] for f in wf["folds"]] == ["2019", "2020", "2021", "2022"]
    b = res["B"]["daily"]
    res["B"]["daily"] = b.where(b.index.year != 2022, b + 0.01)    # B wins only in the last year
    wf2 = P13.nested_wf(res, list(res), years, zero, SPEC["nested_wf"])
    assert [f["pick"] for f in wf2["folds"]] == [f["pick"] for f in wf["folds"]]
    assert wf2["daily"].loc["2022"].equals(res[wf2["folds"][-1]["pick"]]["daily"].loc["2022"])


def _m(sh, ar, mdd, dsr=None):
    return {"sharpe": sh, "ar": ar, "mdd": mdd, "dsr": {"DSR": dsr} if dsr is not None else None}


def test_promotion_needs_every_predeclared_leg():
    full = {"A_spy": _m(0.70, 0.142, -0.338, 0.29), "QV50": _m(0.85, 0.177, -0.323, 0.46),
            "QV50p": _m(0.75, 0.160, -0.330, 0.35), "X": _m(0.90, 0.19, -0.335, 0.55)}
    wfc = {P13.WF: _m(0.80, 0.17, -0.33), "QV50p": _m(0.70, 0.15, -0.33)}
    p = P13.promotion(SPEC, full, wfc, "X")
    assert p["promoted"] == "X" and p["dsr_bar"] == 0.46 and not p["info"]["validated"]
    full["X"] = _m(0.90, 0.19, -0.345, 0.55)                        # 1.5 pt deeper than QV50p
    assert P13.promotion(SPEC, full, wfc, "X")["promoted"] is None
    full["X"] = _m(0.90, 0.19, -0.335, 0.45)                        # DSR below 0.46
    assert P13.promotion(SPEC, full, wfc, "X")["promoted"] is None
    assert P13.promotion(SPEC, full, wfc, "QV50p")["promoted"] is None


# ---------------------------------------------------------------------------
# spec + committed results


def test_spec_hash_is_declared_in_the_doc():
    h = hashlib.sha256(SPEC_FILE.read_bytes()).hexdigest()
    doc = (REPO / "docs/PHASE13_PUSH.md").read_text()
    assert re.search(r"sha256 `([0-9a-f]{64})`", doc).group(1) == h


def test_spec_books_are_well_formed_and_band_feasible():
    c = SPEC["candidates"]
    names = [x["name"] for x in c]
    assert len(names) == len(set(names)) == 13
    assert [x["name"] for x in c if x.get("ref")] == ["A_spy", "B50_honest", "QV50"]
    pool = [x["name"] for x in c if not x.get("ref")]
    assert SPEC["nested_wf"]["fallback"] in pool
    for i, x in enumerate(c):
        if x["kind"] == "sleeve":
            assert x["comp"] in ("b50", "qv", "qvp", "b50p", "qvx")
            assert (1 - x["core"]) / x["n"] >= SPEC["rebalance_band"]      # every pick can be opened
            assert x.get("keep", x["n"]) >= x["n"]
        if x["kind"] == "mix":
            assert set(x["parts"]) <= set(pool) and set(x["parts"]) <= set(names[:i])
    assert set(SPEC["qvx"]["quality_legs"]) <= {"gpa", "roa", "fscore", "neg_accruals", "neg_ni_vol",
                                                "gm_trend", "neg_issuance"}


def test_spec_prior_trials_is_the_pre_phase13_log_total():
    rows = P13.P12._rows()
    first = next((i for i, r in enumerate(rows) if r.get("spec") == P13.SPEC_TAG), len(rows))
    assert max(int(r.get("n_trials") or 0) for r in rows[:first]) == SPEC["prior_trials"]


def test_committed_dev_counts_every_book_window_once():
    if not P13.DEV_OUT.exists():
        pytest.skip("phase-13 dev not run yet")
    d = json.loads(P13.DEV_OUT.read_text())
    assert d["n_trials"] == SPEC["prior_trials"] + 13 * len(d["episodes"])
    rows = [r for r in P13.P12._rows() if r.get("spec") == P13.SPEC_TAG]
    assert len(rows) == 13 and {r["n_trials"] for r in rows} == {d["n_trials"]}
    promo = d["promotion"]
    if promo.get("config"):
        cfg = yaml.safe_load((REPO / promo["config"]).read_text())
        assert cfg["validated"] is False and cfg["live_trading"] is False


def test_cmd_dev_wiring_end_to_end_on_a_synthetic_sim(tmp_path, monkeypatch):
    """prepare/run_book/score_proxies stubbed with synthetic returns: the
    post-scoring path (summaries, DSR, walk-forward, promotion, log,
    candidate config, report) runs and counts 13 x episodes trials."""
    days = pd.bdate_range("2017-01-02", "2026-11-20")
    eps = {str(y): days[days.year == y] for y in range(2017, 2027)}
    rng = np.random.default_rng(1)
    mkt = pd.Series(rng.normal(0.0005, 0.01, len(days)), index=days)
    names = [c["name"] for c in SPEC["candidates"]]

    def fake_run(spec, core, name, eps_):
        r = mkt * (0.9 + 0.02 * names.index(name)) + rng.normal(0.0001 * names.index(name) / 10, 0.003, len(days))
        r = r[r.index.isin(np.concatenate([d.values for d in eps_.values()]))]
        return {"daily": r, "cost": r * 0 + 1e-5, "turnover": 0.01, "n_trades": 10,
                "by_episode": {e: MA.perf(r[r.index.isin(d)]) for e, d in eps_.items()}}

    core = {"days": days, "rf": pd.Series(0.0001, index=days), "spy_r": mkt}
    monkeypatch.setattr(P13, "prepare", lambda spec: {"core": core, "tg": {k: k for k in names},
                                                      "eps": eps, "diag": {"x": 1}})
    monkeypatch.setattr(P13.P12, "run_book", fake_run)
    monkeypatch.setattr(P13.P11, "score_proxies", lambda spec, core_, eps_: {
        p["name"]: {**fake_run(spec, core_, "A_spy", eps_), "turnover": 0.0} for p in SPEC["proxies"]})
    log = tmp_path / "log.jsonl"
    lines = P13.LOG_PATH.read_text().splitlines()        # the log as phase 13 saw it (later phases raise the max)
    first = next(i for i, x in enumerate(lines) if '"phase13_us.yaml"' in x)
    log.write_text("\n".join(lines[:first] + [x for x in lines[first:] if '"phase13_us.yaml"' in x]) + "\n")
    for mod, attr, val in ((P13, "LOG_PATH", log), (P13.P12, "LOG_PATH", log), (P13, "OUT", tmp_path),
                           (P13, "DEV_OUT", tmp_path / "dev.json"), (P13, "DEV_DAILY", tmp_path / "d.csv"),
                           (P13, "TABLES", tmp_path / "t.md"), (P13, "CAND_DIR", tmp_path / "cand")):
        monkeypatch.setattr(mod, attr, val)
    out = P13.cmd_dev(SPEC)
    assert out["n_trials"] == SPEC["prior_trials"] + 130
    assert len(out["nested_wf"]["folds"]) == 8 and out["promotion"]["final_pick"] in names
    rows = [json.loads(x) for x in log.read_text().splitlines() if '"phase13_us.yaml"' in x]
    assert len(rows) == 13 and rows[0]["n_trials"] == out["n_trials"]
    assert "Nested walk-forward folds" in P13.cmd_report()
    with pytest.raises(SystemExit):
        P13.cmd_dev(SPEC)                                              # scored once
