"""Phase-12 tests — attribution/metric code, the sleeve builder and the spec.

Synthetic except for the committed-results checks, which read what the
Actions runs commit (results/phase12/) and skip until it exists.
"""
from __future__ import annotations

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

import phase11_us as P11  # noqa: E402
import phase12_us as P12  # noqa: E402
from quant_research import attribution as AT  # noqa: E402
from quant_research import pit  # noqa: E402

SPEC = yaml.safe_load((REPO / "configs/experiments/phase12_us.yaml").read_text())
SPEC11 = yaml.safe_load((REPO / "configs/experiments/phase11_us.yaml").read_text())
T = pd.Timestamp


# ---------------------------------------------------------------------------
# factors + regression


FRENCH = """This file was created by CMPT_ME_BEME_OP_INV_RETS_DAILY using the 202609 CRSP database.
The 1-month TBill return is from Ibbotson and Associates Inc.

,Mkt-RF,SMB,HML,RMW,CMA,RF
19630701,   -0.67,    0.02,   -0.35,    0.03,    0.13,    0.012
19630702,    0.79,   -0.28,    0.28,   -0.08,   -0.21,    0.012

Copyright 2026 Eugene F. Fama and Kenneth R. French
"""


def test_parse_french_csv_reads_the_daily_block_as_decimals():
    df = AT.parse_french_csv(FRENCH)
    assert list(df.columns) == ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "RF"]
    assert list(df.index) == [T("1963-07-01"), T("1963-07-02")]
    assert df.loc["1963-07-01", "Mkt-RF"] == pytest.approx(-0.0067)
    assert df.loc["1963-07-02", "RF"] == pytest.approx(0.00012)


def _factors(n=3000, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2010-01-01", periods=n)
    return pd.DataFrame(rng.normal(0.0004, 0.01, size=(n, 3)), index=idx,
                        columns=["Mkt-RF", "HML", "MOM"]), rng


def test_factor_attribution_recovers_betas_and_splits_the_mean_exactly():
    F, rng = _factors()
    y = 0.0002 + 1.1 * F["Mkt-RF"] - 0.4 * F["HML"] + 0.3 * F["MOM"] \
        + pd.Series(rng.normal(0, 0.004, len(F)), index=F.index)
    a = AT.factor_attribution(y, F, lags=5)
    assert a["beta"]["Mkt-RF"] == pytest.approx(1.1, abs=0.02)
    assert a["beta"]["HML"] == pytest.approx(-0.4, abs=0.02)
    assert a["t"]["Mkt-RF"] > 50
    assert a["mean_ann"] == pytest.approx(a["alpha_ann"] + sum(a["contrib_ann"].values()))
    assert a["resid_vol_ann"] == pytest.approx(0.004 * np.sqrt(252), rel=0.05)
    assert 0.8 < a["r2"] < 1.0


def test_newey_west_widens_the_se_of_autocorrelated_errors():
    F, rng = _factors(seed=1)
    e = pd.Series(np.convolve(rng.normal(0, 0.003, len(F) + 9), np.ones(10) / 3, "valid"),
                  index=F.index)
    y = 0.5 * F["Mkt-RF"] + e
    t0 = AT.ols_nw(y, F, 0)["t"]["alpha"]
    t10 = AT.ols_nw(y, F, 10)["t"]["alpha"]
    assert abs(t10) < abs(t0)


# ---------------------------------------------------------------------------
# risk metrics + drawdowns


def test_drawdown_episodes_finds_depths_dates_and_open_episodes():
    days = pd.bdate_range("2024-01-01", periods=9)
    r = pd.Series([0.10, -0.10, -0.10, 0.30, 0.0, -0.05, 0.02, -0.20, 0.0], index=days)
    eps = AT.drawdown_episodes(r, 5)
    assert len(eps) == 2
    deep, first = eps
    assert deep["peak"] == days[4] and deep["trough"] == days[7]
    assert deep["recovery"] is None and deep["days_to_recover"] is None
    assert first["peak"] == days[0] and first["trough"] == days[2]
    assert first["depth"] == pytest.approx(0.9 * 0.9 - 1)
    assert first["recovery"] == days[3]
    assert deep["depth"] < first["depth"]


def test_risk_metrics_sortino_calmar_and_excess():
    days = pd.bdate_range("2024-01-01", periods=4)
    r = pd.Series([0.01, -0.02, 0.03, -0.01], index=days)
    rf = pd.Series(0.0, index=days)
    m = AT.risk_metrics(r, rf, bench=pd.Series(0.0, index=days))
    down = np.sqrt(np.mean(np.minimum(r.values, 0) ** 2) * 252)
    assert m["sortino"] == pytest.approx(r.mean() * 252 / down)
    assert m["calmar"] == pytest.approx(m["ar"] / abs(m["mdd"]))
    assert m["xs_ar"] == pytest.approx(r.mean() * 252)


def test_window_return_compounds_after_the_start_close():
    days = pd.bdate_range("2024-01-01", periods=4)
    r = pd.Series([0.5, 0.1, 0.1, 0.5], index=days)
    assert AT.window_return(r, days[0], days[2]) == pytest.approx(1.1 * 1.1 - 1)


# ---------------------------------------------------------------------------
# schedules, books, Brinson


def test_refresh_mask_weekly_handles_holidays_and_monthly_offsets():
    days = pd.bdate_range("2024-03-25", "2024-04-12").drop(T("2024-03-29"))   # Good Friday
    fri = AT.refresh_mask(days, weekly=4)
    assert list(days[fri.values]) == [T("2024-04-05"), T("2024-04-12")]      # no Friday that week
    mon = AT.refresh_mask(days, weekly=0)
    assert list(days[mon.values]) == [T("2024-03-25"), T("2024-04-01"), T("2024-04-08")]
    m1 = AT.refresh_mask(days, monthly=0)
    assert list(days[m1.values]) == [T("2024-03-25"), T("2024-04-01")]
    m5 = AT.refresh_mask(days, monthly=5)
    assert list(days[m5.values]) == [T("2024-04-08")]                       # March has only 4 days here


def test_book_returns_use_yesterdays_weights():
    days = pd.bdate_range("2024-01-01", periods=3)
    close = pd.DataFrame({"A": [10.0, 11.0, 11.0], "B": [10.0, 10.0, 12.0]}, index=days)
    W = AT.weights_frame({days[0]: {"A": 1.0}, days[1]: {"B": 0.5}, days[2]: {}}, days)
    r = AT.book_returns(W, close)
    assert r.tolist() == pytest.approx([0.10, 0.5 * 0.2])


def test_sector_brinson_alloc_plus_selection_equals_active_return():
    rng = np.random.default_rng(3)
    days = pd.bdate_range("2024-01-01", periods=60)
    cols = list("ABCDEF")
    rets = pd.DataFrame(rng.normal(0, 0.02, (60, 6)), index=days, columns=cols)
    bench = pd.DataFrame(rng.uniform(1, 2, (60, 6)), index=days, columns=cols)
    bench = bench.div(bench.sum(axis=1), axis=0)
    w = pd.DataFrame(0.0, index=days, columns=cols)
    w[["A", "D"]] = 0.25                                        # sleeve = 50% of equity
    sec = pd.Series({"A": "X", "B": "X", "C": "Y", "D": "Y", "E": "Z", "F": "Z"})
    b = AT.sector_brinson(w, rets, bench, sec)
    sleeve = (w.shift(1) * rets).sum(axis=1).iloc[1:]
    benchr = (bench.shift(1) * rets).sum(axis=1).iloc[1:]
    assert b["alloc_total"] + b["sel_total"] == pytest.approx(
        float((sleeve - 0.5 * benchr).mean() * 252))
    assert b["active_weight"]["Z"] < 0                             # never held


def _core(n_days=30, seed=5):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2023-01-02", periods=n_days)
    cols = [f"S{i}" for i in range(15)] + ["SPY"]
    close = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0, 0.02, (n_days, 16)), axis=0)),
                         index=days, columns=cols)
    close.iloc[10:, 3] = np.nan                                  # S3 stops trading
    comp = pd.DataFrame(rng.normal(size=(n_days, 15)), index=days, columns=cols[:15])
    return {"feed": {"close": close}, "days": days, "smap": {}}, comp


def test_sleeve_book_matches_the_phase11_path_exactly():
    core, comp = _core()
    ref = P11.sleeve_targets(SPEC11, core, comp, "x", 6)
    mine = P12.sleeve_book(comp, core["feed"]["close"], core["days"], 6, SPEC["max_stock_weight"])
    assert mine == ref


def test_sleeve_book_freezes_picks_between_refreshes():
    core, comp = _core()
    days, close = core["days"], core["feed"]["close"]
    mask = AT.refresh_mask(days, weekly=0)
    tg = P12.sleeve_book(comp, close, days, 6, 0.2, refresh=mask)
    for i, d in enumerate(days[1:], start=1):
        if not mask[d]:
            assert set(tg[d]) == set(tg[days[i - 1]])


def test_hold_buffer_keeps_names_while_in_the_top_keep_and_trades_less():
    core, comp = _core(n_days=60)
    days, close = core["days"], core["feed"]["close"]
    base = P12.sleeve_book(comp, close, days, 4, 0.2)
    buf = P12.sleeve_book(comp, close, days, 4, 0.2, keep=8)
    changes = lambda tg: sum(len(set(tg[a]) ^ set(tg[b])) for a, b in zip(days[:-1], days[1:]))  # noqa: E731
    assert changes(buf) < changes(base)
    for a, b in zip(days[:-1], days[1:]):
        row = comp.loc[b].dropna()
        row = row[close.loc[b].reindex(row.index).notna().values]
        top = set(row.sort_values(ascending=False).index[:8])
        assert {s for s in buf[a] if s in top and s != "SPY"} <= set(buf[b])
        assert len([s for s in buf[b] if s != "SPY"]) == 4


def test_wiki_sector_table_reads_old_and_new_headers():
    old = ("<table><tr><th>Ticker symbol</th><th>Security</th><th>GICS Sector</th></tr>"
           "<tr><td>BRK.B</td><td>Berkshire</td><td>Financials</td></tr>"
           "<tr><td>T</td><td>AT&amp;T</td><td>Telecommunication Services</td></tr></table>")
    new = ("<table><tr><th>Symbol</th><th>Security</th><th>GICS Sector</th>"
           "<th>GICS Sub-Industry</th></tr><tr><td>AAPL</td><td>Apple</td>"
           "<td>Information Technology</td><td>Hardware</td></tr></table>")
    a, b = pit.wiki_sector_table(old), pit.wiki_sector_table(new)
    assert dict(zip(a["symbol"], a["sector"])) == {"BRK-B": "Financials",
                                                  "T": "Communication Services"}
    assert dict(zip(b["symbol"], b["sector"])) == {"AAPL": "Information Technology"}


# ---------------------------------------------------------------------------
# spec + committed results


def test_spec_reuses_the_phase11_inputs_and_holdout():
    for k in ("provider", "fundamentals", "shares", "membership_csv", "etf_bars",
              "holdout", "sample_end", "costs", "max_stock_weight", "books"):
        assert SPEC[k] == SPEC11[k], k
    names = [s["name"] for s in SPEC["gaps"]["schedules"]]
    assert len(names) == len(set(names))
    assert {b["name"] for b in SPEC["gaps"]["books"]} == {"A_spy", "B50_honest", "QV50"}


def test_spec_prior_trials_is_the_pre_phase12_log_total():
    assert P12.prior_trials() == SPEC["prior_trials"]


def test_committed_gaps_never_saw_the_holdout():
    p = REPO / "results/phase12/gaps.json"
    if not p.exists():
        pytest.skip("gaps.json not committed yet (written by the Actions run)")
    g = json.loads(p.read_text())
    assert T(g["dev_window"][1]) < T(SPEC["holdout"]["start"])
    assert g["n_trials"] == SPEC["prior_trials"] + g["n_windows"]
    assert max(g["reproduction_vs_phase11_max_abs_daily_diff"].values()) < 1e-9
