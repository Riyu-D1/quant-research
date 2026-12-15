import copy
import io
import itertools
import json
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import phase20_funding_carry as P20

from quant_research import funding_carry as FC

SPEC = yaml.safe_load((REPO / "configs" / "experiments" / "phase20_funding_carry.yaml").read_text())


def zip_bytes(text: str, name: str) -> bytes:
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr(name, text)
    return b.getvalue()


def test_parse_kline_zip_with_and_without_header():
    rows = []
    for h in range(24):
        rows.append(f"{1577836800000 + h * 3600000},10,11,9,10.5,100,{1577840399999 + h * 3600000},1000,5,50,500,0")
    no_header = "\n".join(rows) + "\n"
    header = "open_time,open,high,low,close,volume,close_time,quote_volume,count,taker_buy_volume,taker_buy_quote_volume,ignore\n"
    for text in (no_header, header + no_header):
        out = FC.parse_kline_zip(zip_bytes(text, "XUSDT-1h-2020-01.csv"))
        assert len(out) == 1
        assert out.iloc[0]["open"] == 10.0 and out.iloc[0]["quote_volume"] == 24_000.0


def test_parse_funding_zip_and_exact_settlement_alignment():
    lines = ["calc_time,funding_interval_hours,last_funding_rate"]
    vals = [
        ("2020-01-01T08:00:00Z", 8, 0.001),
        ("2020-01-01T16:00:00Z", 8, 0.002),
        ("2020-01-02T00:00:00Z", 8, 0.004),
        ("2020-01-02T00:00:00.001Z", 8, 0.008),
        ("2020-01-02T08:00:00Z", 8, 0.016),
    ]
    for t, iv, r in vals:
        lines.append(f"{int(pd.Timestamp(t).timestamp() * 1000)},{iv},{r}")
    ev = FC.parse_funding_zip(zip_bytes("\n".join(lines) + "\n", "XUSDT-fundingRate-2020-01.csv"), "XUSDT")
    daily = FC.funding_by_day(ev)
    assert daily.loc[pd.Timestamp("2020-01-02"), "XUSDT"] == pytest.approx(0.015)
    assert daily.loc[pd.Timestamp("2020-01-03"), "XUSDT"] == pytest.approx(0.016)


def test_funding_day_sums_variable_settlement_intervals():
    times = [pd.Timestamp("2025-06-01 00:00:00") + pd.Timedelta(hours=h) for h in range(1, 25)]
    ev = pd.DataFrame({
        "time": times,
        "rate": [0.001] * 24,
        "interval_hours": [1] * 24,
        "perp": ["XUSDT"] * 24,
    })
    daily = FC.funding_by_day(ev)
    assert daily.loc[pd.Timestamp("2025-06-02"), "XUSDT"] == pytest.approx(0.024)


def test_plain_usdt_perp_filter_accepts_unicode_tickers_and_rejects_quarterlies():
    assert FC.valid_perp_symbol("BTCUSDT")
    assert FC.valid_perp_symbol("牛来USDT")
    assert not FC.valid_perp_symbol("BTCUSDT_260327")
    assert not FC.valid_perp_symbol("BTCUSDC")


def test_spot_mapping_multiplier_and_perp_only_drop():
    spots = {"BTCUSDT", "PEPEUSDT", "1000SATSUSDT", "BOBUSDT"}
    assert FC.map_spot_symbol("BTCUSDT", spots, SPEC["universe"]["multiplier_prefixes"]) == "BTCUSDT"
    assert FC.map_spot_symbol("1000PEPEUSDT", spots, SPEC["universe"]["multiplier_prefixes"]) == "PEPEUSDT"
    assert FC.map_spot_symbol("1000SATSUSDT", spots, SPEC["universe"]["multiplier_prefixes"]) == "1000SATSUSDT"
    assert FC.map_spot_symbol("1000000BOBUSDT", spots, SPEC["universe"]["multiplier_prefixes"]) == "BOBUSDT"
    assert FC.map_spot_symbol("ONLYPERPUSDT", spots, SPEC["universe"]["multiplier_prefixes"]) is None


def synthetic_frames(start="2020-11-01", end="2025-02-27", n=7):
    days = pd.date_range(start, end, freq="D")
    syms = ["BTCUSDT"] + [f"A{i}USDT" for i in range(1, n)]
    daily_rows, funding_rows = [], []
    rng = np.random.default_rng(20)
    rets = {s: rng.normal(0.0001, 0.01, len(days)) for s in syms}
    rates = {s: 0.0 for s in syms}
    rates["A1USDT"] = 0.008
    rates["A2USDT"] = 0.0035
    for j, s in enumerate(syms):
        px, spx = 100.0 + j, 100.0 + j
        for i, d in enumerate(days):
            px *= 1.0 + rets[s][i]
            spx *= 1.0 + rets[s][i] * 0.98
            vol = 1.0e8 if s != "A6USDT" else 2.0e7
            svol = 8.0e7 if s != "A6USDT" else 1.0e7
            daily_rows.append({
                "date": d, "perp": s, "spot_symbol": s, "perp_open": px, "perp_high": px * 1.01,
                "perp_low": px * 0.99, "perp_close": px, "perp_volume": 1.0, "perp_quote_volume": vol,
                "perp_bars": 24, "spot_open": spx, "spot_high": spx * 1.01, "spot_low": spx * 0.99,
                "spot_close": spx, "spot_volume": 1.0, "spot_quote_volume": svol, "spot_bars": 24,
            })
            for hour in (0, 8, 16):
                funding_rows.append({
                    "time": d + pd.Timedelta(hours=hour), "rate": rates[s], "interval_hours": 8, "perp": s,
                })
    return pd.DataFrame(daily_rows), pd.DataFrame(funding_rows), syms


def synthetic_panels():
    daily, funding, _ = synthetic_frames()
    return FC.build_panels(daily, funding, SPEC)


def test_panels_use_completed_prior_day_volume_and_include_delisted_history():
    days = pd.date_range("2020-01-01", periods=35, freq="D")
    rows = []
    for i, d in enumerate(days):
        rows.append({
            "date": d, "perp": "XUSDT", "spot_symbol": "XUSDT", "perp_open": 100.0,
            "spot_open": 100.0, "perp_quote_volume": 1.0e8 if i < 30 else 1.0,
            "spot_quote_volume": 1.0e8,
        })
    daily = pd.DataFrame(rows)
    funding = pd.DataFrame({"time": [pd.Timestamp("2020-01-31 00:00:00")], "rate": [0.0],
                            "interval_hours": [8], "perp": ["XUSDT"]})
    spec = json.loads(json.dumps(SPEC))
    spec["universe"]["adv_days"] = 30
    p = FC.build_panels(daily, funding, spec)
    assert p.perp_adv.loc[days[30], "XUSDT"] == pytest.approx(1.0e8)
    assert p.perp_adv.loc[days[31], "XUSDT"] < 1.0e8
    assert p.last_valid["XUSDT"] == days[30]


def test_one_day_spot_archive_gap_does_not_lock_out_liquidity_for_30_days():
    days = pd.date_range("2020-01-01", periods=50, freq="D")
    rows = []
    for d in days:
        row = {
            "date": d, "perp": "XUSDT", "spot_symbol": "XUSDT", "perp_open": 100.0,
            "spot_open": 100.0, "perp_quote_volume": 1.0e8, "spot_quote_volume": 8.0e7,
        }
        if d != pd.Timestamp("2020-02-10"):
            rows.append(row)
        else:
            row.pop("spot_open")
            row["spot_quote_volume"] = float("nan")
            rows.append(row)
    funding = pd.DataFrame([
        {"time": d + pd.Timedelta(hours=h), "rate": 0.001, "interval_hours": 8, "perp": "XUSDT"}
        for d in days for h in (0, 8, 16)
    ])
    p = FC.build_panels(pd.DataFrame(rows), funding, SPEC)
    assert not bool(p.eligible.loc[pd.Timestamp("2020-02-10"), "XUSDT"])
    assert not bool(p.eligible.loc[pd.Timestamp("2020-02-11"), "XUSDT"])
    assert bool(p.eligible.loc[pd.Timestamp("2020-02-12"), "XUSDT"])


def test_positions_open_on_real_shaped_data_after_isolated_spot_gap():
    days = pd.date_range("2020-01-01", periods=50, freq="D")
    rows, funding_rows = [], []
    for sym, rate in (("XUSDT", 0.003), ("YUSDT", 0.0)):
        for d in days:
            missing_spot = sym == "XUSDT" and d == pd.Timestamp("2020-02-10")
            rows.append({
                "date": d, "perp": sym, "spot_symbol": sym, "perp_open": 100.0,
                "spot_open": float("nan") if missing_spot else 100.0,
                "perp_quote_volume": 1.0e8,
                "spot_quote_volume": float("nan") if missing_spot else 8.0e7,
            })
            for h in (0, 8, 16):
                funding_rows.append({"time": d + pd.Timedelta(hours=h), "rate": rate,
                                     "interval_hours": 8, "perp": sym})
    p = FC.build_panels(pd.DataFrame(rows), pd.DataFrame(funding_rows), SPEC)
    targets, mean, score = FC.carry_targets(p, 3, SPEC, 1.0)
    day = pd.Timestamp("2020-02-12")
    assert "XUSDT" in targets[day]
    assert mean.loc[day, "XUSDT"] > 0.008
    assert score.loc[day, "XUSDT"] > 0.0
    ev = FC.evaluate_targets(p, targets, SPEC, day, day + pd.Timedelta(days=3), 1.0)
    assert ev["weights"].loc[day, "XUSDT"] == pytest.approx(0.2)
    assert ev["funding"].iloc[1] > 0.0


def test_targets_enter_only_above_two_roundtrips_and_positive_score():
    p = synthetic_panels()
    targets, mean, score = FC.carry_targets(p, 7, SPEC, 1.0)
    entries = {s for tg in targets.values() for s in tg}
    assert "A1USDT" in entries
    assert all("A6USDT" not in tg for tg in targets.values())
    first_day, first_tg = next((d, tg) for d, tg in targets.items() if tg)
    assert set(first_tg) == {"A1USDT", "A2USDT"}
    assert all(v == pytest.approx(0.2) for v in first_tg.values())
    assert mean.loc[first_day, "A1USDT"] > 0.0
    assert score.loc[first_day, "A1USDT"] > 0.0
    combined = FC.combined_costs(p, SPEC, 1.0)
    assert combined.loc[first_day, "A1USDT"] == pytest.approx(0.0022)
    assert mean.loc[first_day, "A2USDT"] > 4.0 * combined.loc[first_day, "A2USDT"]
    targets2, _, _ = FC.carry_targets(p, 7, SPEC, 2.0)
    assert sum(len(x) for x in targets2.values()) < sum(len(x) for x in targets.values())


def test_simulation_uses_end_of_row_execution_and_charges_rebalance_costs():
    p = synthetic_panels()
    targets, _, _ = FC.carry_targets(p, 7, SPEC, 1.0)
    first_day = next(d for d, tg in targets.items() if tg)
    ev = FC.evaluate_targets(p, targets, SPEC, first_day, first_day + pd.Timedelta(days=10), 1.0)
    assert ev["weights"].loc[first_day, "A1USDT"] == pytest.approx(0.2)
    assert ev["weights"].loc[first_day, "A2USDT"] == pytest.approx(0.2)
    pair_capital = ev["weights"].drop(columns=["CASH"]).loc[first_day].sum()
    perp_notional = pair_capital * 3.0 / 4.0
    assert pair_capital <= 1.0
    assert perp_notional == pytest.approx(0.3)
    margin_capital = pair_capital / 4.0
    assert perp_notional / margin_capital == pytest.approx(3.0)
    assert ev["external_cost"].loc[first_day] > 0.0
    assert ev["internal_cost"].sum() > 0.0
    assert ev["funding"].iloc[1] > 0.0
    assert ev["turnover"].sum() > 0.0


def test_walkforward_stress_report_and_trial_logging(tmp_path, monkeypatch):
    p = synthetic_panels()
    original_evaluate = FC.evaluate_targets
    calls = []

    def recording_evaluate(panels, targets, spec, start, end, multiplier, frames=None):
        calls.append((pd.Timestamp(start), pd.Timestamp(end)))
        return original_evaluate(panels, targets, spec, start, end, multiplier, frames)

    monkeypatch.setattr(FC, "evaluate_targets", recording_evaluate)
    base = FC.run_validation(p, SPEC, 1.0)
    stress2 = FC.run_validation(p, SPEC, 2.0)
    verdict = FC.judge(base, stress2, SPEC)
    assert set(base["dev_years"]) == {"2021", "2022", "2023", "2024"}
    assert all(end == pd.Timestamp("2021-12-31") for _, end in calls[0:3])
    assert all(end == pd.Timestamp("2022-12-31") for _, end in calls[3:6])
    assert all(end == pd.Timestamp("2023-12-31") for _, end in calls[6:9])
    assert base["holdout_lookback"] in {3, 7, 14}
    assert base["holdout"]["n_days"] > 0
    assert "beta_btc" in base["holdout"] and "top3_abs_pl_share" in base["holdout"]
    stress = FC.stress_intraday(base["holdout_eval"], SPEC, 1.0)
    assert stress["status"] == "ok"
    assert stress["liquidated"] is True
    assert stress["isolated_margin_at_risk_frac_book"] > 0.0
    assert stress["operational_loss_frac_book"] > 0.0
    assert stress["short_leg_loss_before_hedge_frac_book"] == pytest.approx(stress["spot_leg_gain_before_friction_frac_book"])
    log = tmp_path / "holdout_log.jsonl"
    n0 = FC.append_scored_trials(log, SPEC, "dev", {f"L{L}": m for L, m in base["full_dev_candidates"].items()}, REPO)
    rows0 = [json.loads(x) for x in log.read_text().splitlines()]
    assert len(rows0) == 3 and all(r["n_trials"] == 1914 for r in rows0) and n0 == 1914
    n1 = FC.append_scored_trials(log, SPEC, "holdout", {f"L{base['holdout_lookback']}": base["holdout"]}, REPO,
                                 fresh_window=True)
    rows = [json.loads(x) for x in log.read_text().splitlines()]
    assert len(rows) == 4 and rows[-1]["fresh_window"] is True and rows[-1]["re_viewed_holdout"] is False
    assert n1 == n0 + 1
    output = {
        "base": base, "stress_2x": stress2, "verdict": verdict, "stress_intraday": stress,
        "data_end": base["data_end"],
    }
    report = FC.render_report(output)
    assert "### Main table" in report and "holdout" in report and "beta BTC" in report
    assert "PASS" in report or "KILL" in report



def test_script_run_is_once_only_and_writes_report(tmp_path, monkeypatch):
    daily, funding, syms = synthetic_frames()
    data = tmp_path / "data"
    out = tmp_path / "out"
    data.mkdir()
    daily.to_parquet(data / "daily.parquet", index=False)
    funding.to_parquet(data / "funding.parquet", index=False)
    (data / "manifest.json").write_text(json.dumps({"spots": {s: s for s in syms}}))
    log = tmp_path / "holdout.jsonl"
    spec = P20.load_spec()
    result = P20.run_experiment(spec, data, out, log)
    assert (out / "scores.json").exists()
    assert result["verdict"]["verdict"] in {"PASS", "KILL"}
    assert len(log.read_text().splitlines()) == 4
    with pytest.raises(SystemExit):
        P20.run_experiment(spec, data, out, log)
    doc = tmp_path / "PHASE20_FUNDING_CARRY.md"
    doc.write_text("# declaration\n\n## Results\n\nNot computed yet.\n")
    monkeypatch.setattr(P20, "DOC_PATH", doc)
    P20.cmd_report(SimpleNamespace(out_dir=str(out)), spec)
    assert "### Main table" in doc.read_text()
    assert (out / "report.md").exists()


def test_position_entered_after_midnight_does_not_receive_that_midnight_funding():
    days = pd.date_range("2020-01-01", "2020-02-04", freq="D")
    rows = []
    for d in days:
        rows.append({
            "date": d, "perp": "XUSDT", "spot_symbol": "XUSDT", "perp_open": 100.0,
            "spot_open": 100.0, "perp_quote_volume": 1.0e8, "spot_quote_volume": 1.0e8,
        })
    events = []
    for d in days:
        for h in (0, 8, 16):
            events.append({"time": d + pd.Timedelta(hours=h), "rate": 0.0, "interval_hours": 8, "perp": "XUSDT"})
    events.append({"time": pd.Timestamp("2020-01-31 00:00:00"), "rate": 0.01,
                   "interval_hours": 8, "perp": "XUSDT"})
    p = FC.build_panels(pd.DataFrame(rows), pd.DataFrame(events), SPEC)
    d0 = pd.Timestamp("2020-01-30")
    d1 = pd.Timestamp("2020-01-31")
    end = pd.Timestamp("2020-02-02")
    before = FC.evaluate_targets(p, {d0: {"XUSDT": 0.2}}, SPEC, d0, end, 1.0)
    after = FC.evaluate_targets(p, {d1: {"XUSDT": 0.2}}, SPEC, d0, end, 1.0)
    assert before["funding"].loc[d1] > 0.0
    assert after["funding"].loc[d1] == 0.0
    assert after["funding"].loc[end] == 0.0


def test_delisted_pair_exits_on_last_priced_day_not_after_archive_end():
    days = pd.date_range("2020-01-01", "2020-01-12", freq="D")
    rows, events = [], []
    for sym, end in (("XUSDT", pd.Timestamp("2020-01-08")), ("YUSDT", days[-1])):
        for d in days[days <= end]:
            rows.append({
                "date": d, "perp": sym, "spot_symbol": sym, "perp_open": 100.0,
                "spot_open": 100.0, "perp_quote_volume": 1.0e8, "spot_quote_volume": 1.0e8,
            })
            for h in (0, 8, 16):
                events.append({"time": d + pd.Timedelta(hours=h),
                               "rate": 0.01 if sym == "XUSDT" else 0.0,
                               "interval_hours": 8, "perp": sym})
    spec = json.loads(json.dumps(SPEC))
    spec["universe"]["adv_days"] = 3
    p = FC.build_panels(pd.DataFrame(rows), pd.DataFrame(events), spec)
    last = pd.Timestamp("2020-01-08")
    assert p.last_valid["XUSDT"] == last
    targets, _, _ = FC.carry_targets(p, 3, spec, 1.0)
    assert "XUSDT" in targets[last - pd.Timedelta(days=1)]
    assert "XUSDT" not in targets[last]
    assert all("XUSDT" not in targets[d] for d in days[days > last])
    ev = FC.evaluate_targets(p, targets, spec, last - pd.Timedelta(days=2),
                             last + pd.Timedelta(days=1), 1.0)
    assert ev["weights"].loc[last, "XUSDT"] == 0.0
    assert ev["external_cost"].loc[last] > 0.0


def test_lookback_selection_tiebreaks_turnover_then_longer_lookback():
    res = {
        3: {"n_days": 10, "sharpe": 1.0, "turnover_ann": 3.0},
        7: {"n_days": 10, "sharpe": 1.0, "turnover_ann": 2.0},
        14: {"n_days": 10, "sharpe": 1.0, "turnover_ann": 2.0},
    }
    assert FC.choose_lookback(res, SPEC) == 14
    res[14]["sharpe"] = 0.9
    assert FC.choose_lookback(res, SPEC) == 7


def test_score_median_uses_only_the_point_in_time_eligible_universe():
    p = synthetic_panels()
    for sym in ("BTCUSDT", "A3USDT", "A4USDT", "A5USDT", "A6USDT"):
        p.eligible.loc[:, sym] = False
    targets, _, score = FC.carry_targets(p, 7, SPEC, 1.0)
    first_day, first_tg = next((d, tg) for d, tg in targets.items() if tg)
    assert set(first_tg) == {"A1USDT"}
    assert score.loc[first_day, "A2USDT"] < 0.0


def test_exit_rank_hysteresis_reduces_target_switching():
    idx = pd.date_range("2024-01-01", periods=4, freq="D")
    cols = ["A", "B", "C", "D", "E", "F", "G"]
    funding = pd.DataFrame(0.001, index=idx, columns=cols)
    # A/B are persistent leaders. C sits near the boundary while D/E rotate
    # through the last top-three slot, so a plain top-three book churns while
    # a top-three/exit-at-six book keeps the near-boundary incumbent.
    funding["A"] = 0.010; funding["B"] = 0.009; funding["C"] = 0.0065
    funding["D"] = [0.007, 0.002, 0.007, 0.002]
    funding["E"] = [0.002, 0.007, 0.002, 0.007]
    funding["F"] = 0.006
    spot_ret = pd.DataFrame(0.0, index=idx, columns=cols)
    perp_ret = pd.DataFrame(0.0, index=idx, columns=cols)
    adv = pd.DataFrame(1e8, index=idx, columns=cols)
    eligible = pd.DataFrame(True, index=idx, columns=cols)
    last_valid = pd.Series(pd.Timestamp("2024-12-31"), index=cols)
    p = FC.Panels(funding=funding, spot_ret=spot_ret, perp_ret=perp_ret,
                  spot_adv=adv, perp_adv=adv, eligible=eligible, last_valid=last_valid)
    spec = copy.deepcopy(SPEC)
    spec["strategy"]["k"] = 3
    spec["strategy"]["absolute_threshold"] = False
    spec["strategy"]["positive_score_required"] = False
    plain, _, _ = FC.carry_targets(p, 1, spec, 1.0)
    spec["strategy"]["exit_rank"] = 6
    sticky, _, _ = FC.carry_targets(p, 1, spec, 1.0)
    def switches(targets):
        return sum(len(set(targets[a]) ^ set(targets[b])) for a, b in itertools.pairwise(idx))
    assert switches(sticky) < switches(plain)
    assert set(sticky[idx[-1]]) == {"A", "B", "D"}


def test_monthly_rebalance_freezes_membership_but_removes_invalid_pair():
    idx = pd.date_range("2024-01-01", periods=5, freq="D")
    cols = ["A", "B", "C", "D"]
    funding = pd.DataFrame(0.001, index=idx, columns=cols)
    funding["A"] = 0.010; funding["B"] = 0.009
    funding["C"] = [0.008, 0.001, 0.001, 0.001, 0.001]
    funding["D"] = [0.001, 0.008, 0.008, 0.008, 0.008]
    zero = pd.DataFrame(0.0, index=idx, columns=cols)
    adv = pd.DataFrame(1e8, index=idx, columns=cols)
    eligible = pd.DataFrame(True, index=idx, columns=cols)
    eligible.loc[idx[2]:, "A"] = False
    last_valid = pd.Series(pd.Timestamp("2024-12-31"), index=cols)
    p = FC.Panels(funding=funding, spot_ret=zero, perp_ret=zero,
                  spot_adv=adv, perp_adv=adv, eligible=eligible, last_valid=last_valid)
    spec = copy.deepcopy(SPEC)
    spec["strategy"].update({"k": 2, "absolute_threshold": False,
                             "positive_score_required": False, "rebalance_days": 3})
    targets, _, _ = FC.carry_targets(p, 1, spec, 1.0)
    assert set(targets[idx[0]]) == {"A", "B"}
    assert set(targets[idx[1]]) == {"A", "B"}
    assert "A" not in targets[idx[2]]
    assert set(targets[idx[3]]) == {"B", "D"}


def test_cost_amortization_lowers_daily_entry_threshold():
    idx = pd.date_range("2024-01-01", periods=2, freq="D")
    cols = ["A"]
    funding = pd.DataFrame(0.0004, index=idx, columns=cols)
    zero = pd.DataFrame(0.0, index=idx, columns=cols)
    adv = pd.DataFrame(1e8, index=idx, columns=cols)
    eligible = pd.DataFrame(True, index=idx, columns=cols)
    last_valid = pd.Series(pd.Timestamp("2024-12-31"), index=cols)
    p = FC.Panels(funding=funding, spot_ret=zero, perp_ret=zero,
                  spot_adv=adv, perp_adv=adv, eligible=eligible, last_valid=last_valid)
    spec = copy.deepcopy(SPEC)
    spec["strategy"].update({"k": 1, "entry_cost_multiplier": 1.0,
                             "absolute_threshold": True, "positive_score_required": False})
    strict, _, _ = FC.carry_targets(p, 1, spec, 1.0)
    spec["strategy"]["cost_amortization_days"] = 30.0
    amortized, _, _ = FC.carry_targets(p, 1, spec, 1.0)
    assert strict[idx[0]] == {}
    assert set(amortized[idx[0]]) == {"A"}


def test_parse_daily_kline_zip_schema():
    row = "1767225600000,100.0,101.0,99.0,100.5,12.0,1767311999999,1200.0,5,0,0,0\n"
    parsed = FC.parse_daily_kline_zip(zip_bytes(row, "BTCUSDT-1d-2026-01.csv"))
    assert list(parsed.index) == [pd.Timestamp("2026-01-01")]
    assert parsed.iloc[0]["open"] == pytest.approx(100.0)
    assert parsed.iloc[0]["quote_volume"] == pytest.approx(1200.0)
