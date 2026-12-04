"""Phase 18 — synthetic and offline (no network, no keys, no real data).

The fair-leaderboard simulator (lag, band, costs), causality of every
rule, the bond proxy, the brain-style memory (decay, surprise writes,
promotion with a held-out check, reconsolidation, the shuffled control),
the LLM proposer's validation / gate / post-cutoff evaluation, the
default-off collect services, and both once-only stages end to end.
"""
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
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import meta_bot as MB  # noqa: E402
import phase18_us as P18  # noqa: E402

from quant_research import brain as BR  # noqa: E402
from quant_research import leaderboard as LB  # noqa: E402
from quant_research import proposer as PR  # noqa: E402
from quant_research import trendcore as TC  # noqa: E402
from quant_research import webdata as W  # noqa: E402

SPEC = P18.load_spec()
SV = yaml.safe_load((REPO / "configs/meta_services.yaml").read_text())


def _R(cols, start="1993-01-01", end="2026-11-30", seed=0, mu=0.0003, sd=0.01):
    rng = np.random.default_rng(seed)
    d = pd.bdate_range(start, end)
    R = pd.DataFrame(rng.normal(mu, sd, (len(d), len(cols))), index=d, columns=cols)
    R["CASH"] = 0.0001
    return R


# ---------------------------------------------------------------------------
# simulator


def test_simulate_lag_band_and_costs():
    d = pd.bdate_range("2020-01-01", periods=6)
    R = pd.DataFrame({"A": [0.0, 0.10, 0.0, 0.0, 0.0, 0.0], "CASH": 0.0}, index=d)
    c, er = LB.cost_vectors(["A", "CASH"], {"A": {"hs_bps": 1}, "CASH": {"hs_bps": 1}}, {"slip_bps": 5.0})
    s = LB.simulate(R, {d[0]: {"A": 1.0}}, c, er, 0.0, band=0.02, lag=1)
    assert s["daily"].iloc[1] == pytest.approx((1 + 0.0) * (1 - 2 * 0.0006) - 1)   # trades at close 1: no day-1 gain
    assert s["weights"]["A"].iloc[1] == pytest.approx(1.0)
    s2 = LB.simulate(R, {d[0]: {"A": 1.0}, d[2]: {"A": 0.99}}, c, er, 0.0)
    assert s2["cost"].iloc[3] == 0.0                                              # inside the 2% band: no trade
    s3 = LB.simulate(R, {d[0]: {"A": 1.0}, d[2]: {}}, c, er, 0.0003)
    assert s3["weights"]["A"].iloc[3] == 0.0 and s3["cost"].iloc[3] > 2 * 0.0006
    with pytest.raises(ValueError):
        LB.simulate(R, {d[0]: {"A": 1.5}}, c, er, 0.0)


def test_expense_ratio_and_holding_without_return():
    d = pd.bdate_range("2020-01-01", periods=300)
    R = pd.DataFrame({"A": 0.0, "CASH": 0.0}, index=d)
    c, er = LB.cost_vectors(["A", "CASH"], {"A": {"er": 0.0252}}, {"slip_bps": 0.0})
    s = LB.simulate(R, {d[0]: {"A": 1.0}}, c, er, 0.0)
    assert s["daily"].iloc[5] == pytest.approx(-0.0001)
    R.iloc[10, 0] = np.nan
    with pytest.raises(ValueError):
        LB.simulate(R, {d[0]: {"A": 1.0}}, c, er, 0.0)


def test_judges_and_haircut():
    spy = {"ar": 0.10, "sharpe": 0.5, "mdd": -0.50}
    good = {"ar": 0.11, "sharpe": 0.9, "mdd": -0.15, "ir": 0.4, "dsr": {"DSR": 0.97}}
    j = LB.judge_edge(good, spy, SPEC["bar"])
    assert j["dev_ir"] and j["dev_mdd"] and j["dev_dsr"] and not j["pass"]       # not scored on holdout yet
    full = LB.judge_edge(good, spy, SPEC["bar"], {"ir": 0.1, "mdd": -0.1}, {"mdd": -0.2},
                         {"sharpe": 1.0}, {k: {"sharpe": 0.5} for k in SPEC["bar"]["edge"]["era_b_beats"]})
    assert full["pass"]
    assert not LB.judge_edge({**good, "mdd": -0.25}, spy, SPEC["bar"])["dev_mdd"]   # under the -20% cap
    assert LB.haircut(0.05) == pytest.approx(0.021)


# ---------------------------------------------------------------------------
# rules


def _targets_upto(spec, R, univ, cut):
    pn = TC.Panel(R)
    return {k: {d: w for d, w in TC.rule_targets(r, pn, univ).items() if d <= cut}
            for k, r in spec["rules"].items() if r["kind"] != "wf"}


def test_every_rule_is_point_in_time():
    R = _R(P18.ERA_A[:-1], start="2000-01-01", end="2012-12-31")
    univ = SPEC["universe"]["a"]
    cut = pd.Timestamp("2009-06-30")
    a = _targets_upto(SPEC, R, univ, cut)
    R2 = R.copy()
    R2.loc[R2.index > cut, ["US", "INTL", "UST10", "UST20", "GOLDM"]] *= -5   # rewrite the future
    b = _targets_upto(SPEC, R2, univ, cut)
    assert a == b
    assert a["RGTAA"] and a["VM_MM"] and a["R200"]
    for k, tg in a.items():
        for w in tg.values():
            assert all(x >= 0 for x in w.values()) and sum(w.values()) <= 1 + 1e-9, k


def test_rule_semantics():
    d = pd.bdate_range("2010-01-01", "2012-12-31")
    R = pd.DataFrame({"US": 0.001, "INTL": -0.001, "UST10": 0.0002, "UST20": 0.0, "GOLDM": 0.0, "CASH": 0.0001},
                     index=d)
    pn, univ = TC.Panel(R), SPEC["universe"]["a"]
    last = pn.me[-1]
    assert TC.rule_targets(SPEC["rules"]["RGTAA"], pn, univ)[last] == {"US": 0.2, "UST10": 0.2}
    assert TC.rule_targets(SPEC["rules"]["RO_DIV"], pn, univ)[last] == {"US": 1.0}
    assert TC.rule_targets(SPEC["rules"]["RMOM"], pn, univ)[last] == {"US": 0.5, "UST10": 0.5}
    assert TC.rule_targets(SPEC["rules"]["TSM"], pn, univ)[last] == {"US": 0.2, "UST10": 0.2}
    R2 = R.assign(US=-0.001)
    assert TC.rule_targets(SPEC["rules"]["RO_DIV"], TC.Panel(R2), univ)[last] == {"UST10": 1 / 3}


def test_bond_proxy():
    d = pd.bdate_range("2020-01-01", periods=5)
    flat = TC.bond_tr(pd.Series(4.0, index=d), 10, d)
    assert flat.iloc[1:].tolist() == pytest.approx([0.04 / 252] * 4)
    up = TC.bond_tr(pd.Series([4.0, 4.0, 5.0, 5.0, 5.0], index=d), 10, d)
    assert -0.09 < up.iloc[2] < -0.07                                              # duration ~8 x 1 point


def test_proxies_parse_french_and_fred():
    d = pd.bdate_range("2019-12-02", periods=60)

    def ffzip(cols, vals):
        txt = "header text\n\n," + ",".join(cols) + "\n" + "\n".join(
            f"{x:%Y%m%d}," + ",".join(f"{v:.2f}" for v in vals(i)) for i, x in enumerate(d)) + "\n\n footer\n"
        b = io.BytesIO()
        with zipfile.ZipFile(b, "w") as z:
            z.writestr("x.csv", txt)
        return b.getvalue()
    fred = ("observation_date,X\n" + "\n".join(f"{x:%Y-%m-%d},4.0" for x in d)).encode()
    blobs = {SPEC["data"]["ff_us"]: ffzip(["Mkt-RF", "SMB", "HML", "RF"], lambda i: [0.10, 0, 0, 0.01]),
             SPEC["data"]["ff_intl"]: ffzip(["Mkt-RF", "SMB", "HML", "RF"], lambda i: [0.20, 0, 0, 0.01]),
             SPEC["data"]["ff_ind49"]: ffzip(["Gold", "Mines"], lambda i: [-99.99 if i < 3 else 0.5, 0.1])}
    R = P18.proxies(SPEC, lambda u: blobs.get(u, fred), sleep=lambda s: None)
    assert R["US"].iloc[5] == pytest.approx(0.0011) and R["CASH"].iloc[5] == pytest.approx(0.0001)
    assert np.isnan(R["GOLDM"].iloc[0]) and R["GOLDM"].iloc[5] == pytest.approx(0.005)
    assert R["UST10"].iloc[5] == pytest.approx(0.04 / 252) and R["Y10"].iloc[5] == 4.0
    assert R["INTL"].iloc[5] == pytest.approx(0.0021)


# ---------------------------------------------------------------------------
# memory


MC = SPEC["memory"]


def test_brain_decay_surprise_and_shuffle():
    b = BR.Brain(["US", "TC", "CASH"], {"US": 0.5, "TC": 0.5}, MC, "CASH")
    t0 = pd.Timestamp("2000-01-31")
    reg = {"trend": "up", "vol": "low", "rates": "up"}
    b.write(t0, reg, {"US": 0.01, "TC": 0.0, "CASH": 0.0}, t0)
    b.write(t0, reg, {"US": -0.10, "TC": -0.10, "CASH": 0.0}, t0)
    assert b.s0 == [MC["episodes"]["stub_strength"], 1.0] and b.risk == [False, True]
    assert b.hl[1] == 2 * b.hl[0]
    s = b._strength(t0 + pd.Timedelta(days=730))
    assert s[0] == pytest.approx(0.5 * np.exp(-1)) and s[1] == pytest.approx(np.exp(-0.5))
    b.sleep(t0 + pd.Timedelta(days=730 * 3))
    assert b.alive == [False, True]                                              # the stub was forgotten first
    sh = BR.Brain(["US", "TC"], {"US": 0.5, "TC": 0.5}, MC, None, np.random.default_rng(0))
    for i, tr in enumerate(["up", "down", "up"]):
        sh.write(t0 + pd.Timedelta(days=31 * i), {**reg, "trend": tr}, {"US": 0.0, "TC": 0.0}, t0)
    assert all(lab in [s[0] for s in sh.seen[:i + 1]] for i, lab in enumerate(sh.fine))   # labels seen so far only


def test_brain_promotes_held_out_rule_and_supersedes():
    b = BR.Brain(["US", "TC"], {"US": 0.5, "TC": 0.5}, MC)
    reg = {"trend": "down", "vol": "high", "rates": "down"}
    t = pd.Timestamp("2000-01-31")
    for i in range(30):
        b.write(t, reg, {"US": -0.02, "TC": 0.01}, t)
        t += pd.Timedelta(days=30)
    b.sleep(t)
    hits = b.recall(reg)
    assert hits and hits[0][0] == ("fine", "down|high|down", "TC")
    w, key = b.decide(reg)
    assert w == {"US": 0.25, "TC": 0.75} and key == hits[0][0]
    hl0 = list(b.hl)
    b.feedback(key, {"US": -0.01, "TC": 0.01}, t)
    assert max(b.hl) == min(2 * max(hl0), MC["episodes"]["half_life_cap_days"])
    for _ in range(MC["rules"]["supersede_after"]):
        b.feedback(key, {"US": 0.02, "TC": -0.02}, t)
    assert key not in b.rules and b.archive[-1]["status"] == "superseded" and b.since[key] == t
    assert b.brier_scores()["n"] == 1 + MC["rules"]["supersede_after"]
    assert b.working_pack(reg, t)["regime"] == reg


def test_brain_contradicting_holdout_blocks_promotion():
    b = BR.Brain(["US", "TC"], {"US": 0.5, "TC": 0.5}, MC)
    reg = {"trend": "up", "vol": "mid", "rates": "up"}
    t = pd.Timestamp("2000-01-31")
    for i in range(40):
        good = i < 30
        b.write(t, reg, {"US": -0.01 if good else 0.01, "TC": 0.01 if good else -0.01}, t)
        t += pd.Timedelta(days=30)
    b.sleep(t)
    assert not any(k[2] == "TC" and r["status"] == "active" for k, r in b.rules.items())


def test_run_arm_uses_only_known_outcomes():
    d = pd.bdate_range("1995-01-02", "2003-12-31")
    rng = np.random.default_rng(1)
    S = pd.DataFrame({"US": rng.normal(0.0004, 0.01, len(d)), "TC": rng.normal(0.0002, 0.005, len(d)),
                      "CASH": 0.0001}, index=d)
    regs = pd.DataFrame({"trend": "up", "vol": "low", "rates": "up"}, index=TC.month_ends(d))
    base = {"US": 0.5, "TC": 0.5}
    a = BR.run_arm("B", S, regs, MC, base, ["US"], "TC", "CASH")
    cut = pd.Timestamp("2000-06-30")
    S2 = S.copy()
    S2.loc[S2.index > cut] *= -3
    b = BR.run_arm("B", S2, regs, MC, base, ["US"], "TC", "CASH")
    assert {k: v for k, v in a["targets"].items() if k <= cut} == {k: v for k, v in b["targets"].items() if k <= cut}
    dd = BR.run_arm("D", S, regs, MC, base, ["US"], "TC", "CASH")
    assert set(map(json.dumps, dd["targets"].values())) == {json.dumps({"US": 1.0})}


# ---------------------------------------------------------------------------
# LLM proposer (shadow)


LC = SV["llm_shadow"]


def test_proposer_validate_gate_and_route():
    held = {"AAPL": 0.06, "MSFT": 0.04}
    raw = json.dumps({"proposals": [{"symbol": "aapl", "action": "trim", "frac": 0.9, "confidence": 2},
                                    {"symbol": "TSLA", "action": "trim", "frac": 0.5},       # not held
                                    {"symbol": "MSFT", "action": "buy"},                     # not an action
                                    {"symbol": "MSFT", "action": "veto", "frac": 1, "size": 9}]})
    v = PR.validate(raw, set(held), LC["max_trim"])
    assert [p["symbol"] for p in v] == ["AAPL", "MSFT"] and v[0]["frac"] == 0.5 and v[0]["confidence"] == 1.0
    g = PR.gate(v, held, {"max_total_trim": 0.01})
    assert all(not x["applied"] for x in g) and g[0]["trim_weight"] == pytest.approx(0.01)
    assert not any(x["allowed"] for x in PR.gate(v, held, {"max_total_trim": 0.1}, kill_switch=True))
    assert PR.validate("OK", set(held), 0.5) == []

    class Resp:
        def __init__(self, body, ok=True):
            self.body, self.ok = body, ok

        def raise_for_status(self):
            pass

        def json(self):
            if isinstance(self.body, str):
                raise ValueError("not json")
            return self.body
    now = pd.Timestamp("2026-12-04T10:40:00Z")
    r = PR.shadow_run(LC, held, {}, [], now, post=lambda *a, **k: Resp("OK"))
    assert r[0]["status"] == "route_error" and r[0]["eval_ok"]                    # GitHub-Models-style "OK" is not a route
    body = {"choices": [{"message": {"content": raw}}]}
    rows = PR.shadow_run(LC, held, {}, [], now, post=lambda *a, **k: Resp(body))
    assert {x["status"] for x in rows} == {"ok"} and not any(x["applied"] for x in rows)
    old = PR.shadow_run(LC, held, {}, [], pd.Timestamp("2024-09-01T10:00:00Z"), post=lambda *a, **k: Resp(body))
    assert not old[0]["eval_ok"]                                                  # before the model's release: never scored


def test_proposer_evaluate_needs_post_cutoff_events():
    close = pd.DataFrame({"A": np.linspace(100, 90, 40), "B": np.linspace(100, 110, 40)},
                         index=pd.bdate_range("2026-01-01", periods=40))
    rows = pd.DataFrame([{"now": "2026-01-05T10:40:00Z", "status": "ok", "eval_ok": True, "symbol": "A",
                          "action": "veto"}, {"now": "2026-01-05T10:40:00Z", "status": "ok", "eval_ok": True,
                                              "symbol": "B", "action": "hold"}])
    assert PR.evaluate(rows, close, 5, 20, 6.0)["verdict"] == "untestable"
    many = pd.concat([rows] * 20, ignore_index=True)
    ev = PR.evaluate(many, close, 5, 20, 6.0)
    assert ev["verdict"] == "edge" and ev["n"] == 20
    assert PR.evaluate(many.assign(eval_ok=False), close, 5, 20, 6.0)["verdict"] == "untestable"
    assert PR.evaluate(pd.DataFrame(), close, 5, 20, 6.0)["verdict"] == "untestable"


# ---------------------------------------------------------------------------
# collect services


def test_services_switched_on_in_phase19_are_record_only():
    assert SV["shadow_book"]["enabled"] is True and SV["llm_shadow"]["enabled"] is True     # phase 19 stream 5
    assert SV["daytrade"]["enabled"] is False
    assert yaml.safe_load((REPO / "configs/meta_events.yaml").read_text())["mode"] == "off"
    rules = MB.shadow_rules(SV["shadow_book"], SPEC)
    assert set(rules) == {"SPY10", "RO_DIV"} and all(r["kind"] != "wf" for r in rules.values())
    assert rules["RO_DIV"] == SPEC["rules"]["RO_DIV"] and SV["shadow_book"]["gate_months"] == 12
    assert MB.local_llm(SV["llm_shadow"]) and not SV["llm_shadow"]["token_env"]
    assert not MB.local_llm({**SV["llm_shadow"], "base_url": "https://api.openai.com/v1"})
    assert not MB.local_llm({**SV["llm_shadow"], "token_env": "SOME_KEY"})


def test_collect_services_shadow_book_and_llm_record_only(tmp_path):
    cfg = MB.load_cfg()
    cfg["services"] = copy.deepcopy(cfg["services"])
    led = MB.Ledger(tmp_path / "meta")
    led.save({"books": {"QV50p": {"cash": 50.0, "held": {"AAPL": 1.0, "SPY": 0.5}, "basis": {"AAPL": 30.0,
                                                                                                  "SPY": 40.0},
                                  "equity": 100.0}}})
    now = pd.Timestamp("2026-12-04T10:40:00Z")
    cfg["services"]["shadow_book"]["enabled"] = cfg["services"]["llm_shadow"]["enabled"] = False
    out = MB.run_services(cfg, led, W.Store(tmp_path / "web"), now)
    assert "shadow_book" not in out and "llm_shadow" not in out                    # off: nothing runs
    cfg["services"]["shadow_book"]["enabled"] = True
    cfg["services"]["llm_shadow"]["enabled"] = True
    syms = sorted({a for a in P18.load_spec()["assets_b"] if a != "CASH"} | {"BIL"})

    def daily(symbols, start, now_):
        d = pd.bdate_range(start, pd.Timestamp(now_).tz_convert(None).normalize())
        rng = np.random.default_rng(0)
        px = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, (len(d), len(syms))), axis=0)),
                          index=d, columns=syms)
        return {"close": px[[s for s in symbols if s in px]], "open": px, "volume": px * 0 + 1e6}
    asked = []

    def post(url, **kw):
        asked.append((url, kw["json"]["messages"][1]["content"]))
        raise MB.requests.ConnectionError("no local LLM")
    out = MB.run_services(cfg, led, W.Store(tmp_path / "web"), now, daily_fetch=daily, post=post)
    assert set(out["shadow_book"]) == {"SPY10", "RO_DIV"}
    assert all(v["start"] == "2026-12-04" and v["days"] == 0 for v in out["shadow_book"].values())
    assert out["llm_shadow"]["status"] == ["route_error"] and '"AAPL": 0.3' in asked[0][1] and "SPY" not in asked[0][1]
    assert asked[0][0].startswith("http://127.0.0.1")                             # local model only
    st = led.state
    st["shadow_books"]["SPY10"]["start"] = "2026-06-01"                           # as if switched on in June
    led.save(st)
    out = MB.run_services(cfg, led, W.Store(tmp_path / "web"), now, daily_fetch=daily, post=post)
    sb = pd.read_csv(tmp_path / "meta" / "shadow_books.csv")
    spy10 = sb[sb["book"] == "SPY10"]
    assert out["shadow_book"]["SPY10"]["days"] == len(spy10) > 100 and spy10["date"].max() < "2026-12-04"
    assert out["shadow_book"]["RO_DIV"]["days"] == (sb["book"] == "RO_DIV").sum() == 0
    assert set(json.loads(spy10["weights"].iloc[-1])) <= {"SPY", "CASH"} and len(led.table("llm_shadow")) == 2
    assert not (tmp_path / "meta" / "orders.csv").exists()
    cfg["services"]["shadow_book"]["books"]["SPY10"] = {"kind": "faber", "assets": ["eq"], "months": 12}
    out = MB.run_services(cfg, led, W.Store(tmp_path / "web"), now, daily_fetch=daily, post=post)
    assert out["shadow_book"]["SPY10"]["start"] == "2026-12-04"                   # a changed rule restarts its clock
    n = len(asked)
    cfg["services"]["llm_shadow"]["base_url"] = "https://api.example.com/v1"      # a paid route is refused
    out = MB.run_services(cfg, led, W.Store(tmp_path / "web"), now, daily_fetch=daily, post=post)
    assert "skipped" in out["llm_shadow"] and len(asked) == n


# ---------------------------------------------------------------------------
# the once-only stages, end to end on fake data


def _era_a(seed=0, poison_holdout=False):
    R = _R(["US", "INTL", "UST10", "UST20", "GOLDM"], seed=seed)
    R.loc[R.index < "1994-06-01", "UST20"] = np.nan
    R["Y10"] = 4 + np.cumsum(np.random.default_rng(seed + 1).normal(0, 0.03, len(R)))
    if poison_holdout:
        R.loc[R.index >= SPEC["sample"]["holdout"][0], ["US", "INTL"]] *= -4
    return R


def _era_b(seed=2):
    cols = [c for c in SPEC["assets_b"] if c != "CASH"]
    Rb = _R(cols, start="2016-01-04", end="2026-11-23", seed=seed)
    rng = np.random.default_rng(seed)
    d = Rb.index[Rb.index >= "2017-01-04"]
    books = pd.DataFrame({"SPY_rec": Rb["SPY"].reindex(d), "B50p": rng.normal(0.0003, 0.011, len(d)),
                          "QV50p": rng.normal(0.0004, 0.011, len(d))}, index=d)
    books["META"] = books["QV50p"].where(books.index >= "2019-01-02")
    return Rb, books


def test_phase18_stages_end_to_end(tmp_path):
    spec = copy.deepcopy(SPEC)
    log = tmp_path / "holdout_log.jsonl"
    log.write_text(json.dumps({"spec": "phase17_us.yaml", "stage": "fdev", "n_trials": 1809}) + "\n")
    R = _era_a()
    dev = P18.cmd_dev(spec, R, tmp_path / "out", log, seeds=4)
    assert dev["n_trials"] == 1809 + 17 and len(dev["judged"]) == 17 == len(P18.trial_names(spec, "dev"))
    assert max(pd.read_csv(tmp_path / "out" / "dev_daily.csv", index_col=0, parse_dates=True).index) \
        <= pd.Timestamp(spec["sample"]["dev"][1])
    with pytest.raises(SystemExit):
        P18.cmd_dev(spec, R, tmp_path / "out", log, seeds=4)
    log2 = tmp_path / "log2.jsonl"
    log2.write_text(log.read_text().splitlines()[0] + "\n")
    other = P18.cmd_dev(spec, _era_a(poison_holdout=True), tmp_path / "out2", log2, seeds=4)
    rt = lambda x: json.loads(json.dumps(x, default=str))  # noqa: E731
    assert rt(other["metrics"]) == rt(dev["metrics"])                               # dev never reads the holdout
    Rb, books = _era_b()
    with pytest.raises(SystemExit):                                                # amendment 2 must be scored first
        P18.cmd_holdout(spec, R, Rb, books, tmp_path / "out", log, seeds=4)
    m2 = P18.cmd_mem2(spec, R, tmp_path / "out", log, seeds=4)
    assert m2["n_trials"] == 1809 + 17 + 2 and set(m2["metrics"]) == {"MA_B2", "MA_C2"}
    with pytest.raises(SystemExit):
        P18.cmd_mem2(spec, R, tmp_path / "out", log, seeds=4)
    hold = P18.cmd_holdout(spec, R, Rb, books, tmp_path / "out", log, seeds=4)
    assert hold["n_trials"] == 1809 + 17 + 2 + 38 and set(hold["final"]) == set(P18.trial_names(spec))
    rows = [json.loads(x) for x in log.read_text().splitlines()]
    assert [sum(r.get("stage") == s for r in rows) for s in ("dev", "mem2", "holdout")] == [17, 2, 38]
    assert {"B50p", "QV50p", "META", "SPY_rec", "MA_B", "MA_B2"} <= set(hold["era_b"]["metrics"])
    with pytest.raises(SystemExit):
        P18.cmd_holdout(spec, R, Rb, books, tmp_path / "out", log, seeds=4)
    text = P18.cmd_report(spec, tmp_path / "out")
    assert "Era B" in text and "MA_B2" in text and "Amendment 2" in text


def test_count_support_lets_a_supported_rule_act():
    mc2 = P18.memory_cfg2(SPEC)
    assert mc2["rules"]["support"] == "count" and SPEC["memory"]["rules"].get("support", "weighted") == "weighted"
    reg = {"trend": "up", "vol": "low", "rates": "up"}
    out = {}
    for name, mc in (("weighted", MC), ("count", mc2)):
        b = BR.Brain(["US", "TC"], {"US": 0.5, "TC": 0.5}, mc)
        t = pd.Timestamp("2000-01-31")
        for i in range(200):                                                       # monthly stubs: weighted support saturates < 8
            b.write(t, reg, {"US": 0.002, "TC": 0.003 if i % 10 < 7 else 0.001}, t)   # base never loses: all stubs
            t += pd.Timedelta(days=30)
        b.sleep(t)
        out[name] = bool(b.recall(reg))
    assert out == {"weighted": False, "count": True}
