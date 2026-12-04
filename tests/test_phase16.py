"""Phase-16 event flags — synthetic and offline (no network, no keys).

The brief's list: the rule extractor; LLM output can set nothing but its
four fields (ticker, URL and time come from the item); no look-ahead (a
flag is used only after it was available; outcomes enter at the first open
after it); trust stays 0 without a proven after-cost edge; hard limits in
code; memory lost in a save/restore fails loudly; mode off changes nothing;
act mode trims only through the monitor's idempotent sell path (one order
per name and session); the scorecard section; the workflows give branch
runs no trading keys; and the once-only backtest end to end on a synthetic
dump (check -> dev -> refuses a second run -> report).
"""
from __future__ import annotations

import json
import json as json_mod
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "tests"))

import meta_bot as MB  # noqa: E402
import meta_dashboard as MD  # noqa: E402
import phase12_us as P12  # noqa: E402
import phase16_us as P16  # noqa: E402
import test_meta_bot as TM  # noqa: E402

from quant_research import eventflags as EF  # noqa: E402
from quant_research import memory as MEM  # noqa: E402
from quant_research import meta as MT  # noqa: E402
from quant_research import webdata as W  # noqa: E402

EV = MB.load_cfg()["events"]


# ---------------------------------------------------------------------------
# extractors


def test_rule_extractor_labels_headlines_filings_and_form4():
    cats = EV["categories"]
    assert EF.news_label("Acme files for Chapter 11 bankruptcy", cats) == ("distress", -1, 0.9)
    assert EF.news_label("Goldman downgrades Acme to sell", cats)[:2] == ("analyst", -1)
    assert EF.news_label("Acme upgraded to outperform", cats)[:2] == ("analyst", 1)
    assert EF.news_label("Acme faces SEC fraud investigation", cats)[:2] == ("legal", -1)
    assert EF.news_label("Acme to hold annual meeting", cats) is None
    assert EF.filing_label("5.02, 9.01", EV) == ("management", -1, 0.25)
    assert EF.filing_label("1.01,4.02", EV) == ("distress", -1, 1.0)      # the most negative item wins
    assert EF.filing_label("2.02,9.01", EV) == ("earnings", 0, 0.0)       # earnings tag, no direction
    assert EF.filing_label("7.01,9.01", EV) is None
    ins = pd.DataFrame({"item_id": ["form4:a"] * 2 + ["form4:b", "form4:c"], "symbol": ["AAA"] * 2 + ["BBB", "CCC"],
                        "available_at": "2026-12-01T03:00:00Z", "code": ["S", "S", "P", "S"],
                        "usd": [6e5, 6e5, 2e5, 5e6], "insider": [True, True, True, False], "url": ""})
    f = EF.rule_flags(pd.DataFrame(), pd.DataFrame(), ins, EV).set_index("symbol")
    assert f.loc["AAA", "category"] == "insider_sell" and f.loc["AAA", "direction"] == -1   # lines summed per filing
    assert f.loc["BBB", "category"] == "insider_buy" and f.loc["BBB", "proposal"] == "none"
    assert "CCC" not in f.index                                       # a non-insider's sale is no flag
    news = pd.DataFrame({"item_id": ["alpaca:1:AAA", "alpaca:1:BBB"], "symbol": ["AAA", "BBB"],
                         "available_at": "2026-12-01T14:00:00Z", "text": "AAA and BBB sued in fraud lawsuit",
                         "url": "https://x/1"})
    nf = EF.rule_flags(news, pd.DataFrame(), pd.DataFrame(), EV)
    assert nf["flag_id"].nunique() == 2 and set(nf["proposal"]) == {"trim"}   # one flag per (item, ticker)


class _Resp:
    def __init__(self, content):
        self.content = content

    def raise_for_status(self):
        pass

    def json(self):
        return {"choices": [{"message": {"content": self.content}}]}


def test_llm_output_cannot_set_ticker_url_time_or_size():
    news = pd.DataFrame({"item_id": ["alpaca:1:AAA", "alpaca:2:BBB", "alpaca:3:CCC", "alpaca:4:DDD"],
                         "symbol": ["AAA", "BBB", "CCC", "DDD"],
                         "available_at": ["2026-12-01T14:00:00Z", "2026-12-01T14:01:00Z", "2026-12-01T14:02:00Z",
                                          "2026-12-01T14:03:00Z"],
                         "text": ["a", "b", "c", "d"], "url": ["https://x/1", "https://x/2", "https://x/3", "https://x/4"]})
    answers = {"AAA": json.dumps({"category": "legal", "direction": -1, "confidence": 7, "proposal": "trim",
                                  "symbol": "TSLA", "url": "https://evil", "frac": 1.0, "buy": "NVDA"}),
               "BBB": json.dumps({"category": "earnings", "direction": 1, "confidence": 0.9, "proposal": "trim"}),
               "CCC": "Sure! Here is the JSON you asked for",
               "DDD": json.dumps({"category": "crypto", "direction": -1, "confidence": 0.5, "proposal": "trim"})}
    calls = []

    def post(url, json=None, timeout=None, headers=None):
        calls.append(json)
        return _Resp(answers[json["messages"][1]["content"].split("\n")[0].split(": ")[1]])
    f, st = EF.llm_flags(news, EV, post, token="secret", sleep=lambda s: None)
    assert st == {"asked": 4, "valid": 2, "failed": 0, "seconds": st["seconds"]}
    a = f.set_index("symbol")
    assert set(a.index) == {"AAA", "BBB"}
    assert a.loc["AAA", "url"] == "https://x/1" and a.loc["AAA", "available_at"] == "2026-12-01T14:00:00Z"
    assert a.loc["AAA", "confidence"] == 1.0 and a.loc["AAA", "extractor"].startswith("llm:")
    assert a.loc["BBB", "proposal"] == "none"                         # a positive flag never proposes
    assert set(f.columns) == set(EF.FLAG_COLS)                          # nothing else gets through
    assert calls[0]["response_format"]["json_schema"]["schema"]["properties"]["direction"]["enum"] == [-1, 0, 1]
    assert "secret" not in f.to_json()                                   # the token goes in a header only


def test_live_llm_labels_stay_inside_the_daily_budget(tmp_path, world, monkeypatch):
    monkeypatch.setenv("GITHUB_TOKEN", "tok")
    ctx = _two_days(tmp_path, world, mode="shadow")
    ctx.cfg["events"]["llm"].update({"enabled": True, "max_requests_per_day": 3, "min_interval_s": 0.0,
                                     "token_env": "GITHUB_TOKEN"})          # a hosted route's token header
    seen = []

    def post(url, json=None, timeout=None, headers=None):
        seen.append(headers)
        return _Resp(json_mod.dumps({"category": "legal", "direction": -1, "confidence": 0.7, "proposal": "veto"}))
    ctx.llm_post = post
    syms = MB.universe(ctx.cfg)[:5]
    for i, now in enumerate(("2026-12-01T15:00:00Z", "2026-12-01T16:00:00Z")):
        ctx.store.append("alpaca_news", pd.DataFrame([{"id": f"{i}{s}", "created_at": now, "headline": f"{s} sued",
                                                       "symbols": s, "url": "u", "source": "b"} for s in syms]),
                         ["id"], pd.Timestamp(now))
        ctx.now = pd.Timestamp(now) + pd.Timedelta(minutes=5)
        MB.run_monitor(ctx)
    assert len(seen) == 3 and seen[0] == {"Authorization": "Bearer tok"}  # 3 a day, across runs
    f = ctx.memory.get("flags")
    assert (f["extractor"] == f"llm:{EV['llm']['model']}").sum() == 3 and (f["extractor"] == "rule").sum() == 10


# ---------------------------------------------------------------------------
# outcomes, trust, limits, memory


def _panel():
    days = pd.bdate_range("2026-01-05", periods=60)
    rng = np.random.default_rng(3)
    O = pd.DataFrame({"SPY": 100 * np.exp(np.cumsum(rng.normal(0, 0.01, 60))),
                      "AAA": 50 * np.exp(np.cumsum(rng.normal(0, 0.02, 60)))}, index=days)
    return days, O, pd.DataFrame(5e-4, index=days, columns=O.columns)


def test_outcomes_enter_at_the_first_open_after_availability():
    days, O, CP = _panel()
    d = days[10]
    fl = pd.DataFrame({"flag_id": ["pre", "post", "zero"], "symbol": "AAA", "direction": [-1, -1, 0],
                       "available_at": [f"{d:%Y-%m-%d}T14:29:00Z", f"{d:%Y-%m-%d}T14:31:00Z",
                                        f"{d:%Y-%m-%d}T12:00:00Z"]})          # 09:29 / 09:31 ET (EST)
    o = EF.forward(fl, O, CP, "SPY", {"1d": 1, "5d": 5}).set_index(["flag_id", "horizon"])
    assert o.loc[("pre", "1d"), "entry"] == f"{days[10]:%Y-%m-%d}"     # before the open -> that open
    assert o.loc[("post", "1d"), "entry"] == f"{days[11]:%Y-%m-%d}"    # after the open -> the next one
    r = O["AAA"].iloc[15] / O["AAA"].iloc[10] - 1 - (O["SPY"].iloc[15] / O["SPY"].iloc[10] - 1)
    assert o.loc[("pre", "5d"), "gain"] == pytest.approx(-r - 2 * (5e-4 + 5e-4))
    assert "zero" not in o.index.get_level_values(0)                     # direction 0: logged, never scored
    late = EF.forward(fl, O, CP, "SPY", {"5d": 5}, last=days[14])
    assert late.empty                                                    # no label before its exit open


def _weekly(gain: float, sd: float, n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    wk = pd.date_range("2024-01-01", periods=n, freq="W-MON")
    return pd.DataFrame({("rule", "x"): gain + rng.normal(0, sd, n)}, index=wk)


def test_trust_is_zero_without_a_proven_edge():
    assert EF.trust_from_weekly(_weekly(0.0, 0.01, 104, 1), EV)["trust"].iloc[0] == 0.0          # noise
    assert EF.trust_from_weekly(_weekly(-0.004, 0.01, 104, 1), EV)["trust"].iloc[0] == 0.0       # acting loses
    assert EF.trust_from_weekly(_weekly(0.01, 0.01, 20, 1), EV)["trust"].iloc[0] == 0.0          # < min_weeks
    assert EF.trust_from_weekly(_weekly(0.01, 0.01, 104, 1), EV)["trust"].iloc[0] == 1.0         # t >> 3
    flags = pd.DataFrame({"flag_id": ["a", "b"], "extractor": "rule", "category": "legal", "direction": [-1, 1]})
    oc = pd.DataFrame({"flag_id": ["a", "b"], "horizon": "5d", "exit": "2026-11-30", "gain": [0.02, 0.5]})
    G = EF.weekly_gains(oc, flags, "5d")
    assert G[("rule", "legal")].iloc[0] == 0.02                          # positive flags never feed trust
    assert EF.decide({"direction": -1, "proposal": "trim", "category": "legal", "extractor": "rule"}, 0.0, EV)[0] == "none"
    assert EF.decide({"direction": -1, "proposal": "trim", "category": "legal", "extractor": "rule"}, 1.0, EV)[:2] == ("trim", 0.5)
    assert EF.decide({"direction": -1, "proposal": "trim", "category": "legal", "extractor": "rule"}, 0.05, EV)[0] == "veto"
    assert EF.decide({"direction": 1, "proposal": "trim", "category": "legal", "extractor": "rule"}, 1.0, EV)[0] == "none"


def test_hard_limits_cap_actions_turnover_and_never_short():
    w = {s: 0.01 for s in "ABCD"}
    acts = [{"sym": s, "frac": f} for s, f in (("A", 1.7), ("B", 0.5), ("C", 0.5), ("D", 0.5))]
    kept, refused = EF.limit(acts, w, EV, room=3, used_turnover=0.0)
    assert kept[0]["frac"] == 1.0                                        # never more than held: no shorting
    assert [a["sym"] for a in kept] == ["A", "B", "C"]
    assert [(r["sym"], r["why"]) for r in refused] == [("D", "daily action cap")]
    kept, refused = EF.limit([{"sym": "A", "frac": 0.5}], {"A": 0.04}, EV, room=3, used_turnover=0.04)
    assert not kept and "turnover cap" in refused[0]["why"]               # 0.04 + 0.02 > 5% of the book
    caps = EF.name_caps({"BIG": 0.2, "SPY": 0.7, "OK": 0.05}, {"SPY"}, EV)
    assert [c["sym"] for c in caps] == ["BIG"] and caps[0]["frac"] == pytest.approx(0.5)


def test_memory_fails_loudly_when_rows_go_missing(tmp_path):
    mem = MEM.Memory(W.Store(tmp_path / "memory"))
    now = pd.Timestamp("2026-12-01T15:00:00Z")
    fl = pd.DataFrame([{c: "x" for c in EF.FLAG_COLS} | {"flag_id": "f1"}])
    assert mem.add("flags", fl, now) == 1 and mem.add("flags", fl, now) == 0     # idempotent
    rows = mem.counts()
    mem.verify(rows)
    (tmp_path / "memory" / "flags.csv").unlink()
    with pytest.raises(RuntimeError, match="memory is missing rows"):
        mem.verify(rows)


def test_live_items_use_the_later_of_publication_and_first_sight(tmp_path):
    s = W.Store(tmp_path)
    s.append("alpaca_news", pd.DataFrame([{"id": "1", "created_at": "2026-12-01T13:00:00Z", "headline": "AAA sued",
                                           "symbols": "AAA ZZZ", "url": "u", "source": "b"}]), ["id"],
             pd.Timestamp("2026-12-01T15:30:00Z"))
    news, _, _ = EF.live_items(s, pd.Timestamp("2026-12-01T00:00:00Z"), pd.Timestamp("2026-12-01T16:00:00Z"), {"AAA"})
    assert news["available_at"].tolist() == ["2026-12-01T15:30:00Z"] and news["symbol"].tolist() == ["AAA"]
    early, _, _ = EF.live_items(s, pd.Timestamp("2026-12-01T00:00:00Z"), pd.Timestamp("2026-12-01T15:00:00Z"), {"AAA"})
    assert early.empty                                                   # not seen yet -> not there


# ---------------------------------------------------------------------------
# the bot: off / shadow / act


@pytest.fixture(scope="module")
def world():
    syms = MB.universe(TM.CFG)[:30] + TM.CFG["etf_universe"] + [TM.CFG["cash_symbol"]]
    return MB.synthetic_bars(sorted(set(syms)), pd.Timestamp("2026-12-31"))


def _two_days(tmp, world, mode="off", broker=None):
    ctx = TM.make_ctx(tmp, world, "2026-11-27T22:30:00Z", broker=broker)
    ctx.cfg["events"]["mode"] = mode
    MB.run_daily(ctx)
    ctx.now = pd.Timestamp("2026-11-30T22:30:00Z")
    if broker is not None:
        broker.now = ctx.now
    MB.run_daily(ctx)
    return ctx


def _held(ctx) -> list[str]:
    st = ctx.ledger.state
    etfs = set(TM.CFG["etf_universe"]) | {"BIL"}
    return sorted({s for b in st["books"].values() for s in b["held"] if s not in etfs})


def test_mode_off_runs_nothing_new(tmp_path, world):
    ctx = _two_days(tmp_path, world)
    ctx.now = pd.Timestamp("2026-12-01T16:00:00Z")
    MB.run_monitor(ctx)
    assert not (ctx.ledger.root / "memory").exists() and "events" not in ctx.ledger.state
    assert not (ctx.ledger.root / "event_trust.csv").exists()


def test_shadow_records_flags_outcomes_and_trust_but_never_trades(tmp_path, world):
    ctx = TM.make_ctx(tmp_path, world, "2026-11-20T22:30:00Z")
    ctx.cfg["events"]["mode"] = "shadow"
    MB.run_daily(ctx)
    sym = MB.universe(ctx.cfg)[0]
    ctx.store.append("alpaca_news", pd.DataFrame([{"id": "n1", "created_at": "2026-11-23T13:00:00Z",
                                                   "headline": f"{sym} hit by fraud lawsuit", "symbols": sym,
                                                   "url": "https://x/n1", "source": "b"}]), ["id"],
                     pd.Timestamp("2026-11-23T13:05:00Z"))
    for now in ("2026-11-23T22:30:00Z", "2026-11-30T22:30:00Z", "2026-12-02T22:30:00Z"):
        ctx.now = pd.Timestamp(now)
        rec = MB.run_daily(ctx)
    mem = ctx.memory
    f = mem.get("flags")
    assert f["symbol"].tolist() == [sym] and f["available_at"].iloc[0] == "2026-11-23T13:05:00Z"
    o = mem.get("outcomes").set_index("horizon")
    assert o.loc["1d", "entry"] == "2026-11-23" and o.loc["5d", "exit"] == "2026-11-30"   # 08:05 ET -> that open
    assert rec["event_flags"]["mode"] == "shadow" and (ctx.ledger.root / "event_trust.csv").exists()
    assert not mem.get("actions").shape[0]                                # shadow never decides or trades
    assert not ctx.ledger.table("trades")["reason"].str.startswith("monitor").any()
    assert ctx.ledger.state["memory"]["rows"]["flags"] == 1
    (ctx.ledger.root / "memory" / "outcomes.csv").unlink()                # a lost memory table ...
    ctx.now = pd.Timestamp("2026-12-03T22:30:00Z")
    with pytest.raises(RuntimeError, match="memory is missing rows"):   # ... stops the next run
        MB.run_daily(ctx)


def test_act_trims_trusted_flags_through_the_idempotent_monitor_path(tmp_path, world):
    fb = TM.fake_broker("2026-11-27T22:30:00Z")
    ctx = _two_days(tmp_path, world, broker=fb)
    held = _held(ctx)
    sym, other = held[0], held[1]
    st = ctx.ledger.state
    st["events"] = {"trust": [{"extractor": "rule", "category": "legal", "trust": 1.0}]}
    ctx.ledger.save(st)
    seen = pd.Timestamp("2026-12-01T15:05:00Z")
    ctx.store.append("alpaca_news", pd.DataFrame([
        {"id": "n1", "created_at": "2026-12-01T15:00:00Z", "headline": f"{sym} faces SEC fraud investigation, lawsuit",
         "symbols": sym, "url": "https://x/n1", "source": "b"},
        {"id": "n2", "created_at": "2026-12-01T15:00:00Z", "headline": f"{other} files for bankruptcy",
         "symbols": other, "url": "https://x/n2", "source": "b"}]), ["id"], seen)
    ctx.cfg["events"]["mode"] = "act"
    ctx.now = fb.now = pd.Timestamp("2026-12-01T16:00:00Z")
    fb.clock_ret = {"is_open": True}
    fb.pos = {sym: {"qty": 10.0, "market_value": 1000.0, "avg_entry_price": 100.0}}
    n0 = len(fb.orders)
    q0 = {n: b["held"].get(sym, 0.0) for n, b in ctx.ledger.state["books"].items()}
    spy0 = {n: b["held"].get("SPY", 0.0) for n, b in ctx.ledger.state["books"].items()}
    out = MB.run_monitor(ctx)
    ev = [e for e in out["events"] if e["rule"] == "event"]
    assert [(e["sym"], e["action"], e["frac"]) for e in ev if e["action"] == "trim"] == [(sym, "trim", 0.5)]
    st = ctx.ledger.state
    for n, q in q0.items():
        if q:
            assert st["books"][n]["held"].get(sym, 0.0) == pytest.approx(q * 0.5)
            assert st["books"][n]["held"]["SPY"] > spy0[n]                # stayed invested: proceeds bought the core
    new = fb.orders[n0:]
    assert [(o["sym"], o["side"], o["client_order_id"]) for o in new] == [(sym, "sell", f"qm-20261201-{sym}-event")]
    assert new[0]["qty"] == pytest.approx(5.0)
    acts = ctx.memory.get("actions").set_index("symbol")
    assert acts.loc[sym, "applied"] == "True" and acts.loc[other, "action"] == "none"   # distress: untrusted
    assert st["events"]["turnover"]["used"] > 0
    again = MB.run_monitor(ctx)                                          # same session: nothing twice
    assert not [e for e in again["events"] if e["rule"] == "event" and e["action"] != "flag"]
    assert len(fb.orders) == n0 + 1


def test_act_respects_the_turnover_cap(tmp_path, world):
    ctx = _two_days(tmp_path, world)
    sym = _held(ctx)[0]
    st = ctx.ledger.state
    st["events"] = {"trust": [{"extractor": "rule", "category": "legal", "trust": 1.0}],
                    "turnover": {"session": "2026-12-01", "used": 0.05}}
    ctx.ledger.save(st)
    ctx.store.append("press", pd.DataFrame([{"link": "https://x/p1", "title": f"{sym} sued over fraud",
                                             "published": "2026-12-01T15:00:00Z", "tickers": sym, "sentiment": -1.0}]),
                     ["link"], pd.Timestamp("2026-12-01T15:05:00Z"))
    ctx.cfg["events"]["mode"] = "act"
    ctx.now = pd.Timestamp("2026-12-01T16:00:00Z")
    out = MB.run_monitor(ctx)
    ev = [e for e in out["events"] if e["sym"] == sym and e["rule"] == "event"]
    assert ev and all(e["action"] == "flag" for e in ev) and "turnover cap" in ev[0]["reason"]


def test_scorecard_shows_the_event_section(tmp_path):
    mem = MEM.Memory(W.Store(tmp_path / "meta" / "memory"))
    now = pd.Timestamp("2026-12-01T22:00:00Z")
    fl = pd.DataFrame([{"flag_id": f"f{i}", "item_id": f"alpaca:{i // 2}:AAA", "source": "news", "symbol": "AAA",
                        "available_at": "2026-12-01T14:00:00Z", "category": "legal", "direction": -1,
                        "confidence": 1.0, "proposal": "trim", "extractor": "rule" if i % 2 == 0 else "llm:m",
                        "url": "u", "text": "t"} for i in range(4)])
    mem.add("flags", fl, now)
    mem.add("outcomes", pd.DataFrame([{"flag_id": f"f{i}", "horizon": "5d", "entry": "2026-12-02", "exit": "2026-12-09",
                                       "r_sym": -0.05, "r_spy": 0.0, "excess": -0.05, "cost": 0.001, "gain": 0.049}
                                      for i in range(4)]), now)
    mem.add("actions", pd.DataFrame([{"flag_id": "f0", "session": "2026-12-01", "time": str(now), "symbol": "AAA",
                                      "category": "legal", "extractor": "rule", "trust": 1.0, "action": "trim",
                                      "frac": 0.5, "applied": True, "reason": "legal flag"}]), now)
    txt = MD.build(tmp_path / "meta", tmp_path / "site", tmp_path / "noreplay", tmp_path / "nop16").read_text()
    for s in ("Event flags (filings, insider trades, news)", "UNVALIDATED", "Acted on", "Scoreboard",
              "LLM on vs LLM off", "same category 100%"):
        assert s in txt
    off = MD.build(tmp_path / "empty", tmp_path / "site2", tmp_path / "noreplay", tmp_path / "nop16").read_text()
    assert "Event flags are <b>off</b>" in off


def test_defaults_and_workflows_keep_live_behaviour_and_keys_safe():
    raw = yaml.safe_load((REPO / "configs" / "meta_events.yaml").read_text())
    assert raw["mode"] == "off" and raw["llm"]["enabled"] is False and raw["extractor"] == "rule"
    assert MB.load_cfg()["_sha256"].startswith("1feb7bca")              # the phase-15 config is untouched
    wf = (REPO / ".github" / "workflows" / "phase16.yml").read_text()
    for k in ("ALPACA_META_KEY", "ALPACA_META_SECRET", "NOTION_TOKEN", "ALPACA_QV50"):
        assert k not in wf
    assert "repository_dispatch" not in wf and "schedule" not in wf
    mb = yaml.safe_load((REPO / ".github" / "workflows" / "meta_bot.yml").read_text())
    steps = mb["jobs"]["tick"]["steps"]
    llm = [s for s in steps if "llm_server.sh" in str(s.get("run", ""))]
    assert llm and all(s.get("if") == "steps.llm.outputs.on == '1'" for s in llm)
    assert "tests/test_phase16.py" in str(mb["jobs"]["mock_day"]["steps"])
    text = (REPO / "scripts" / "meta_bot.py").read_text()
    assert text.count("AB.PaperClient(") == 1 and text.count("buy_notional(") == 1   # flags add no order path


# ---------------------------------------------------------------------------
# probe (offline: every source unreachable, GitHub Models answers "gone")


def test_probe_records_every_source_without_crashing(tmp_path, monkeypatch):
    for k in ("ALPACA_API_KEY", "ALPACA_API_SECRET", "ALPACA_SECRET_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("GITHUB_TOKEN", "t")
    cfg = MB.load_cfg()

    class Gone:                                                          # what the retired endpoint really answers
        ok, status_code, text, headers = True, 200, "OK\r\n", {"content-type": "text/plain"}
    res = P16.cmd_probe(cfg, tmp_path, W.Fetcher(cfg["web"], offline={}), post=lambda *a, **k: Gone())
    assert json.loads((tmp_path / "probe.json").read_text())["stage"] == "phase16_probe"
    assert {"sec_daily_index", "alpaca_news", "fred_release_calendar_page", "bls_release_schedule_page"} <= set(res["sources"])
    assert "skipped" in res["sources"]["alpaca_news"]
    assert res["llm"]["github_models"]["ok"] is False and res["llm"]["github_models"]["status"] == 200
    assert res["llm"]["local_llama_cpp_labels"] == {"ok": False, "note": "no news to label",
                                                    "seconds": res["llm"]["local_llama_cpp_labels"]["seconds"]}


# ---------------------------------------------------------------------------
# the once-only backtest, end to end on a synthetic dump


@pytest.fixture(scope="module")
def p16world(tmp_path_factory):
    import phase14_us as P14
    from test_phase14_e2e import build_world
    t = tmp_path_factory.mktemp("p16")
    w = build_world(t)
    spec14 = w["spec"]
    (t / "spec14.yaml").write_text(yaml.safe_dump(spec14))
    core = P14.build_core(spec14, "main")
    days, op = core["days"], core["open"]
    spy_o = core["sfeed"]["bars"]["open"]["open"].unstack("instrument")["SPY"].reindex(days)
    fwd = (op.shift(-5) / op - 1).sub(spy_o.shift(-5) / spy_o - 1, axis=0)
    rng = np.random.default_rng(16)
    rows = []
    worst = fwd.stack()
    worst = worst[worst < worst.quantile(0.03)]                          # a planted, real distress signal
    for (d, s) in worst.index:
        rows.append({"article_id": f"d{d:%Y%m%d}{s}", "published_at": pd.Timestamp(f"{d:%Y-%m-%d} 08:00", tz=P16.ET)
                     .tz_convert("UTC"), "headline": f"{s} files for bankruptcy protection", "symbol": s})
    for i in range(1500):                                                # noise: legal + positive headlines
        d, s = days[rng.integers(5, len(days) - 6)], f"S{rng.integers(0, 24):02d}"
        h = f"{s} hit by lawsuit" if i % 2 else f"{s} beats estimates"
        rows.append({"article_id": f"n{i}", "published_at": pd.Timestamp(f"{d:%Y-%m-%d} 12:00", tz="UTC"),
                     "headline": h, "symbol": s})
    pd.DataFrame(rows).to_parquet(t / "news.parquet")
    pd.DataFrame([{"accession": f"f4-{i}", "symbol": f"S{i % 24:02d}", "issuer_cik": 1000 + i % 24,
                   "filing_date": f"{days[30 + i]:%Y-%m-%d}", "code": "S" if i % 3 else "P", "shares": 1e5,
                   "price": 50.0, "role": "Officer"} for i in range(300)]).to_parquet(t / "insider.parquet")
    mcfg = MB.load_cfg()
    spec = P16.load_spec()
    spec.update({"spec14": str(t / "spec14.yaml"), "news": str(t / "news.parquet"), "insider": str(t / "insider.parquet"),
                 "replay_daily": str(t / "replay_daily.csv"), "replay_weights": str(t / "replay_weights.csv"),
                 "flags_from": "2016-01-01", "window": ["2017-01-03", "2018-12-31"]})
    lines = "observation_date,X\n" + "".join(f"{d:%Y-%m-%d},{v:.3f}\n" for d, v in
                                             zip(pd.bdate_range("2015-01-01", "2018-12-31"), rng.normal(1, 1, 1043)))
    fx = W.Fetcher(mcfg["web"], offline={f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={s}": lines
                                         for s in ("T10Y3M", "BAA10Y", "VIXCLS")})
    p = P16.prepare(spec, mcfg)
    cache = {"p": p}
    eps = {y: d for y, d in P16.P10.dev_episodes(days, 2017).items()}
    names = [e["name"] for e in mcfg["experts"] if e["kind"] != "llm"]
    R = pd.DataFrame(rng.normal(3e-4, 0.01, (len(days), len(names))), index=days, columns=names)
    for k in p["tg"]:
        R[k] = P16.run_held(p["spec14"], core, p["tg"][k], eps)["daily"]
    R = R.loc["2017-01-03":]
    res = MT.run(R, mcfg, P16.meta_states(mcfg, fx, R.index), mcfg["core_symbol"])
    pd.DataFrame({"META": res["daily"], **{f"x_{k}": R[k] for k in names}}).to_csv(t / "replay_daily.csv")
    pd.DataFrame({d: x["applied"] for d, x in res["log"].items()}).T.to_csv(t / "replay_weights.csv")
    log = w["log"]
    spec["prior_trials"] = max(int(json.loads(x).get("n_trials") or 0) for x in log.read_text().splitlines() if x)
    return {"spec": spec, "mcfg": mcfg, "fx": fx, "log": log, "t": t, "cache": cache}


def test_backtest_end_to_end_on_synthetic_data(p16world, monkeypatch, tmp_path):
    w = p16world
    monkeypatch.setattr(P12, "LOG_PATH", w["log"])
    monkeypatch.setattr(P16, "prepare", lambda spec, mcfg: w["cache"]["p"])      # built once in the fixture
    chk = P16.cmd_check(w["spec"], w["mcfg"], tmp_path)
    assert chk["coverage"]["flags_by_category_direction"]["distress -1"] > 0
    assert "event_study" not in json.dumps(chk) and "gain" not in json.dumps(chk)   # check sees no returns
    n0 = len(w["log"].read_text().splitlines())
    out = P16.cmd_dev(w["spec"], w["mcfg"], tmp_path, w["fx"], w["log"])
    assert max(out["reproduction"]["sub_books"].values()) <= 1e-6 and out["reproduction"]["meta_max_abs_daily"] < 1e-12
    assert out["n_trials"] == w["spec"]["prior_trials"] + 35
    assert len(w["log"].read_text().splitlines()) == n0 + 4 + 11
    assert {"SPY", "META", "META_OVL_LEARN", "META_OVL_ALWAYS", "QV50p_OVL_LEARN", "META_OVL_LEARN_2x"} <= set(out["window_metrics"])
    assert out["trust"]["distress"]["weeks_trusted_in_window"] > 0         # the planted signal earns trust ...
    assert out["trust"]["legal"]["weeks_trusted_in_window"] == 0           # ... noise does not
    assert out["event_study"]["distress|negative|5d"]["mean"] > 0
    a = out["actions"]
    assert a["ALWAYS"]["trims"] >= a["LEARN"]["trims"] > 0
    D = pd.read_csv(tmp_path / "dev_daily.csv", index_col=0)
    assert (D["META_OVL_LEARN"] != D["META"]).any() and (D["META_OVL_LEARN_2x"] != D["META_OVL_LEARN"]).any()
    assert out["verdict"].split(":")[0] in ("act", "shadow")
    with pytest.raises(SystemExit):
        P16.cmd_dev(w["spec"], w["mcfg"], tmp_path, w["fx"], w["log"])
    assert "Event study" in P16.cmd_report(tmp_path / "dev.json")


def test_overlay_book_trim_and_veto_arithmetic():
    days = pd.bdate_range("2026-01-05", periods=8)
    O = pd.DataFrame({"SPY": 100.0, "AAA": [50, 50, 40, 40, 40, 40, 40, 40]}, index=days, dtype=float)
    Cl = pd.DataFrame({"SPY": 100.0, "AAA": [50, 50, 40, 40, 40, 40, 40, 40]}, index=days, dtype=float)
    CP = pd.DataFrame(0.0, index=days, columns=O.columns)
    q = pd.DataFrame({"AAA": [0, 20, 20, 20, 20, 0, 0, 0]}, index=days, dtype=float)
    book = {"eps": {"2026": {"q": q, "eq": pd.Series(10000.0, index=days)}}}
    d, c = P16.overlay_book(book, [{"t": 0, "sym": "AAA", "kind": "trim", "frac": 0.5}], days, O, Cl, CP, "SPY", 0.02, 10)
    assert d.sum() == 0.0                                                  # nothing held at the decision: no trim
    d, c = P16.overlay_book(book, [{"t": 1, "sym": "AAA", "kind": "trim", "frac": 0.5}], days, O, Cl, CP, "SPY", 0.02, 10)
    assert d.sum() == pytest.approx(0.0)                                   # trimmed at 50 -> the drop happened at the open
    O.loc[days[2], "AAA"] = 50.0                                           # now the fall is intraday on day 2
    d, c = P16.overlay_book(book, [{"t": 1, "sym": "AAA", "kind": "trim", "frac": 0.5}], days, O, Cl, CP, "SPY", 0.02, 10)
    assert d.iloc[2] == pytest.approx(10 * (50 - 40) / 10000)              # 10 shares fewer, SPY flat
    assert d.iloc[3:].sum() == pytest.approx(0.0) and c.sum() == 0.0
    CP[:] = 1e-3
    d2, c2 = P16.overlay_book(book, [{"t": 1, "sym": "AAA", "kind": "trim", "frac": 0.5}], days, O, Cl, CP, "SPY", 0.02, 10)
    assert c2.sum() > 0 and d2.sum() == pytest.approx(d.sum() - c2.sum())  # both legs, in and out, are charged
    q2 = pd.DataFrame({"AAA": [0, 0, 20, 20, 20, 20, 20, 20]}, index=days, dtype=float)
    book2 = {"eps": {"2026": {"q": q2, "eq": pd.Series(10000.0, index=days)}}}
    d3, _ = P16.overlay_book(book2, [{"t": 1, "sym": "AAA", "kind": "veto", "frac": 0.0}], days, O, Cl, CP * 0, "SPY",
                             0.02, 3)
    assert d3.iloc[2] == pytest.approx(20 * (40 - 50) / 10000 * -1)        # the vetoed buy missed the intraday fall
