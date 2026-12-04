#!/usr/bin/env python3
"""Phase-15 META bot — many experts, one online meta-learner, paper only.

    uv run python scripts/meta_bot.py tick       # what the schedule runs: monitor in session, daily otherwise
    uv run python scripts/meta_bot.py daily      # fills at the open, marks at the close, next decision
    uv run python scripts/meta_bot.py monitor    # intraday risk rules on the META book
    uv run python scripts/meta_bot.py collect    # full web-data pass (SEC, FRED, GDELT, RSS, Wikipedia)
    uv run python scripts/meta_bot.py replay     # the ONE walk-forward replay 2019-2026 (Actions only)
    add --dry-run for a synthetic offline day (fake market, broker and journal; no keys, no network)

Each trading day (configs/meta_bot.yaml has every rule, predeclared):
  1. every expert sub-book fills the orders it decided at the last close
     at THIS session's official open (Alpaca SIP daily bar), paying the
     liquidity-bucket cost, then marks to the close -> one after-cost
     daily return per expert (results/meta/expert_returns.csv);
  2. after the close (or before the next open) each expert builds its next
     target book from data known at that close;
  3. the meta-learner (quant_research.meta.run) re-splits the META book on
     the first decision of each week, from realised returns only, with
     the regime and drawdown-brake rules;
  4. the net META weights go to the separate Alpaca paper account ONLY if
     ALPACA_META_KEY / ALPACA_META_SECRET are set (queued for the next
     open, idempotent per target session); otherwise it is shadow only.
Decisions are keyed on the decision close: one decision per close, made
only while the next session has not opened, so a missed run skips a
decision instead of trading twice.

State lives in results/meta/ and data/web/ (the workflow syncs both with
the `meta-state` branch). Nothing here touches the B50/QV50 accounts or
secrets; their configs are read only (the QV50p/B50p experts).
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import paper_trade as PT

from quant_research import alpaca_bot as AB
from quant_research import daytrade as DT
from quant_research import eventflags as EF
from quant_research import experts as EX
from quant_research import live as LV
from quant_research import memory as MEM
from quant_research import meta as MT
from quant_research import micro as MC
from quant_research import monitor as MON
from quant_research import multiasset as MA
from quant_research import notion_journal as NJ
from quant_research import pit
from quant_research import proposer as PR
from quant_research import trendcore as TC
from quant_research import webdata as W

CFG_PATH = REPO / "configs" / "meta_bot.yaml"
EVENTS_PATH = REPO / "configs" / "meta_events.yaml"
SERVICES_PATH = REPO / "configs" / "meta_services.yaml"
STATE_DIR = REPO / "results" / "meta"
WEB_DIR = REPO / "data" / "web"
P15 = REPO / "results" / "phase15"
ET = "America/New_York"
SNAP_URL = "https://data.alpaca.markets/v2/stocks/snapshots"


def log(msg: str) -> None:
    print(f"[meta {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_cfg(path: Path = CFG_PATH) -> dict:
    raw = Path(path).read_bytes()
    cfg = yaml.safe_load(raw)
    cfg["_sha256"] = hashlib.sha256(raw).hexdigest()
    assert cfg["validated"] is False and cfg["live_trading"] is False, "META is paper only"
    ev = EVENTS_PATH.read_bytes()
    cfg["events"] = {**yaml.safe_load(ev), "_sha256": hashlib.sha256(ev).hexdigest()}
    assert cfg["events"]["mode"] in ("off", "shadow", "act"), "configs/meta_events.yaml mode: off | shadow | act"
    sv = SERVICES_PATH.read_bytes()
    cfg["services"] = {**yaml.safe_load(sv), "_sha256": hashlib.sha256(sv).hexdigest()}
    return cfg


def et(ts: pd.Timestamp) -> pd.Timestamp:
    ts = pd.Timestamp(ts)
    return (ts if ts.tzinfo else ts.tz_localize("UTC")).tz_convert(ET)


def close_utc(day: pd.Timestamp) -> pd.Timestamp:
    """16:00 ET of `day`, in UTC — what the decision close may know."""
    return pd.Timestamp(f"{pd.Timestamp(day):%Y-%m-%d} 16:00").tz_localize(ET).tz_convert("UTC")


def session_closed(day: pd.Timestamp, now: pd.Timestamp, delay_min: int) -> bool:
    n = et(now)
    return n.tz_localize(None).normalize() > day or n.hour * 60 + n.minute >= 16 * 60 + delay_min


# ---------------------------------------------------------------------------
# ledger: results/meta/


class Ledger:
    def __init__(self, root: Path = STATE_DIR):
        self.root = Path(root)

    def _p(self, name: str) -> Path:
        return self.root / name

    @property
    def state(self) -> dict:
        p = self._p("state.json")
        return json.loads(p.read_text()) if p.exists() else {}

    def save(self, st: dict) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        self._p("state.json").write_text(json.dumps(st, indent=1, default=str, sort_keys=True))

    def table(self, name: str) -> pd.DataFrame:
        p = self._p(f"{name}.csv")
        return pd.read_csv(p) if p.exists() and p.stat().st_size else pd.DataFrame()

    def add(self, name: str, rows: list[dict]) -> None:
        if not rows:
            return
        self.root.mkdir(parents=True, exist_ok=True)
        pd.concat([self.table(name), pd.DataFrame(rows)], ignore_index=True).to_csv(self._p(f"{name}.csv"), index=False)

    def write(self, name: str, df: pd.DataFrame) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        df.to_csv(self._p(f"{name}.csv"))

    def returns(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        r = self.table("expert_returns")
        if r.empty:
            return pd.DataFrame(), pd.DataFrame()
        r["date"] = pd.to_datetime(r["date"])
        R = r.pivot_table(index="date", columns="expert", values="ret").sort_index()
        Cc = r.pivot_table(index="date", columns="expert", values="cost").sort_index()
        return R, Cc


# ---------------------------------------------------------------------------
# market data


def bars_live(key: str, secret: str, cfg: dict):
    def fetch(symbols: list[str], start: pd.Timestamp, now: pd.Timestamp) -> dict:
        end = pd.Timestamp(now).tz_convert("UTC") - pd.Timedelta(minutes=cfg["bars"]["delay_min"])
        return LV.alpaca_ohlcv(key, secret, sorted(set(symbols)), start, end, feed=cfg["bars"]["feed"])
    return fetch


def quotes_live(key: str, secret: str):
    """Latest IEX trade per symbol (free real-time feed) for the monitor."""
    def fetch(symbols: list[str]) -> dict:
        out = {}
        hdr = {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}
        for i in range(0, len(symbols), 100):
            r = requests.get(SNAP_URL, headers=hdr, timeout=30,
                             params={"symbols": ",".join(LV.to_alpaca(s) for s in symbols[i:i + 100]), "feed": "iex"})
            r.raise_for_status()
            for s, d in r.json().items():
                lt = d.get("latestTrade") or {}
                if lt.get("p"):
                    out[s.replace(".", "-")] = {"last": float(lt["p"]), "last_trade": pd.Timestamp(lt["t"])}
        return out
    return fetch


def universe(cfg: dict) -> list[str]:
    return [ln.strip() for ln in (REPO / cfg["universe"]).read_text().splitlines()
            if ln.strip() and not ln.startswith("#")]


def members_panel(cfg: dict, store: W.Store, days: pd.DatetimeIndex, cols: list[str]) -> pd.DataFrame:
    """S&P 500 PIT membership: the phase-11 spells, then (after the spell
    file's last change) the scraped Wikipedia constituents as first seen."""
    win = pd.read_csv(REPO / cfg["membership_csv"], parse_dates=["start", "end"])
    m = pit.member_mask(win, days, pd.Index(cols))
    last = max(win["start"].max(), win["end"].max())
    for d in days[days > last]:
        cur, seen = W.current_members(store, close_utc(d))
        if seen is not None:
            m.loc[d] = [c in cur for c in cols]
    return m


def build_market(cfg: dict, bars: dict, store: W.Store, state_dir: Path) -> EX.Market:
    close, open_, vol = bars["close"], bars["open"], bars["volume"]
    etf = set(cfg["etf_universe"]) | {cfg["cash_symbol"], cfg["core_symbol"]}
    stocks = [c for c in close.columns if c not in etf]
    sec = pd.read_csv(REPO / cfg["sector_map"]).set_index("symbol")["sector"].to_dict()
    return EX.Market(close, open_.reindex_like(close), vol.reindex_like(close),
                     members_panel(cfg, store, close.index, stocks), sec, state_dir)


# ---------------------------------------------------------------------------
# expert sub-books (virtual, next-open fills, phase 8-14 rules)


def new_book(usd: float, last_close: str | None) -> dict:
    return {"cash": usd, "held": {}, "basis": {}, "pending": None, "last_close": last_close,
            "equity": usd, "filled": None}


def capped(targets: dict, held_w: dict, cool: set[str], core: str) -> dict:
    """Cool-off: a monitored name may be held or sold but not bought back
    above its current weight; the excess goes to the core."""
    t = dict(targets)
    for s in cool & set(t):
        cut = max(0.0, t[s] - held_w.get(s, 0.0))
        t[s] -= cut
        t[core] = t.get(core, 0.0) + cut
    return {k: v for k, v in t.items() if v > 1e-12}


def book_weights(book: dict, px: dict) -> dict:
    eq = book["cash"] + sum(q * px.get(s, 0.0) for s, q in book["held"].items())
    return {s: q * px.get(s, 0.0) / eq for s, q in book["held"].items()} if eq > 0 else {}


def fill_open(name: str, book: dict, day: pd.Timestamp, opens: dict, cost: dict, cfg: dict,
              cool: set[str]) -> list[dict]:
    """Fill the pending decision at `day`'s open (weights_step, 2% band)."""
    px = {s: v for s, v in opens.items() if np.isfinite(v) and v > 0}
    eq = book["cash"] + sum(q * px.get(s, book["basis"].get(s, 0.0)) for s, q in book["held"].items())
    tg = capped(book["pending"]["targets"], book_weights(book, px), cool, cfg["core_symbol"])
    step = MC.weights_step(tg, eq, px, dict(book["held"]), cost, band=cfg["rebalance_band"],
                           min_order=cfg["account"]["min_order_usd"])
    rows = []
    for t in step["trades"]:
        rate = cost.get(t["sym"], cfg["costs"]["flat_bps"] / 1e4)
        if t["side"] == "buy":
            book["cash"] -= t["notional"]
            q0 = book["held"].get(t["sym"], 0.0)
            b0 = book["basis"].get(t["sym"], t["price"])
            book["basis"][t["sym"]] = (q0 * b0 + t["qty"] * t["price"]) / (q0 + t["qty"])
        else:
            book["cash"] += t["notional"]
        rows.append({"session": f"{day:%Y-%m-%d}", "expert": name, "sym": t["sym"], "side": t["side"],
                     "qty": round(t["qty"], 9), "price": round(t["price"], 6), "open": round(px[t["sym"]], 6),
                     "notional": round(t["notional"], 4), "cost_usd": round(t["notional"] * rate, 4),
                     "book_eq": round(eq, 4), "reason": f"shadow fill at the {day:%Y-%m-%d} open (decided {book['pending']['decision']})"})
    book["held"] = {s: q for s, q in step["held"].items() if q > 1e-9}
    book["basis"] = {s: b for s, b in book["basis"].items() if s in book["held"]}
    book["pending"], book["filled"] = None, f"{day:%Y-%m-%d}"
    book["day_cost"] = book.get("day_cost", 0.0) + sum(r["cost_usd"] for r in rows)
    return rows


def mark_close(name: str, book: dict, day: pd.Timestamp, mkt: EX.Market, cfg: dict) -> tuple[dict, list[dict]]:
    """Close mark (+ delist liquidation: a held name with no bar for 5
    sessions is sold at its last close, as the simulator does)."""
    rows, closes = [], mkt.close.loc[:day]
    for s in list(book["held"]):
        ser = closes[s].dropna() if s in closes.columns else pd.Series(dtype=float)
        if ser.empty or (closes.index[-1] - ser.index[-1]).days > 7:
            px = float(ser.iloc[-1]) if len(ser) else book["basis"].get(s, 0.0)
            q = book["held"].pop(s)
            book["basis"].pop(s, None)
            rate = (20.0 + cfg["costs"]["flat_bps"]) / 1e4
            book["cash"] += q * px * (1 - rate)
            book["day_cost"] = book.get("day_cost", 0.0) + q * px * rate
            rows.append({"session": f"{day:%Y-%m-%d}", "expert": name, "sym": s, "side": "sell", "qty": q,
                         "price": px * (1 - rate), "open": px, "notional": q * px * (1 - rate),
                         "cost_usd": q * px * rate, "book_eq": book["equity"], "reason": "no bars for a week (delisted?) — sold at last close"})
    last = closes.ffill().iloc[-1]
    eq = book["cash"] + sum(q * float(last.get(s, np.nan)) if np.isfinite(last.get(s, np.nan)) else 0.0
                            for s, q in book["held"].items())
    ret = {"date": f"{day:%Y-%m-%d}", "expert": name, "ret": eq / book["equity"] - 1,
           "cost": book.get("day_cost", 0.0) / book["equity"], "equity": round(eq, 4)}
    book["equity"], book["last_close"], book["day_cost"] = eq, f"{day:%Y-%m-%d}", 0.0
    return ret, rows


# ---------------------------------------------------------------------------
# experts at a decision close


def experts_on(cfg: dict) -> list[dict]:
    out = []
    for e in cfg["experts"]:
        if e["kind"] == "llm":
            sc = EX.llm_scores(cfg)
            if sc is None or (pd.Timestamp.now(tz="UTC") - sc["accepted"].max()).days > cfg["llm"]["max_age_days"]:
                continue
        out.append(e)
    return out


def overlay_ic(cfg: dict, mkt: EX.Market, store: W.Store, day: pd.Timestamp) -> pd.DataFrame:
    """Weekly out-of-sample rank IC of each web feature family: the
    signal as known at each past week's first decision close (rebuilt from
    first_seen, so nothing later leaks in) vs the realised next-h-session
    open-to-open return. Only weeks whose label has ended count."""
    h = cfg["overlay"]["horizon"]
    days = mkt.close.loc[:day].index
    seen = [pd.to_datetime(store.load(t)["first_seen"], utc=True).min() for t in ("insider", "sec_8k", "press", "holders13f")
            if not store.load(t).empty]
    if not seen:
        return pd.DataFrame(columns=list(cfg["overlay"]["families"]))
    firsts = [d for i, d in enumerate(days) if (i == 0 or MT.week(d) != MT.week(days[i - 1]))
              and close_utc(d) >= min(seen)]
    rows = {}
    for d in firsts:
        i = days.get_loc(d)
        if i + 1 + h > len(days) - 1:
            continue
        fwd = mkt.open.iloc[i + 1 + h] / mkt.open.iloc[i + 1] - 1
        sig = W.family_signals(store, close_utc(d), cfg)
        rows[d] = {f: (s.rank().corr(fwd.reindex(s.index).rank()) if fwd.reindex(s.index).notna().sum() >= 20
                       else np.nan) for f, s in sig.items()}
    return pd.DataFrame.from_dict(rows, orient="index").reindex(columns=list(cfg["overlay"]["families"]))


def decide(cfg: dict, mkt: EX.Market, day: pd.Timestamp, books: dict, store: W.Store, paper_cfgs: dict) -> tuple[dict, dict]:
    """{expert: targets | None (no trade today)} and per-expert notes."""
    m, out, info = mkt.upto(day), {}, {}
    core = cfg["core_symbol"]
    for e in experts_on(cfg):
        n, k = e["name"], e["kind"]
        try:
            if k == "hold":
                out[n] = dict(e["weights"])
            elif k == "paper_book":
                pc = paper_cfgs[n]
                uni = set(universe(pc)) | {core}
                sub = EX.Market(m.close[[c for c in m.close.columns if c in uni]], m.open, m.volume, m.members,
                                m.sectors, m.state_dir)
                out[n] = paper_book(pc, sub, day)
            elif k == "etf":
                out[n] = EX.etf_book(cfg, m, day, int(e["k"]))
            elif k == "str_lt":
                out[n] = EX.str_lt(cfg, m, day, [s for s in books[n]["held"] if s != core])
                info[n] = {"beta": m.extra.get("str_lt_beta")}
            elif k == "ml":
                fam = W.family_signals(store, close_utc(day), cfg)
                ic = overlay_ic(cfg, m, store, day)
                a = MT.overlay_weights(ic.dropna(how="all"), cfg["overlay"], cfg["meta"]["halflife_weeks"])
                out[n], info[n] = EX.ml_book(cfg, m, day, out.get("QV50p"), fam, a)
                info[n]["overlay_weights"] = a.round(4).to_dict()
                info[n]["overlay_ic_last"] = ic.iloc[-1].round(4).to_dict() if len(ic) else {}
            elif k == "llm":
                sc = EX.llm_scores(cfg)
                out[n] = EX.llm_book(cfg, sc, m.close.index, set(m.members.columns[m.members.loc[day].values]), day)
        except Exception as ex:  # noqa: BLE001 — one broken expert holds its book; the rest still decide
            out[n], info[n] = None, {"error": f"{type(ex).__name__}: {ex}"[:300]}
            log(f"expert {n} failed: {info[n]['error']}")
    return out, info


def paper_book(pc: dict, mkt: EX.Market, day: pd.Timestamp) -> dict | None:
    """The paper bot's own target map (None = the bot would not trade)."""
    exposure, _, pick_day, sig, weights, _ = PT.signal_book(pc, mkt.close, day, mkt.state_dir)
    if not sig:
        return None if pc.get("require_signals") else {pc["core"]["symbol"]: 1.0}
    comp = LV.final_scores(sig, weights, pick_day)
    _, fresh = PT.price_marks(mkt.close, set(comp.index), day)
    return PT.sleeve_targets(pc, comp[comp.index.isin(fresh)], mkt.close, day, exposure)[1]


# ---------------------------------------------------------------------------
# meta book


def meta_returns(cfg: dict, R: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Expert return frame for the learner, with MIX experts derived from
    their parts' sub-books; returns (R, mix shares)."""
    R = R.copy()
    mix_sh = None
    for e in experts_on(cfg):
        if e["kind"] == "mix" and not R.empty and all(p in R.columns for p in e["parts"]):
            R[e["name"]], mix_sh = MT.mix(R[list(e["parts"])], e["parts"])
    names = [e["name"] for e in experts_on(cfg)]
    return R.reindex(columns=names), mix_sh


def regimes(cfg: dict, store: W.Store, days: pd.DatetimeIndex, now: pd.Timestamp) -> pd.DataFrame:
    return MT.regime_states(W.market_series(store, now), days, cfg["regime"]["families"])


def expand(shares: pd.Series, cfg: dict, mix_sh: pd.DataFrame | None) -> dict:
    """META shares with every MIX expert spread over its parts' books."""
    out = dict(shares)
    for e in experts_on(cfg):
        if e["kind"] == "mix" and e["name"] in out:
            w = out.pop(e["name"])
            sh = mix_sh.iloc[-1] if mix_sh is not None and len(mix_sh) else pd.Series(e["parts"])
            for p in e["parts"]:
                out[p] = out.get(p, 0.0) + w * float(sh[p])
    return out


# ---------------------------------------------------------------------------
# real META paper account (only with its own secrets)


def meta_broker(dry: bool, fake=None):
    """The ONLY trading client: built from ALPACA_META_KEY/SECRET, paper
    URL, never allow_live. No secrets -> None -> shadow mode."""
    if dry:
        return fake
    key, sec = os.environ.get("ALPACA_META_KEY", ""), os.environ.get("ALPACA_META_SECRET", "")
    if not key or not sec:
        return None
    return AB.PaperClient(key, sec, AB.PAPER_URL, allow_live=False)


def halted() -> bool:
    return os.environ.get("BOT_HALT") == "1" or os.environ.get("META_HALT") == "1"


def account_activity(broker, now: pd.Timestamp) -> str:
    """Positions or recent live orders on the META paper account — the sign
    that a book already exists even when results/meta is missing. Empty
    string means the account is clean. Read-only; an unreadable account
    counts as active (fail closed — no blind second book)."""
    try:
        pos = broker.positions() or {}
        ords = [o for o in broker.orders_since(pd.Timestamp(now) - pd.Timedelta(days=10))
                if o.get("status") not in ("canceled", "expired", "rejected")]
    except Exception as e:  # noqa: BLE001
        return f"account unreadable ({type(e).__name__}: {e})"
    bits = []
    if pos:
        bits.append("positions " + ",".join(sorted(pos)[:10]))
    if ords:
        bits.append(f"{len(ords)} live order(s) in the last 10 days")
    return "; ".join(bits)


def sync_account(ctx: "Ctx") -> None:
    """Read-only snapshot of the real META paper account into the ledger —
    positions, equity and the status of every order the bot sent (open,
    filled, canceled): the scorecard's real-book view, and the record that
    makes a lost state recoverable. Never cancels or submits anything."""
    broker = ctx.broker
    if broker is None:
        return
    try:
        pos = broker.positions() or {}
        ctx.ledger.write("account_positions", pd.DataFrame(
            [{"sym": s, "qty": p["qty"], "market_value": p.get("market_value"),
              "avg_entry_price": p.get("avg_entry_price"), "asof": str(ctx.now)} for s, p in sorted(pos.items())],
            columns=["sym", "qty", "market_value", "avg_entry_price", "asof"]))
        acct = broker.account() or {}
        eq = float(acct.get("portfolio_value") or acct.get("equity") or 0.0)
        have = ctx.ledger.table("real_equity")
        today = f"{et(ctx.now):%Y-%m-%d}"
        if eq and (have.empty or str(have["date"].iloc[-1]) != today or float(have["equity"].iloc[-1]) != eq):
            ctx.ledger.add("real_equity", [{"date": today, "equity": eq}])
        ro = ctx.ledger.table("real_orders")
        if ro.empty:
            return
        since = pd.Timestamp(sorted(ro["session"])[0]) - pd.Timedelta(days=7)   # queued orders predate their target session
        cols = ["client_order_id", "sym", "side", "notional", "qty", "tif", "status",
                "filled_qty", "filled_avg_price", "submitted_at", "filled_at"]
        rows = [{"client_order_id": o.get("client_order_id"), "sym": o.get("symbol"), "side": o.get("side"),
                 "notional": o.get("notional"), "qty": o.get("qty"), "tif": o.get("time_in_force"),
                 "status": o.get("status"), "filled_qty": o.get("filled_qty"),
                 "filled_avg_price": o.get("filled_avg_price"), "submitted_at": o.get("submitted_at"),
                 "filled_at": o.get("filled_at")}
                for o in broker.orders_since(since)
                if str(o.get("client_order_id") or "").startswith(("qr-", "qm-"))]
        ctx.ledger.write("order_status", pd.DataFrame(rows, columns=cols))
    except Exception as e:  # noqa: BLE001 — the sync is a read-only view; a hiccup must not kill the tick
        log(f"account sync failed (non-fatal): {type(e).__name__}: {e}")


def real_rebalance(cfg: dict, broker, targets: dict, prices: dict, now: pd.Timestamp, ledger: Ledger) -> dict:
    """Queue the next session's orders on the META paper account toward
    the net shadow weights. Out of session only (the shadow fills at the
    next open, so the real orders must too); one batch per target session."""
    gate = {**cfg["account"]}
    mode, target, note = PT.order_session(broker, now, gate)
    if mode != "closed":
        return {"skipped": f"{note} — META queues for the next open only"}
    if PT.orders_for_session(broker, target, strict=True):
        return {"skipped": f"orders already exist for {target.date()} — idempotent"}
    if isinstance(broker, PT.FakeBroker):
        broker.day = target          # fake order records carry the target session (as paper_trade's dry run)
    acct = broker.account()
    eq = float(acct.get("portfolio_value") or acct.get("equity") or 0.0)
    held = {s: p["qty"] for s, p in broker.positions().items()}
    step = MC.weights_step(targets, eq, prices, held, 0.0, band=cfg["account"]["real_band"],
                           min_order=cfg["account"]["min_order_usd"])
    trades, blocked = PT.pdt_guard([], step["trades"])
    broker.cancel_all()
    rows = []
    for t in [t for t in trades if t["side"] == "sell"] + [t for t in trades if t["side"] == "buy"]:
        coid = AB.client_order_id(target, t["sym"], t["side"])
        try:
            if t["side"] == "buy":
                res = broker.buy_notional(t["sym"], t["notional"], "META net weight", coid=coid, tif="day")
            else:
                res = broker.sell_qty(t["sym"], float(t["qty"]), "META net weight", coid=coid, tif=PT.queued_tif(t))
            status = "submitted" if res is not None else "skipped (< $1)"
        except AB.OrderExistsError:
            status = "already-exists"
        rows.append({"session": f"{target:%Y-%m-%d}", "sym": t["sym"], "side": t["side"],
                     "qty": round(float(t["qty"]), 9), "notional": round(float(t["notional"]), 2),
                     "client_order_id": coid, "status": status})
    ledger.add("real_orders", rows)
    ledger.add("real_equity", [{"date": f"{et(now):%Y-%m-%d}", "equity": eq}])
    return {"target_session": f"{target:%Y-%m-%d}", "orders": len(rows), "blocked": blocked, "equity": eq}


# ---------------------------------------------------------------------------
# journal (Notion, tagged META)


def journal_for(dry: bool):
    if dry:
        return PT.FakeJournal(strategy="META")
    tok = os.environ.get("NOTION_TOKEN", "")
    if not tok:
        log("NOTION_TOKEN missing — journal to results/meta/ only")
        return None
    return NJ.NotionJournal(tok, os.environ.get("NOTION_DB_ID", ""), os.environ.get("NOTION_PARENT_PAGE_ID", ""),
                            strategy="META")


def jctx(weights: dict, summary: str, equity: float, state: dict | None = None) -> dict:
    return {"weights_str": ", ".join(f"{k}:{v:.2f}" for k, v in sorted(weights.items(), key=lambda x: -x[1])),
            "regime": "calm", "strategy": "META", "validated": False, "budget_usd": equity,
            "summary": summary, "recon_state": state}


def journal_safe(fn, *a) -> None:
    try:
        fn(*a)
    except Exception as e:  # noqa: BLE001 — the ledger is the record of truth; a journal hiccup is logged
        log(f"journal write failed (non-fatal): {e}")


# ---------------------------------------------------------------------------
# daily


class Ctx:
    """Everything a run needs; tests swap the data/broker/journal fakes in."""

    def __init__(self, cfg, ledger, store, bars, quotes, broker, journal, now, state_dir):
        self.cfg, self.ledger, self.store, self.bars, self.quotes = cfg, ledger, store, bars, quotes
        self.broker, self.journal, self.now, self.state_dir = broker, journal, now, state_dir
        self.memory = MEM.Memory(W.Store(ledger.root / "memory"))
        self.llm_post = requests.post
        self.paper_cfgs = {e["name"]: yaml.safe_load((REPO / e["config"]).read_text())
                           for e in cfg["experts"] if e["kind"] == "paper_book"}

    def symbols(self, st: dict) -> list[str]:
        held = {s for b in st.get("books", {}).values() for s in b["held"]}
        return sorted(set(universe(self.cfg)) | set(self.cfg["etf_universe"])
                      | {self.cfg["cash_symbol"], self.cfg["core_symbol"]} | held)


def advance(ctx: Ctx, st: dict, mkt: EX.Market) -> dict:
    """Open fills + close marks for every session the books have not
    processed yet. Returns {"fills", "marks", "net"}."""
    cfg, now = ctx.cfg, ctx.now
    days = mkt.close.index
    cool = {s for s, until in st.get("cooloff", {}).items()}
    fills, marks, done = [], [], []
    for d in days:
        if all(b["last_close"] and pd.Timestamp(b["last_close"]) >= d for b in st["books"].values()):
            continue
        prev = days[days < d]
        cost = EX.cost_rates(mkt.close, mkt.volume, prev[-1], cfg["costs"]["flat_bps"]) if len(prev) else {}
        cool_d = {s for s in cool if pd.Timestamp(st["cooloff"][s]) >= d}
        for name, b in st["books"].items():
            if b["last_close"] and pd.Timestamp(b["last_close"]) >= d:
                continue
            if b["pending"] and pd.Timestamp(b["pending"]["decision"]) < d and b.get("filled") != f"{d:%Y-%m-%d}":
                fills += fill_open(name, b, d, mkt.open.loc[d].to_dict(), cost, cfg, cool_d)
            if session_closed(d, now, cfg["bars"]["delay_min"]):
                r, extra = mark_close(name, b, d, mkt, cfg)
                marks.append(r)
                fills += extra
        if session_closed(d, now, cfg["bars"]["delay_min"]):
            done.append(d)
    ctx.ledger.add("trades", fills)
    ctx.ledger.add("expert_returns", marks)
    net = net_fills(st, fills)
    ctx.ledger.add("net_trades", net)
    for s in [s for s, u in st.get("cooloff", {}).items() if done and pd.Timestamp(u) < done[-1]]:
        st["cooloff"].pop(s)
    return {"fills": fills, "marks": marks, "net": net, "closed": done}


def net_fills(st: dict, fills: list[dict]) -> list[dict]:
    """The META book's own trades: each expert fill scaled by the META
    dollars in that sub-book (shares decided before the fill)."""
    eff, eq = st.get("meta", {}).get("eff_next", {}), st.get("meta", {}).get("equity", 0.0)
    acc: dict[tuple, dict] = {}
    for f in fills:
        be = f["book_eq"]
        sc = eff.get(f["expert"], 0.0) * eq / be if be > 0 else 0.0
        sign = 1 if f["side"] == "buy" else -1
        k = (f["session"], f["sym"])
        a = acc.setdefault(k, {"session": f["session"], "sym": f["sym"], "qty": 0.0, "notional": 0.0,
                               "cost_usd": 0.0, "price": f["open"]})
        a["qty"] += sign * sc * f["qty"]
        a["notional"] += sign * sc * f["notional"]
        a["cost_usd"] += sc * f["cost_usd"]
    return [{**a, "side": "buy" if a["qty"] > 0 else "sell", "qty": round(abs(a["qty"]), 6),
             "notional": round(abs(a["notional"]), 2), "cost_usd": round(a["cost_usd"], 4),
             "reason": "META shadow fill at the open (net of all experts)"}
            for a in acc.values() if abs(a["notional"]) * 1.0 >= 1.0]


def net_positions(st: dict, px: dict, shares: dict) -> pd.DataFrame:
    """Net META shadow holdings: sum_e share_e * META equity / book equity * qty."""
    eq, rows = st.get("meta", {}).get("equity", 0.0), {}
    for name, b in st["books"].items():
        sc = shares.get(name, 0.0) * eq / b["equity"] if b["equity"] > 0 else 0.0
        for s, q in b["held"].items():
            r = rows.setdefault(s, {"qty": 0.0, "cost_value": 0.0})
            r["qty"] += sc * q
            r["cost_value"] += sc * q * b["basis"].get(s, px.get(s, 0.0))
    df = pd.DataFrame.from_dict(rows, orient="index", columns=["qty", "cost_value"])
    if df.empty:
        return pd.DataFrame(columns=["qty", "cost", "price", "value", "weight"])
    df["cost"] = df["cost_value"] / df["qty"].where(df["qty"] > 0)
    df["price"] = pd.Series(px).reindex(df.index)
    df["value"] = df["qty"] * df["price"]
    df["weight"] = df["value"] / eq if eq else np.nan
    return df.drop(columns="cost_value").sort_values("value", ascending=False)


def run_daily(ctx: Ctx) -> dict:
    cfg, ledger, now = ctx.cfg, ctx.ledger, ctx.now
    ledger.root.mkdir(parents=True, exist_ok=True)
    st = ledger.state
    st.setdefault("config_sha256", cfg["_sha256"])
    if st["config_sha256"] != cfg["_sha256"]:
        log("config changed since the first live day — must be a dated amendment in docs/PHASE15_ADAPTIVE_BOT.md")
        st.setdefault("amendments_seen", []).append({"at": str(now), "sha256": cfg["_sha256"]})
        st["config_sha256"] = cfg["_sha256"]
    bars = ctx.bars(ctx.symbols(st), pd.Timestamp(now).tz_convert("UTC").tz_localize(None).normalize()
                    - pd.Timedelta(days=cfg["bars"]["lookback_days"]), now)
    mkt = build_market(cfg, bars, ctx.store, ctx.state_dir)
    days = mkt.close.index
    closed = [d for d in days if session_closed(d, now, cfg["bars"]["delay_min"])]
    if not closed:
        return {"note": "no completed session in the bars"}
    C = closed[-1]
    if "books" not in st:
        if ctx.broker is not None:
            active = account_activity(ctx.broker, now)
            if active:
                raise RuntimeError(
                    f"results/meta/state.json is missing but the META paper account is active ({active}). "
                    "Refusing to start a blind second book — restore results/meta from the meta-state "
                    "branch or a meta-tick artifact first.")
        st["books"] = {e["name"]: new_book(cfg["account"]["expert_book_usd"], f"{C:%Y-%m-%d}")
                       for e in experts_on(cfg) if e["kind"] != "mix"}
        st["meta"] = {"equity": cfg["account"]["shadow_equity_usd"], "start": f"{C:%Y-%m-%d}"}
        log(f"first live day: books start flat at the {C.date()} close")
    for e in experts_on(cfg):                  # an optional expert switched on later starts flat
        if e["kind"] != "mix" and e["name"] not in st["books"]:
            st["books"][e["name"]] = new_book(cfg["account"]["expert_book_usd"], f"{C:%Y-%m-%d}")
    adv = advance(ctx, st, mkt)
    rec = {"now": str(now), "config_sha256": cfg["_sha256"], "closed_through": f"{C:%Y-%m-%d}",
           "fills": len(adv["fills"]), "marked": sorted({m["date"] for m in adv["marks"]})}
    if events_on(cfg):
        rec["event_flags"] = {"mode": cfg["events"]["mode"], "config_sha256": cfg["events"]["_sha256"],
                              **ingest_events(ctx, st), **event_outcomes(ctx, st, mkt, C)}

    # -- the meta book over every realised day (deterministic recomputation) --
    R, _ = ledger.returns()
    R, mix_sh = meta_returns(cfg, R)
    st_days = R.index if len(R) else pd.DatetimeIndex([])
    res = MT.run(R, cfg, regimes(cfg, ctx.store, st_days, close_utc(C)) if len(R) else None, cfg["core_symbol"])
    eq = cfg["account"]["shadow_equity_usd"] * float((1 + res["daily"]).prod())
    st["meta"]["equity"] = eq
    if len(R):
        md = pd.DataFrame({"ret": res["daily"], "equity": cfg["account"]["shadow_equity_usd"] * (1 + res["daily"]).cumprod(),
                           "transfer_cost": res["transfer_cost"]})
        ledger.write("meta_daily", md.rename_axis("date"))
        R.rename_axis("date").to_csv(ledger.root / "expert_returns_wide.csv")
    (ledger.root / "meta_log.json").write_text(json.dumps(res["log"], indent=1))

    # -- decision at the latest close, only while the next session has not opened
    decided = st.get("last_decision")
    px = mkt.close.ffill().loc[C].dropna().to_dict()
    if decided != f"{C:%Y-%m-%d}" and C == days[-1]:
        targets, info = decide(cfg, mkt, C, st["books"], ctx.store, ctx.paper_cfgs)
        for n, t in targets.items():
            if n in st["books"] and t is not None:
                st["books"][n]["pending"] = {"decision": f"{C:%Y-%m-%d}", "targets": {k: round(v, 8) for k, v in t.items()}}
        st["last_decision"] = f"{C:%Y-%m-%d}"
        eff = expand(res["shares"], cfg, mix_sh)
        st["meta"]["eff_next"] = {k: round(float(v), 8) for k, v in eff.items()}
        post = {}
        for n, b in st["books"].items():
            if b["pending"]:
                sim = copy.deepcopy(b)
                fill_open(n, sim, C + pd.Timedelta(days=1), px, {}, cfg, set(st.get("cooloff", {})))
                post[n] = book_weights(sim, px)
            else:
                post[n] = book_weights(b, px)
        net = MT.net_weights(eff, post)
        st["meta"]["net_next"] = {k: round(v, 6) for k, v in net.items()}
        last_upd = [k for k, v in res["log"].items() if v["update"]]
        rec.update({"decision": f"{C:%Y-%m-%d}", "expert_info": info, "shares_next": st["meta"]["eff_next"],
                    "brake": res["brake"], "weekly_update": bool(last_upd and last_upd[-1] == f"{C:%Y-%m-%d}")})
        if ctx.broker is not None and not halted():
            rec["real"] = real_rebalance(cfg, ctx.broker, net, px, now, ledger)
        elif ctx.broker is not None:
            rec["real"] = {"skipped": "BOT_HALT/META_HALT set — no orders"}
        else:
            rec["real"] = {"skipped": "no ALPACA_META_KEY/ALPACA_META_SECRET — shadow only"}
        log(f"decision at the {C.date()} close: META split {json.dumps(st['meta']['eff_next'])}")
    elif decided != f"{C:%Y-%m-%d}":
        rec["decision"] = f"skipped: the session after {C.date()} has already opened (no catch-up trades)"
    pos = net_positions(st, px, expand(res["close_shares"], cfg, mix_sh))
    ledger.write("positions", pos.rename_axis("sym"))
    rec["meta_equity"] = round(eq, 2)
    journal_daily(ctx, st, C, adv, res, eq)
    sync_account(ctx)
    if events_on(cfg):
        st.setdefault("memory", {})["rows"] = ctx.memory.counts()
    ledger.save(st)
    ledger.add("runs", [{"kind": "daily", **{k: json.dumps(v, default=str) if isinstance(v, (dict, list)) else v
                                           for k, v in rec.items()}}])
    return rec


def journal_daily(ctx: Ctx, st: dict, C: pd.Timestamp, adv: dict, res: dict, eq: float) -> None:
    j = ctx.journal
    if j is None:
        return
    sh = st["meta"].get("eff_next", {})
    nt = ctx.ledger.table("net_trades")
    recent = nt[pd.to_datetime(nt["session"]) > C - pd.Timedelta(days=7)].to_dict("records") if len(nt) else []
    for t in recent:                                   # fills from the monitor run or this run, journaled once
        if abs(t["notional"]) >= 50 and not j.trade_logged(t["sym"], t["side"], pd.Timestamp(t["session"])):
            journal_safe(j.log_trade, pd.Timestamp(t["session"]),
                         {**t, "price": t["price"], "score": None}, jctx(sh, "", eq))
    if not j.day_logged(C):
        R = res["daily"]
        spy = ctx.ledger.returns()[0].get("SPY", pd.Series(dtype=float))
        line = (f"META shadow ${eq:,.0f} | since start {(1 + R).prod() - 1:+.2%} vs SPY {(1 + spy.fillna(0)).prod() - 1:+.2%}"
                f" | brake {'ON' if res['brake'] else 'off'} | next split {json.dumps(sh)} | UNVALIDATED, paper")
        journal_safe(j.log_day_summary, C, jctx(sh, line, eq, {"date": f"{C:%Y-%m-%d}", "strategy": "META",
                                                                "equity_usd": round(eq, 2)}))
    upd = [k for k, v in res["log"].items() if v["update"]]
    if len(upd) >= 2 and upd[-1] == f"{C:%Y-%m-%d}" and not j.day_logged(C, "weights-change"):
        journal_safe(j.log_weights_change, upd[-1], res["log"][upd[-2]]["applied"], res["log"][upd[-1]]["applied"],
                     jctx(sh, "", eq))


# ---------------------------------------------------------------------------
# event flags (configs/meta_events.yaml). Nothing here runs while mode is off.


def events_on(cfg: dict) -> bool:
    return cfg["events"]["mode"] != "off"


def acting_extractor(ev: dict) -> str:
    return f"llm:{ev['llm']['model']}" if ev["extractor"] == "llm" else "rule"


def ingest_events(ctx: Ctx, st: dict) -> dict:
    """Items first seen since the last run -> flags in memory (the rule
    extractor always; the LLM labeller as well when llm.enabled). First
    checks that memory still holds every row the state recorded."""
    ev, now = ctx.cfg["events"], pd.Timestamp(ctx.now).tz_convert("UTC")
    es = st.setdefault("events", {})
    ctx.memory.verify(st.get("memory", {}).get("rows", {}))
    since = pd.Timestamp(es["cursor"]) if es.get("cursor") else \
        now - pd.Timedelta(hours=ev["sources"]["alpaca_news"]["lookback_hours"])
    news, filings, insider = EF.live_items(ctx.store, since, now, set(universe(ctx.cfg)))
    out = {"news": len(news), "filings": len(filings), "form4": int(insider["item_id"].nunique()),
           "rule_flags": ctx.memory.add("flags", EF.rule_flags(news, filings, insider, ev), now)}
    if ev["llm"]["enabled"] and len(news):
        day = f"{et(now):%Y-%m-%d}"
        used = es.get("llm_used", {}).get(day, 0)
        held = {x for b in st.get("books", {}).values() for x in b["held"]}
        lf, out["llm"] = EF.llm_flags(news, ev, ctx.llm_post, limit=ev["llm"]["max_requests_per_day"] - used,
                                      first=held, token=os.environ.get(ev["llm"]["token_env"] or "-", ""))
        es["llm_used"] = {day: used + out["llm"]["asked"]}
        out["llm_flags"] = ctx.memory.add("flags", lf, now)
    es["cursor"] = f"{now:%Y-%m-%dT%H:%M:%SZ}"
    return out


def event_outcomes(ctx: Ctx, st: dict, mkt: EX.Market, C: pd.Timestamp) -> dict:
    """1d / 5d outcomes of every flag whose exit open is in the bars, then
    trust per (extractor, category) from completed weeks."""
    ev = ctx.cfg["events"]
    fl = ctx.memory.get("flags")
    hz = {h: int(h[:-1]) for h in ev["outcomes"]["horizons"] if h.endswith("d")}
    n = 0
    if len(fl):
        cost = EF.cost_panel(mkt.close, mkt.volume, ctx.cfg["costs"]["flat_bps"])
        n = ctx.memory.add("outcomes", EF.forward(fl, mkt.open, cost, ctx.cfg["core_symbol"], hz, last=C), ctx.now)
    tr = EF.trust_now(ctx.memory, ev, ctx.now)
    st["events"]["trust"] = tr.round(6).to_dict("records")
    ctx.ledger.write("event_trust", tr.set_index(["extractor", "category"]))
    return {"new_outcomes": n, "trusted": int((tr["trust"] > 0).sum())}


def event_marks(ctx: Ctx, D: pd.Timestamp, cost: dict) -> int:
    """1h outcomes from monitor prices: a same-session flag is marked at the
    first tick after it is available and scored at the first tick at least
    60 minutes later, inside that session. Returns the outcomes written."""
    if ctx.quotes is None:
        return 0
    now, core, mem = pd.Timestamp(ctx.now).tz_convert("UTC"), ctx.cfg["core_symbol"], ctx.memory
    t0 = pd.Timestamp(f"{D:%Y-%m-%d} 09:30").tz_localize(ET).tz_convert("UTC")
    fl, mk, oc = mem.get("flags"), mem.get("marks"), mem.get("outcomes")
    if fl.empty:
        return 0
    fl = fl[fl["direction"].astype(int) != 0]
    av = pd.to_datetime(fl["available_at"], utc=True)
    new = fl[(av >= t0) & (av <= now) & ~fl["flag_id"].isin(set(mk.get("flag_id", [])))]
    done = set(oc.loc[oc["horizon"] == "1h", "flag_id"]) if len(oc) else set()
    if len(mk):
        tm = pd.to_datetime(mk["t0"], utc=True)
        due = mk[(tm >= t0) & (tm <= now - pd.Timedelta(minutes=60)) & ~mk["flag_id"].isin(done)]
        due = due.merge(fl[["flag_id", "symbol", "direction"]], on="flag_id")
    else:
        due = pd.DataFrame(columns=["flag_id", "symbol", "direction", "p0", "s0"])
    if new.empty and due.empty:
        return 0
    q = ctx.quotes(sorted(set(new["symbol"]) | set(due["symbol"]) | {core}))
    if core not in q:
        return 0
    s1 = q[core]["last"]
    mem.add("marks", pd.DataFrame([{"flag_id": r.flag_id, "t0": f"{now:%Y-%m-%dT%H:%M:%SZ}", "p0": q[r.symbol]["last"],
                                    "s0": s1} for r in new.itertuples() if r.symbol in q],
                                  columns=["flag_id", "t0", "p0", "s0"]), now)
    flat = ctx.cfg["costs"]["flat_bps"] / 1e4
    rows = []
    for r in due.itertuples():
        if r.symbol not in q:
            continue
        rs, rc = q[r.symbol]["last"] / float(r.p0) - 1, s1 / float(r.s0) - 1
        c = 2 * (cost.get(r.symbol, flat) + cost.get(core, flat))
        rows.append({"flag_id": r.flag_id, "horizon": "1h", "entry": r.t0, "exit": f"{now:%Y-%m-%dT%H:%M:%SZ}",
                     "r_sym": rs, "r_spy": rc, "excess": rs - rc, "cost": c, "gain": int(r.direction) * (rs - rc) - c})
    return mem.add("outcomes", pd.DataFrame(rows), now)


def event_acts(ctx: Ctx, st: dict, pos: pd.DataFrame, D: pd.Timestamp, taken: list[dict],
               n_act: int, done: set) -> tuple[list[dict], list[dict]]:
    """act mode: negative flags of the acting extractor on held stocks ->
    trims (to the SPY core) and vetoes (cool-off), plus the net name-weight
    cap; the hard limits decide what is kept. Every flag is decided once
    (memory `actions`). Returns (trims for the monitor's sell path, notes)."""
    cfg, ev, now = ctx.cfg, ctx.cfg["events"], pd.Timestamp(ctx.now).tz_convert("UTC")
    protected = set(cfg["etf_universe"]) | {cfg["cash_symbol"]} | set(cfg["monitor"]["exempt"])
    w = {s: float(x) for s, x in pos["weight"].items() if s not in protected and np.isfinite(x) and x > 0}
    busy = {a["sym"] for a in taken if a["action"] != "flag"}
    trust = {(t["extractor"], t["category"]): float(t["trust"]) for t in st["events"].get("trust", [])}
    fl, seen = ctx.memory.get("flags"), set(ctx.memory.get("actions").get("flag_id", []))
    if len(fl):
        av = pd.to_datetime(fl["available_at"], utc=True)
        fl = fl[(fl["extractor"] == acting_extractor(ev)) & fl["symbol"].isin(w) & (av <= now)
                & (av > now - pd.Timedelta(hours=ev["policy"]["max_age_hours"])) & ~fl["flag_id"].isin(seen)]
    decisions, trims, notes = [], {}, []
    cool = st.setdefault("cooloff", {})
    until = f"{D + pd.offsets.BDay(ev['policy']['cooloff_sessions']):%Y-%m-%d}"
    for f in fl.sort_values("available_at").to_dict("records") if len(fl) else []:
        tr = trust.get((f["extractor"], f["category"]), 0.0)
        action, frac, why = EF.decide(f, tr, ev)
        decisions.append({"flag_id": f["flag_id"], "session": f"{D:%Y-%m-%d}", "time": str(now), "symbol": f["symbol"],
                          "category": f["category"], "extractor": f["extractor"], "trust": tr, "action": action,
                          "frac": frac, "applied": False, "reason": why})
        why = f"{why}: {f['text'][:80]} ({f['url']})"
        if action == "veto":
            cool[f["symbol"]] = max(cool.get(f["symbol"], until), until)
            decisions[-1]["applied"] = True
            notes.append({"sym": f["symbol"], "rule": "event", "action": "flag", "frac": 0.0, "reason": "veto — " + why})
        elif action == "trim" and f["symbol"] not in busy and (f["symbol"], "event") not in done \
                and frac > trims.get(f["symbol"], {}).get("frac", 0.0):
            trims[f["symbol"]] = {"sym": f["symbol"], "rule": "event", "action": "trim", "frac": frac,
                                  "reason": why, "flag_id": f["flag_id"], "to_core": True}
    caps = [{**c, "action": "trim", "to_core": True}
            for c in EF.name_caps(w, protected, ev) if c["sym"] not in busy and (c["sym"], "cap") not in done]
    room = max(0, cfg["monitor"]["max_actions_per_day"] - n_act - len(busy))
    turn = st["events"].get("turnover", {})
    used = turn.get("used", 0.0) if turn.get("session") == f"{D:%Y-%m-%d}" else 0.0
    kept, refused = EF.limit(caps + list(trims.values()), w, ev, room, used)
    st["events"]["turnover"] = {"session": f"{D:%Y-%m-%d}",
                                "used": used + sum(a["frac"] * w[a["sym"]] for a in kept)}
    applied = {a.get("flag_id") for a in kept}
    for d in decisions:
        d["applied"] = d["applied"] or d["flag_id"] in applied
    notes += [{"sym": a["sym"], "rule": a["rule"], "action": "flag", "frac": 0.0,
               "reason": f"refused by hard limit ({a['why']}) — {a['reason']}"} for a in refused]
    ctx.memory.add("actions", pd.DataFrame(decisions), now)
    return kept, notes


# ---------------------------------------------------------------------------
# intraday monitor


def buy_core(b: dict, name: str, usd: float, px: float, rate: float, core: str, D: pd.Timestamp, a: dict) -> dict:
    """Shadow sub-book buys the core with `usd` at the monitor price + cost."""
    q = usd / (px * (1 + rate))
    q0 = b["held"].get(core, 0.0)
    b["basis"][core] = (q0 * b["basis"].get(core, px) + q * px) / (q0 + q)
    b["held"][core] = q0 + q
    b["cash"] -= usd
    b["day_cost"] = b.get("day_cost", 0.0) + q * px * rate
    return {"session": f"{D:%Y-%m-%d}", "expert": name, "sym": core, "side": "buy", "qty": q, "price": px * (1 + rate),
            "open": px, "notional": usd, "cost_usd": q * px * rate, "book_eq": b["equity"],
            "reason": f"monitor {a['rule']}: proceeds of the {a['sym']} trim to the core"}


def run_monitor(ctx: Ctx) -> dict:
    cfg, ledger, now = ctx.cfg, ctx.ledger, ctx.now
    st = ledger.state
    if "books" not in st:
        return {"note": "no META book yet"}
    evr = {"ingest": ingest_events(ctx, st)} if events_on(cfg) else {}
    D = et(now).tz_localize(None).normalize()
    syms = sorted({s for b in st["books"].values() for s in b["held"]}
                  | {s for b in st["books"].values() if b["pending"] for s in b["pending"]["targets"]}
                  | {cfg["core_symbol"]})
    bars = ctx.bars(syms, D - pd.Timedelta(days=30), now)
    if D not in bars["open"].index:
        return {"note": f"no {D.date()} session bar yet — monitor waits"}
    mkt = build_market(cfg, bars, ctx.store, ctx.state_dir)
    prev = mkt.close.index[mkt.close.index < D]
    cost = EX.cost_rates(mkt.close, mkt.volume, prev[-1], cfg["costs"]["flat_bps"])
    cool = {s for s, u in st.get("cooloff", {}).items() if pd.Timestamp(u) >= D}
    fills = []
    for name, b in st["books"].items():
        if b["pending"] and pd.Timestamp(b["pending"]["decision"]) < D and b.get("filled") != f"{D:%Y-%m-%d}":
            fills += fill_open(name, b, D, mkt.open.loc[D].to_dict(), cost, cfg, cool)
    ledger.add("trades", fills)
    ledger.add("net_trades", net_fills(st, fills))
    live_q = ctx.quotes(syms) if ctx.quotes else {}
    quotes = {s: {"prev_close": float(mkt.close.loc[prev[-1], s]) if s in mkt.close else None,
                  "open": float(mkt.open.loc[D, s]) if s in mkt.open else None,
                  "last": live_q.get(s, {}).get("last", float(mkt.close.loc[D, s]) if s in mkt.close else None),
                  "last_trade": live_q.get(s, {}).get("last_trade")} for s in syms}
    shares = st["meta"].get("eff_next", {})
    pos = net_positions(st, {s: q["last"] for s, q in quotes.items() if q["last"]}, shares)
    t0 = pd.Timestamp(f"{D:%Y-%m-%d}").tz_localize(ET).tz_convert("UTC")
    ev = ctx.store.asof("sec_8k", now, ["accession"])
    news = {}
    for s in pos.index:
        hl = W.headlines(ctx.store, s, t0, now)
        e8 = ev[(ev["symbol"] == s) & (pd.to_datetime(ev["accepted"], utc=True) >= t0)] if not ev.empty else ev
        news[s] = {"sentiment": float(hl["sentiment"].astype(float).min()) if len(hl) else None,
                   "items": ",".join(sorted(set(",".join(e8["items"]).split(",")) - {""})) if len(e8) else ""}
    cur, seen = W.current_members(ctx.store, now)
    log_today = ledger.table("monitor")
    today = log_today[log_today["session"] == f"{D:%Y-%m-%d}"] if not log_today.empty else log_today
    done = set(zip(today["sym"], today["rule"])) if len(today) else set()
    n_act = int((today["action"] != "flag").sum()) if len(today) else 0
    etfs = set(cfg["etf_universe"]) | {cfg["cash_symbol"]}
    acts = MON.evaluate(pos[["qty", "cost"]], quotes, news, cur if seen is not None else None, etfs, now,
                        bool(ctx.broker is None or (ctx.broker.clock() or {}).get("is_open", True)), cfg["monitor"],
                        done, n_act)
    if events_on(cfg):
        evr["marks_1h"] = event_marks(ctx, D, cost)
    if cfg["events"]["mode"] == "act":
        ev_trims, ev_notes = event_acts(ctx, st, pos, D, acts, n_act, done)
        acts += ev_trims + ev_notes
    rows, trades = [], []
    core = cfg["core_symbol"]
    for a in acts:
        rows.append({"session": f"{D:%Y-%m-%d}", "time": str(now), **a})
        if a["action"] == "flag":
            continue
        px = quotes[a["sym"]]["last"]
        rate = cost.get(a["sym"], cfg["costs"]["flat_bps"] / 1e4)
        for name, b in st["books"].items():
            q = b["held"].get(a["sym"], 0.0) * a["frac"]
            if q <= 0:
                continue
            b["held"][a["sym"]] -= q
            if b["held"][a["sym"]] <= 1e-9:
                b["held"].pop(a["sym"])
                b["basis"].pop(a["sym"], None)
            b["cash"] += q * px * (1 - rate)
            b["day_cost"] = b.get("day_cost", 0.0) + q * px * rate
            trades.append({"session": f"{D:%Y-%m-%d}", "expert": name, "sym": a["sym"], "side": "sell",
                           "qty": q, "price": px * (1 - rate), "open": px, "notional": q * px * (1 - rate),
                           "cost_usd": q * px * rate, "book_eq": b["equity"], "reason": f"monitor {a['rule']}: {a['reason']}"})
            if a.get("to_core"):                   # event trims stay invested: the proceeds buy the SPY core
                trades.append(buy_core(b, name, q * px * (1 - rate), quotes[core]["last"],
                                       cost.get(core, cfg["costs"]["flat_bps"] / 1e4), core, D, a))
        st.setdefault("cooloff", {})[a["sym"]] = f"{D + pd.offsets.BDay(cfg['monitor']['cooloff_sessions']):%Y-%m-%d}"
        if ctx.broker is not None and not halted() and PT.order_window(ctx.broker, now, cfg["account"])[0]:
            held = ctx.broker.positions().get(a["sym"], {}).get("qty", 0.0)
            if held > 0:
                coid = f"qm-{D:%Y%m%d}-{a['sym']}-{a['rule']}"[:48]
                try:
                    ctx.broker.sell_qty(a["sym"], held * a["frac"], f"monitor {a['rule']}", coid=coid, tif="day")
                    rows[-1]["real_order"] = coid
                except AB.OrderExistsError:
                    rows[-1]["real_order"] = f"{coid} (exists)"
    ledger.add("trades", trades)
    ledger.add("net_trades", net_fills(st, trades))
    ledger.add("monitor", rows)
    if events_on(cfg):
        st.setdefault("memory", {})["rows"] = ctx.memory.counts()
    if ctx.journal is not None:
        for r in rows:
            txt = f"META monitor {r['rule']} -> {r['action']}: {r['reason']}"
            if not ctx.journal.note_logged(D, txt):
                journal_safe(ctx.journal.log_note, D, txt, {"strategy": "META", "validated": False})
    sync_account(ctx)
    ledger.save(st)
    ledger.add("runs", [{"kind": "monitor", "now": str(now), "open_fills": len(fills), "flags": len(rows),
                         "actions": sum(r["action"] != "flag" for r in rows),
                         **({"event_flags": json.dumps(evr, default=str)} if evr else {})}])
    return {"open_fills": len(fills), "events": rows, **({"event_flags": evr} if evr else {})}


# ---------------------------------------------------------------------------
# collect


def run_collect(cfg: dict, store: W.Store, fx: W.Fetcher, now: pd.Timestamp, held: list[str], full: bool,
                ledger: Ledger) -> dict:
    tmap = W.ticker_map(fx, REPO / "results/phase14/ciks.csv")
    summ = W.collect(cfg, store, fx, tmap, set(universe(cfg)), now, held=held, full=full)
    ledger.add("collect_log", [{"now": str(now), "full": full, "summary": json.dumps(summ, default=str)}])
    log(f"collect: {json.dumps(summ, default=str)[:1500]}")
    return summ


def collect_news(cfg: dict, store: W.Store, key: str, secret: str, now: pd.Timestamp, ledger: Ledger) -> dict:
    """Alpaca news (market-data keys) for universe names -> data/web/alpaca_news."""
    try:
        h = cfg["events"]["sources"]["alpaca_news"]["lookback_hours"]
        df = EF.fetch_alpaca_news(key, secret, now - pd.Timedelta(hours=h), now, cfg["events"])
        uni = set(universe(cfg))
        df = df[df["symbols"].str.split(" ").map(lambda x: bool(set(x) & uni))]
        out = {"alpaca_news": {"fetched": len(df), "new": store.append("alpaca_news", df, ["id"], now)}}
    except Exception as e:  # noqa: BLE001 — a news outage is a logged skip; the bot trades the same
        out = {"alpaca_news": {"error": f"{type(e).__name__}: {e}"[:300]}}
    ledger.add("collect_log", [{"now": str(now), "full": False, "summary": json.dumps(out, default=str)}])
    log(f"news: {json.dumps(out, default=str)}")
    return out


# ---------------------------------------------------------------------------
# daily services (configs/meta_services.yaml), collect only: never in a tick,
# never an order


def daytrade_picks(cfg: dict, st: dict, store: W.Store, daily_fetch, now: pd.Timestamp) -> list[str]:
    """This year's symbols by the backtest's rule (daytrade.pick_symbols on
    the daily bars up to 1 January), cached in the state for the year."""
    y, d = et(now).year, cfg["services"]["daytrade"]
    c = st.get("daytrade_picks", {})
    if c.get("year") == y:
        return c["symbols"]
    jan1 = pd.Timestamp(f"{y}-01-01", tz="UTC")
    syms = sorted(set(universe(cfg)) | set(d["universe"]["fixed"]))
    bars = daily_fetch(syms, (jan1 - pd.Timedelta(days=130)).tz_localize(None), jan1 + pd.Timedelta(minutes=30))
    dv = bars["close"] * bars["volume"]
    picks = DT.pick_symbols(dv, members_panel(cfg, store, dv.index, list(dv.columns)), y, d)
    st["daytrade_picks"] = {"year": y, "symbols": picks}
    return picks


def record_daytrade(cfg: dict, st: dict, mem: MEM.Memory, store: W.Store, daily_fetch, minute_fetch,
                    now: pd.Timestamp) -> dict:
    """RECORD ONLY: the setups on every complete session of the last
    lookback_days not yet in memory -> memory table `daytrade`."""
    d = cfg["services"]["daytrade"]
    picks = daytrade_picks(cfg, st, store, daily_fetch, now)
    df = minute_fetch(picks, now - pd.Timedelta(days=d["lookback_days"]), now - pd.Timedelta(minutes=cfg["bars"]["delay_min"]))
    done = set(mem.get("daytrade").get("session", []))
    today = et(now).tz_localize(None).normalize()
    rows = DT.run_sessions(df, picks, d, lambda day: day < today and f"{day:%Y-%m-%d}" not in done)
    n = mem.add("daytrade", pd.DataFrame(rows, columns=DT.TRADE_COLS), now)
    return {"picks": picks, "sessions": sorted({r["session"] for r in rows}), "new_trades": n}


def shadow_rules(sb: dict, spec: dict) -> dict[str, dict]:
    """configs/meta_services.yaml shadow_book -> {book: trendcore rule}. A
    book is a phase-18 rule name or an inline rule; the phase-18 single
    `rule:` form still works."""
    books = sb.get("books") or {sb["rule"]: sb["rule"]}
    return {n: copy.deepcopy(spec["rules"][r] if isinstance(r, str) else r) for n, r in books.items()}


def record_shadow_book(cfg: dict, st: dict, ledger: Ledger, daily_fetch, now: pd.Timestamp) -> dict:
    """RECORD ONLY (phases 18-19): each configured rule on real ETF closes
    from the day it was switched on (a changed rule restarts its clock) ->
    ledger table shadow_books (book, date, ret, cost, nav, weights; rewritten
    whole). Never an order, never an Alpaca write."""
    sb = cfg["services"]["shadow_book"]
    spec = yaml.safe_load((REPO / sb["spec"]).read_text())
    rules = shadow_rules(sb, spec)
    ss = st.setdefault("shadow_books", {})
    today = str(et(now).date())
    for n, r in rules.items():
        sha = hashlib.sha256(json.dumps(r, sort_keys=True).encode()).hexdigest()[:16]
        if ss.get(n, {}).get("rule_sha") != sha:
            ss[n] = {"rule_sha": sha, "start": today}
    for n in [n for n in ss if n not in rules]:
        ss.pop(n)
    first = min(pd.Timestamp(v["start"]) for v in ss.values())
    syms = sorted({a for a in spec["assets_b"] if a != "CASH"} | {"BIL"})
    bars = daily_fetch(syms, first - pd.Timedelta(days=sb["lookback_days"]), now)
    close = bars["close"].reindex(columns=syms)
    close = close[close.index < et(now).tz_localize(None).normalize()].dropna(how="all")
    parts, out = [], {}
    for n, r in rules.items():
        df = TC.shadow_book(r, spec["universe"]["b"], close, spec["assets_b"], spec["costs"], pd.Timestamp(ss[n]["start"]))
        parts.append(df.assign(book=n)[["book", "date", "ret", "cost", "nav", "weights"]])
        out[n] = {"start": ss[n]["start"], "days": len(df), "nav": float(df["nav"].iloc[-1]) if len(df) else 1.0}
    ledger.root.mkdir(parents=True, exist_ok=True)
    pd.concat(parts, ignore_index=True).to_csv(ledger.root / "shadow_books.csv", index=False)
    return out


def local_llm(c: dict) -> bool:
    """llm_shadow may only call a model on this machine (no paid API, no token)."""
    from urllib.parse import urlparse
    return urlparse(str(c.get("base_url", ""))).hostname in ("127.0.0.1", "localhost", "::1") and not c.get("token_env")


def record_llm_shadow(cfg: dict, st: dict, ledger: Ledger, mem: MEM.Memory, now: pd.Timestamp,
                      post=requests.post) -> dict:
    """RECORD ONLY (phase 18): one LLM proposal round on the names the META
    books hold, gated by code, never applied -> ledger table llm_shadow."""
    c = cfg["services"]["llm_shadow"]
    if not local_llm(c):
        return {"skipped": "llm_shadow runs only against a local model (base_url on 127.0.0.1, no token): no paid calls"}
    tot, val = 0.0, {}
    for b in st.get("books", {}).values():
        tot += float(b.get("equity") or 0.0)
        for sym, q in b["held"].items():
            val[sym] = val.get(sym, 0.0) + q * float(b["basis"].get(sym, 0.0))
    held = {sym: v / tot for sym, v in val.items() if tot > 0 and v > 0 and sym != cfg["core_symbol"]}
    if not held:
        return {"skipped": "no held names"}
    lt = MEM.lesson_table(mem)
    rules = [] if lt.empty else lt.sort_values("n", ascending=False).head(5)[
        ["source", "extractor", "category", "horizon", "n", "mean", "hit"]].round(4).to_dict("records")
    rows = PR.shadow_run(c, held, {}, rules, now, post, "", kill_switch=bool(st.get("kill_switch")))
    ledger.add("llm_shadow", [{k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in r.items()}
                              for r in rows])
    return {"rows": len(rows), "status": sorted({r["status"] for r in rows})}


def run_services(cfg: dict, ledger: Ledger, store: W.Store, now: pd.Timestamp, daily_fetch=None,
                 minute_fetch=None, post=requests.post) -> dict:
    """The record-only recorders (day trades, the shadow books and
    LLM proposals; each only if enabled), then memory pruning. Fails loudly
    if memory lost rows, and after a size emergency (lessons deleted)."""
    st, sv = ledger.state, cfg["services"]
    if not st:
        return {"skipped": "no META state yet"}
    mem = MEM.Memory(W.Store(ledger.root / "memory"))
    mem.verify(st.get("memory", {}).get("rows", {}))
    out: dict = {}
    if sv["daytrade"]["enabled"]:
        if daily_fetch is None or minute_fetch is None:
            dk, ds = os.environ["ALPACA_DATA_KEY"], os.environ["ALPACA_DATA_SECRET"]
            daily_fetch = bars_live(dk, ds, cfg)
            minute_fetch = lambda s, a, b: LV.alpaca_minutes(dk, ds, s, a, b, feed=cfg["bars"]["feed"])  # noqa: E731
        out["daytrade"] = record_daytrade(cfg, st, mem, store, daily_fetch, minute_fetch, now)
    if sv.get("shadow_book", {}).get("enabled"):
        try:                       # record-only: a failed recording is logged, never stops the collect
            if daily_fetch is None:
                daily_fetch = bars_live(os.environ["ALPACA_DATA_KEY"], os.environ["ALPACA_DATA_SECRET"], cfg)
            out["shadow_book"] = record_shadow_book(cfg, st, ledger, daily_fetch, now)
        except Exception as e:  # noqa: BLE001
            out["shadow_book"] = {"error": f"{type(e).__name__}: {e}"[:300]}
    if sv.get("llm_shadow", {}).get("enabled"):
        try:
            out["llm_shadow"] = record_llm_shadow(cfg, st, ledger, mem, now, post)
        except Exception as e:  # noqa: BLE001
            out["llm_shadow"] = {"error": f"{type(e).__name__}: {e}"[:300]}
    if (ledger.root / "memory").exists():
        out["prune"] = mem.prune(now, sv["memory"])
        if events_on(cfg):
            out["trust_changes"] = mem.log_trust(EF.trust_now(mem, cfg["events"], now), now)
        if sv["memory"]["vault_dir"]:
            out["vault_note"] = str(MEM.export_markdown(mem, REPO / sv["memory"]["vault_dir"], now))
        st.setdefault("memory", {})["rows"] = mem.counts()
    ledger.save(st)
    ledger.add("collect_log", [{"now": str(now), "full": True, "summary": json.dumps(out, default=str)}])
    log(f"services: {json.dumps(out, default=str)[:1500]}")
    if any(p.get("level") == "emergency" for p in out.get("prune", [])):
        raise RuntimeError("memory size emergency: long-term lessons were deleted to fit memory.max_mb — see "
                           "results/meta/memory/prune_log.csv, then raise max_mb or find what grew")
    return out


# ---------------------------------------------------------------------------
# the one walk-forward replay (Actions only)


def cmd_replay(cfg: dict, spec: dict, fx: W.Fetcher, out_dir: Path = P15, log_path: Path | None = None) -> dict:
    import phase10_us as P10
    import phase12_us as P12
    import phase14_us as P14

    from quant_research import attribution as AT
    out = out_dir / "replay.json"
    if out.exists():
        sys.exit(f"{out} exists — the phase-15 replay runs ONCE (predeclared)")
    rp = cfg["replay"]
    core = P14.build_core(spec, "main")
    days, eps = core["days"], P10.dev_episodes(core["days"], spec["dev_start_year"])
    log("STR_LT targets (cost-aware sector-relative reversal)")
    tg = EX.str_lt_book(core["feed"]["close"], core["open"], core["volume"], core["member"], core["sector"], days,
                        cfg["str_lt"], cfg["costs"]["flat_bps"], core=cfg["core_symbol"],
                        cap=cfg["max_stock_weight"], cost_map=core["cmap"])
    P12.check_picks({"STR_LT": tg}, ["STR_LT"], core["win"])
    str_res = P12.run_book(spec, core, tg, eps)
    R = pd.DataFrame({"STR_LT": str_res["daily"], "CASH": core["rf"]})
    for f, cols in rp["sources"].items():
        dd = pd.read_csv(REPO / f, index_col=0, parse_dates=True)
        for k, v in cols.items():
            R[k] = dd[v]
    lo, hi = pd.Timestamp(rp["start"]), pd.Timestamp(rp["end"])
    names = [e["name"] for e in cfg["experts"] if e["kind"] != "llm"]
    R = R.loc[(R.index >= lo) & (R.index <= hi), names].dropna(how="all")
    series = {}
    for sid in {c["series"] for c in cfg["regime"]["families"].values() if c["source"] == "fred"}:
        series[sid] = W.parse_fred(fx.get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}").text)
    fams = {k: v for k, v in cfg["regime"]["families"].items() if v["series"] in series}
    states = MT.regime_states(series, R.index, fams)
    res = MT.run(R, cfg, states, cfg["core_symbol"])
    eqb_cfg = copy.deepcopy(cfg)
    eqb_cfg["meta"].update({"eta": 0.0, "shrink_to_spy": 0.0, "max_weight": 1.0,
                            "brake": {"window": 10 ** 9, "lag": 1.0, "release": 1.0}})
    eqb = MT.run(R, eqb_cfg, None, cfg["core_symbol"])["daily"]
    rf, spy_r = core["rf"], core["spy_r"]
    yrs = sorted({d.year for d in R.index})
    by_ep = {str(y): MA.perf(res["daily"][res["daily"].index.year == y]) for y in yrs}
    meta_r = {"daily": res["daily"], "turnover": float(res["transfer_cost"].sum() / max(len(R), 1)),
              "by_episode": by_ep, "cost": res["transfer_cost"]}
    prior = max([int(r.get("n_trials") or 0) for r in P12._rows() if isinstance(r, dict)] or [0])
    n = prior + sum(rp["trials"].values())
    ff = pd.read_csv(REPO / spec["factors"]["out"], index_col=0, parse_dates=True)
    sets = P12.frozen_sharpes(spy_r)
    summ = {"META_replay": P12.summarise("META_replay", meta_r, core, ff, spec["factors"]["nw_lags"], n, sets),
            "STR_LT": P12.summarise("STR_LT", str_res, core, ff, spec["factors"]["nw_lags"], n, sets)}
    comp = {"META": res["daily"], "EQB": eqb, **{k: R[k] for k in rp["compare"] if k in R}}
    window = {k: AT.risk_metrics(v.dropna(), rf, spy_r) for k, v in comp.items()}
    yearly = {k: {str(y): float((1 + v[v.index.year == y].fillna(0)).prod() - 1) for y in yrs} for k, v in
              {**comp, **{c: R[c] for c in R.columns}}.items()}
    applied = pd.DataFrame({d: x["applied"] for d, x in res["log"].items()}).T
    applied.index = pd.to_datetime(applied.index)
    avgw = {str(y): applied[applied.index.year == y].mean().round(4).to_dict() for y in yrs}
    fam_w = pd.DataFrame({d: x["families"] for d, x in res["log"].items()}).T
    brake_days = int(sum(1 for x in res["log"].values() if x["brake"]))
    body = {"stage": "phase15_replay", "git_sha": P12.git_sha(), "config_sha256": cfg["_sha256"],
            "window": [rp["start"], rp["end"]], "n_days": len(R), "n_trials": n, "prior_trials": prior,
            "experts": list(R.columns), "regime_families": list(fams),
            "summary": summ, "window_metrics": window, "yearly": yearly, "avg_weights_by_year": avgw,
            "final_weights": res["log"][list(res["log"])[-1]]["applied"],
            "family_weights_last": fam_w.iloc[-1].round(4).to_dict() if len(fam_w) else {},
            "family_weight_mean": fam_w.mean().round(4).to_dict() if len(fam_w) else {},
            "brake_resplits": brake_days, "str_lt_turnover": str_res["turnover"],
            "str_lt_cost_ann": float(str_res["cost"].mean() * 252)}
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({**comp, **{f"x_{c}": R[c] for c in R.columns}}).to_csv(out_dir / "replay_daily.csv")
    applied.to_csv(out_dir / "replay_weights.csv")
    out.write_text(json.dumps(body, indent=1, default=str))
    ts = dt.datetime.now().isoformat()
    rows = [{"ts": ts, "market": "us", "git_sha": P12.git_sha(), "spec": "meta_bot.yaml", "stage": "replay",
             "candidate": f"phase15:{k}", "re_viewed_holdout": True,
             **{kk: summ[k][kk] for kk in ("ar", "sharpe", "mdd", "n_days")}, "dsr": summ[k]["dsr"], "n_trials": n}
            for k in summ]
    lp = log_path or P12.LOG_PATH
    lp.write_text(lp.read_text() + "".join(json.dumps(r, default=str) + "\n" for r in rows))
    log(f"replay: META {window['META']['ar']:+.2%} / {window['META']['sharpe']:.2f} / {window['META']['mdd']:+.1%} "
        f"vs SPY {window['SPY']['ar']:+.2%} / {window['SPY']['sharpe']:.2f} (n = {n})")
    return body


# ---------------------------------------------------------------------------
# dry-run world (synthetic, offline)


def synthetic_bars(symbols: list[str], end: pd.Timestamp, start: str = "2023-06-01", seed: int = 11) -> dict:
    """Deterministic OHLCV from a fixed start, one generator per symbol, so
    a date's bar never changes as `end` moves (runs on later days agree)."""
    days = pd.bdate_range(start, pd.Timestamp(end).normalize())
    n = len(days)
    c, o, v = {}, {}, {}
    for i, s in enumerate(symbols):
        rng = np.random.default_rng(seed + int(hashlib.md5(s.encode()).hexdigest()[:6], 16))
        r = rng.normal(0.0003 + (i % 7) * 0.00005, 0.002 if s == "BIL" else 0.015, n)
        px = (40 + i % 50) * np.exp(np.cumsum(r))
        c[s] = px
        o[s] = px * np.exp(rng.normal(0, 0.003, n))
        v[s] = rng.uniform(2e5, 5e6, n)
    return {"close": pd.DataFrame(c, index=days), "open": pd.DataFrame(o, index=days),
            "volume": pd.DataFrame(v, index=days)}


def dry_ctx(cfg: dict, now: pd.Timestamp, root: Path) -> Ctx:
    syms = universe(cfg)[:80] + cfg["etf_universe"] + [cfg["cash_symbol"]]
    full = synthetic_bars(sorted(set(syms)), et(now).tz_localize(None).normalize())

    def bars(symbols, start, nw):
        cut = et(nw).tz_localize(None).normalize()
        return {k: v.loc[(v.index >= start) & (v.index <= cut), [s for s in v.columns if s in set(symbols)]]
                for k, v in full.items()}
    fb = PT.FakeBroker()
    fb.acct = {"portfolio_value": "100000", "cash": "100000"}
    fb.now = now
    return Ctx(cfg, Ledger(root / "meta"), W.Store(root / "web"), bars, None, fb, PT.FakeJournal(strategy="META"),
               now, REPO / "state" / "live")


# ---------------------------------------------------------------------------
# CLI


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["tick", "daily", "monitor", "collect", "replay"])
    ap.add_argument("--config", default=str(CFG_PATH))
    ap.add_argument("--dry-run", action="store_true", help="synthetic offline world, fake broker + journal")
    ap.add_argument("--now", default="", help="pin the clock (ISO, UTC)")
    ap.add_argument("--out", default="", help="dry-run state root (default: a temp dir under build/)")
    a = ap.parse_args()
    cfg = load_cfg(Path(a.config))
    now = pd.Timestamp(a.now, tz="UTC") if a.now else pd.Timestamp.now(tz="UTC")
    if a.cmd == "replay":
        spec = yaml.safe_load((REPO / cfg["replay"]["spec"]).read_text())
        cmd_replay(cfg, spec, W.Fetcher(cfg["web"], REPO / "build" / "web_cache"))
        return
    n = et(now)
    in_session = n.weekday() < 5 and (9 * 60 + 45) <= n.hour * 60 + n.minute < 16 * 60
    cmd = ("monitor" if in_session else "daily") if a.cmd == "tick" else a.cmd
    if a.dry_run and cmd == "collect":
        sys.exit("collect has no dry run — tests/test_meta_bot.py runs it on saved fixtures")
    if a.dry_run:
        root = Path(a.out) if a.out else REPO / "build" / "meta_dry"
        ctx = dry_ctx(cfg, now, root)
    else:
        fx = W.Fetcher(cfg["web"], REPO / "build" / "web_cache")
        ledger, store = Ledger(), W.Store(WEB_DIR)
        held = sorted({s for b in ledger.state.get("books", {}).values() for s in b["held"]})
        run_collect(cfg, store, fx, now, held, full=cmd == "collect", ledger=ledger)
        if cmd == "collect":
            run_services(cfg, ledger, store, now)
            return
        dk, ds = os.environ.get("ALPACA_DATA_KEY", ""), os.environ.get("ALPACA_DATA_SECRET", "")
        if not dk or not ds:
            sys.exit("ALPACA_DATA_KEY / ALPACA_DATA_SECRET missing (market data only)")
        if events_on(cfg):
            collect_news(cfg, store, dk, ds, now, ledger)
        ctx = Ctx(cfg, ledger, store, bars_live(dk, ds, cfg), quotes_live(dk, ds),
                  meta_broker(False), journal_for(False), now, REPO / "state" / "live")
        log("real orders: " + ("ON — META paper account" if ctx.broker is not None else
                               "off — no ALPACA_META_KEY/SECRET, shadow only"))
    try:
        out = run_daily(ctx) if cmd == "daily" else run_monitor(ctx)
    except Exception as e:
        if ctx.journal is not None:
            journal_safe(ctx.journal.log_error, pd.Timestamp.now(), f"META {cmd}: {type(e).__name__}: {e}",
                         {"strategy": "META"})
        raise
    log(f"{cmd}: {json.dumps(out, default=str)[:3000]}")


if __name__ == "__main__":
    main()
