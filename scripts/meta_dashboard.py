#!/usr/bin/env python3
"""Static scorecard for the META paper bot -> site/index.html (GitHub Pages).

    uv run python scripts/meta_dashboard.py [--state results/meta] [--out site]

Reads only the bot's own files (results/meta/, results/phase15/replay*).
No keys, no account access, no JavaScript: charts are inline SVG.
"""
from __future__ import annotations

import argparse
import html
import json
from pathlib import Path

import meta_api as MA
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b", "#17becf", "#7f7f7f", "#bcbd22"]


def svg_lines(series: dict[str, pd.Series], title: str, fmt: str = "{:.0f}", w: int = 860, h: int = 260) -> str:
    series = {k: v.dropna() for k, v in series.items() if v is not None and len(v.dropna()) >= 2}
    if not series:
        return f"<p><i>{html.escape(title)}: not enough data yet.</i></p>"
    lo = min(float(v.min()) for v in series.values())
    hi = max(float(v.max()) for v in series.values())
    hi = hi if hi > lo else lo + 1
    t0 = min(v.index.min() for v in series.values())
    t1 = max(v.index.max() for v in series.values())
    span = max((t1 - t0).total_seconds(), 1.0)
    L, R, T, B = 60, 160, 28, 28

    def xy(d, y):
        return (L + (w - L - R) * (d - t0).total_seconds() / span, T + (h - T - B) * (hi - y) / (hi - lo))

    out = [f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="{html.escape(title)}">',
           f'<text x="{L}" y="16" font-size="14" font-weight="bold">{html.escape(title)}</text>']
    for k in range(5):
        y = lo + (hi - lo) * k / 4
        _, py = xy(t0, y)
        out.append(f'<line x1="{L}" x2="{w - R}" y1="{py:.1f}" y2="{py:.1f}" stroke="#eee"/>'
                   f'<text x="{L - 6}" y="{py + 4:.1f}" font-size="10" text-anchor="end">{fmt.format(y)}</text>')
    out.append(f'<text x="{L}" y="{h - 8}" font-size="10">{t0:%Y-%m-%d}</text>'
               f'<text x="{w - R}" y="{h - 8}" font-size="10" text-anchor="end">{t1:%Y-%m-%d}</text>')
    for i, (name, s) in enumerate(series.items()):
        c = COLORS[i % len(COLORS)]
        pts = " ".join("{:.1f},{:.1f}".format(*xy(d, float(v))) for d, v in s.items())
        out.append(f'<polyline fill="none" stroke="{c}" stroke-width="{2.2 if i == 0 else 1.4}" points="{pts}"/>')
        out.append(f'<text x="{w - R + 8}" y="{T + 14 * i + 4}" font-size="11" fill="{c}">'
                   f'{html.escape(name)} {fmt.format(float(s.iloc[-1]))}</text>')
    return "".join(out) + "</svg>"


def table(df: pd.DataFrame, fmts: dict | None = None) -> str:
    if df is None or df.empty:
        return "<p><i>nothing yet</i></p>"
    fmts = fmts or {}
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    rows = []
    for _, r in df.iterrows():
        cells = []
        for c in df.columns:
            v = r[c]
            f = fmts.get(c)
            cells.append(f"<td>{html.escape(f.format(v) if f and isinstance(v, (int, float, np.floating)) and np.isfinite(v) else str(v))}</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return f"<table><tr>{head}</tr>{''.join(rows)}</table>"


def read(p: Path) -> pd.DataFrame:
    return pd.read_csv(p) if p.exists() and p.stat().st_size else pd.DataFrame()


def events_section(state: Path, p16: Path) -> list[str]:
    """Event flags (configs/meta_events.yaml): what was seen, what was acted
    on, the forward-return scoreboard, rule vs LLM, and the backtest."""
    mem = state / "memory"
    fl, act, oc = read(mem / "flags.csv"), read(mem / "actions.csv"), read(mem / "outcomes.csv")
    trust = read(state / "event_trust.csv")
    parts = ["<h2>Event flags (filings, insider trades, news)</h2>",
             "<p class=warn>UNVALIDATED. Flags can only trim or veto a stock the bot already holds — never buy. "
             "A kind of flag earns trust only from its own realised, after-cost record (t &gt; 2 vs doing "
             "nothing); until then it changes nothing.</p>"]
    if fl.empty:
        parts.append("<p>Event flags are <b>off</b> (configs/meta_events.yaml <code>mode: off</code>) or have "
                     "seen nothing yet.</p>")
    else:
        fl = fl.drop_duplicates("flag_id", keep="last")
        fl["day"] = pd.to_datetime(fl["available_at"], utc=True).dt.strftime("%Y-%m-%d")
        recent = fl[fl["day"] >= sorted(fl["day"].unique())[-min(5, fl["day"].nunique())]]
        parts += ["<h3>Flags seen (last 5 days)</h3>",
                  table(recent.groupby(["extractor", "source", "category"]).size().rename("flags").reset_index())]
        if not act.empty:
            a = act.drop_duplicates("flag_id", keep="last")
            done = a[a["applied"].astype(str) == "True"]
            parts += [f"<h3>Acted on</h3><p>{len(done)} of {len(a)} decided flags were applied "
                      f"({(a['action'] == 'none').sum()} untrusted or not negative).</p>",
                      table(done.tail(20).iloc[::-1][["time", "symbol", "category", "action", "frac", "trust", "reason"]],
                            {"frac": "{:.0%}", "trust": "{:.2f}"})]
        if not oc.empty:
            o = oc.drop_duplicates(["flag_id", "horizon"], keep="last").merge(
                fl[["flag_id", "extractor", "category", "direction"]], on="flag_id")
            o["gain"] = pd.to_numeric(o["gain"])
            o["side"] = np.where(o["direction"].astype(int) < 0, "negative", "positive")
            sb = o.pivot_table(index=["extractor", "category", "side"], columns="horizon", values="gain",
                               aggfunc=["count", "mean"])
            sb.columns = [f"{a_} {h}" for a_, h in sb.columns]
            sb = sb.reset_index()
            if not trust.empty:
                sb = sb.merge(trust[["extractor", "category", "t", "trust"]].assign(side="negative"),
                              on=["extractor", "category", "side"], how="left")
            parts += ["<h3>Scoreboard: what acting would have earned, after costs, vs SPY</h3>",
                      "<p>gain = direction × (stock − SPY) − a round-trip cost; for a negative flag that is what "
                      "trimming into SPY at the next open would have earned. Trust uses negative flags, 5 days.</p>",
                      table(sb, {c: "{:+.2%}" for c in sb.columns if c.startswith("mean")}
                            | {"t": "{:+.2f}", "trust": "{:.2f}"})]
            llm = sorted(x for x in fl["extractor"].unique() if x.startswith("llm"))
            if llm:
                both = fl[fl["extractor"] == "rule"].merge(fl[fl["extractor"] == llm[0]], on="item_id",
                                                           suffixes=("_rule", "_llm"))
                five = o[(o["horizon"] == "5d") & (o["side"] == "negative")].groupby("extractor")["gain"]
                cmp_ = pd.DataFrame({"negative flags scored (5d)": five.count(), "mean gain if acted": five.mean()})
                parts += ["<h3>LLM on vs LLM off (shadow comparison)</h3>",
                          f"<p>Items labelled by both: {len(both)}; same category {(both['category_rule'] == both['category_llm']).mean():.0%}, "
                          f"same direction {(both['direction_rule'].astype(int) == both['direction_llm'].astype(int)).mean():.0%}. "
                          "Only the acting extractor (configs/meta_events.yaml <code>extractor</code>) can trade.</p>"
                          if len(both) else "<p>No item labelled by both extractors yet.</p>",
                          table(cmp_.reset_index(), {"mean gain if acted": "{:+.2%}"})]
    dev = p16 / "dev.json"
    if dev.exists():
        d = json.loads(dev.read_text())
        parts += ["<h3>The phase-16 backtest (run once, 2021-2026)</h3>",
                  table(pd.DataFrame([{"book": k, "CAGR": v["ar"], "Sharpe": v["sharpe"], "max drawdown": v["mdd"]}
                                      for k, v in d["window_metrics"].items()]),
                        {"CAGR": "{:+.1%}", "Sharpe": "{:.2f}", "max drawdown": "{:+.1%}"}),
                  f"<p>{html.escape(d.get('verdict', ''))}</p>"]
    return parts


def build(state: Path, out: Path, replay_dir: Path, p16: Path = REPO / "results" / "phase16") -> Path:
    md = read(state / "meta_daily.csv")
    wide = read(state / "expert_returns_wide.csv")
    pos = read(state / "positions.csv")
    net = read(state / "net_trades.csv")
    mon = read(state / "monitor.csv")
    real = read(state / "real_equity.csv")
    acct_pos = read(state / "account_positions.csv")
    ostat = read(state / "order_status.csv")
    runs = read(state / "runs.csv")
    coll = read(state / "collect_log.csv")
    st = json.loads((state / "state.json").read_text()) if (state / "state.json").exists() else {}
    mlog = json.loads((state / "meta_log.json").read_text()) if (state / "meta_log.json").exists() else {}
    parts = ["<h1>META paper bot — scorecard</h1>",
             "<p class=warn>Paper trading only. UNVALIDATED: nothing here is evidence of an edge until at least "
             "6 months of live paper results beat SPY after costs with a drawdown no worse than SPY's.</p>"]
    if not st:
        parts.append("<p class=warn><b>results/meta/state.json is missing</b> — the bot's book is not visible. "
                     "The state branch (meta-state) must carry the ledger; check the last tick's error log.</p>")
    if md.empty:
        parts.append("<p>The bot has not completed a trading day yet.</p>")
    else:
        md["date"] = pd.to_datetime(md["date"])
        md = md.set_index("date")
        wide["date"] = pd.to_datetime(wide["date"])
        wide = wide.set_index("date")
        start = md.index[0] - pd.Timedelta(days=1)
        curve = lambda r: pd.concat([pd.Series([100.0], index=[start]), 100 * (1 + r.fillna(0)).cumprod()])
        meta_c, spy_c = curve(md["ret"]), curve(wide.get("SPY", pd.Series(0.0, index=md.index)))
        eq = float(md["equity"].iloc[-1])
        gap = meta_c.iloc[-1] - spy_c.iloc[-1]
        brake = bool(mlog[list(mlog)[-1]]["brake"]) if mlog else False
        parts.append(f"<p class=big>Shadow book <b>${eq:,.0f}</b> — {meta_c.iloc[-1] / 100 - 1:+.2%} since "
                     f"{md.index[0]:%d %b %Y}, SPY {spy_c.iloc[-1] / 100 - 1:+.2%} "
                     f"({'ahead' if gap >= 0 else 'behind'} by {abs(gap):.2f} points). "
                     f"Drawdown brake: <b>{'ON — parked in SPY/T-bills' if brake else 'off'}</b>. "
                     f"Real orders on the META paper account: <b>{'yes' if not real.empty else 'not yet (shadow only)'}</b>. "
                     f"Last close processed: {md.index[-1]:%a %d %b %Y}.</p>")
        lines = {"META (shadow)": meta_c, "SPY": spy_c}
        for k, lab in (("QV50p", "QV50 recipe"), ("B50p", "B50 recipe")):
            if k in wide:
                lines[lab] = curve(wide[k])
        if not real.empty:
            real["date"] = pd.to_datetime(real["date"])
            r = real.drop_duplicates("date", keep="last").set_index("date")["equity"]
            lines["META paper account"] = 100 * r / r.iloc[0]
        parts += ["<h2>How the book has done (start = 100)</h2>", svg_lines(lines, "Growth of 100")]
        x = md["ret"] - wide.get("SPY", 0.0)
        roll = {"3-month lead over SPY (points)": 100 * ((1 + md["ret"]).rolling(63).apply(np.prod, raw=True)
                                                         - (1 + wide["SPY"]).rolling(63).apply(np.prod, raw=True))}
        if len(md) >= 126:
            b = md["ret"].rolling(126).cov(wide["SPY"]) / wide["SPY"].rolling(126).var()
            roll["6-month alpha vs SPY (%/yr)"] = 100 * 252 * (md["ret"].rolling(126).mean() - b * wide["SPY"].rolling(126).mean())
        parts += ["<h2>Is it beating SPY?</h2>", svg_lines(roll, "Rolling comparison", "{:+.1f}"),
                  f"<p>Average daily lead over SPY so far: {10000 * x.mean():+.1f} basis points.</p>"]
        cost_usd = net["cost_usd"].groupby(pd.to_datetime(net["session"])).sum() if not net.empty else pd.Series(dtype=float)
        transfer = md["transfer_cost"] * md["equity"].shift(1).fillna(st.get("meta", {}).get("equity", 0))
        cum = cost_usd.reindex(md.index).fillna(0.0).add(transfer, fill_value=0.0).cumsum()
        yrs = max((md.index[-1] - md.index[0]).days / 365.25, 1 / 252)
        parts += ["<h2>What trading cost</h2>",
                  f"<p>Spreads and slippage paid so far: <b>${cum.iloc[-1]:,.2f}</b> "
                  f"(about {cum.iloc[-1] / eq / yrs:.2%} of the book a year at this pace), including the weekly "
                  "re-split between strategies.</p>", svg_lines({"cumulative cost $": cum}, "Costs paid", "${:,.0f}")]

    # -- sections that only need the ledger/state, shown even before the first completed day --
    applied = pd.DataFrame({k: v["applied"] for k, v in mlog.items()}).T if mlog else pd.DataFrame()
    if len(applied):
        applied.index = pd.to_datetime(applied.index)
    cur = pd.Series(st.get("meta", {}).get("eff_next", {}), dtype=float).sort_values(ascending=False)
    if len(cur):
        parts += ["<h2>Who the bot trusts now</h2>",
                  "<p>Share of the book in each strategy for the next session (the meta-learner re-splits once a "
                  "week, from realised after-cost returns only; most money stays in SPY until a strategy earns more).</p>",
                  table(cur.rename("share").reset_index().rename(columns={"index": "strategy"}), {"share": "{:.1%}"})]
        if len(applied) >= 2:
            parts.append(svg_lines({c: 100 * applied[c] for c in applied.columns}, "Weekly split (%)", "{:.0f}%"))
        fam = mlog[list(mlog)[-1]].get("families", {}) if mlog else {}
        gain = mlog[list(mlog)[-1]].get("family_gain", {}) if mlog else {}
        if fam:
            parts += ["<h3>Market-regime inputs: how much each one is trusted</h3>",
                      table(pd.DataFrame({"input": list(fam), "weight": list(fam.values()),
                                          "gain vs no-regime split": [gain.get(k, 0.0) for k in fam]}),
                            {"weight": "{:.1%}", "gain vs no-regime split": "{:+.2%}"})]
        ml = [json.loads(x).get("ML", {}) for x in runs.get("expert_info", pd.Series(dtype=str)).dropna()
              if isinstance(x, str) and x.startswith("{")]
        if ml and ml[-1].get("overlay_weights"):
            parts += ["<h3>Web-data feature families inside the ML strategy</h3>",
                      "<p>Weights move with each family's out-of-sample hit rate (rank IC); families that do not "
                      "help fall back on their own.</p>",
                      table(pd.Series(ml[-1]["overlay_weights"]).rename("weight").reset_index()
                            .rename(columns={"index": "family"}), {"weight": "{:.1%}"}),
                      f"<p>ML drift check: trailing out-of-sample IC {ml[-1].get('mean_ic', float('nan')):+.3f}; "
                      f"now using: {html.escape(str(ml[-1].get('used')))}.</p>"]
    if not pos.empty:
        pos = pos.rename(columns={"sym": "symbol"})
        parts += ["<h2>What it holds (net of all strategies)</h2>",
                  table(pos[["symbol", "qty", "price", "value", "weight", "cost"]].head(40),
                        {"qty": "{:.4f}", "price": "{:.2f}", "value": "${:,.0f}", "weight": "{:.2%}",
                         "cost": "{:.2f}"})]
    if not net.empty:
        parts += ["<h2>Recent trades (simulated at the official open)</h2>",
                  table(net.tail(30).iloc[::-1][["session", "side", "sym", "qty", "price", "notional", "cost_usd",
                                                 "reason"]],
                        {"qty": "{:.4f}", "price": "{:.2f}", "notional": "${:,.0f}", "cost_usd": "${:,.2f}"})]

    if not acct_pos.empty or not ostat.empty:
        parts.append("<h2>The real META paper account</h2>")
        if not real.empty:
            parts.append(f"<p>Account equity: <b>${float(real['equity'].iloc[-1]):,.2f}</b> "
                         f"(as of {real['date'].iloc[-1]}).</p>")
        if not acct_pos.empty:
            parts += ["<h3>Open positions</h3>",
                      table(acct_pos[["sym", "qty", "market_value", "avg_entry_price"]],
                            {"qty": "{:.4f}", "market_value": "${:,.2f}", "avg_entry_price": "{:.2f}"})]
        else:
            parts.append("<p>No open positions — everything is cash or queued.</p>")
        if not ostat.empty:
            o = ostat.copy()
            o["session"] = o["client_order_id"].astype(str).str.extract(r"qr-(\d{8})-", expand=False)
            cols = ["session", "sym", "side", "notional", "tif", "status", "filled_qty", "filled_avg_price",
                    "client_order_id"]
            parts += ["<h3>Orders (status synced from Alpaca every tick)</h3>",
                      table(o.tail(30).iloc[::-1][[c for c in cols if c in o]],
                            {"notional": "${:,.2f}", "filled_qty": "{:.4f}", "filled_avg_price": "{:.2f}"})]

    if not mon.empty:
        parts += ["<h2>Intraday watch (gap-downs, halts, filings, stops)</h2>",
                  table(mon.tail(25).iloc[::-1][["time", "sym", "rule", "action", "reason"]])]
    parts += events_section(state, p16)
    rp = replay_dir / "replay.json"
    if rp.exists():
        r = json.loads(rp.read_text())
        d = pd.read_csv(replay_dir / "replay_daily.csv", index_col=0, parse_dates=True)
        lines = {k: 100 * (1 + d[k].fillna(0)).cumprod() for k in ("META", "SPY", "QV50p", "MIX_QVXA", "EQB") if k in d}
        wm = r["window_metrics"]
        parts += ["<h2>What to expect: the one backtest replay (2019-2026)</h2>",
                  "<p>The same learner, run once over 2019-2026 on the strategies' backtested after-cost returns, "
                  "starting cold as it does live. This sets expectations; it is not a live result.</p>",
                  svg_lines(lines, "Replay: growth of 100"),
                  table(pd.DataFrame([{"book": k, "CAGR": v["ar"], "Sharpe": v["sharpe"], "max drawdown": v["mdd"]}
                                      for k, v in wm.items()]), {"CAGR": "{:+.1%}", "Sharpe": "{:.2f}",
                                                                  "max drawdown": "{:+.1%}"})]
    sbooks, sfresh = MA.shadow_books(state, pd.Timestamp.now(tz="UTC"), MA.gate_months())
    if sbooks:
        parts += ["<h2>Forward-paper shadow books (UNVALIDATED)</h2>",
                  "<p class=warn>Record-only rules simulated forward from the day they were switched on, with the same "
                  "cost model as the research leaderboard. No orders are sent. None is validated: the earliest review "
                  "is after 12 months of forward record, and only an information ratio above 0.3 vs SPY with a "
                  "drawdown no worse than SPY's would count.</p>",
                  table(pd.DataFrame([{"book": b["id"], "rule": b["rule"], "start": b["start_date"],
                                       "sessions": b["sessions"], "since start": b["total_return"],
                                       "SPY, same sessions": b["spy_total_return_same_sessions"],
                                       "max drawdown": b["max_drawdown"], "earliest review": b["earliest_review_date"]}
                                      for b in sbooks]),
                        {"since start": "{:+.2%}", "SPY, same sessions": "{:+.2%}", "max drawdown": "{:+.2%}"}),
                  f"<p class=small>Shadow ledger freshness: {html.escape(str(sfresh['freshness']))} "
                  f"(last close {html.escape(str(sfresh['last_close_processed']))}).</p>"]
    if not coll.empty:
        last = json.loads(coll["summary"].iloc[-1])
        parts += ["<h2>Data feeds (last collection)</h2>",
                  table(pd.DataFrame([{"source": k, "result": json.dumps(v)[:160]} for k, v in last.items()]))]
    parts.append("<p class=small>Machine-readable read-only JSON: <a href=\"api/v1/index.json\">api/v1/index.json</a> "
                 "(same unvalidated paper data; not advice).</p>")
    parts.append(f"<p class=small>Config sha256 {html.escape(str(st.get('config_sha256', '— missing with the state')))}. Generated "
                 f"{pd.Timestamp.now(tz='UTC'):%Y-%m-%d %H:%M} UTC by GitHub Actions.</p>")
    out.mkdir(parents=True, exist_ok=True)
    css = ("body{font-family:system-ui,sans-serif;max-width:900px;margin:2em auto;padding:0 1em;color:#222}"
           "table{border-collapse:collapse;font-size:13px;margin:.5em 0}td,th{border:1px solid #ddd;padding:3px 6px}"
           "th{background:#f4f4f4}.warn{background:#fff3cd;padding:.6em;border-radius:4px}.big{font-size:16px}"
           ".small{font-size:11px;color:#777}")
    page = out / "index.html"
    page.write_text(f"<!doctype html><html><head><meta charset=utf-8><title>META paper bot</title>"
                    f"<style>{css}</style></head><body>{''.join(parts)}</body></html>")
    MA.build_api(state, out)
    return page


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", default=str(REPO / "results" / "meta"))
    ap.add_argument("--replay", default=str(REPO / "results" / "phase15"))
    ap.add_argument("--out", default=str(REPO / "site"))
    a = ap.parse_args()
    print(build(Path(a.state), Path(a.out), Path(a.replay)))


if __name__ == "__main__":
    main()
