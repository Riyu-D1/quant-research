"""Phase-16 event flags for the META bot (configs/meta_events.yaml).

items -> flags -> memory -> outcomes -> trust -> policy, one rule for the
live bot (scripts/meta_bot.py) and the backtest (scripts/phase16_us.py):

  extract   rule extractor (keywords + the phase-15 word list for headlines,
            ITEM_SIGN for 8-K items, Form 4 transaction codes) and an
            optional LLM labeller (OpenAI-style chat endpoint, e.g. a local
            llama.cpp server). LLM output is validated field by field; the
            ticker, URL and timestamp always come from the item, never from
            the model.
  memory    append-only tables (flags, actions, outcomes, marks) on a
            webdata.Store; anything with the same append/asof/load methods
            (e.g. a VAULT backend) can replace it.
  outcomes  direction x (stock - SPY) forward return from the first open
            after the flag was available, minus a round-trip cost.
  trust     per (extractor, category), from realised weekly gains of the
            negative flags only; 0 until the edge is proven (t > t_min).
  policy    what a negative flag on a held stock may do (trim / veto, never
            buy), then the hard limits in plain code.
"""
from __future__ import annotations

import hashlib
import json
import re
import time

import numpy as np
import pandas as pd
import requests

from quant_research import micro as MC
from quant_research import webdata as W

ETZ = "America/New_York"
FLAG_COLS = ["flag_id", "item_id", "source", "symbol", "available_at", "category", "direction",
             "confidence", "proposal", "extractor", "url", "text"]

# headline keywords, first match wins (the order of `categories` in the config)
NEWS_RX = {
    "distress": r"bankrupt|chapter 11|\bdefault|delist|going concern|restat|non-reliance|insolven",
    "legal": r"lawsuit|\bsues?\b|\bsued\b|litigation|investigat|\bprobe|subpoena|antitrust|class action"
             r"|settle|\bfined?\b|penalt|indict|fraud",
    "analyst": r"upgrade|downgrade|price target|initiat\w* coverage|overweight|underweight|outperform"
               r"|underperform|reiterat",
    "guidance": r"guidance|outlook|forecast",
    "earnings": r"earnings|\beps\b|quarterly results|\bq[1-4]\b.*results|revenue|\bbeats?\b|\bmiss(es|ed)?\b",
    "deal": r"acqui|merger|\bmerge|buyout|takeover|divest|spin-?off|\bstake\b",
    "management": r"\bceo\b|\bcfo\b|chief executive|chief financial|resign|steps down|appoint",
    "capital": r"offering|buyback|repurchase|dividend|notes due|\bdebt\b|share sale",
    "product": r"\bfda\b|approv|launch|recall|contract|award|partnership|patent",
}
ANALYST_UP = re.compile(r"upgrade|outperform|overweight|\bbuy\b", re.I)
ANALYST_DOWN = re.compile(r"downgrade|underperform|underweight|\bsell\b", re.I)


def flag_id(item_id: str, extractor: str) -> str:
    return hashlib.sha1(f"{item_id}|{extractor}".encode()).hexdigest()[:16]


def proposal(direction: int, confidence: float, cfg: dict) -> str:
    if direction >= 0:
        return "none"
    return "trim" if confidence >= cfg["rule"]["trim_confidence"] else "veto"


def news_label(text: str, cats: list[str]) -> tuple[str, int, float] | None:
    """(category, direction, confidence) of one headline, None if no category."""
    t = str(text or "").lower()
    cat = next((c for c in cats if c in NEWS_RX and re.search(NEWS_RX[c], t)), None)
    if cat is None:
        return None
    if cat == "distress":
        return cat, -1, 0.9
    if cat == "analyst":
        up, down = bool(ANALYST_UP.search(t)), bool(ANALYST_DOWN.search(t))
        if up != down:
            return cat, 1 if up else -1, 0.6
    s = W.sentiment(t)
    return cat, int(np.sign(s)), round(abs(s), 4)


def filing_label(items: str, cfg: dict) -> tuple[str, int, float] | None:
    """An 8-K's most negative mapped item (else its most positive; else 2.02
    as a direction-0 earnings flag)."""
    codes = [i.strip() for i in str(items).split(",")]
    got = [(W.ITEM_SIGN.get(i, 0.0), i) for i in codes if i in cfg["item_category"]]
    if not got:
        return None
    lo, hi = min(got), max(got)
    v, i = lo if lo[0] < 0 else hi
    return cfg["item_category"][i], int(np.sign(v)), abs(v)


def _rows(df: pd.DataFrame, source: str, lab: pd.Series, extractor: str, cfg: dict) -> pd.DataFrame:
    ok = lab.notna()
    if not ok.any():
        return pd.DataFrame(columns=FLAG_COLS)
    d, lab = df[ok], lab[ok]
    out = pd.DataFrame({"item_id": d["item_id"].values, "source": source, "symbol": d["symbol"].values,
                        "available_at": d["available_at"].values,
                        "category": [x[0] for x in lab], "direction": [x[1] for x in lab],
                        "confidence": [x[2] for x in lab], "extractor": extractor,
                        "url": d["url"].values, "text": d["text"].str.slice(0, 200).values})
    out["proposal"] = [proposal(a, b, cfg) for a, b in zip(out["direction"], out["confidence"])]
    out["flag_id"] = [flag_id(i, extractor) for i in out["item_id"]]
    return out[FLAG_COLS]


def rule_flags(news: pd.DataFrame, filings: pd.DataFrame, insider: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Normalised item frames -> flags.
    news:    item_id, symbol, available_at, text, url (one row per symbol;
             item_id is unique per (item, symbol))
    filings: item_id, symbol, available_at, items, url
    insider: item_id, symbol, available_at, code, usd, insider (officer or
             director), url — one row per Form 4 transaction line."""
    cats, out = cfg["categories"], []
    if len(news):
        uniq = news.drop_duplicates("text")["text"]
        lab = dict(zip(uniq, uniq.map(lambda t: news_label(t, cats))))
        out.append(_rows(news, "news", news["text"].map(lab), "rule", cfg))
    if len(filings):
        out.append(_rows(filings.assign(text=filings["items"]), "sec_8k",
                         filings["items"].map(lambda x: filing_label(x, cfg)), "rule", cfg))
    if len(insider):
        g = insider.assign(buy=insider["usd"].where(insider["code"] == "P", 0.0),
                           sell=insider["usd"].where((insider["code"] == "S") & insider["insider"], 0.0)) \
            .groupby("item_id").agg(symbol=("symbol", "first"), available_at=("available_at", "first"),
                                    url=("url", "first"), buy=("buy", "sum"), sell=("sell", "sum")).reset_index()

        def lab(r):
            if r.buy > 0:
                return "insider_buy", 1, round(min(1.0, r.buy / 1e6), 4)
            if r.sell >= cfg["rule"]["insider_sell_usd"]:
                return "insider_sell", -1, round(min(1.0, r.sell / 1e7), 4)
            return None
        g["text"] = [f"Form 4: buys ${b:,.0f}, sales ${s:,.0f}" for b, s in zip(g["buy"], g["sell"])]
        out.append(_rows(g, "form4", pd.Series([lab(r) for r in g.itertuples()], index=g.index, dtype=object),
                         "rule", cfg))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=FLAG_COLS)


# ---------------------------------------------------------------------------
# LLM labeller (shadow, or the acting extractor when configured)


def llm_schema(cats: list[str]) -> dict:
    return {"type": "object", "additionalProperties": False,
            "required": ["category", "direction", "confidence", "proposal"],
            "properties": {"category": {"type": "string", "enum": cats + ["other"]},
                           "direction": {"type": "integer", "enum": [-1, 0, 1]},
                           "confidence": {"type": "number"},
                           "proposal": {"type": "string", "enum": ["none", "veto", "trim"]}}}


def llm_prompt(sym: str, text: str, cats: list[str]) -> list[dict]:
    return [{"role": "system", "content": "You label one news headline for a long-only stock bot. "
                                          "Answer with one JSON object and nothing else."},
            {"role": "user", "content": (
                f"Ticker: {sym}\nHeadline: {text}\n"
                f"category: one of {', '.join(cats)}, or other.\n"
                "direction: -1 if the news is bad for this stock, 1 if good, 0 if unclear.\n"
                "confidence: 0 to 1.\n"
                "proposal: trim (sell part now), veto (do not buy more) or none.")}]


def validate(raw: str, cats: list[str]) -> dict | None:
    """Model text -> {category, direction, confidence, proposal}, or None.
    Unknown keys are ignored, so a model cannot set the ticker, URL, time,
    size or anything else; a non-negative direction never proposes."""
    try:
        d = json.loads(raw)
        cat, dr, cf, pr = d["category"], int(d["direction"]), float(d["confidence"]), str(d["proposal"])
    except (ValueError, TypeError, KeyError):
        return None
    if cat not in cats or dr not in (-1, 0, 1) or not np.isfinite(cf) or pr not in ("none", "veto", "trim"):
        return None
    return {"category": cat, "direction": dr, "confidence": round(min(max(cf, 0.0), 1.0), 4),
            "proposal": pr if dr < 0 else "none"}


def llm_flags(news: pd.DataFrame, cfg: dict, post=requests.post, limit: int | None = None,
              first: set[str] | None = None, token: str = "", sleep=time.sleep) -> tuple[pd.DataFrame, dict]:
    """Label up to `limit` (default llm.max_items_per_run) news rows through
    the chat endpoint — symbols in `first` (the held names) first, then
    newest first — one request every llm.min_interval_s. Returns (flags,
    stats: asked / valid / failed / seconds)."""
    c, cats = cfg["llm"], cfg["categories"]
    ext = f"llm:{c['model']}"
    n = c["max_items_per_run"] if limit is None else min(limit, c["max_items_per_run"])
    todo = news.assign(_later=~news["symbol"].isin(first or set())) \
        .sort_values(["_later", "available_at"], ascending=[True, False]).head(max(n, 0))
    hdr = {"Authorization": f"Bearer {token}"} if token else {}
    rows, st, t0 = [], {"asked": 0, "valid": 0, "failed": 0}, pd.Timestamp.now()
    for r in todo.itertuples():
        if st["asked"]:
            sleep(c.get("min_interval_s", 0.0))
        st["asked"] += 1
        try:
            resp = post(f"{c['base_url']}/chat/completions", timeout=c["timeout_s"], headers=hdr, json={
                "model": c["model"], "temperature": 0, "max_tokens": 80,
                "messages": llm_prompt(r.symbol, r.text, cats),
                "response_format": {"type": "json_schema",
                                    "json_schema": {"name": "flag", "strict": True, "schema": llm_schema(cats)}}})
            resp.raise_for_status()
            v = validate(resp.json()["choices"][0]["message"]["content"], cats)
        except (requests.RequestException, KeyError, IndexError, TypeError, ValueError) as e:
            st["failed"] += 1
            st["last_error"] = f"{type(e).__name__}: {e}"[:160]
            continue
        if v is None:
            continue
        st["valid"] += 1
        rows.append({"flag_id": flag_id(r.item_id, ext), "item_id": r.item_id, "source": "news",
                     "symbol": r.symbol, "available_at": r.available_at, **v, "extractor": ext,
                     "url": r.url, "text": str(r.text)[:200]})
    st["seconds"] = round((pd.Timestamp.now() - t0).total_seconds(), 1)
    return pd.DataFrame(rows, columns=FLAG_COLS), st


# ---------------------------------------------------------------------------
# live items (data/web tables) -> normalised frames


def _avail(published: pd.Series, first_seen: pd.Series) -> pd.Series:
    """When we could have acted: the later of publication and first sight."""
    p = pd.to_datetime(published, utc=True, errors="coerce")
    f = pd.to_datetime(first_seen, utc=True)
    return pd.concat([p.fillna(f), f], axis=1).max(axis=1).dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def live_items(store: W.Store, since: pd.Timestamp, now: pd.Timestamp, universe: set[str]
               ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """News (Alpaca + press RSS), 8-K and Form 4 rows first seen in (since, now]."""
    def new(t, key=None):
        df = store.asof(t, now, key)
        return df[pd.to_datetime(df["first_seen"], utc=True) > since] if len(df) else df
    news = []
    a = new("alpaca_news", ["id"])
    if len(a):
        a = a.assign(symbol=a["symbols"].str.split(" ")).explode("symbol")
        news.append(pd.DataFrame({"item_id": "alpaca:" + a["id"] + ":" + a["symbol"], "symbol": a["symbol"].values,
                                  "available_at": _avail(a["created_at"], a["first_seen"]).values,
                                  "text": a["headline"].values, "url": a["url"].values}))
    p = new("press", ["link"])
    if len(p):
        p = p.assign(symbol=p["tickers"].str.split(" ")).explode("symbol")
        news.append(pd.DataFrame({"item_id": "press:" + p["link"] + ":" + p["symbol"], "symbol": p["symbol"].values,
                                  "available_at": _avail(p["published"], p["first_seen"]).values,
                                  "text": p["title"].values, "url": p["link"].values}))
    news = pd.concat(news, ignore_index=True) if news else pd.DataFrame(
        columns=["item_id", "symbol", "available_at", "text", "url"])
    news = news[news["symbol"].isin(universe)]
    e = new("sec_8k", ["accession"])
    fl = store.load("filings")
    path = dict(zip(fl["accession"], fl["path"])) if len(fl) else {}
    filings = pd.DataFrame({"item_id": "8k:" + e["accession"], "symbol": e["symbol"],
                            "available_at": _avail(e["accepted"], e["first_seen"]), "items": e["items"],
                            "url": [f"https://www.sec.gov/Archives/{path[x]}" if x in path else
                                    f"https://www.sec.gov/edgar/search/#/q=%22{x}%22" for x in e["accession"]]}
                           ) if len(e) else pd.DataFrame(columns=["item_id", "symbol", "available_at", "items", "url"])
    i = new("insider", ["accession", "line"])
    insider = pd.DataFrame({"item_id": "form4:" + i["accession"], "symbol": i["symbol"],
                            "available_at": _avail(i["first_seen"], i["first_seen"]), "code": i["code"],
                            "usd": pd.to_numeric(i["shares"], errors="coerce") * pd.to_numeric(i["price"], errors="coerce"),
                            "insider": (i["officer"] == "True") | (i["director"] == "True"),
                            "url": [f"https://www.sec.gov/Archives/{path[x]}" if x in path else "" for x in i["accession"]]}
                           ) if len(i) else pd.DataFrame(columns=["item_id", "symbol", "available_at", "code", "usd",
                                                                    "insider", "url"])
    return news, filings[filings["symbol"].isin(universe)], insider[insider["symbol"].isin(universe)]


def fetch_alpaca_news(key: str, secret: str, start: pd.Timestamp, end: pd.Timestamp, cfg: dict,
                      get=requests.get) -> pd.DataFrame:
    """Alpaca news in [start, end], newest pages first: id, created_at,
    headline, symbols (space separated), url, source."""
    c = cfg["sources"]["alpaca_news"]
    hdr = {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}
    params = {"start": f"{start:%Y-%m-%dT%H:%M:%SZ}", "end": f"{end:%Y-%m-%dT%H:%M:%SZ}",
              "limit": c["page_limit"], "sort": "desc"}
    rows = []
    for _ in range(c["max_pages"]):
        r = get(c["url"], headers=hdr, params=params, timeout=30)
        r.raise_for_status()
        d = r.json()
        rows += [{"id": str(a["id"]), "created_at": a.get("created_at", ""), "headline": a.get("headline", ""),
                  "symbols": " ".join(s.replace(".", "-") for s in a.get("symbols") or []),
                  "url": a.get("url", ""), "source": a.get("source", "")} for a in d.get("news", [])]
        if not d.get("next_page_token"):
            break
        params["page_token"] = d["next_page_token"]
    return pd.DataFrame(rows, columns=["id", "created_at", "headline", "symbols", "url", "source"])


# ---------------------------------------------------------------------------
# memory


class Memory:
    """The bot's event memory: flags, actions, outcomes, 1h price marks.
    Append-only (webdata.Store semantics: every row keeps first_seen and is
    never revised in place). `verify` fails loudly if a table has fewer
    rows than the state recorded — memory lost in a save/restore."""
    KEYS = {"flags": ["flag_id"], "actions": ["flag_id"], "outcomes": ["flag_id", "horizon"],
            "marks": ["flag_id"]}

    def __init__(self, store):
        self.store = store

    def add(self, table: str, df: pd.DataFrame, now: pd.Timestamp) -> int:
        return self.store.append(table, df, self.KEYS[table], now)

    def get(self, table: str) -> pd.DataFrame:
        df = self.store.load(table)
        return df.drop_duplicates(self.KEYS[table], keep="last") if len(df) else df

    def counts(self) -> dict[str, int]:
        return {t: len(self.store.load(t)) for t in self.KEYS}

    def verify(self, expected: dict[str, int]) -> None:
        have = self.counts()
        short = {t: (have.get(t, 0), n) for t, n in expected.items() if have.get(t, 0) < n}
        if short:
            raise RuntimeError(f"event memory is missing rows (have, recorded): {short} — the state "
                               "branch lost results/meta/memory. Restore it from a meta-tick artifact.")


# ---------------------------------------------------------------------------
# outcomes


def cost_panel(close: pd.DataFrame, volume: pd.DataFrame, flat_bps: float) -> pd.DataFrame:
    """days x symbols per-side cost of a fill AFTER that day (experts.cost_rates,
    vectorised; no volume -> the widest bucket)."""
    dv = (close * volume).values
    bps = np.full(dv.shape, MC.HALF_SPREAD_BUCKETS[-1][1])
    for floor, b in reversed(MC.HALF_SPREAD_BUCKETS):
        bps = np.where(np.nan_to_num(dv, nan=-1.0) >= floor, b, bps)
    return pd.DataFrame((bps + flat_bps) / 1e4, index=close.index, columns=close.columns)


def utc_ns(t) -> np.ndarray:
    """Times (strings, Timestamps) -> int64 UTC nanoseconds."""
    return pd.to_datetime(pd.Series(t), utc=True).astype("int64").values


def open_times(days: pd.DatetimeIndex) -> np.ndarray:
    """int64 UTC ns of each session's 09:30 ET open."""
    return utc_ns([pd.Timestamp(f"{d:%Y-%m-%d} 09:30").tz_localize(ETZ) for d in days])


def forward(flags: pd.DataFrame, open_: pd.DataFrame, cost: pd.DataFrame, core: str, horizons: dict[str, int],
            last: pd.Timestamp | None = None) -> pd.DataFrame:
    """Daily-horizon outcomes of every flag whose exit open is <= `last`:
    entry = first open strictly after available_at; gain = direction x
    (r_stock - r_core) - 2 x (cost_stock + cost_core) at the entry day's
    prior-day rates. Direction-0 flags and unpriced names are skipped."""
    cols = ["flag_id", "horizon", "entry", "exit", "r_sym", "r_spy", "excess", "cost", "gain"]
    f = flags[(flags["direction"].astype(int) != 0) & flags["symbol"].isin(open_.columns)]
    if f.empty:
        return pd.DataFrame(columns=cols)
    days = open_.index
    i0 = np.searchsorted(open_times(days), utc_ns(f["available_at"]), side="right")
    j = open_.columns.get_indexer(f["symbol"])
    jc = open_.columns.get_loc(core)
    O, Cs = open_.values, cost.reindex(index=days, columns=open_.columns).values
    n_last = len(days) - 1 if last is None else days.searchsorted(last, side="right") - 1
    out = []
    for name, h in horizons.items():
        ok = (i0 >= 1) & (i0 + h <= n_last)
        a, b, jj = i0[ok], i0[ok] + h, j[ok]
        r = O[b, jj] / O[a, jj] - 1
        rc = O[b, jc] / O[a, jc] - 1
        c = 2 * (Cs[a - 1, jj] + Cs[a - 1, jc])
        dr = f["direction"].astype(int).values[ok]
        g = pd.DataFrame({"flag_id": f["flag_id"].values[ok], "horizon": name, "entry": days[a].strftime("%Y-%m-%d"),
                          "exit": days[b].strftime("%Y-%m-%d"), "r_sym": r, "r_spy": rc, "excess": r - rc,
                          "cost": c, "gain": dr * (r - rc) - c})
        out.append(g[np.isfinite(g["gain"])])
    return pd.concat(out, ignore_index=True)[cols]


# ---------------------------------------------------------------------------
# trust


def weekly_gains(outcomes: pd.DataFrame, flags: pd.DataFrame, horizon: str) -> pd.DataFrame:
    """weeks (Monday of the exit week) x (extractor, category): mean gain of
    the NEGATIVE flags whose `horizon` label exited that week."""
    o = outcomes[outcomes["horizon"] == horizon].merge(
        flags[["flag_id", "extractor", "category", "direction"]], on="flag_id")
    o = o[o["direction"].astype(int) < 0]
    if o.empty:
        return pd.DataFrame()
    ex = pd.to_datetime(o["exit"])
    wk = (ex - pd.to_timedelta(ex.dt.weekday, unit="D")).dt.normalize()
    return o.assign(week=wk.values, gain=o["gain"].astype(float)).pivot_table(
        index="week", columns=["extractor", "category"], values="gain", aggfunc="mean").sort_index()


def trust_from_weekly(G: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Per (extractor, category): weeks, discounted mean, t and trust."""
    c = cfg["trust"]
    rows = []
    gam = 0.5 ** (1.0 / c["halflife_weeks"])
    for k in G.columns:
        s = G[k].dropna()
        n = len(s)
        if n < 2:
            m, t = (float(s.mean()) if n else np.nan), np.nan
        else:
            age = (G.index[-1] - s.index).days.values / 7.0
            w = gam ** age
            m = float(np.sum(w * s.values) / w.sum())
            var = float(np.sum(w * (s.values - m) ** 2) / w.sum())
            n_eff = w.sum() ** 2 / np.sum(w ** 2)
            t = m / np.sqrt(var / n_eff) if var > 0 else np.nan
        tr = 0.0 if n < c["min_weeks"] or not np.isfinite(t) else \
            float(np.clip((t - c["t_min"]) / (c["t_full"] - c["t_min"]), 0.0, 1.0))
        rows.append({"extractor": k[0], "category": k[1], "weeks": n, "mean_gain": m, "t": t, "trust": tr})
    return pd.DataFrame(rows, columns=["extractor", "category", "weeks", "mean_gain", "t", "trust"])


def trust_now(memory: Memory, cfg: dict, now: pd.Timestamp) -> pd.DataFrame:
    """Trust from completed weeks only (exit week before now's week)."""
    o, f = memory.get("outcomes"), memory.get("flags")
    if o.empty or f.empty:
        return pd.DataFrame(columns=["extractor", "category", "weeks", "mean_gain", "t", "trust"])
    G = weekly_gains(o, f, cfg["trust"]["horizon"])
    n = pd.Timestamp(now).tz_convert(ETZ).tz_localize(None).normalize()
    G = G[G.index < n - pd.Timedelta(days=n.weekday())] if len(G) else G
    return trust_from_weekly(G, cfg) if len(G) else trust_from_weekly(pd.DataFrame(), cfg)


# ---------------------------------------------------------------------------
# policy + hard limits


def decide(flag: dict, trust: float, cfg: dict) -> tuple[str, float, str]:
    """(action, fraction, reason) for one flag on a held stock."""
    p = cfg["policy"]
    if int(flag["direction"]) >= 0 or flag["proposal"] == "none":
        return "none", 0.0, "not a negative flag"
    if trust <= 0:
        return "none", 0.0, f"{flag['category']} not trusted yet ({flag['extractor']})"
    frac = p["max_trim_frac"] * trust
    if flag["proposal"] == "trim" and frac >= p["min_trim_frac"]:
        return "trim", round(frac, 4), f"{flag['category']} flag, trust {trust:.2f}"
    return "veto", 0.0, f"{flag['category']} flag, trust {trust:.2f}: no buy-back for the cool-off"


def limit(acts: list[dict], weights: dict[str, float], cfg: dict, room: int, used_turnover: float
          ) -> tuple[list[dict], list[dict]]:
    """Hard limits on proposed trims ({sym, frac, ...}, in priority order):
    fraction in (0, 1] (never more than held: no shorting), the daily
    action room and the daily turnover cap (sum of frac x weight). Returns
    (kept, refused); refused rows carry the reason."""
    cap = cfg["hard_limits"]["max_daily_turnover"]
    kept, refused = [], []
    for a in acts:
        a = {**a, "frac": float(min(max(a["frac"], 0.0), 1.0))}
        t = a["frac"] * weights.get(a["sym"], 0.0)
        if a["frac"] <= 0:
            refused.append({**a, "why": "zero fraction"})
        elif len(kept) >= room:
            refused.append({**a, "why": "daily action cap"})
        elif used_turnover + t > cap + 1e-12:
            refused.append({**a, "why": f"daily turnover cap {cap:.0%}"})
        else:
            kept.append(a)
            used_turnover += t
    return kept, refused


def name_caps(weights: dict[str, float], protected: set[str], cfg: dict) -> list[dict]:
    """Stocks above the net META weight cap -> trim back to the cap."""
    cap = cfg["hard_limits"]["max_name_weight"]
    return [{"sym": s, "frac": round(1 - cap / w, 6), "rule": "cap",
             "reason": f"{s} is {w:.1%} of META (cap {cap:.0%})"}
            for s, w in sorted(weights.items()) if s not in protected and w > cap]
