"""Phase-15 web data pipeline: free, keyless, polite, point in time.

Fetcher   robots.txt honoured per host (unreadable 401/403 -> disallowed,
          missing 404 -> allowed, network failure -> not verified -> skipped),
          per-host minimum interval, on-disk cache with a TTL, a declared
          User-Agent (the SEC fair-access policy asks for one).
Store     append-only CSV tables under data/web/. Every row carries
          `first_seen` (UTC, when this pipeline first saw it). A row is never
          revised in place: a changed value for the same key is a new row
          with a new first_seen, and readers take values as of a time.
Parsers   pure functions on saved text (tests run them on fixtures):
          EDGAR daily form index, filing headers (8-K items + acceptance
          time), Form 4 XML, submissions JSON, RSS/Atom, GDELT DOC JSON, FRED
          CSV. Rule-based NLP: a finance word list for headline sentiment
          and a sign per 8-K item.
Features  per-name families for the ML overlay and market series for the
          regime layer, all read as of a time from `first_seen`.
"""
from __future__ import annotations

import hashlib
import io
import json
import re
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import requests

from quant_research import edgar as E

ETZ = "America/New_York"


class Blocked(Exception):
    """robots.txt (or an unreadable one) forbids the URL."""


class Resp:
    def __init__(self, content: bytes, status: int = 200):
        self.content, self.status_code = content, status

    @property
    def text(self) -> str:
        return self.content.decode("utf-8", errors="replace")

    def json(self):
        return json.loads(self.content)


def robots_allows(text: str, ua: str, url: str) -> bool:
    """RFC 9309 / Google semantics (the stdlib parser drops rules after a
    blank line and has no wildcards, which misreads sec.gov's file): the
    group of the most specific matching user-agent (else `*`), longest
    matching rule wins, Allow wins a tie, `*` and `$` wildcards."""
    groups, cur, in_agents = [], None, False
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if ":" not in line:
            continue
        k, v = (x.strip() for x in line.split(":", 1))
        k = k.lower()
        if k == "user-agent":
            if not in_agents:
                cur = {"agents": [], "rules": []}
                groups.append(cur)
            cur["agents"].append(v.lower())
            in_agents = True
        elif k in ("allow", "disallow") and cur is not None:
            in_agents = False
            if v:
                cur["rules"].append((k == "allow", v))
    name = ua.split("/")[0].lower()
    mine = [g for g in groups if any(a != "*" and a in name for a in g["agents"])] or \
        [g for g in groups if "*" in g["agents"]]
    u = urlparse(url)
    path = (u.path or "/") + (f"?{u.query}" if u.query else "")
    best = (-1, True)
    for g in mine:
        for allow, pat in g["rules"]:
            rx = re.escape(pat).replace(r"\*", ".*")
            rx = rx[:-2] + "$" if rx.endswith(r"\$") else rx
            if re.match(rx, path) and (len(pat) > best[0] or (len(pat) == best[0] and allow)):
                best = (len(pat), allow)
    return best[1]


class Fetcher:
    """Polite GET. `offline` = {url: bytes|str} serves fixtures (tests);
    a URL missing from it is a 404, so tests never touch the web."""

    def __init__(self, web: dict, cache_dir: Path | None = None, offline: dict | None = None):
        self.ua, self.gap = web["user_agent"], web["min_interval_s"]
        self.ttl = 60.0 * web.get("cache_ttl_min", 25)
        self.cache, self.offline = cache_dir, offline
        self.s = requests.Session()
        self.s.headers.update({"User-Agent": self.ua, "Accept-Encoding": "gzip, deflate"})
        self.robots: dict[str, str | bool] = {}
        self.last: dict[str, float] = {}
        self.requests = 0

    def _raw(self, url: str) -> Resp:
        if self.offline is not None:
            if url not in self.offline:
                return Resp(b"", 404)             # a missing fixture behaves like a missing page
            v = self.offline[url]
            return v if isinstance(v, Resp) else Resp(v.encode() if isinstance(v, str) else v)
        host = urlparse(url).netloc
        for attempt in range(4):
            wait = self.gap.get(host, self.gap["default"]) - (time.time() - self.last.get(host, 0.0))
            if wait > 0:
                time.sleep(wait)
            r = self.s.get(url, timeout=60)
            self.last[host], self.requests = time.time(), self.requests + 1
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(2.0 * (attempt + 1))
                continue
            return Resp(r.content, r.status_code)
        return Resp(b"", 503)

    def allowed(self, url: str) -> bool:
        u = urlparse(url)
        host = f"{u.scheme}://{u.netloc}"
        if host not in self.robots:
            try:
                r = self._raw(f"{host}/robots.txt")
            except requests.RequestException:
                r = Resp(b"", 599)
            if r.status_code in (401, 403) or r.status_code >= 500:
                self.robots[host] = False         # unreadable -> can't verify -> don't fetch
            elif r.status_code >= 400:
                self.robots[host] = True          # no robots.txt -> allowed
            else:
                self.robots[host] = r.text
        rp = self.robots[host]
        return rp if isinstance(rp, bool) else robots_allows(rp, self.ua, url)

    def get(self, url: str, ttl_s: float | None = None) -> Resp:
        if not self.allowed(url):
            raise Blocked(f"robots.txt disallows {url}")
        path = self.cache / hashlib.sha1(url.encode()).hexdigest() if self.cache else None
        ttl = self.ttl if ttl_s is None else ttl_s
        if path and path.exists() and time.time() - path.stat().st_mtime < ttl:
            return Resp(path.read_bytes())
        r = self._raw(url)
        if r.status_code >= 400:
            raise requests.HTTPError(f"{r.status_code} {url}", response=r)
        if path:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(r.content)
        return r


# ---------------------------------------------------------------------------
# point-in-time store


class Store:
    def __init__(self, root: Path):
        self.root = Path(root)

    def path(self, table: str) -> Path:
        return self.root / f"{table}.csv"

    def load(self, table: str) -> pd.DataFrame:
        p = self.path(table)
        return pd.read_csv(p, dtype=str, keep_default_na=False) if p.exists() else pd.DataFrame()

    def append(self, table: str, df: pd.DataFrame, key: list[str], seen: pd.Timestamp) -> int:
        """Add rows that are new, or whose values differ from the key's
        latest row. Existing rows are never touched."""
        if df is None or df.empty:
            return 0
        new = df.astype(str).replace({"nan": "", "None": "", "NaT": ""})
        old = self.load(table)
        if not old.empty:
            cols = [c for c in new.columns if c in old.columns]
            last = old.drop_duplicates(key, keep="last").set_index(key)[[c for c in cols if c not in key]]
            nk = new.set_index(key)
            same = nk.index.isin(last.index)
            if same.any():
                prev = last.reindex(nk.index[same])
                unchanged = (prev.values == nk.loc[same, prev.columns].values).all(axis=1)
                drop = np.zeros(len(nk), dtype=bool)
                drop[np.flatnonzero(same)[unchanged]] = True
                new = new[~drop]
        new = new.drop_duplicates(key, keep="last")
        if new.empty:
            return 0
        new = new.assign(first_seen=pd.Timestamp(seen).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ"))
        out = pd.concat([old, new], ignore_index=True) if not old.empty else new
        self.root.mkdir(parents=True, exist_ok=True)
        out.to_csv(self.path(table), index=False)
        return len(new)

    def replace(self, table: str, df: pd.DataFrame) -> None:
        """Rewrite a table (memory pruning only; everything else appends)."""
        self.root.mkdir(parents=True, exist_ok=True)
        df.to_csv(self.path(table), index=False)

    def nbytes(self) -> int:
        return sum(p.stat().st_size for p in self.root.glob("*.csv")) if self.root.exists() else 0

    def asof(self, table: str, t: pd.Timestamp, key: list[str] | None = None) -> pd.DataFrame:
        """Rows first seen at or before t (UTC); with `key`, the latest
        version per key as known at t."""
        df = self.load(table)
        if df.empty:
            return df
        fs = pd.to_datetime(df["first_seen"], utc=True)
        df = df[fs <= pd.Timestamp(t).tz_convert("UTC")]
        return df.drop_duplicates(key, keep="last") if key else df


# ---------------------------------------------------------------------------
# parsers (pure)

_IDX = re.compile(r"^(\S+(?: \S+)?)\s{2,}(.+?)\s{2,}(\d+)\s+(\d{8})\s+(edgar/\S+)\s*$")


def parse_daily_index(text: str, forms: list[str]) -> pd.DataFrame:
    """EDGAR daily form index (form.YYYYMMDD.idx) -> form, company, cik,
    filed, path, accession."""
    rows = []
    for ln in text.splitlines():
        m = _IDX.match(ln)
        if m and m.group(1) in forms:
            path = m.group(5)
            rows.append({"form": m.group(1), "company": m.group(2).strip(), "cik": int(m.group(3)),
                         "filed": f"{m.group(4)[:4]}-{m.group(4)[4:6]}-{m.group(4)[6:]}", "path": path,
                         "accession": path.rsplit("/", 1)[-1].removesuffix(".txt")})
    return pd.DataFrame(rows, columns=["form", "company", "cik", "filed", "path", "accession"])


def parse_header(sgml: str) -> dict:
    """Filing header (.hdr.sgml): acceptance time (US/Eastern in the
    header) -> UTC, 8-K item codes, form."""
    acc = re.search(r"<ACCEPTANCE-DATETIME>(\d{14})", sgml)
    t = pd.Timestamp(acc.group(1)).tz_localize(ETZ).tz_convert("UTC") if acc else None
    return {"accepted": t.strftime("%Y-%m-%dT%H:%M:%SZ") if t is not None else "",
            "items": ",".join(re.findall(r"<ITEMS>([\d.]+)", sgml)),
            "form": (re.search(r"<TYPE>(\S+)", sgml) or [None, ""])[1]}


def _loc(el) -> str:
    return el.tag.split("}")[-1]


def parse_form4(txt: str) -> pd.DataFrame:
    """Non-derivative transactions of a Form 4 submission (.txt with the
    <ownershipDocument> XML)."""
    m = re.search(r"<ownershipDocument>.*?</ownershipDocument>", txt, re.DOTALL)
    cols = ["issuer_cik", "ticker", "owner", "officer", "director", "date", "code", "shares", "price", "ad"]
    if not m:
        return pd.DataFrame(columns=cols)
    root = ET.fromstring(m.group(0))

    def tx(el, path):
        x = el.find(path)
        return (x.text or "").strip() if x is not None and x.text else ""

    owner = tx(root, "reportingOwner/reportingOwnerId/rptOwnerName")
    rel = root.find("reportingOwner/reportingOwnerRelationship")
    flag = lambda k: tx(rel, k).lower() in ("1", "true") if rel is not None else False
    rows = []
    for t in root.iter("nonDerivativeTransaction"):
        rows.append({"issuer_cik": int(tx(root, "issuer/issuerCik") or 0),
                     "ticker": tx(root, "issuer/issuerTradingSymbol").upper(), "owner": owner,
                     "officer": flag("isOfficer"), "director": flag("isDirector"),
                     "date": tx(t, "transactionDate/value"), "code": tx(t, "transactionCoding/transactionCode"),
                     "shares": float(tx(t, "transactionAmounts/transactionShares/value") or 0),
                     "price": float(tx(t, "transactionAmounts/transactionPricePerShare/value") or 0),
                     "ad": tx(t, "transactionAmounts/transactionAcquiredDisposedCode/value")})
    return pd.DataFrame(rows, columns=cols)


def parse_submissions(d: dict) -> pd.DataFrame:
    """data.sec.gov submissions JSON (recent block) -> form, accession,
    accepted (UTC), items."""
    r = d.get("filings", {}).get("recent", {})
    n = len(r.get("accessionNumber", []))
    return pd.DataFrame({"form": r.get("form", [""] * n), "accession": r.get("accessionNumber", []),
                         "accepted": r.get("acceptanceDateTime", [""] * n), "items": r.get("items", [""] * n)})


def parse_rss(text: str) -> pd.DataFrame:
    """RSS 2.0 or Atom -> title, link, published (UTC), summary."""
    root = ET.fromstring(text.encode() if isinstance(text, str) else text)
    rows = []
    for it in root.iter():
        if _loc(it) not in ("item", "entry"):
            continue
        f = {_loc(c): c for c in it}
        link = f.get("link")
        href = (link.get("href") or link.text) if link is not None else ""
        when = f.get("pubDate", f.get("published", f.get("updated")))
        rows.append({"title": (f["title"].text or "").strip() if "title" in f else "",
                     "link": (href or "").strip(),
                     "published": _utc(when.text) if when is not None and when.text else "",
                     "summary": re.sub(r"<[^>]+>", " ", (f.get("description", f.get("summary")).text or ""))
                     if f.get("description", f.get("summary")) is not None else ""})
    return pd.DataFrame(rows, columns=["title", "link", "published", "summary"])


def _utc(s: str) -> str:
    try:
        return pd.Timestamp(pd.to_datetime(s, utc=True)).strftime("%Y-%m-%dT%H:%M:%SZ")
    except (ValueError, TypeError):
        return ""


_TICK = re.compile(r"\((?:NYSE American|NYSE|NASDAQ|Nasdaq|NasdaqGS|NasdaqGM|Cboe BZX)\s*:\s*([A-Z][A-Z.\-]{0,5})")


def tickers_in(text: str) -> list[str]:
    """Exchange tags in press-release text: "(NYSE: CAG)" -> CAG."""
    return sorted({t.replace(".", "-") for t in _TICK.findall(text or "")})


def parse_gdelt_tone(text: str) -> pd.Series:
    """GDELT DOC 2.0 mode=timelinetone -> date -> average tone. GDELT
    answers rate-limited calls with plain text; that is an empty series."""
    try:
        d = json.loads(text)
    except ValueError:
        return pd.Series(dtype=float)
    pts = [p for s in d.get("timeline", []) for p in s.get("data", [])]
    s = pd.Series({pd.Timestamp(p["date"][:8]): float(p["value"]) for p in pts}, dtype=float)
    return s.groupby(level=0).mean().sort_index()


def parse_gdelt_articles(text: str) -> pd.DataFrame:
    try:
        d = json.loads(text)
    except ValueError:
        return pd.DataFrame(columns=["title", "url", "seen", "domain"])
    return pd.DataFrame([{"title": a.get("title", ""), "url": a.get("url", ""),
                          "seen": _utc(a.get("seendate", "").replace("T", " ").replace("Z", "")),
                          "domain": a.get("domain", "")} for a in d.get("articles", [])],
                        columns=["title", "url", "seen", "domain"])


def parse_fred(text: str) -> pd.Series:
    df = pd.read_csv(io.StringIO(text))
    s = pd.to_numeric(df.iloc[:, 1], errors="coerce")
    s.index = pd.to_datetime(df.iloc[:, 0])
    return s.dropna()


# ---------------------------------------------------------------------------
# rule-based NLP

POS = set(["beat", "beats", "exceeded", "exceeds", "record", "growth", "grew", "raises", "raised", "upgrade", "upgraded", "strong", "stronger", "gain", "gains", "improved", "improvement", "profit", "profitable", "surge", "surged", "outperform", "expansion", "accelerate", "accelerated", "approval", "approved", "award", "awarded", "wins", "win", "milestone", "breakthrough", "increase", "increased", "dividend", "repurchase", "buyback", "robust", "momentum", "higher", "exceed", "favorable", "successful", "success", "launch"])
NEG = set(["miss", "missed", "misses", "decline", "declined", "declines", "loss", "losses", "lower", "cut", "cuts", "downgrade", "downgraded", "weak", "weaker", "lawsuit", "litigation", "investigation", "subpoena", "recall", "recalled", "delay", "delayed", "impairment", "restatement", "restate", "fraud", "bankruptcy", "default", "defaulted", "layoffs", "layoff", "resign", "resigned", "resignation", "warning", "warns", "warned", "suspend", "suspended", "halt", "halted", "delisting", "deficiency", "probe", "penalty", "fine", "fined", "shortfall", "plunge", "plunged", "slump", "negative", "adverse", "terminated", "termination", "withdraw", "withdrawn"])

# 8-K items: a predeclared sign (tag only = 0). 2.02 = earnings release.
ITEM_SIGN = {"1.01": 0.25, "1.02": -0.25, "1.03": -1.0, "1.05": -0.5, "2.01": 0.25, "2.02": 0.0,
             "2.03": 0.0, "2.04": -0.5, "2.05": -0.5, "2.06": -1.0, "3.01": -1.0, "3.03": -0.25,
             "4.01": -0.5, "4.02": -1.0, "5.01": 0.0, "5.02": -0.25, "5.03": 0.0, "7.01": 0.0,
             "8.01": 0.0, "9.01": 0.0}


def sentiment(text: str) -> float:
    """(positive - negative) / (positive + negative) word hits, 0 if none."""
    w = re.findall(r"[a-z]+", (text or "").lower())
    p, n = sum(x in POS for x in w), sum(x in NEG for x in w)
    return 0.0 if p + n == 0 else (p - n) / (p + n)


def item_score(items: str) -> float:
    return float(sum(ITEM_SIGN.get(i.strip(), 0.0) for i in str(items).split(",") if i.strip()))


def norm_name(s: str) -> str:
    s = re.sub(r"[^A-Z0-9 ]", " ", str(s).upper())
    s = re.sub(r"\b(INC|CORP|CORPORATION|CO|COMPANY|LTD|PLC|HOLDINGS?|GROUP|CL|CLASS|COM|NEW|THE|SA|NV|AG|A|B)\b",
               " ", s)
    return " ".join(s.split())


# ---------------------------------------------------------------------------
# features, as of time t (UTC)


def _window(df: pd.DataFrame, col: str, t: pd.Timestamp, days: int) -> pd.DataFrame:
    if df.empty:
        return df
    x = pd.to_datetime(df[col], utc=True, errors="coerce")
    return df[(x > t - pd.Timedelta(days=days)) & (x <= t)]


def family_signals(store: Store, t: pd.Timestamp, cfg: dict) -> dict[str, pd.Series]:
    """Per-symbol overlay families as known at t (only rows first seen <= t)."""
    t = pd.Timestamp(t).tz_convert("UTC")
    fam = cfg["overlay"]["families"]
    out = {}
    ins = _window(store.asof("insider", t), "first_seen", t, fam["insider"]["days"])
    if not ins.empty:
        b = ins[ins["code"] == "P"]
        val = pd.to_numeric(b["shares"], errors="coerce") * pd.to_numeric(b["price"], errors="coerce")
        out["insider"] = np.log1p(val.groupby(b["symbol"]).sum())
    ev = _window(store.asof("sec_8k", t, ["accession"]), "first_seen", t, fam["events"]["days"])
    if not ev.empty:
        out["events"] = ev.assign(s=ev["items"].map(item_score)).groupby("symbol")["s"].sum()
    pr = _window(store.asof("press", t), "first_seen", t, fam["news"]["days"])
    if not pr.empty:
        pr = pr.assign(symbol=pr["tickers"].str.split(" ")).explode("symbol")
        pr = pr[pr["symbol"].astype(bool)]
        out["news"] = pd.to_numeric(pr["sentiment"]).groupby(pr["symbol"]).mean()
    h = store.asof("holders13f", t)
    if not h.empty:
        h = h.assign(shares=pd.to_numeric(h["shares"], errors="coerce")).sort_values("filed")
        h["prev"] = h.groupby(["filer", "symbol"])["shares"].shift(1)
        rec = _window(h, "first_seen", t, fam["holders"]["days"])
        out["holders"] = (rec["shares"] > rec["prev"]).groupby(rec["symbol"]).sum().astype(float)
    return {k: v[v.index.astype(bool)].astype(float) for k, v in out.items() if len(v)}


def market_series(store: Store, t: pd.Timestamp) -> dict[str, pd.Series]:
    """Daily market series for the regime layer: for each observation
    date, the FIRST value we saw (never a later revision) — FRED series,
    GDELT market tone and the daily count of insider open-market buys."""
    out = {}
    fr = store.asof("fred", t)
    for sid, g in (fr.groupby("series") if not fr.empty else []):
        g = g.drop_duplicates("date", keep="first")
        out[sid] = pd.Series(pd.to_numeric(g["value"], errors="coerce").values,
                             index=pd.to_datetime(g["date"])).dropna().sort_index()
    tone = store.asof("gdelt_tone", t)
    if not tone.empty:
        g = tone.drop_duplicates("date", keep="first")
        out["gdelt_market_tone"] = pd.Series(pd.to_numeric(g["tone"]).values, index=pd.to_datetime(g["date"])).sort_index()
    ins = store.asof("insider", t)
    if not ins.empty:
        b = ins[ins["code"] == "P"]
        d = pd.to_datetime(b["first_seen"], utc=True).dt.tz_convert(ETZ).dt.tz_localize(None).dt.normalize()
        out["insider_buy_count"] = b.groupby(d.values).size().astype(float).sort_index()
    return out


def current_members(store: Store, t: pd.Timestamp) -> tuple[set[str], pd.Timestamp | None]:
    """S&P 500 members per the latest scraped constituents table as of t,
    and when that membership state was first seen (None = never scraped)."""
    m = store.asof("sp500_current", t, ["symbol"])
    if m.empty:
        return set(), None
    return set(m.loc[m["member"] == "1", "symbol"]), pd.Timestamp(m["first_seen"].max())


def headlines(store: Store, sym: str, since: pd.Timestamp, t: pd.Timestamp) -> pd.DataFrame:
    """Press headlines tagged with `sym`, first seen in (since, t]."""
    pr = store.asof("press", t)
    if pr.empty:
        return pr
    pr = pr[pr["tickers"].str.split(" ").map(lambda x: sym in x)]
    fs = pd.to_datetime(pr["first_seen"], utc=True)
    return pr[fs > since]


# ---------------------------------------------------------------------------
# collection


def _record(summary: dict, name: str, fn) -> None:
    """One source failing never stops the others; the reason is kept."""
    try:
        summary[name] = fn()
    except Blocked as e:
        summary[name] = {"skipped": str(e)}
    except Exception as e:  # noqa: BLE001 — a broken source is a logged skip, not a dead pipeline
        summary[name] = {"error": f"{type(e).__name__}: {e}"[:300]}


def ticker_map(fx: Fetcher, ciks_csv: Path) -> pd.DataFrame:
    """symbol, cik, title: the phase-14 CIK table (point-in-time matched,
    includes leavers) first, then SEC's current ticker file."""
    sec = E.ticker_cik_map(fx).rename(columns={"ticker": "symbol"})
    sec["symbol"] = sec["symbol"].str.replace(".", "-")
    p14 = pd.read_csv(ciks_csv).dropna(subset=["cik"])[["symbol", "cik"]] if Path(ciks_csv).exists() \
        else pd.DataFrame(columns=["symbol", "cik"])
    p14 = p14.assign(cik=p14["cik"].astype(int)).merge(sec[["cik", "title"]].drop_duplicates("cik"), on="cik", how="left")
    out = pd.concat([p14, sec[~sec["symbol"].isin(p14["symbol"])]], ignore_index=True)
    return out.assign(cik=out["cik"].astype(int))


def collect(cfg: dict, store: Store, fx: Fetcher, tmap: pd.DataFrame, universe: set[str],
            now: pd.Timestamp, held: list[str] | None = None, full: bool = True) -> dict:
    """One collection pass. full=False (intraday ticks) pulls only the
    fast sources: press RSS and the held names' latest filings."""
    w, summary = cfg["web"], {}
    now = pd.Timestamp(now).tz_convert("UTC")
    tm = tmap[tmap["symbol"].isin(universe)]
    sym_of = dict(zip(tm["cik"], tm["symbol"]))

    def sec_index():
        done = set(store.load("sec_index_days").get("day", pd.Series(dtype=str)))
        n = {"days": 0, "8k": 0, "form4": 0, "13f": 0}
        for d in pd.bdate_range(now.tz_convert(ETZ).normalize().tz_localize(None)
                                - pd.Timedelta(days=w["daily_index_lookback_days"]),
                                now.tz_convert(ETZ).normalize().tz_localize(None) - pd.Timedelta(days=1)):
            key = f"{d:%Y-%m-%d}"
            if key in done:
                continue
            url = f"https://www.sec.gov/Archives/edgar/daily-index/{d.year}/QTR{(d.month - 1) // 3 + 1}/form.{d:%Y%m%d}.idx"
            try:
                idx = parse_daily_index(fx.get(url, ttl_s=86400).text, w["sec_forms"])
            except requests.HTTPError:
                continue                          # holiday or not published yet
            uni = idx[idx["cik"].isin(sym_of)]
            store.append("filings", uni.assign(symbol=uni["cik"].map(sym_of)), ["accession"], now)
            for r in uni[uni["form"].str.startswith("8-K")].itertuples():
                n["8k"] += store_8k(store, fx, r.cik, r.accession, sym_of[r.cik], now)
            for r in uni[uni["form"] == "4"].drop_duplicates("accession").itertuples():
                tx = parse_form4(fx.get(f"https://www.sec.gov/Archives/{r.path}", ttl_s=86400).text)
                tx = tx[tx["issuer_cik"] == r.cik]
                n["form4"] += store.append("insider", tx.assign(symbol=sym_of[r.cik], accession=r.accession,
                                                                 line=range(len(tx))), ["accession", "line"], now)
            for r in idx[(idx["form"] == "13F-HR") & idx["cik"].isin([int(k) for k in w["tracked_13f"]])].itertuples():
                n["13f"] += store_13f(store, fx, r.cik, r.accession, r.filed, tmap, universe, now)
            store.append("sec_index_days", pd.DataFrame({"day": [key]}), ["day"], now)
            n["days"] += 1
        return n

    def held_filings():
        n = 0
        for s in held or []:
            cik = tm.loc[tm["symbol"] == s, "cik"]
            if cik.empty:
                continue
            sub = parse_submissions(fx.get(f"https://data.sec.gov/submissions/CIK{int(cik.iloc[0]):010d}.json").json())
            for r in sub[sub["form"].str.startswith("8-K")].head(3).itertuples():
                n += store.append("sec_8k", pd.DataFrame([{"accession": r.accession, "symbol": s,
                                                           "accepted": r.accepted, "items": r.items}]),
                                  ["accession"], now)
        return {"new_8k": n}

    def earnings():
        rot = [c for c in sorted(sym_of) if c % 5 == now.weekday() % 5]
        rows = []
        for cik in rot:
            sub = parse_submissions(fx.get(f"https://data.sec.gov/submissions/CIK{cik:010d}.json", ttl_s=86400).json())
            e = pd.to_datetime(sub.loc[sub["items"].str.contains("2.02", regex=False), "accepted"], utc=True)
            if len(e) >= 2:
                gap = e.sort_values().diff().dt.days.dropna().tail(4).median()
                rows.append({"symbol": sym_of[cik], "last_202": f"{e.max():%Y-%m-%d}",
                             "next_est": f"{e.max() + pd.Timedelta(days=float(gap)):%Y-%m-%d}"})
        return {"names": store.append("earnings_est", pd.DataFrame(rows), ["symbol"], now)}

    def rss():
        n = 0
        for url in w["rss"]:
            try:
                items = parse_rss(fx.get(url).text)
            except Blocked:
                continue
            items["tickers"] = (items["title"] + " " + items["summary"]).map(lambda x: " ".join(tickers_in(x)))
            items = items[items["tickers"].str.split(" ").map(lambda x: bool(set(x) & universe))]
            items["sentiment"] = items["title"].map(sentiment).round(4)
            n += store.append("press", items[["link", "title", "published", "tickers", "sentiment"]], ["link"], now)
        return {"headlines": n, "skipped": [u for u in w["rss"] if not fx.allowed(u)]}

    def fred():
        n = 0
        for sid in w["fred_series"]:
            s = parse_fred(fx.get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}", ttl_s=3600 * 6).text)
            s = s[s.index >= pd.Timestamp("2015-01-01")]
            n += store.append("fred", pd.DataFrame({"series": sid, "date": s.index.strftime("%Y-%m-%d"),
                                                    "value": s.values}), ["series", "date"], now)
        return {"rows": n}

    def gdelt():
        q = requests.utils.quote(w["gdelt_market_query"])
        s = parse_gdelt_tone(fx.get(f"https://api.gdeltproject.org/api/v2/doc/doc?query={q}"
                                    f"&mode=timelinetone&timespan=7d&format=json", ttl_s=3600 * 6).text)
        s = s[s.index < now.tz_convert(ETZ).normalize().tz_localize(None)]   # completed days only
        return {"days": store.append("gdelt_tone", pd.DataFrame({"date": s.index.strftime("%Y-%m-%d"),
                                                                 "tone": s.round(4).values}), ["date"], now)}

    def sp500():
        from quant_research import pitsources as PS
        now_set = set(PS.constituents_table(fx.get(w["sp500_page"], ttl_s=3600 * 6).text)["symbol"])
        if len(now_set) < 480:
            return {"skipped": f"table has {len(now_set)} rows — not a full constituents table"}
        old = store.asof("sp500_current", now, ["symbol"])
        gone = set(old.loc[old.get("member", pd.Series(dtype=str)) == "1", "symbol"]) - now_set if not old.empty else set()
        rows = [{"symbol": x, "member": "1"} for x in sorted(now_set)] + [{"symbol": x, "member": "0"} for x in sorted(gone)]
        return {"changes": store.append("sp500_current", pd.DataFrame(rows), ["symbol"], now), "members": len(now_set)}

    def reddit():
        fx.get(w["reddit"]["url"])
        return {"note": "allowed by robots.txt (not expected)"}

    _record(summary, "press_rss", rss)
    if held:
        _record(summary, "sec_held_8k", held_filings)
    if full:
        for name, fn in (("sp500_members", sp500), ("sec_daily_index", sec_index), ("earnings_calendar", earnings), ("fred", fred),
                         ("gdelt_tone", gdelt), ("reddit", reddit)):
            _record(summary, name, fn)
    summary["requests"] = fx.requests
    return summary


def store_8k(store: Store, fx: Fetcher, cik: int, acc: str, sym: str, now: pd.Timestamp) -> int:
    h = parse_header(fx.get(f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc.replace('-', '')}/{acc}.hdr.sgml",
                            ttl_s=86400).text)
    return store.append("sec_8k", pd.DataFrame([{"accession": acc, "symbol": sym, "accepted": h["accepted"],
                                                 "items": h["items"]}]), ["accession"], now)


def store_13f(store: Store, fx: Fetcher, cik: int, acc: str, filed: str, tmap: pd.DataFrame,
              universe: set[str], now: pd.Timestamp) -> int:
    """Tracked filer's 13F info table -> rows per universe symbol, matched
    by normalised issuer name (13F tables carry CUSIPs, not tickers)."""
    tab = E.fetch_13f_infotable(fx, cik, acc)
    if tab.empty:
        return 0
    names = tmap[tmap["symbol"].isin(universe)].dropna(subset=["title"])
    by_name = dict(zip(names["title"].map(norm_name), names["symbol"]))
    tab = tab[tab["put_call"].isna() | (tab["put_call"] == "")]
    tab = tab.assign(symbol=tab["issuer"].map(norm_name).map(by_name)).dropna(subset=["symbol"])
    g = tab.assign(shares=pd.to_numeric(tab["shares"], errors="coerce")).groupby("symbol")["shares"].sum()
    return store.append("holders13f", pd.DataFrame({"filer": cik, "accession": acc, "filed": filed,
                                                    "symbol": g.index, "shares": g.values}),
                        ["accession", "symbol"], now)
