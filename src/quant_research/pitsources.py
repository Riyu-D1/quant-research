"""Phase-14 point-in-time data sources (free, no key).

* S&P 400 membership from Wikipedia "List of S&P 400 companies": the
  constituents table of the last revision of each week, 2015-12 onward
  (full 400-row tables exist from 2015). A name is a member from the first
  weekly snapshot that lists it (no back-filling) until the first snapshot
  that drops it; a flip counts once it holds for `persist` snapshots.
* 8-K filings with item codes and SEC acceptance timestamps from the
  EDGAR submissions API (Item 2.02 = results of operations, i.e. the
  earnings release).
* Ticker/name -> CIK for names that left the index (SEC's current ticker
  file only knows today's tickers).
"""
from __future__ import annotations

import io
import re

import numpy as np
import pandas as pd
import requests

from quant_research import events as ev
from quant_research import pit

WIKI_API = pit.WIKI_API
SP400 = "List of S&P 400 companies"
TICKER = r"[A-Z]{1,5}(-[A-Z]{1,2})?"     # canonical ticker; drops template junk and blank cells


# ---------------------------------------------------------------------------
# Wikipedia snapshots -> membership spells


def revisions(title: str, start: str, end: str, session: requests.Session) -> pd.Series:
    """All revisions of `title` in [start - 90d, end]: timestamp -> revid."""
    params = {"action": "query", "prop": "revisions", "titles": title,
              "rvprop": "ids|timestamp", "rvlimit": "max",
              "rvstart": f"{end}T23:59:59Z",
              "rvend": f"{pd.Timestamp(start) - pd.Timedelta(days=90):%Y-%m-%d}T00:00:00Z",
              "format": "json", "formatversion": "2"}
    revs, cont = [], {}
    while True:
        d = session.get(WIKI_API, params={**params, **cont}, timeout=60).json()
        revs += d["query"]["pages"][0].get("revisions", [])
        if "continue" not in d:
            break
        cont = d["continue"]
    return pd.Series({pd.Timestamp(r["timestamp"]).tz_localize(None): r["revid"]
                      for r in revs}).sort_index()


def last_per_week(revs: pd.Series, start: str, end: str) -> dict[pd.Timestamp, int]:
    """{Friday of each week in [start, end]: the last revision at or
    before that Friday's end}."""
    out = {}
    for fri in pd.date_range(start, end, freq="W-FRI"):
        upto = revs.loc[:fri + pd.Timedelta(hours=23, minutes=59, seconds=59)]
        if len(upto):
            out[fri] = int(upto.iloc[-1])
    return out


def constituents_table(html: str) -> pd.DataFrame:
    """(symbol, company, sector) from one revision: the largest table with
    a ticker column (old revisions say "Ticker Symbol", newer "Symbol")."""
    best = None
    for t in pd.read_html(io.StringIO(html)):
        cols = [str(c) for c in t.columns]
        sym = next((c for c in cols if "symbol" in c.lower() or c.lower() == "ticker"), None)
        if sym is None or (best is not None and len(t) <= len(best[0])):
            continue
        best = (t, sym, cols)
    if best is None:
        return pd.DataFrame(columns=["symbol", "company", "sector"])
    t, sym, cols = best
    t.columns = cols
    comp = next((c for c in cols if c.lower() in ("company", "security")), None)
    sec = next((c for c in cols if "sector" in c.lower()), None)
    out = pd.DataFrame({"symbol": t[sym].astype(str).str.replace(r"\[.*?\]", "", regex=True)
                        .str.strip().map(ev.canon),
                        "company": t[comp].astype(str) if comp else "",
                        "sector": t[sec].astype(str).str.strip() if sec else ""})
    return out[out["symbol"].str.fullmatch(TICKER)].reset_index(drop=True)


def spells(snaps: dict[pd.Timestamp, set[str]], persist: int) -> pd.DataFrame:
    """Debounced membership spells (symbol, start, end[NaT = open]) from
    dated snapshots. start is the snapshot day the (debounced) name first
    appears, end the snapshot day it is first absent: never earlier than
    the evidence."""
    days = sorted(snaps)
    names = sorted(set().union(*snaps.values()))
    rows = []
    for s in names:
        on = pit.debounce(np.array([s in snaps[d] for d in days]), persist)
        start = None
        for d, now in zip(days, on):
            if now and start is None:
                start = d
            elif not now and start is not None:
                rows.append({"symbol": s, "start": start, "end": d})
                start = None
        if start is not None:
            rows.append({"symbol": s, "start": start, "end": pd.NaT})
    return pd.DataFrame(rows, columns=["symbol", "start", "end"])


# ---------------------------------------------------------------------------
# EDGAR 8-K filings with items


def filing_rows(block: dict) -> pd.DataFrame:
    """One submissions 'recent' block (or an older page) -> 8-K rows."""
    n = len(block.get("accessionNumber", []))
    df = pd.DataFrame({k: block.get(k, [None] * n) for k in
                       ("form", "accessionNumber", "filingDate", "acceptanceDateTime",
                        "items", "primaryDocument")})
    df = df[df["form"].isin(["8-K", "8-K/A"])]
    return df.rename(columns={"accessionNumber": "accession", "filingDate": "filing_date",
                              "acceptanceDateTime": "accepted", "primaryDocument": "primary_doc"})


def is_earnings(items: pd.Series) -> pd.Series:
    """8-K Item 2.02 (results of operations and financial condition)."""
    return items.fillna("").str.split(",").map(lambda x: "2.02" in [i.strip() for i in x])


# ---------------------------------------------------------------------------
# ticker / name -> CIK

_SUFFIX = re.compile(r"\b(the|inc|incorporated|corp|corporation|co|company|companies|ltd|limited|"
                     r"plc|llc|lp|nv|sa|ag|holdings?|group|class [a-c]|new|intl|international)\b")


def name_key(name: str) -> str:
    """Normalised company name: lower case, SEC state suffixes ("/TX",
    "/DE/"), punctuation and legal words removed ("Curtiss-Wright Corp"
    -> "curtiss wright", "Aaron's, Inc." -> "aarons")."""
    s = re.sub(r"/[a-z]{2,3}/?\s*$", "", str(name).lower().strip())
    s = re.sub(r"&", " and ", s.replace("'", ""))
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    return re.sub(r"\s+", " ", _SUFFIX.sub(" ", s)).strip()


def parse_cik_lookup(text: str) -> dict[str, set[int]]:
    """SEC cik-lookup-data.txt ("NAME:CIK:" lines) -> {name key: CIKs}."""
    out: dict[str, set[int]] = {}
    for ln in text.splitlines():
        parts = ln.rsplit(":", 2)
        if len(parts) == 3 and parts[1].strip().isdigit():
            k = name_key(parts[0])
            if k:
                out.setdefault(k, set()).add(int(parts[1]))
    return out


def match_ciks(names: pd.DataFrame, known: pd.DataFrame, tickers: pd.DataFrame,
               lookup: dict[str, set[int]], current: set[str]) -> pd.DataFrame:
    """(symbol, company) -> (symbol, cik, how). Order: the repo's CIK map
    (dead S&P 500 tickers included); SEC's current ticker file when the
    name's first word agrees or the symbol is a member today (a recycled
    ticker is only a risk for names that left); a name with exactly one
    CIK in cik-lookup-data ("name", to be confirmed by `pick_cik`)."""
    k = dict(zip(known["symbol"], known["cik"]))
    t = {ev.canon(r.ticker): (int(r.cik), name_key(r.title)) for r in tickers.itertuples()}
    rows = []
    for r in names.drop_duplicates("symbol").itertuples():
        key = name_key(r.company)
        first = key.split(" ")[0] if key else ""
        if r.symbol in k:
            rows.append((r.symbol, int(k[r.symbol]), "cik_map"))
        elif r.symbol in t and (r.symbol in current or (first and t[r.symbol][1].split(" ")[0] == first)):
            rows.append((r.symbol, t[r.symbol][0], "ticker+name"))
        elif len(lookup.get(key, ())) == 1:
            rows.append((r.symbol, next(iter(lookup[key])), "name"))
    return pd.DataFrame(rows, columns=["symbol", "cik", "how"])


def pick_cik(periodic: dict[int, list[str]], start: pd.Timestamp, end: pd.Timestamp) -> int | None:
    """Among candidate CIKs ({cik: 10-K/10-Q filing dates}), the one with
    the most periodic reports filed from a year before the membership
    spell to 120 days after it; None if no candidate filed in that span."""
    a, b = start - pd.Timedelta(days=365), end + pd.Timedelta(days=120)
    n = {c: sum(a <= pd.Timestamp(d) <= b for d in ds) for c, ds in periodic.items()}
    best = max(n, key=n.get, default=None)
    return best if best is not None and n[best] > 0 else None
