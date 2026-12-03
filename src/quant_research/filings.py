"""Phase-17 slow-edge filing reader: 10-K / 10-Q text -> year-over-year
change features, by plain rules (no LLM, no look-ahead).

"Lazy Prices" (Cohen, Malloy & Nguyen 2020, JF): firms whose periodic
filing changes a lot from the same filing a year earlier tend to
underperform over the following months. Each filing is compared with the
same form whose report date is 330-400 days earlier (nearest to 365):
10-K with the prior 10-K, a 10-Q with the same fiscal quarter's 10-Q.

  sim_doc   cosine similarity of the word counts of the whole document
  sim_rf    the same on the risk-factor section (10-K Item 1A, 10-Q Part II
            Item 1A), only when both sections have at least MIN_RF chars
  d_neg     change in the share of negative words (webdata.NEG)
  d_unc     change in the share of uncertainty words (UNC below)
  size_chg  log of the word-count ratio

A feature is known from the first decision close (16:00 ET) after the
filing's EDGAR acceptance time; on each day a symbol carries the latest
filing with a value, for at most `valid_days` days.
"""
from __future__ import annotations

import html
import math
import re
from collections import Counter

import numpy as np
import pandas as pd

from quant_research import webdata as W

ETZ = "America/New_York"
WORD = re.compile(r"[a-z]{3,}")
UNC = frozenset("""approximate approximately assume assumed assumption assumptions believe believes
believed could depend depends dependent uncertain uncertainty uncertainties unknown unpredictable
may might possible possibly perhaps probable probably risk risks risky variable volatile volatility
anticipate anticipated anticipates estimate estimated estimates expect expected expects
fluctuate fluctuates fluctuation fluctuations unclear unforeseen contingent contingency""".split())
RF_START = re.compile(r"item\s*1a\s*[\.\:\-\u2013\u2014]?\s*risk\s+factors", re.I)
RF_END = re.compile(r"item\s*(1b|1c|2|3|4|5|6)\s*[\.\:\-\u2013\u2014]?\s*"
                    r"(unresolved|cybersecurity|properties|unregistered|defaults|mine|other|exhibits)", re.I)
MIN_RF = 2000
FEATURES = ["sim_doc", "sim_rf", "d_neg", "d_unc", "size_chg"]


def html_text(raw: bytes) -> str:
    """Primary-document HTML -> plain text (inline-XBRL header dropped).
    Regex tag stripping: the section cut only needs approximate text."""
    s = raw.decode("utf-8", errors="ignore")
    s = re.sub(r"<ix:header>.*?</ix:header>", " ", s, flags=re.S | re.I)
    s = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", s, flags=re.S | re.I)
    s = re.sub(r"<[^>]+>", " ", s)
    return re.sub(r"\s+", " ", html.unescape(s).replace("\xa0", " "))


def risk_section(text: str) -> str:
    """The longest 'Item 1A. Risk Factors' .. next-item span (the table of
    contents gives short spans, the section itself the long one)."""
    best = ""
    for m in RF_START.finditer(text):
        e = RF_END.search(text, m.end())
        span = text[m.end(): e.start()] if e else ""
        if len(span) > len(best):
            best = span
    return best.strip() if len(best.strip()) >= MIN_RF else ""


def doc_stats(text: str) -> dict:
    """Word counts of the document and of its risk section, plus tone shares."""
    words = WORD.findall(text.lower())
    rf = risk_section(text)
    n = len(words)
    return {"tf": Counter(words), "rf": Counter(WORD.findall(rf.lower())) if rf else None, "n_words": n,
            "neg": sum(w in W.NEG for w in words) / n if n else np.nan,
            "unc": sum(w in UNC for w in words) / n if n else np.nan}


def cosine(a: Counter, b: Counter) -> float:
    if not a or not b:
        return np.nan
    small, big = (a, b) if len(a) < len(b) else (b, a)
    dot = sum(v * big.get(k, 0) for k, v in small.items())
    na, nb = math.sqrt(sum(v * v for v in a.values())), math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else np.nan


def pair_features(cur: dict, prior: dict) -> dict:
    return {"sim_doc": cosine(cur["tf"], prior["tf"]),
            "sim_rf": cosine(cur["rf"], prior["rf"]) if cur["rf"] and prior["rf"] else np.nan,
            "d_neg": cur["neg"] - prior["neg"], "d_unc": cur["unc"] - prior["unc"],
            "size_chg": math.log(cur["n_words"] / prior["n_words"]) if cur["n_words"] and prior["n_words"] else np.nan}


def prior_of(filings: pd.DataFrame, lo: int = 330, hi: int = 400) -> pd.Series:
    """For each filing (rows of one issuer: form, report_date), the index
    of the same form with report date lo..hi days earlier (nearest 365)."""
    rd = pd.to_datetime(filings["report_date"], errors="coerce")
    out = {}
    for i in filings.index:
        gap = (rd[i] - rd).dt.days
        ok = (filings["form"] == filings.at[i, "form"]) & gap.between(lo, hi)
        out[i] = (gap[ok] - 365).abs().idxmin() if ok.any() else None
    return pd.Series(out, dtype=object)


def issuer_features(filings: pd.DataFrame, stats: dict) -> pd.DataFrame:
    """One issuer's filings (index -> stats from doc_stats) -> feature rows."""
    pr = prior_of(filings)
    rows = []
    for i, j in pr.items():
        f = {"accession": filings.at[i, "accession"], "prior": None, "n_words": np.nan, **dict.fromkeys(FEATURES, np.nan)}
        if i in stats:
            f["n_words"] = stats[i]["n_words"]
            if j is not None and j in stats:
                f.update(pair_features(stats[i], stats[j]), prior=filings.at[j, "accession"])
        rows.append(f)
    return pd.DataFrame(rows)


def decision_days(accepted: pd.Series, days: pd.DatetimeIndex) -> np.ndarray:
    """Index of the first decision close (16:00 ET) strictly after each
    acceptance time (UTC); len(days) if none."""
    close = pd.DatetimeIndex([pd.Timestamp(f"{d:%Y-%m-%d} 16:00").tz_localize(ETZ) for d in days]).tz_convert("UTC")
    return np.searchsorted(close.asi8, pd.to_datetime(accepted, utc=True).astype("int64").values, side="right")


def panel(feats: pd.DataFrame, col: str, days: pd.DatetimeIndex, symbols, valid_days: int) -> pd.DataFrame:
    """days x symbols: on each decision day, the latest filing's value of
    `col` known by that close, for at most valid_days calendar days.
    feats: one row per (symbol, filing) with `accepted` (UTC) and col."""
    out = pd.DataFrame(np.nan, index=days, columns=pd.Index(symbols))
    f = feats.dropna(subset=[col])
    f = f.assign(i=decision_days(f["accepted"], days))
    f = f[(f["i"] < len(days)) & f["symbol"].isin(out.columns)].sort_values(["symbol", "i", "accepted"])
    for s, g in f.groupby("symbol"):
        g = g.drop_duplicates("i", keep="last")
        v = pd.Series(g[col].astype(float).values, index=days[g["i"].values])
        start = pd.Series(days[g["i"].values], index=days[g["i"].values])
        v, start = v.reindex(days).ffill(), start.reindex(days).ffill()
        out[s] = v.where((days - pd.DatetimeIndex(start)).days <= valid_days)
    return out
