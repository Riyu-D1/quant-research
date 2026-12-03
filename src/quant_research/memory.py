"""Phase-17 memory of the META bot: a short-term tier that forgets and a
long-term tier that keeps what was learned (configs/meta_services.yaml
`memory`; results/meta/memory/, carried by the meta-state save/restore).

short-term  the raw rows: flags, actions, outcomes, marks (phase-16 event
            flags) and daytrade (phase-17 record-only intraday setups).
            A flag expires, with its actions, outcomes and marks, once it
            became available before the cut; a day-trade row once its
            session is before the cut. cut = the Monday of the week of
            now - raw_ttl_days. While the store is over max_mb the ttl
            halves (never below min_ttl_days) and the cut moves up.
long-term   lessons: what the expired rows taught, per week (exit week for
            flag outcomes, session week for day trades) and per (source,
            extractor | setup, category | symbol, horizon, side, acted):
            n, sum and sum of squares of the after-cost gain, hits, first
            and last date. trust_log: every change of a category's trust.
            prune_log: every prune, what it removed and why.
            Lessons are deleted only in a size emergency (still over
            max_mb with the raw tier at min_ttl_days): the oldest weeks go
            first, it is logged, and the caller fails the run.

Exact: trust (eventflags.trust_now) reads weekly_sums = the lessons of
committed prunes + the raw rows after the last cut, so pruning never
changes a trust value. A prune writes its lessons, then its prune_log row
(the commit), then rewrites the raw tables. A crash at any step leaves
trust exact: lessons of an uncommitted batch are ignored, raw rows before
the last committed cut are ignored and later deleted without being
distilled twice, and an expired flag can never be added again.

Storage: any backend with load / append / replace / nbytes (webdata.Store
is the CSV one). export_markdown writes the long-term tier as one Markdown
note, which a VAULT (Engram) vault indexes as-is; off unless
memory.vault_dir is set. The bot never depends on it.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from quant_research import eventflags as EF

ETZ = "America/New_York"
RAW = {"flags": ["flag_id"], "actions": ["flag_id"], "outcomes": ["flag_id", "horizon"], "marks": ["flag_id"],
       "daytrade": ["session", "setup", "symbol"]}
LONG = {"lessons": ["batch", "source", "week", "extractor", "category", "horizon", "side", "acted"],
        "trust_log": ["extractor", "category"], "prune_log": ["batch"]}
LESSON_COLS = LONG["lessons"] + ["n", "sum", "sum_sq", "hits", "first", "last"]
KEYS = {**RAW, **LONG}


def monday(t: pd.Timestamp) -> pd.Timestamp:
    """The Monday (ET calendar date) of t's week, tz-naive."""
    d = pd.Timestamp(t).tz_convert(ETZ).tz_localize(None).normalize()
    return d - pd.Timedelta(days=d.weekday())


def _utc(day: pd.Timestamp) -> pd.Timestamp:
    return pd.Timestamp(day).tz_localize(ETZ).tz_convert("UTC")


def _week(s: pd.Series) -> pd.Series:
    """Date strings -> 'YYYY-MM-DD' of their week's Monday (eventflags.weekly_sums' rule)."""
    ex = pd.to_datetime(s, utc=True).dt.tz_localize(None)
    return (ex - pd.to_timedelta(ex.dt.weekday, unit="D")).dt.strftime("%Y-%m-%d")


def _agg(df: pd.DataFrame, by: list[str], gain: str, date: str) -> pd.DataFrame:
    g = df.assign(_g=df[gain].astype(float)).groupby(by)
    return pd.DataFrame({"n": g["_g"].count(), "sum": g["_g"].sum(), "sum_sq": g["_g"].apply(lambda x: float((x ** 2).sum())),
                         "hits": g["_g"].apply(lambda x: int((x > 0).sum())), "first": g[date].min(),
                         "last": g[date].max()}).reset_index()


class Memory:
    def __init__(self, store):
        self.store = store

    def add(self, table: str, df: pd.DataFrame, now: pd.Timestamp) -> int:
        cut = self.cut()
        if table == "flags" and cut is not None and df is not None and len(df):
            df = df[pd.to_datetime(df["available_at"], utc=True) >= _utc(cut)]   # expired: already a lesson
        return self.store.append(table, df, KEYS[table], now)

    def get(self, table: str) -> pd.DataFrame:
        df = self.store.load(table)
        return df.drop_duplicates(KEYS[table], keep="last") if len(df) else df

    def counts(self) -> dict[str, int]:
        return {t: len(self.store.load(t)) for t in KEYS}

    def verify(self, expected: dict[str, int]) -> None:
        have = self.counts()
        short = {t: (have.get(t, 0), n) for t, n in expected.items() if have.get(t, 0) < n}
        if short:
            raise RuntimeError(f"memory is missing rows (have, recorded): {short} — the state branch lost "
                               "results/meta/memory. Restore it from a meta-tick artifact.")

    def cut(self) -> pd.Timestamp | None:
        """The last committed cut: raw rows before it are already lessons."""
        log = self.get("prune_log")
        log = log[log["level"] != "emergency"] if len(log) else log
        return pd.Timestamp(log["cut"].max()) if len(log) else None

    def lessons(self) -> pd.DataFrame:
        """Lessons of committed prunes only."""
        L, log = self.get("lessons"), self.get("prune_log")
        if L.empty or log.empty:
            return pd.DataFrame(columns=LESSON_COLS)
        return L[L["batch"].isin(set(log["batch"]))]

    def weekly_sums(self, horizon: str) -> pd.DataFrame:
        """eventflags.weekly_sums over both tiers: committed lessons + raw
        flags available at or after the last cut."""
        fl, cut = self.get("flags"), self.cut()
        if cut is not None and len(fl):
            fl = fl[pd.to_datetime(fl["available_at"], utc=True) >= _utc(cut)]
        raw = EF.weekly_sums(self.get("outcomes"), fl, horizon)
        L = self.lessons()
        L = L[(L["source"] == "event") & (L["horizon"] == horizon) & (L["side"].astype(int) < 0)]
        if L.empty:
            return raw
        long = pd.DataFrame({"week": pd.to_datetime(L["week"]).values, "extractor": L["extractor"].values,
                             "category": L["category"].values, "n": L["n"].astype(int).values,
                             "sum": L["sum"].astype(float).values})
        return pd.concat([long, raw], ignore_index=True) if len(raw) else long

    def log_trust(self, trust: pd.DataFrame, now: pd.Timestamp) -> int:
        """Long-term record of trust: a row whenever a category's value changes."""
        return self.store.append("trust_log", trust, LONG["trust_log"], now)

    # -- pruning -----------------------------------------------------------

    def prune(self, now: pd.Timestamp, cfg: dict) -> list[dict]:
        """Expire raw rows (ttl, then size), distilling them into lessons.
        Deterministic for a given store and `now`. The last entry has
        level 'emergency' if lessons had to be deleted (the caller fails)."""
        cap, ttl, lo = float(cfg["max_mb"]) * 1e6, int(cfg["raw_ttl_days"]), int(cfg["min_ttl_days"])
        out = [self._prune_at(now, ttl, "ttl")]
        while self.store.nbytes() > cap and ttl > lo:
            ttl = max(lo, ttl // 2)
            out.append(self._prune_at(now, ttl, "size"))
        if self.store.nbytes() > cap:
            out.append(self._emergency(now, cap))
        return out

    def _prune_at(self, now: pd.Timestamp, ttl: int, level: str) -> dict:
        cut, last = monday(pd.Timestamp(now) - pd.Timedelta(days=ttl)), self.cut()
        batch = f"{cut:%Y-%m-%d}"
        if last is not None and cut <= last:
            return {"level": level, "ttl_days": ttl, "cut": batch, "skipped": "not past the last cut"}
        before = self.store.nbytes()
        fl = self.get("flags")
        av = pd.to_datetime(fl["available_at"], utc=True) if len(fl) else pd.Series(dtype="datetime64[ns, UTC]")
        old = (av < _utc(cut)).values if len(fl) else np.zeros(0, dtype=bool)
        new = old & ((av >= _utc(last)).values if last is not None else True)
        gone = set(fl.loc[old, "flag_id"]) if len(fl) else set()
        dt_ = self.get("daytrade")
        ds = pd.to_datetime(dt_["session"]) if len(dt_) else pd.Series(dtype="datetime64[ns]")
        dnew = (ds < cut) & ((ds >= last) if last is not None else True)
        parts = [x for x in (self._event_lessons(fl[new] if len(fl) else fl), self._daytrade_lessons(dt_[dnew.values]))
                 if len(x)]
        L = pd.concat(parts, ignore_index=True).assign(batch=batch) if parts else pd.DataFrame()
        added = self.store.append("lessons", L[LESSON_COLS], LONG["lessons"], now) if len(L) else 0
        keep, removed = {}, {}
        for t in RAW:
            df = self.store.load(t)
            if df.empty:
                continue
            drop = (pd.to_datetime(df["session"]) < cut).values if t == "daytrade" else df["flag_id"].isin(gone).values
            keep[t], removed[t] = df[~drop], int(drop.sum())
        self.store.append("prune_log", pd.DataFrame([{
            "batch": batch, "cut": batch, "level": level, "ttl_days": ttl, "removed": json.dumps(removed, sort_keys=True),
            "lessons_added": added, "bytes_before": before}]), LONG["prune_log"], now)
        for t, df in keep.items():
            if removed[t]:
                self.store.replace(t, df)
        return {"level": level, "ttl_days": ttl, "cut": batch, "removed": removed, "lessons_added": added,
                "bytes_before": before, "bytes_after": self.store.nbytes()}

    def _event_lessons(self, flags: pd.DataFrame) -> pd.DataFrame:
        oc = self.get("outcomes")
        if flags.empty or oc.empty:
            return pd.DataFrame(columns=LESSON_COLS)
        act = self.get("actions")
        acted = set(act.loc[act["applied"].astype(str) == "True", "flag_id"]) if len(act) else set()
        o = oc.merge(flags[["flag_id", "extractor", "category", "direction"]], on="flag_id")
        if o.empty:
            return pd.DataFrame(columns=LESSON_COLS)
        o["week"] = o.groupby("horizon")["exit"].transform(_week)
        o["side"] = np.sign(o["direction"].astype(int))
        o["acted"] = o["flag_id"].isin(acted).astype(int)
        return _agg(o, ["week", "extractor", "category", "horizon", "side", "acted"], "gain", "exit").assign(source="event")

    @staticmethod
    def _daytrade_lessons(dt_: pd.DataFrame) -> pd.DataFrame:
        if dt_.empty:
            return pd.DataFrame(columns=LESSON_COLS)
        d = dt_.assign(week=_week(dt_["session"]), extractor=dt_["setup"], category=dt_["symbol"],
                       horizon="intraday", side=1, acted=0)
        return _agg(d, ["week", "extractor", "category", "horizon", "side", "acted"], "net", "session") \
            .assign(source="daytrade")

    def _emergency(self, now: pd.Timestamp, cap: float) -> dict:
        """Over the cap with the raw tier at its shortest: drop the oldest
        lesson weeks until the store fits (or no lessons are left)."""
        before, L = self.store.nbytes(), self.store.load("lessons")
        weeks, dropped = sorted(set(L["week"])) if len(L) else [], []
        while weeks and self.store.nbytes() > cap:
            dropped.append(weeks.pop(0))
            self.store.replace("lessons", L[~L["week"].isin(set(dropped))])
        self.store.append("prune_log", pd.DataFrame([{
            "batch": f"emergency-{pd.Timestamp(now):%Y%m%dT%H%M%SZ}", "cut": "", "level": "emergency", "ttl_days": "",
            "removed": json.dumps({"lessons_weeks": dropped}), "lessons_added": 0, "bytes_before": before}]),
            LONG["prune_log"], now)
        return {"level": "emergency", "lessons_weeks_dropped": dropped, "bytes_before": before,
                "bytes_after": self.store.nbytes(), "still_over_cap": self.store.nbytes() > cap}


def lesson_table(mem: Memory) -> pd.DataFrame:
    """Committed lessons pooled over weeks: n, mean, sd, hit rate, dates."""
    L = mem.lessons()
    if L.empty:
        return pd.DataFrame()
    L = L.assign(n=L["n"].astype(int), sum=L["sum"].astype(float), sum_sq=L["sum_sq"].astype(float),
                 hits=L["hits"].astype(int), side=L["side"].astype(int), acted=L["acted"].astype(int))
    g = L.groupby(["source", "extractor", "category", "horizon", "side", "acted"])
    t = g.agg(n=("n", "sum"), s=("sum", "sum"), ss=("sum_sq", "sum"), hits=("hits", "sum"), first=("first", "min"),
              last=("last", "max")).reset_index()
    t["mean"] = t["s"] / t["n"]
    t["sd"] = np.sqrt(np.maximum(t["ss"] / t["n"] - t["mean"] ** 2, 0.0))
    t["hit"] = t["hits"] / t["n"]
    return t.drop(columns=["s", "ss", "hits"])


def export_markdown(mem: Memory, vault_dir: Path, now: pd.Timestamp) -> Path:
    """The long-term tier as one Markdown note (a VAULT / Engram vault
    indexes plain Markdown files). Rewritten whole each time."""
    t, tr = lesson_table(mem), mem.get("trust_log")
    lines = ["---", "title: META bot memory — long-term lessons", f"updated: {pd.Timestamp(now):%Y-%m-%dT%H:%M:%SZ}",
             "tags: [quant-research, meta-bot, memory]", "---", "", "# META bot memory — long-term lessons", "",
             "After-cost gains of expired items, pooled over every week kept. Paper only, UNVALIDATED.", ""]
    if t.empty:
        lines.append("No lessons yet (nothing has expired from the short-term tier).")
    else:
        lines += ["| source | extractor / setup | category / symbol | horizon | side | acted | n | mean | sd | hit | first | last |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        lines += [f"| {r.source} | {r.extractor} | {r.category} | {r.horizon} | {r.side} | {r.acted} | {r.n} | "
                  f"{r.mean:+.4%} | {r.sd:.4%} | {r.hit:.0%} | {r.first} | {r.last} |" for r in t.itertuples()]
    if len(tr):
        lines += ["", "## Trust (latest per category)", "", "| extractor | category | weeks | t | trust | since |",
                  "|---|---|---|---|---|---|"]
        lines += [f"| {r.extractor} | {r.category} | {r.weeks} | {r.t} | {r.trust} | {r.first_seen} |"
                  for r in tr.itertuples()]
    p = Path(vault_dir) / "meta-memory-lessons.md"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(lines) + "\n")
    return p
