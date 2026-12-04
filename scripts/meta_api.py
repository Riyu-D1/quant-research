"""Read-only static JSON API for the public META paper-bot scorecard.

The scorecard job writes these files under ``site/api/v1`` together with
``site/index.html``. Everything here is derived only from the ledger files
that already feed the public scorecard. In particular this module never reads
broker account files, order-status files, environment variables or secrets.
"""
from __future__ import annotations

import datetime as dt
import json
import shutil
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
STATIC_API = REPO / "api" / "v1"
BOT_ID = "meta-paper"
API_VERSION = "v1"
STATUS = "UNVALIDATED paper results, not advice"
DISCLAIMER = (
    "Paper-trading research output only. The bot is unvalidated, results are hypothetical or paper fills, "
    "costs may be incomplete, and past or paper performance does not predict future results. This is general "
    "information, not investment advice or a recommendation; do not trade real money based on it."
)
FRESHNESS_THRESHOLD_HOURS = 96
ET = ZoneInfo("America/New_York")


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() and path.stat().st_size else pd.DataFrame()


def utc(ts: pd.Timestamp | None = None) -> pd.Timestamp:
    out = pd.Timestamp.now(tz="UTC") if ts is None else pd.Timestamp(ts)
    out = out.tz_localize("UTC") if out.tzinfo is None else out.tz_convert("UTC")
    return out.floor("s")


def iso_z(ts: pd.Timestamp) -> str:
    return utc(ts).isoformat().replace("+00:00", "Z")


def num(value, digits: int = 8):
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return round(x, digits) if np.isfinite(x) else None


def close_utc(day: pd.Timestamp) -> pd.Timestamp:
    """The official close instant (16:00 New York) for a session date."""
    d = pd.Timestamp(day).date()
    return pd.Timestamp(dt.datetime(d.year, d.month, d.day, 16, tzinfo=ET)).tz_convert("UTC")


def frame_with_date(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or "date" not in df:
        return pd.DataFrame()
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    return out.dropna(subset=["date"]).sort_values("date").drop_duplicates("date", keep="last").set_index("date")


def data_quality(state: Path, md: pd.DataFrame, wide: pd.DataFrame, net: pd.DataFrame, now: pd.Timestamp) -> dict:
    inputs = {
        "state_json": (state / "state.json").exists(),
        "meta_daily_csv": (state / "meta_daily.csv").exists(),
        "expert_returns_wide_csv": (state / "expert_returns_wide.csv").exists(),
        "net_trades_csv": (state / "net_trades.csv").exists(),
    }
    warnings = [f"missing {name.replace('_', '.')}" for name, present in inputs.items()
                if not present and name != "net_trades_csv"]
    if md.empty:
        freshness, age_hours, last_close = "empty", None, None
    else:
        last_day = md.index.max()
        last_close = f"{last_day:%Y-%m-%d}"
        age_hours = round((utc(now) - close_utc(last_day)).total_seconds() / 3600, 2)
        if age_hours < 0:
            freshness = "future-dated"
            warnings.append("the newest processed close is dated after the generation time")
        elif age_hours <= FRESHNESS_THRESHOLD_HOURS:
            freshness = "fresh"
        else:
            freshness = "stale"
            warnings.append("the newest processed close is older than the freshness threshold")
    if not wide.empty and "SPY" not in wide.columns:
        warnings.append("SPY benchmark returns are missing")
    return {
        "freshness": freshness,
        "freshness_rule": "fresh when the newest processed close is no more than 96 hours old at generation time; a recency check, not a trading-calendar completeness check",
        "freshness_threshold_hours": FRESHNESS_THRESHOLD_HOURS,
        "age_hours_since_close": age_hours,
        "last_close_processed": last_close,
        "inputs": inputs,
        "warnings": warnings,
        "source": "results/meta ledger files already used by the public scorecard",
    }


def curve_and_drawdown(returns: pd.Series) -> tuple[pd.Series, pd.Series]:
    r = pd.to_numeric(returns, errors="coerce").dropna()
    if r.empty:
        return pd.Series(dtype=float), pd.Series(dtype=float)
    curve = 100 * (1 + r).cumprod()
    peak = curve.cummax().clip(lower=100.0)
    return curve, curve / peak - 1


def cost_summary(md: pd.DataFrame, net: pd.DataFrame) -> dict:
    trade_cost = pd.to_numeric(net.get("cost_usd", pd.Series(dtype=float)), errors="coerce").fillna(0).sum()
    transfer_cost = 0.0
    if not md.empty and {"equity", "ret", "transfer_cost"} <= set(md.columns):
        eq = pd.to_numeric(md["equity"], errors="coerce")
        ret = pd.to_numeric(md["ret"], errors="coerce")
        first_prev = 0.0
        if len(eq) and pd.notna(eq.iloc[0]) and pd.notna(ret.iloc[0]) and ret.iloc[0] != -1:
            first_prev = float(eq.iloc[0] / (1 + ret.iloc[0]))
        prev_eq = eq.shift(1).fillna(first_prev)
        transfer = pd.to_numeric(md["transfer_cost"], errors="coerce").fillna(0) * prev_eq
        transfer_cost = float(transfer.sum())
    total = float(trade_cost + transfer_cost)
    return {
        "total_usd": round(total, 4),
        "net_trade_cost_usd": round(float(trade_cost), 4),
        "transfer_cost_usd": round(transfer_cost, 4),
        "cost_model": "simulated spread/slippage plus the weekly strategy re-split cost; no broker commission",
    }


def metrics(md: pd.DataFrame, wide: pd.DataFrame, net: pd.DataFrame) -> tuple[dict, list[dict]]:
    meta_g = pd.Series(dtype=float)
    meta_dd = pd.Series(dtype=float)
    spy_g = pd.Series(dtype=float)
    spy_dd = pd.Series(dtype=float)
    if not md.empty and "ret" in md:
        meta_g, meta_dd = curve_and_drawdown(md["ret"])
    if not wide.empty and "SPY" in wide:
        spy_g, spy_dd = curve_and_drawdown(wide["SPY"])

    rows = []
    for day, growth in meta_g.items():
        rows.append({
            "date": f"{day:%Y-%m-%d}",
            "meta_growth_of_100": num(growth, 6),
            "spy_growth_of_100": num(spy_g.get(day, np.nan), 6),
            "meta_drawdown": num(meta_dd.get(day, np.nan)),
            "spy_drawdown": num(spy_dd.get(day, np.nan)),
        })

    meta_total = None if meta_g.empty else num(meta_g.iloc[-1] / 100 - 1)
    spy_total = None if spy_g.empty else num(spy_g.iloc[-1] / 100 - 1)
    out = {
        "start_date": None if meta_g.empty else f"{meta_g.index[0]:%Y-%m-%d}",
        "end_date": None if meta_g.empty else f"{meta_g.index[-1]:%Y-%m-%d}",
        "sessions": len(meta_g),
        "meta_total_return": meta_total,
        "spy_total_return": spy_total,
        "excess_return": None if meta_total is None or spy_total is None else num(meta_total - spy_total),
        "meta_max_drawdown": None if meta_dd.empty else num(meta_dd.min()),
        "spy_max_drawdown": None if spy_dd.empty else num(spy_dd.min()),
        "trades_count": len(net),
        "trades_count_basis": "net META shadow fills in results/meta/net_trades.csv; not broker orders",
        "fees": cost_summary(md, net),
    }
    return out, rows


# ---------------------------------------------------------------------------
# phase 19: the research leaderboard and the record-only shadow books


LEADERBOARD_P19 = REPO / "results" / "phase19" / "leaderboard.json"
LEADERBOARD_P18 = REPO / "results" / "phase18" / "holdout.json"
SERVICES = REPO / "configs" / "meta_services.yaml"
SHADOW_RULES = {"SPY10": "SPY while above its 10-month average, else T-bills (BIL)",
                "RO_DIV": "SPY while above its 10-month average, else the trending defensives (IEF, TLT, GLD)"}
VALIDATION = {"validated": False, "live_trading": False, "performance_claim": "none"}


def leaderboard_rows(p19: Path = LEADERBOARD_P19, p18: Path = LEADERBOARD_P18) -> tuple[dict, list[dict]]:
    """The newest after-cost research leaderboard: phase 19's benchmark table
    if it exists, else phase 18's era-B table. Book-level metrics only."""
    if p19.exists():
        d = json.loads(p19.read_text())
        meta = {"source": "results/phase19/leaderboard.json (phase-19 benchmark table)", "window": d["window"],
                "n_trials": d.get("n_trials"), "basis": d.get("basis", "after costs")}
        rows = d["rows"]
    elif p18.exists():
        d = json.loads(p18.read_text())
        eb = d["era_b"]
        meta = {"source": "results/phase18/holdout.json (phase-18 era B, real ETFs)", "window": eb["window"],
                "n_trials": d.get("n_trials"), "basis": "after costs, one harness, same dates"}
        rows = [{"book": k, "cagr": v.get("ar"), "sharpe": v.get("sharpe"), "max_drawdown": v.get("mdd"),
                 "ir_vs_spy": v.get("ir"), "vol": v.get("vol"), "cost_per_year": v.get("cost_ann")}
                for k, v in eb["metrics"].items()]
        rows.sort(key=lambda r: -(r["sharpe"] if r["sharpe"] is not None else -9))
    else:
        return {"source": None, "window": None, "n_trials": None, "basis": "after costs"}, []
    keys = ("cagr", "sharpe", "max_drawdown", "ir_vs_spy", "vol", "cost_per_year")
    return meta, [{"book": str(r["book"]), **{k: num(r.get(k)) for k in keys}} for r in rows]


def gate_months(path: Path = SERVICES) -> int:
    try:
        import yaml
        return int(yaml.safe_load(path.read_text())["shadow_book"].get("gate_months", 12))
    except Exception:  # noqa: BLE001 — the API never fails on a config read
        return 12


def shadow_books(state: Path, now: pd.Timestamp, months: int) -> tuple[list[dict], dict]:
    """Per shadow book: start, sessions, growth of 100, drawdown, SPY over the
    same sessions, the 12-month gate. No weights, no holdings, no orders."""
    sb = read_csv(state / "shadow_books.csv")
    st = json.loads((state / "state.json").read_text()) if (state / "state.json").exists() else {}
    starts = {k: v.get("start") for k, v in st.get("shadow_books", {}).items()}
    wide = frame_with_date(read_csv(state / "expert_returns_wide.csv"))
    books, last = [], None
    for name in sorted(set(starts) | (set(sb["book"]) if "book" in sb else set())):
        g = frame_with_date(sb[sb["book"] == name]) if "book" in sb else pd.DataFrame()
        r = pd.to_numeric(g.get("ret", pd.Series(dtype=float)), errors="coerce").dropna()
        curve, dd = curve_and_drawdown(r)
        spy = None
        if len(r) and "SPY" in wide:
            sr = pd.to_numeric(wide["SPY"], errors="coerce").reindex(r.index)
            spy = num((1 + sr).prod() - 1) if sr.notna().all() else None
        start = starts.get(name) or (f"{r.index[0]:%Y-%m-%d}" if len(r) else None)
        gate = f"{pd.Timestamp(start) + pd.DateOffset(months=months):%Y-%m-%d}" if start else None
        if len(r):
            last = max(last, r.index[-1]) if last is not None else r.index[-1]
        books.append({
            "id": name, "rule": SHADOW_RULES.get(name, "a record-only phase-18/19 rule (see the repository docs)"),
            "status": "UNVALIDATED forward paper", "validated": False, "start_date": start, "sessions": len(r),
            "total_return": None if curve.empty else num(curve.iloc[-1] / 100 - 1),
            "spy_total_return_same_sessions": spy, "max_drawdown": None if dd.empty else num(dd.min()),
            "gate_months": months, "earliest_review_date": gate,
            "gate_reached": bool(gate and utc(now) >= utc(pd.Timestamp(gate))),
            "series": [{"date": f"{d:%Y-%m-%d}", "growth_of_100": num(c, 6), "drawdown": num(dd[d])}
                       for d, c in curve.items()]})
    if last is None:
        fresh = {"freshness": "empty", "last_close_processed": None, "age_hours_since_close": None}
    else:
        age = round((utc(now) - close_utc(last)).total_seconds() / 3600, 2)
        fresh = {"freshness": "future-dated" if age < 0 else "fresh" if age <= FRESHNESS_THRESHOLD_HOURS else "stale",
                 "last_close_processed": f"{last:%Y-%m-%d}", "age_hours_since_close": age}
    return books, {**fresh, "freshness_threshold_hours": FRESHNESS_THRESHOLD_HOURS,
                   "source": "results/meta/shadow_books.csv (record-only collect service)"}


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")


def copy_static(api_out: Path) -> None:
    for f in STATIC_API.glob("*.json"):
        shutil.copy2(f, api_out / f.name)
    if (STATIC_API / "schemas").exists():
        shutil.copytree(STATIC_API / "schemas", api_out / "schemas", dirs_exist_ok=True)


def build_api(state: Path, out: Path, now: pd.Timestamp | None = None) -> Path:
    """Build ``out/api/v1`` from the public scorecard's input ledger."""
    state, out = Path(state), Path(out)
    now = utc(now)
    md = frame_with_date(read_csv(state / "meta_daily.csv"))
    wide = frame_with_date(read_csv(state / "expert_returns_wide.csv"))
    net = read_csv(state / "net_trades.csv")
    st = json.loads((state / "state.json").read_text()) if (state / "state.json").exists() else {}
    quality = data_quality(state, md, wide, net, now)
    met, series = metrics(md, wide, net)
    updated = iso_z(now)
    config_sha = st.get("config_sha256")

    summary = {
        "api_version": API_VERSION,
        "id": BOT_ID,
        "name": "META paper bot — shadow book",
        "status": STATUS,
        "disclaimer": DISCLAIMER,
        "paper_only": True,
        "validation": {
            "validated": False,
            "evidence_required": "at least 6 months of live paper results beating SPY after costs, with drawdown no worse than SPY",
            "performance_claim": "none",
        },
        "benchmark": "SPY",
        "last_updated": updated,
        "config_sha256": config_sha,
        "data_quality": quality,
        "metrics": met,
        "units": {
            "returns": "decimal fractions; 0.01 means +1%",
            "drawdown": "decimal fraction below the high-water mark; -0.1 means -10%",
            "growth_of_100": "normalized to 100 immediately before the first processed close; actual session rows only",
            "fees": "USD, using the scorecard's simulated cost model",
        },
        "links": {"equity": "bots/meta-paper/equity.json", "openapi": "openapi.json"},
    }
    bots = {
        "api_version": API_VERSION,
        "status": STATUS,
        "disclaimer": DISCLAIMER,
        "last_updated": updated,
        "data_quality": quality,
        "bots": [{
            "id": BOT_ID,
            "name": summary["name"],
            "paper_only": True,
            "validation_status": "unvalidated",
            "summary_path": "bots/meta-paper.json",
            "equity_path": "bots/meta-paper/equity.json",
            "config_sha256": config_sha,
            "last_close_processed": quality["last_close_processed"],
        }],
    }
    equity = {
        "api_version": API_VERSION,
        "bot_id": BOT_ID,
        "status": STATUS,
        "disclaimer": DISCLAIMER,
        "benchmark": "SPY",
        "frequency": "1 trading day",
        "last_updated": updated,
        "data_quality": quality,
        "units": summary["units"],
        "series": series,
    }
    index = {
        "api_version": API_VERSION,
        "status": STATUS,
        "disclaimer": DISCLAIMER,
        "last_updated": updated,
        "data_quality": quality,
        "endpoints": [
            {"path": "bots.json", "description": "list of published paper bots"},
            {"path": "bots/meta-paper.json", "description": "META paper-bot summary, metrics, costs and configuration hash"},
            {"path": "bots/meta-paper/equity.json", "description": "daily META and SPY growth-of-100 curves and drawdowns"},
            {"path": "leaderboard.json", "description": "after-cost research leaderboard (ours, rivals, baselines; unvalidated)"},
            {"path": "shadow-books.json", "description": "record-only forward-paper shadow books (unvalidated; no positions)"},
            {"path": "openapi.json", "description": "OpenAPI description of these static JSON files"},
        ],
    }
    lmeta, lrows = leaderboard_rows()
    leader = {
        "api_version": API_VERSION, "status": STATUS, "disclaimer": DISCLAIMER, "last_updated": updated,
        "validation": VALIDATION,
        "freshness": {"freshness": "static research result" if lrows else "empty",
                      "as_of_window_end": lmeta["window"][1] if lmeta["window"] else None},
        "basis": lmeta["basis"], "window": lmeta["window"], "n_trials": lmeta["n_trials"], "source": lmeta["source"],
        "units": {"cagr": "decimal per year", "max_drawdown": "decimal fraction below the high-water mark",
                  "cost_per_year": "decimal of the book per year", "sharpe": "annualised, excess of T-bills"},
        "rows": lrows,
    }
    months = gate_months()
    sbooks, sfresh = shadow_books(state, now, months)
    shadow = {
        "api_version": API_VERSION, "status": STATUS, "disclaimer": DISCLAIMER, "last_updated": updated,
        "validation": {**VALIDATION, "evidence_required": f"a {months}-month forward record with an information ratio "
                                                           "above 0.3 vs SPY and a drawdown no worse than SPY's"},
        "freshness": sfresh, "books": sbooks,
    }

    api_out = out / "api" / "v1"
    write_json(api_out / "index.json", index)
    write_json(api_out / "bots.json", bots)
    write_json(api_out / "bots" / "meta-paper.json", summary)
    write_json(api_out / "bots" / "meta-paper" / "equity.json", equity)
    write_json(api_out / "leaderboard.json", leader)
    write_json(api_out / "shadow-books.json", shadow)
    copy_static(api_out)
    return api_out
