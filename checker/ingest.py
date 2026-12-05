from __future__ import annotations

import csv
import io
from dataclasses import dataclass, field

import numpy as np
import pandas as pd


class InputError(ValueError):
    def __init__(self, errors: list[str]):
        self.errors = errors
        super().__init__(" ".join(errors))


@dataclass
class InputData:
    kind: str
    returns: pd.Series
    equity: pd.Series
    input_values: pd.Series
    raw_dates: pd.Series
    rows: int
    asset_type: str
    starting_capital: float | None
    benchmark_returns: pd.Series | None = None
    benchmark_source: str | None = None
    turnover: pd.Series | None = None
    trades: pd.DataFrame | None = None
    assumptions: list[str] = field(default_factory=list)

    @property
    def n_trades(self) -> int:
        return 0 if self.trades is None else len(self.trades)


def _norm_col(name: object) -> str:
    return str(name).strip().lower().replace("-", "_").replace(" ", "_")


def _short_value(value: object) -> str:
    text = str(value)
    return text if len(text) <= 60 else text[:57] + "..."


def _bad_value_messages(df: pd.DataFrame, col: str, mask: pd.Series, label: str,
                        problem: str, fix: str, limit: int = 3) -> list[str]:
    positions = list(np.flatnonzero(mask.to_numpy()))
    messages = []
    for pos in positions[:limit]:
        value = _short_value(df[col].iloc[int(pos)])
        messages.append(f"Row {int(pos) + 2}, column '{col}': the {label} value '{value}' {problem}. {fix}")
    extra = len(positions) - limit
    if extra > 0:
        messages.append(f"{extra} more row(s) in column '{col}' have the same kind of problem.")
    return messages


def _parse_dates(values: pd.Series, errors: list[str]) -> pd.Series:
    try:
        out = pd.to_datetime(values, errors="coerce", utc=True, format="mixed")
    except TypeError:
        out = pd.to_datetime(values, errors="coerce", utc=True)
    bad = out.isna()
    if bad.any():
        frame = pd.DataFrame({"date": values})
        errors.extend(_bad_value_messages(
            frame, "date", bad, "date", "is not a real date", "Use YYYY-MM-DD, for example 2024-01-31."
        ))
    try:
        return out.dt.tz_convert(None).dt.normalize()
    except (AttributeError, TypeError):
        return pd.Series(pd.DatetimeIndex(out).tz_convert(None).normalize(), index=values.index)


def _numeric(df: pd.DataFrame, col: str, errors: list[str], label: str | None = None,
             optional: bool = False) -> pd.Series:
    if col not in df:
        return pd.Series(np.nan, index=df.index, dtype=float)
    x = pd.to_numeric(df[col], errors="coerce")
    bad = x.isna() if not optional else x.isna() & df[col].notna() & (df[col].astype(str).str.strip() != "")
    if bad.any():
        errors.extend(_bad_value_messages(
            df, col, bad, label or col, "is not a number",
            "Use a plain number, for example 0.004 for a daily return or 100000 for an equity value."
        ))
    bad = ~np.isfinite(x.fillna(0.0))
    if bad.any():
        errors.extend(_bad_value_messages(
            df, col, bad, label or col, "is infinite", "Use a finite plain number."
        ))
    return x.astype(float)


def _read_csv(content: bytes, cfg: dict) -> tuple[pd.DataFrame, list[str]]:
    errors: list[str] = []
    limit = int(cfg["limits"]["max_file_bytes"])
    if not content:
        raise InputError(["The file is empty."])
    if len(content) > limit:
        raise InputError([f"The file is too large. The limit is {limit // 1000} KB."])
    if b"\x00" in content[:2048]:
        raise InputError(["This does not look like a CSV text file."])
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise InputError(["The file is not UTF-8 text. Save it as a CSV and try again."]) from None
    try:
        header = next(csv.reader(io.StringIO(text)))
    except (csv.Error, StopIteration):
        header = []
    norm = [_norm_col(c) for c in header]
    if len(norm) != len(set(norm)):
        errors.append("The CSV has repeated column names. Please give every column a different name.")
    try:
        df = pd.read_csv(io.StringIO(text))
    except (csv.Error, TypeError, ValueError):
        raise InputError(["The CSV could not be read. Check for missing commas, unmatched quotes, or extra columns, then save it as UTF-8 CSV."]) from None
    df.columns = [_norm_col(c) for c in df.columns]
    if df.empty:
        errors.append("The CSV has a header but no data rows.")
    if len(df) > int(cfg["limits"]["max_rows"]):
        errors.append(f"The CSV has {len(df)} rows. The limit is {cfg['limits']['max_rows']} rows.")
    if len(df) < int(cfg["limits"]["min_rows"]):
        errors.append("The file has too few rows to calculate even basic statistics.")
    return df, errors


def _series_kind(x: pd.Series, column: str) -> str | None:
    if column in {"return", "returns", "ret", "daily_return", "daily_returns", "benchmark_return", "spy_return"}:
        return "returns"
    if column in {"equity", "portfolio_value", "nav", "balance", "equity_curve", "benchmark_equity"}:
        return "equity"
    v = x.dropna()
    if len(v) < 3:
        return None
    signed = ((v < 0).mean() > 0.05) and ((v > 0).mean() > 0.05)
    if signed and v.abs().quantile(0.9) <= 0.30:
        return "returns"
    positive = bool((v > 0).all())
    if positive:
        spread = float(v.max() / max(float(v.min()), 1e-12))
        if spread > 1.03 or spread < 0.985 or float(v.median()) > 10.0:
            return "equity"
    return None


def _choose_performance_column(df: pd.DataFrame, forced: str, errors: list[str]) -> tuple[str, str] | tuple[None, None]:
    ret_names = ["daily_return", "return", "returns", "ret", "daily_returns"]
    eq_names = ["equity", "portfolio_value", "nav", "balance", "equity_curve"]
    generic = [c for c in ("value", "close") if c in df]
    rets = [c for c in ret_names if c in df]
    eqs = [c for c in eq_names if c in df]
    if forced == "returns" and (rets or generic):
        return ((rets or generic)[0], "returns")
    if forced == "equity" and (eqs or generic):
        return ((eqs or generic)[0], "equity")
    if rets and not eqs:
        return (rets[0], "returns")
    if eqs and not rets:
        return (eqs[0], "equity")
    if len(rets) + len(eqs) > 1:
        errors.append("The file has both return and equity columns. Keep one, or choose the input type in the form.")
        return None, None
    if generic:
        return (generic[0], "auto")
    return None, None


def _benchmark_returns(df: pd.DataFrame, errors: list[str]) -> pd.Series | None:
    cols = [c for c in ("benchmark_return", "spy_return", "benchmark", "spy", "sp500", "benchmark_equity")
            if c in df]
    if not cols:
        return None
    col = cols[0]
    x = _numeric(df, col, errors, col)
    if errors:
        return None
    kind = _series_kind(x, col)
    if kind is None:
        positive = bool((x.dropna() > 0).all())
        kind = "equity" if positive and x.dropna().median() > 1.0 else "returns"
    d = pd.to_datetime(df["_parsed_date"])
    s = pd.Series(x.to_numpy(), index=d)
    s = s.groupby(level=0).last().sort_index()
    if kind == "equity":
        s = s.pct_change(fill_method=None).dropna()
    return s.dropna()


def hygiene_facts(dates: pd.Series, values: pd.Series, asset_cfg: dict, *,
                  count_duplicates: bool = True, count_stale: bool = True) -> dict:
    d = pd.Series(pd.to_datetime(dates)).reset_index(drop=True)
    unique = pd.Series(d.drop_duplicates().sort_values().reset_index(drop=True))
    gaps = []
    if len(unique) > 1:
        a, b = unique.iloc[:-1].reset_index(drop=True), unique.iloc[1:].reset_index(drop=True)
        gaps = [max(0, np.busday_count(x.date(), y.date()) - 1) for x, y in zip(a, b)]
    sorted_values = pd.Series(values.to_numpy(), index=pd.to_datetime(dates)).sort_index()
    runs, longest, current = [], 1, 1
    if len(sorted_values) > 1:
        arr = sorted_values.to_numpy()
        for i in range(1, len(arr)):
            if np.isfinite(arr[i]) and arr[i] == arr[i - 1]:
                current += 1
            else:
                longest = max(longest, current)
                current = 1
        longest = max(longest, current)
        runs = sorted_values.duplicated().sum()
    else:
        runs = 0
    now = pd.Timestamp.utcnow().tz_localize(None).normalize()
    return {
        "duplicate_rows": int(d.duplicated().sum()) if count_duplicates else 0,
        "weekend_rows": int((d.dt.weekday >= 5).sum()) if asset_cfg.get("weekend_rows_suspicious", True) else 0,
        "future_rows": int((d > now).sum()),
        "unsorted_rows": int((d.diff().fillna(pd.Timedelta(0)) < pd.Timedelta(0)).sum()),
        "longest_gap_bdays": int(max(gaps, default=0)),
        "stale_longest_run": int(longest if count_stale else 0),
        "stale_rows": int(runs if count_stale else 0),
    }


def _performance_input(df: pd.DataFrame, forced: str, asset_cfg: dict, errors: list[str]) -> tuple[dict, list[str]]:
    col, kind = _choose_performance_column(df, forced, errors)
    if col is None:
        errors.append("Add a value column: daily returns (for example 0.004) or an equity curve (for example 100000).")
        return {}, []
    x = _numeric(df, col, errors, col)
    if kind == "auto":
        kind = _series_kind(x, col)
        if kind is None:
            errors.append(
                f"The column '{col}' is ambiguous. Rename it 'return' for daily returns or 'equity' for an equity curve, "
                "or choose the input type in the form."
            )
            return {}, []
    if kind == "returns":
        impossible = x <= -1.0
        if impossible.any():
            errors.extend(_bad_value_messages(
                df, col, impossible, col, "is -100% or lower",
                "A daily loss cannot be larger than the whole account; check for a decimal or sign error."
            ))
    else:
        impossible = x <= 0.0
        if impossible.any():
            errors.extend(_bad_value_messages(
                df, col, impossible, col, "is zero or negative",
                "An equity curve must stay above zero; check the starting value and signs."
            ))
    if errors:
        return {}, []
    d = pd.Series(df["_parsed_date"].to_numpy(), name="date")
    raw_values = pd.Series(x.to_numpy(), index=d)
    values = raw_values.groupby(level=0).last().sort_index()
    if kind == "equity":
        equity = values.astype(float)
        returns = equity.pct_change(fill_method=None).dropna()
    else:
        returns = values.astype(float)
        equity = (1.0 + returns).cumprod()
    facts = hygiene_facts(d, raw_values, asset_cfg, count_stale=(kind == "equity"))
    return {"kind": kind, "returns": returns, "equity": equity, "input_values": raw_values,
            "raw_dates": d, "facts": facts}, []


def _trade_equity(df: pd.DataFrame, starting_capital: float, crypto_calendar: bool) -> tuple[pd.Series, pd.Series, pd.Series]:
    day0, day1 = df["_parsed_date"].min(), df["_parsed_date"].max()
    freq = "D" if crypto_calendar else "B"
    first = day0 - pd.Timedelta(days=1) if crypto_calendar else day0 - pd.offsets.BDay(1)
    calendar = pd.date_range(first, day1, freq=freq).union(pd.DatetimeIndex(df["_parsed_date"].unique()))
    cash, positions, marks = float(starting_capital), {}, {}
    equity, turnover, fees = [], [], []
    previous_equity = float(starting_capital)
    for day in calendar:
        rows = df[df["_parsed_date"] == day]
        notional = 0.0
        day_fees = 0.0
        for row in rows.itertuples():
            sign = 1.0 if row.side == "buy" else -1.0
            amount = float(row.qty) * float(row.price)
            cash -= sign * amount
            cash -= float(row.fees)
            positions[row.symbol] = positions.get(row.symbol, 0.0) + sign * float(row.qty)
            if abs(positions[row.symbol]) < 1e-12:
                positions[row.symbol] = 0.0
            marks[row.symbol] = float(row.price)
            notional += amount
            day_fees += float(row.fees)
        value = cash + sum(q * marks[sym] for sym, q in positions.items() if sym in marks)
        equity.append(float(value))
        turnover.append(float(notional / max(abs(previous_equity), 1.0)))
        fees.append(float(day_fees))
        previous_equity = value
    idx = pd.DatetimeIndex(calendar)
    return (pd.Series(equity, index=idx), pd.Series(turnover, index=idx),
            pd.Series(fees, index=idx))


def _trades_input(df: pd.DataFrame, asset_cfg: dict, starting_capital: float | None,
                  default_capital: float, errors: list[str]) -> tuple[dict, list[str]]:
    assumptions: list[str] = []
    if starting_capital is None or starting_capital <= 0:
        starting_capital = float(default_capital)
        assumptions.append(f"No starting capital was given, so the trade ledger uses ${starting_capital:,.0f} as a scaling assumption.")
    for col, label, positive in (("qty", "quantity", True), ("price", "price", True), ("fees", "fees", False)):
        df[col] = _numeric(df, col, errors, label, optional=(col == "fees"))
        if errors:
            continue
        if col != "fees":
            bad = df[col] <= 0
        else:
            df[col] = df[col].fillna(0.0)
            bad = df[col] < 0
        if bad.any():
            requirement = "must be above zero" if positive else "must be zero or above"
            correction = "Use a positive quantity or price." if positive else "Use zero or a positive fee amount."
            errors.extend(_bad_value_messages(df, col, bad, label, requirement, correction))
    side = df["side"].astype(str).str.strip().str.lower().map({"b": "buy", "buy": "buy", "s": "sell", "sell": "sell"})
    bad = side.isna()
    if bad.any():
        errors.extend(_bad_value_messages(
            df, "side", bad, "side", "is not buy or sell", "Use buy or sell in every trade row."
        ))
    df["side"] = side
    df["symbol"] = df["symbol"].astype(str).str.strip().str.upper()
    bad = df["symbol"].eq("") | df["symbol"].str.len().gt(20)
    if bad.any():
        errors.extend(_bad_value_messages(
            df, "symbol", bad, "symbol", "is empty or implausibly long", "Use the short ticker or instrument symbol."
        ))
    if errors:
        return {}, []
    work = df.sort_values(["_parsed_date"], kind="stable").reset_index(drop=True)
    crypto = not asset_cfg.get("weekend_rows_suspicious", True)
    equity, turnover, _fees = _trade_equity(work, float(starting_capital), crypto)
    if (equity <= 0).any():
        errors.append("This trade list takes the account value to zero or below; v1 cannot score a negative account.")
        return {}, []
    returns = equity.pct_change(fill_method=None).dropna()
    raw_dates = pd.Series(work["_parsed_date"].to_numpy(), name="date")
    facts = hygiene_facts(raw_dates, pd.Series(np.zeros(len(raw_dates)), index=raw_dates), asset_cfg,
                          count_duplicates=False, count_stale=False)
    assumptions.append(
        "A trade list does not include daily market prices for open positions, so positions are valued at the latest trade price. "
        "This makes the curve an approximation."
    )
    return {"kind": "trades", "returns": returns, "equity": equity, "input_values": equity,
            "raw_dates": raw_dates, "facts": facts, "turnover": turnover, "trades": work,
            "starting_capital": float(starting_capital)}, assumptions


def parse_upload(content: bytes, cfg: dict, *, asset_type: str = "stocks",
                 starting_capital: float | None = None, input_kind: str = "auto") -> tuple[InputData, dict]:
    df, errors = _read_csv(content, cfg)
    if errors:
        raise InputError(errors)
    asset_type = asset_type if asset_type in cfg["costs"]["asset_types"] else "other"
    asset_cfg = cfg["costs"]["asset_types"][asset_type]
    if "date" not in df:
        raise InputError(["The CSV needs a date column. Add a column named date using YYYY-MM-DD."])
    df["_parsed_date"] = _parse_dates(df["date"], errors)
    if errors:
        raise InputError(errors)
    trade_needed = {"date", "symbol", "side", "qty", "price"}
    has_trades = trade_needed <= set(df.columns)
    forced = input_kind if input_kind in {"returns", "equity", "trades"} else "auto"
    if forced == "trades" and not has_trades:
        raise InputError(["A trade list needs these columns: date, symbol, side, qty, price. fees is optional."])
    assumptions: list[str] = []
    if has_trades and forced in {"auto", "trades"}:
        parsed, assumptions = _trades_input(df.copy(), asset_cfg, starting_capital,
                                            float(cfg["costs"]["default_starting_capital"]), errors)
    else:
        if has_trades and forced in {"returns", "equity"}:
            errors.append("This looks like a trade list. Choose trades as the input type, or upload a returns/equity CSV.")
        parsed, _ = _performance_input(df.copy(), forced, asset_cfg, errors)
    if errors:
        raise InputError(errors)
    bench = _benchmark_returns(df, errors)
    if errors:
        raise InputError(errors)
    turnover = None
    if parsed["kind"] != "trades" and "turnover" in df:
        t = _numeric(df, "turnover", errors, "turnover")
        if errors:
            raise InputError(errors)
        bad = (t < 0) | (t > 20)
        if bad.any():
            raise InputError(_bad_value_messages(
                df, "turnover", bad, "turnover", "is outside the allowed range",
                "Use a daily fraction from 0 to 20, for example 0.01 for 1% of the book."
            ))
        turnover = pd.Series(t.to_numpy(), index=df["_parsed_date"]).groupby(level=0).last().sort_index()
    elif parsed["kind"] == "trades":
        turnover = parsed.get("turnover")
    data = InputData(
        kind=parsed["kind"], returns=parsed["returns"],
        equity=parsed["equity"], input_values=parsed["input_values"], raw_dates=parsed["raw_dates"],
        rows=len(df), asset_type=asset_type, starting_capital=parsed.get("starting_capital", starting_capital),
        benchmark_returns=bench, benchmark_source=("uploaded" if bench is not None else None),
        turnover=turnover, trades=parsed.get("trades"), assumptions=assumptions,
    )
    return data, parsed["facts"]
