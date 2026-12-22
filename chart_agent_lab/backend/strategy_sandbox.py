"""AST-validated safe custom indicator & strategy sandbox for Chart Agent Lab v6.

Zero `eval()` / `exec()` execution: user and LLM scripts are parsed with `ast.parse`,
strictly validated against a narrow whitelist (no imports, no attribute access, no
dunder identifiers, no file/network I/O, no negative/future `shift`), and evaluated by
a pure causal bar-by-bar AST interpreter.
"""

from __future__ import annotations

import ast
import math
from dataclasses import dataclass
from typing import Any

from .engine import Candle, PaperBroker
from .orderflow import compute_orderflow_series
from .tournament import (
    _aggregate_oos_brokers,
    build_purged_splits,
)

MAX_SCRIPT_CHARS = 4000
MAX_AST_NODES = 320


class SandboxSecurityError(ValueError):
    """Raised when a sandbox script violates security or no-lookahead rules."""


class SandboxRuntimeError(ValueError):
    """Raised when a sandbox script has an invalid expression or runtime error."""


@dataclass
class Series:
    """Causal numeric series aligned 1:1 with candles."""

    values: list[float | None]

    def __len__(self) -> int:
        return len(self.values)

    @staticmethod
    def _coerce(other: Series | float | bool, n: int) -> list[float | None]:
        if isinstance(other, Series):
            return other.values
        val = float(other)
        return [val] * n

    def _binop(self, other: Series | float | bool, fn: Any) -> Series:
        n = len(self.values)
        b = self._coerce(other, n)
        out: list[float | None] = []
        for x, y in zip(self.values, b, strict=False):
            if x is None or y is None:
                out.append(None)
            else:
                try:
                    res = fn(x, y)
                    out.append(float(res) if math.isfinite(float(res)) else None)
                except ZeroDivisionError:
                    out.append(None)
        return Series(out)

    def _rbinop(self, other: float | bool, fn: Any) -> Series:
        n = len(self.values)
        a = [float(other)] * n
        out: list[float | None] = []
        for x, y in zip(a, self.values, strict=False):
            if x is None or y is None:
                out.append(None)
            else:
                try:
                    res = fn(x, y)
                    out.append(float(res) if math.isfinite(float(res)) else None)
                except ZeroDivisionError:
                    out.append(None)
        return Series(out)

    def __add__(self, other: Any) -> Series:
        return self._binop(other, lambda x, y: x + y)

    def __radd__(self, other: Any) -> Series:
        return self._rbinop(other, lambda x, y: x + y)

    def __sub__(self, other: Any) -> Series:
        return self._binop(other, lambda x, y: x - y)

    def __rsub__(self, other: Any) -> Series:
        return self._rbinop(other, lambda x, y: x - y)

    def __mul__(self, other: Any) -> Series:
        return self._binop(other, lambda x, y: x * y)

    def __rmul__(self, other: Any) -> Series:
        return self._rbinop(other, lambda x, y: x * y)

    def __truediv__(self, other: Any) -> Series:
        return self._binop(other, lambda x, y: x / y if abs(y) > 1e-12 else float("nan"))

    def __rtruediv__(self, other: Any) -> Series:
        return self._rbinop(other, lambda x, y: x / y if abs(y) > 1e-12 else float("nan"))

    def __neg__(self) -> Series:
        return Series([-x if x is not None else None for x in self.values])

    def __pos__(self) -> Series:
        return Series(list(self.values))

    def cmp(self, other: Any, op: str) -> Series:
        ops = {
            "gt": lambda x, y: 1.0 if x > y else 0.0,
            "gte": lambda x, y: 1.0 if x >= y else 0.0,
            "lt": lambda x, y: 1.0 if x < y else 0.0,
            "lte": lambda x, y: 1.0 if x <= y else 0.0,
            "eq": lambda x, y: 1.0 if abs(x - y) < 1e-12 else 0.0,
            "neq": lambda x, y: 1.0 if abs(x - y) >= 1e-12 else 0.0,
        }
        return self._binop(other, ops[op])

    def __and__(self, other: Any) -> Series:
        return self._binop(other, lambda x, y: 1.0 if (x > 0.0 and y > 0.0) else 0.0)

    def __or__(self, other: Any) -> Series:
        return self._binop(other, lambda x, y: 1.0 if (x > 0.0 or y > 0.0) else 0.0)

    def __invert__(self) -> Series:
        return Series([None if x is None else (0.0 if x > 0.0 else 1.0) for x in self.values])


# --- Causal technical indicator helpers ---

def _to_series(val: Series | float, n: int) -> Series:
    if isinstance(val, Series):
        return val
    return Series([float(val)] * n)


def _sma(s: Series, period: int) -> Series:
    p = max(1, min(int(period), 500))
    vals = s.values
    out: list[float | None] = []
    for i in range(len(vals)):
        if i + 1 < p:
            out.append(None)
            continue
        window = [v for v in vals[i - p + 1 : i + 1] if v is not None]
        out.append(sum(window) / len(window) if len(window) == p else None)
    return Series(out)


def _ema(s: Series, period: int) -> Series:
    p = max(1, min(int(period), 500))
    alpha = 2.0 / (p + 1.0)
    out: list[float | None] = []
    prev: float | None = None
    for v in s.values:
        if v is None:
            out.append(prev)
            continue
        prev = v if prev is None else (alpha * v + (1.0 - alpha) * prev)
        out.append(prev)
    return Series(out)


def _rsi(s: Series, period: int = 14) -> Series:
    p = max(2, min(int(period), 200))
    vals = s.values
    out: list[float | None] = [None] * len(vals)
    gains: list[float] = []
    losses: list[float] = []
    for i in range(1, len(vals)):
        a, b = vals[i - 1], vals[i]
        if a is None or b is None:
            continue
        diff = b - a
        gains.append(max(diff, 0.0))
        losses.append(max(-diff, 0.0))
        if len(gains) >= p:
            avg_g = sum(gains[-p:]) / p
            avg_l = sum(losses[-p:]) / p
            if avg_l <= 1e-12:
                out[i] = 100.0
            else:
                rs = avg_g / avg_l
                out[i] = 100.0 - (100.0 / (1.0 + rs))
    return Series(out)


def _atr(candles: list[Candle], period: int = 14) -> Series:
    p = max(1, min(int(period), 200))
    trs: list[float] = []
    out: list[float | None] = []
    for i, c in enumerate(candles):
        prev_c = candles[i - 1].close if i > 0 else c.open
        tr = max(c.high - c.low, abs(c.high - prev_c), abs(c.low - prev_c))
        trs.append(tr)
        window = trs[max(0, i - p + 1) : i + 1]
        out.append(sum(window) / len(window))
    return Series(out)


def _vwap(candles: list[Candle]) -> Series:
    out: list[float | None] = []
    cum_pv = 0.0
    cum_v = 0.0
    for c in candles:
        tp = (c.high + c.low + c.close) / 3.0
        vol = max(c.volume, 1e-9)
        cum_pv += tp * vol
        cum_v += vol
        out.append(cum_pv / cum_v)
    return Series(out)


def _bbands(s: Series, period: int = 20, mult: float = 2.0) -> tuple[Series, Series, Series]:
    p = max(2, min(int(period), 300))
    m = max(0.1, min(float(mult), 10.0))
    vals = s.values
    upper: list[float | None] = []
    mid: list[float | None] = []
    lower: list[float | None] = []
    for i in range(len(vals)):
        if i + 1 < p:
            upper.append(None)
            mid.append(None)
            lower.append(None)
            continue
        w = [v for v in vals[i - p + 1 : i + 1] if v is not None]
        if len(w) < p:
            upper.append(None)
            mid.append(None)
            lower.append(None)
            continue
        mean = sum(w) / p
        var = sum((x - mean) ** 2 for x in w) / p
        std = math.sqrt(max(var, 0.0))
        mid.append(mean)
        upper.append(mean + m * std)
        lower.append(mean - m * std)
    return Series(upper), Series(mid), Series(lower)


def _shift(s: Series, n: int) -> Series:
    lag = int(n)
    if lag < 0:
        raise SandboxSecurityError("Future lookahead shift(n < 0) is strictly forbidden")
    if lag == 0:
        return Series(list(s.values))
    vals = s.values
    if lag >= len(vals):
        return Series([None] * len(vals))
    return Series([None] * lag + vals[:-lag])


def _rolling_max(s: Series, period: int) -> Series:
    p = max(1, min(int(period), 500))
    vals = s.values
    out: list[float | None] = []
    for i in range(len(vals)):
        w = [v for v in vals[max(0, i - p + 1) : i + 1] if v is not None]
        out.append(max(w) if w else None)
    return Series(out)


def _rolling_min(s: Series, period: int) -> Series:
    p = max(1, min(int(period), 500))
    vals = s.values
    out: list[float | None] = []
    for i in range(len(vals)):
        w = [v for v in vals[max(0, i - p + 1) : i + 1] if v is not None]
        out.append(min(w) if w else None)
    return Series(out)


def _crossover(a: Series, b: Series) -> Series:
    n = len(a.values)
    out: list[float | None] = [0.0] * n
    for i in range(1, n):
        pa, pb, ca, cb = a.values[i - 1], b.values[i - 1], a.values[i], b.values[i]
        if pa is not None and pb is not None and ca is not None and cb is not None:
            out[i] = 1.0 if (pa <= pb and ca > cb) else 0.0
    return Series(out)


def _crossunder(a: Series, b: Series) -> Series:
    n = len(a.values)
    out: list[float | None] = [0.0] * n
    for i in range(1, n):
        pa, pb, ca, cb = a.values[i - 1], b.values[i - 1], a.values[i], b.values[i]
        if pa is not None and pb is not None and ca is not None and cb is not None:
            out[i] = 1.0 if (pa >= pb and ca < cb) else 0.0
    return Series(out)


ALLOWED_FUNCS = frozenset({
    "ema",
    "sma",
    "rsi",
    "atr",
    "vwap",
    "bbands",
    "crossover",
    "crossunder",
    "shift",
    "rolling_max",
    "rolling_min",
    "abs",
    "and_",
    "or_",
    "not_",
    "plot",
})

FORBIDDEN_NAMES = frozenset({
    "__import__",
    "__builtins__",
    "__class__",
    "__bases__",
    "__subclasses__",
    "__globals__",
    "eval",
    "exec",
    "compile",
    "open",
    "input",
    "getattr",
    "setattr",
    "delattr",
    "globals",
    "locals",
    "vars",
    "dir",
    "type",
    "object",
    "breakpoint",
    "os",
    "sys",
    "subprocess",
    "pathlib",
    "requests",
})

_ALLOWED_AST_NODES = (
    ast.Module,
    ast.Assign,
    ast.Expr,
    ast.Name,
    ast.Load,
    ast.Store,
    ast.Constant,
    ast.BinOp,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.BitAnd,
    ast.BitOr,
    ast.UnaryOp,
    ast.UAdd,
    ast.USub,
    ast.Invert,
    ast.Not,
    ast.Compare,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.Eq,
    ast.NotEq,
    ast.Call,
    ast.keyword,
    ast.Tuple,
    ast.List,
)


def validate_sandbox_ast(code: str) -> ast.Module:
    """Strictly parse and validate a sandbox script AST. Raises SandboxSecurityError on any violation."""
    if not isinstance(code, str) or not code.strip():
        raise SandboxSecurityError("Strategy script cannot be empty")
    if len(code) > MAX_SCRIPT_CHARS:
        raise SandboxSecurityError(f"Script exceeds maximum length ({MAX_SCRIPT_CHARS} chars)")
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        raise SandboxRuntimeError(f"Syntax error on line {exc.lineno}: {exc.msg}") from exc

    nodes = list(ast.walk(tree))
    if len(nodes) > MAX_AST_NODES:
        raise SandboxSecurityError(f"Script too complex ({len(nodes)} AST nodes > {MAX_AST_NODES})")

    for node in nodes:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            raise SandboxSecurityError("Import statements are forbidden in strategy sandbox")
        if isinstance(node, ast.Attribute):
            raise SandboxSecurityError("Attribute access is forbidden in strategy sandbox")
        if isinstance(node, ast.Subscript):
            raise SandboxSecurityError("Direct indexing is forbidden; use causal shift(series, n >= 0)")
        if not isinstance(node, _ALLOWED_AST_NODES):
            raise SandboxSecurityError(f"Disallowed Python construct: {type(node).__name__}")
        if isinstance(node, ast.Name) and (node.id.startswith("_") or node.id in FORBIDDEN_NAMES):
            raise SandboxSecurityError(f"Forbidden identifier: {node.id}")
        if isinstance(node, ast.Constant) and not isinstance(node.value, (int, float, bool, str)):
            raise SandboxSecurityError(f"Disallowed constant type: {type(node.value).__name__}")
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in ALLOWED_FUNCS:
                fname = node.func.id if isinstance(node.func, ast.Name) else type(node.func).__name__
                raise SandboxSecurityError(f"Disallowed function call: {fname}")
            if node.func.id == "shift" and len(node.args) >= 2:
                arg1 = node.args[1]
                if isinstance(arg1, ast.UnaryOp) and isinstance(arg1.op, ast.USub):
                    raise SandboxSecurityError("Future lookahead shift(n < 0) is strictly forbidden")
                if isinstance(arg1, ast.Constant) and isinstance(arg1.value, (int, float)) and arg1.value < 0:
                    raise SandboxSecurityError("Future lookahead shift(n < 0) is strictly forbidden")
    return tree


def _eval_expr(node: ast.AST, env: dict[str, Any], funcs: dict[str, Any]) -> Any:
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        if node.id not in env:
            raise SandboxRuntimeError(f"Undefined variable: {node.id}")
        return env[node.id]
    if isinstance(node, ast.Tuple):
        return tuple(_eval_expr(e, env, funcs) for e in node.elts)
    if isinstance(node, ast.List):
        return [_eval_expr(e, env, funcs) for e in node.elts]
    if isinstance(node, ast.UnaryOp):
        val = _eval_expr(node.operand, env, funcs)
        if isinstance(node.op, ast.UAdd):
            return +val
        if isinstance(node.op, ast.USub):
            return -val
        if isinstance(node.op, (ast.Invert, ast.Not)):
            return ~val if isinstance(val, Series) else (not val)
        raise SandboxSecurityError(f"Unsupported unary op: {type(node.op).__name__}")
    if isinstance(node, ast.BinOp):
        left = _eval_expr(node.left, env, funcs)
        right = _eval_expr(node.right, env, funcs)
        if not isinstance(left, (Series, int, float, bool)) or not isinstance(right, (Series, int, float, bool)):
            raise SandboxSecurityError("Binary operations are only allowed on numbers and causal Series")
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            return left / right
        if isinstance(node.op, ast.BitAnd):
            return left & right
        if isinstance(node.op, ast.BitOr):
            return left | right
        raise SandboxSecurityError(f"Unsupported binary op: {type(node.op).__name__}")
    if isinstance(node, ast.Compare):
        if len(node.ops) != 1 or len(node.comparators) != 1:
            raise SandboxRuntimeError("Chained comparisons are not supported; combine with & or and_()")
        left = _eval_expr(node.left, env, funcs)
        right = _eval_expr(node.comparators[0], env, funcs)
        op = node.ops[0]
        op_map = {
            ast.Gt: "gt",
            ast.GtE: "gte",
            ast.Lt: "lt",
            ast.LtE: "lte",
            ast.Eq: "eq",
            ast.NotEq: "neq",
        }
        op_key = op_map.get(type(op))
        if op_key is None:
            raise SandboxSecurityError(f"Unsupported comparison: {type(op).__name__}")
        if isinstance(left, Series):
            return left.cmp(right, op_key)
        if isinstance(right, Series):
            inv = {"gt": "lt", "gte": "lte", "lt": "gt", "lte": "gte", "eq": "eq", "neq": "neq"}[op_key]
            return right.cmp(left, inv)
        py_ops = {
            "gt": lambda a, b: a > b,
            "gte": lambda a, b: a >= b,
            "lt": lambda a, b: a < b,
            "lte": lambda a, b: a <= b,
            "eq": lambda a, b: a == b,
            "neq": lambda a, b: a != b,
        }
        return py_ops[op_key](left, right)
    if isinstance(node, ast.Call):
        assert isinstance(node.func, ast.Name)
        fn = funcs[node.func.id]
        args = [_eval_expr(a, env, funcs) for a in node.args]
        kwargs = {kw.arg: _eval_expr(kw.value, env, funcs) for kw in node.keywords if kw.arg}
        return fn(*args, **kwargs)
    raise SandboxSecurityError(f"Unsupported expression node: {type(node).__name__}")


def execute_sandbox_script(code: str, candles: list[Candle]) -> dict[str, Any]:
    """Validate and execute a sandbox script on `candles`, returning plotted indicators & signals."""
    tree = validate_sandbox_ast(code)
    n = len(candles)
    of_series = compute_orderflow_series(candles)
    of_bars = of_series.get("bars", [])
    bar_deltas = [float(d.get("delta", 0.0)) for d in of_bars]
    cvds = [float(d.get("cvd", 0.0)) for d in of_bars]
    if len(bar_deltas) != n:
        bar_deltas = [0.0] * n
        cvds = [0.0] * n

    env: dict[str, Any] = {
        "open": Series([c.open for c in candles]),
        "high": Series([c.high for c in candles]),
        "low": Series([c.low for c in candles]),
        "close": Series([c.close for c in candles]),
        "volume": Series([c.volume for c in candles]),
        "delta": Series(bar_deltas),
        "cvd": Series(cvds),
    }

    plots: list[dict[str, Any]] = []

    def _plot(name: str, series: Any, pane: str = "overlay", color: str = "#38bdf8") -> Series:
        s = _to_series(series, n)
        pane_clean = "subpane" if str(pane).lower() in {"subpane", "sub", "oscillator", "lower"} else "overlay"
        pts = [
            {"time": int(candles[i].open_time), "value": round(float(v), 6)}
            for i, v in enumerate(s.values)
            if v is not None and math.isfinite(float(v))
        ]
        plots.append({
            "name": str(name)[:48],
            "pane": pane_clean,
            "color": str(color)[:24],
            "data": pts,
        })
        return s

    funcs: dict[str, Any] = {
        "ema": lambda s, period=20: _ema(_to_series(s, n), int(period)),
        "sma": lambda s, period=20: _sma(_to_series(s, n), int(period)),
        "rsi": lambda s, period=14: _rsi(_to_series(s, n), int(period)),
        "atr": lambda period=14: _atr(candles, int(period)),
        "vwap": lambda: _vwap(candles),
        "bbands": lambda s, period=20, mult=2.0: _bbands(_to_series(s, n), int(period), float(mult)),
        "crossover": lambda a, b: _crossover(_to_series(a, n), _to_series(b, n)),
        "crossunder": lambda a, b: _crossunder(_to_series(a, n), _to_series(b, n)),
        "shift": lambda s, lag=1: _shift(_to_series(s, n), int(lag)),
        "rolling_max": lambda s, period=20: _rolling_max(_to_series(s, n), int(period)),
        "rolling_min": lambda s, period=20: _rolling_min(_to_series(s, n), int(period)),
        "abs": lambda s: Series([abs(v) if v is not None else None for v in _to_series(s, n).values]),
        "and_": lambda a, b: _to_series(a, n) & _to_series(b, n),
        "or_": lambda a, b: _to_series(a, n) | _to_series(b, n),
        "not_": lambda a: ~_to_series(a, n),
        "plot": _plot,
    }

    for stmt in tree.body:
        if isinstance(stmt, ast.Assign):
            val = _eval_expr(stmt.value, env, funcs)
            for target in stmt.targets:
                if isinstance(target, ast.Name):
                    env[target.id] = val
                elif isinstance(target, ast.Tuple) and isinstance(val, tuple):
                    if len(target.elts) != len(val):
                        raise SandboxRuntimeError("Tuple unpack length mismatch")
                    for elt, item in zip(target.elts, val, strict=True):
                        if not isinstance(elt, ast.Name):
                            raise SandboxSecurityError("Only simple variable unpacking is allowed")
                        env[elt.id] = item
                else:
                    raise SandboxSecurityError("Unsupported assignment target")
        elif isinstance(stmt, ast.Expr):
            _eval_expr(stmt.value, env, funcs)

    long_sig = _to_series(env.get("long_entry", 0.0), n).values
    short_sig = _to_series(env.get("short_entry", 0.0), n).values
    exit_sig = _to_series(env.get("exit_signal", 0.0), n).values

    return {
        "plots": plots,
        "long_entry": [bool(v and v > 0.0) for v in long_sig],
        "short_entry": [bool(v and v > 0.0) for v in short_sig],
        "exit_signal": [bool(v and v > 0.0) for v in exit_sig],
        "stop_atr_mult": max(0.3, min(10.0, float(env.get("stop_atr_mult", 1.5)))),
        "tp_atr_mult": max(0.3, min(15.0, float(env.get("tp_atr_mult", 2.5)))),
        "size_pct": max(0.05, min(0.5, float(env.get("size_pct", 0.25)))),
    }


def _buy_and_hold_benchmark(
    candles: list[Candle],
    *,
    fee_bps: float = 10.0,
    slippage_bps: float = 5.0,
    initial_equity: float = 10_000.0,
) -> dict[str, Any]:
    if not candles:
        return {"net_return": 0.0, "equity_curve": []}
    cost_rate = (fee_bps + slippage_bps) / 10_000.0
    entry = candles[0].open * (1.0 + cost_rate)
    curve = [
        {
            "time": c.open_time,
            "equity": round(initial_equity * ((c.close * (1.0 - cost_rate)) / max(entry, 1e-9)), 2),
        }
        for c in candles
    ]
    net_ret = (curve[-1]["equity"] / initial_equity) - 1.0
    return {"net_return": net_ret, "equity_curve": curve}


def _run_slice_broker(
    candles: list[Candle],
    code: str,
    *,
    fee_bps: float,
    slippage_bps: float,
    precomputed: dict[str, Any] | None = None,
    atr_slice: list[float | None] | None = None,
    offset: int = 0,
) -> tuple[PaperBroker, PaperBroker, dict[str, Any]]:
    """Run a sandbox strategy causally on a candle slice at 1x and 2x costs."""
    res = precomputed if precomputed is not None else execute_sandbox_script(code, candles)
    atr_vals = atr_slice if atr_slice is not None else _atr(candles, 14).values
    b1 = PaperBroker(fee_bps=fee_bps, slippage_bps=slippage_bps)
    b2 = PaperBroker(fee_bps=fee_bps * 2.0, slippage_bps=slippage_bps * 2.0)

    stop_m = res["stop_atr_mult"]
    tp_m = res["tp_atr_mult"]
    size_pct = res["size_pct"]

    for i, c in enumerate(candles):
        b1.process_bar(c, i)
        b2.process_bar(c, i)
        if offset + i < 20:
            continue
        atr_v = atr_vals[i] or max(c.high - c.low, c.close * 0.005)
        if res["exit_signal"][i]:
            if b1.position is not None:
                b1.queue_close("sandbox_exit")
            if b2.position is not None:
                b2.queue_close("sandbox_exit")
        if res["long_entry"][i]:
            sl = c.close - stop_m * atr_v
            tp = c.close + tp_m * atr_v
            b1.queue_trade("long", size_pct, sl, tp, "sandbox_long", ["custom_strategy"], "sandbox", {}, signal_index=i)
            b2.queue_trade("long", size_pct, sl, tp, "sandbox_long", ["custom_strategy"], "sandbox", {}, signal_index=i)
        elif res["short_entry"][i]:
            sl = c.close + stop_m * atr_v
            tp = c.close - tp_m * atr_v
            b1.queue_trade("short", size_pct, sl, tp, "sandbox_short", ["custom_strategy"], "sandbox", {}, signal_index=i)
            b2.queue_trade("short", size_pct, sl, tp, "sandbox_short", ["custom_strategy"], "sandbox", {}, signal_index=i)

    if candles:
        if b1.position is not None:
            b1._close(candles[-1].close, len(candles) - 1, "end_of_fold", candles[-1].open_time)
        if b2.position is not None:
            b2._close(candles[-1].close, len(candles) - 1, "end_of_fold", candles[-1].open_time)
    return b1, b2, res


def backtest_custom_strategy(
    candles: list[Candle],
    code: str,
    *,
    name: str = "Custom Strategy",
    fee_bps: float = 10.0,
    slippage_bps: float = 5.0,
    n_splits: int = 3,
    purge_bars: int = 10,
) -> dict[str, Any]:
    """Run a 1-click purged walk-forward paper backtest for a validated sandbox strategy."""
    if len(candles) < 60:
        raise SandboxRuntimeError("Need at least 60 candles for walk-forward backtesting")

    # Full-window indicator computation for chart plotting (strictly causal)
    full_exec = execute_sandbox_script(code, candles)

    splits = build_purged_splits(len(candles), n_splits=n_splits, purge_bars=purge_bars)
    oos_1x: list[PaperBroker] = []
    oos_2x: list[PaperBroker] = []
    oos_trades: list[dict[str, Any]] = []
    oos_equity_curve: list[dict[str, Any]] = []
    running_eq = 10_000.0

    for sp in splits:
        # Run strictly on candles[:sp.test_end] so prior bars warm up long indicators
        # causally while candles after sp.test_end can never affect this fold.
        prefix = candles[: sp.test_end]
        prefix_exec = execute_sandbox_script(code, prefix)
        prefix_atr = _atr(prefix, 14).values
        test_slice = candles[sp.test_start : sp.test_end]
        fold_pre = {
            "long_entry": prefix_exec["long_entry"][sp.test_start : sp.test_end],
            "short_entry": prefix_exec["short_entry"][sp.test_start : sp.test_end],
            "exit_signal": prefix_exec["exit_signal"][sp.test_start : sp.test_end],
            "stop_atr_mult": prefix_exec["stop_atr_mult"],
            "tp_atr_mult": prefix_exec["tp_atr_mult"],
            "size_pct": prefix_exec["size_pct"],
        }
        b1, b2, _ = _run_slice_broker(
            test_slice,
            code,
            fee_bps=fee_bps,
            slippage_bps=slippage_bps,
            precomputed=fold_pre,
            atr_slice=prefix_atr[sp.test_start : sp.test_end],
            offset=sp.test_start,
        )
        oos_1x.append(b1)
        oos_2x.append(b2)
        b1_eq = b1.equity[-1] if b1.equity else 10_000.0
        b1_init = b1.equity[0] if b1.equity else 10_000.0
        fold_scale = running_eq / max(b1_init, 1e-9)
        for ci, eq_val in enumerate(b1.equity):
            c_idx = min(ci, len(test_slice) - 1)
            oos_equity_curve.append({
                "time": test_slice[c_idx].open_time,
                "equity": round(eq_val * fold_scale, 2),
            })
        if b1.equity:
            running_eq = round(b1_eq * fold_scale, 2)
        for t in b1.trades:
            if t.pnl is not None:
                oos_trades.append({
                    "agent": name,
                    "side": t.side,
                    "entry": t.entry,
                    "exit": t.exit,
                    "stop_loss": t.stop_loss,
                    "take_profit": t.take_profit,
                    "size_pct": t.size_pct,
                    "pnl": round(t.pnl, 4),
                    "pnl_pct": round(t.pnl_pct or 0.0, 6),
                    "r_multiple": t.r_multiple,
                    "fee": round(t.fee, 4),
                    "reason": t.reason,
                    "opened_index": sp.test_start + t.opened_index,
                    "closed_index": sp.test_start + (t.closed_index if t.closed_index is not None else t.opened_index),
                    "open_time": test_slice[min(t.opened_index, len(test_slice) - 1)].open_time,
                    "patterns": list(t.patterns),
                    "regime_label": t.regime_label,
                })

    agg = _aggregate_oos_brokers(oos_1x, oos_2x, n_trials=max(1, len(BUILTIN_TEMPLATES) + 1))

    # Aggregate 2x return across folds
    eq2 = 10_000.0
    for b2 in oos_2x:
        if b2.equity and b2.equity[0] > 0:
            eq2 *= b2.equity[-1] / b2.equity[0]
    oos_ret_2x = (eq2 / 10_000.0) - 1.0

    bh = _buy_and_hold_benchmark(candles[splits[0].test_start :], fee_bps=fee_bps, slippage_bps=slippage_bps)

    return {
        "name": name,
        "paper_only": True,
        "badge": agg["badge"],
        "net_sharpe_1x": agg["net_sharpe_1x"],
        "net_sharpe_2x": agg["stress_sharpe_2x"],
        "deflated_sharpe": agg["deflated_sharpe"],
        "oos_net_return_1x": agg["oos_net_return"],
        "oos_net_return_2x": round(oos_ret_2x, 6),
        "max_drawdown": agg["max_drawdown"],
        "trades_count": agg["trade_count"],
        "win_rate": agg["win_rate"],
        "buy_and_hold_return": round(bh.get("net_return", 0.0), 6),
        "buy_and_hold_curve": bh.get("equity_curve", []),
        "equity_curve": oos_equity_curve,
        "trades": oos_trades,
        "plots": full_exec["plots"],
        "splits": [
            {
                "fold": s.fold,
                "train_start": s.train_start,
                "train_end": s.train_end,
                "test_start": s.test_start,
                "test_end": s.test_end,
            }
            for s in splits
        ],
        "fee_bps": fee_bps,
        "slippage_bps": slippage_bps,
    }


BUILTIN_TEMPLATES: list[dict[str, str]] = [
    {
        "id": "vwap_rsi_mr",
        "name": "VWAP + RSI Mean-Reversion",
        "description": "Fade stretched moves away from VWAP when RSI(14) hits oversold/overbought extremes.",
        "code": (
            "v = vwap()\n"
            "r = rsi(close, 14)\n"
            "plot('VWAP', v, 'overlay', '#f59e0b')\n"
            "plot('RSI(14)', r, 'subpane', '#38bdf8')\n"
            "long_entry = (close < v) & (r < 32)\n"
            "short_entry = (close > v) & (r > 68)\n"
            "stop_atr_mult = 1.4\n"
            "tp_atr_mult = 2.0\n"
            "size_pct = 0.25\n"
        ),
    },
    {
        "id": "ema_atr_trend",
        "name": "EMA Trend + ATR Stop",
        "description": "Classic 9/21 EMA crossover aligned with 50 EMA trend filter and ATR-scaled stops.",
        "code": (
            "fast = ema(close, 9)\n"
            "slow = ema(close, 21)\n"
            "trend = ema(close, 50)\n"
            "plot('EMA 9', fast, 'overlay', '#22c55e')\n"
            "plot('EMA 21', slow, 'overlay', '#ef4444')\n"
            "plot('EMA 50', trend, 'overlay', '#a855f7')\n"
            "long_entry = crossover(fast, slow) & (close > trend)\n"
            "short_entry = crossunder(fast, slow) & (close < trend)\n"
            "stop_atr_mult = 1.8\n"
            "tp_atr_mult = 3.0\n"
            "size_pct = 0.25\n"
        ),
    },
    {
        "id": "orderflow_cvd_div",
        "name": "Orderflow CVD Divergence",
        "description": "Enter when price sweeps a 12-bar extreme while causal CVD diverges in the opposite direction.",
        "code": (
            "cvd_ma = ema(cvd, 10)\n"
            "prev_low = shift(rolling_min(low, 12), 1)\n"
            "prev_high = shift(rolling_max(high, 12), 1)\n"
            "plot('CVD', cvd, 'subpane', '#06b6d4')\n"
            "plot('CVD EMA(10)', cvd_ma, 'subpane', '#f97316')\n"
            "long_entry = (low < prev_low) & (cvd > cvd_ma) & (delta > 0)\n"
            "short_entry = (high > prev_high) & (cvd < cvd_ma) & (delta < 0)\n"
            "stop_atr_mult = 1.3\n"
            "tp_atr_mult = 2.4\n"
            "size_pct = 0.2\n"
        ),
    },
    {
        "id": "opening_range_breakout",
        "name": "Opening Range Breakout",
        "description": "Breakout above/below the prior 16-bar range confirmed by Bollinger mid-band and volume.",
        "code": (
            "bb_up, bb_mid, bb_lo = bbands(close, 20, 2.0)\n"
            "range_hi = shift(rolling_max(high, 16), 1)\n"
            "range_lo = shift(rolling_min(low, 16), 1)\n"
            "vol_avg = sma(volume, 20)\n"
            "plot('Range High', range_hi, 'overlay', '#38bdf8')\n"
            "plot('Range Low', range_lo, 'overlay', '#fb7185')\n"
            "plot('BB Mid', bb_mid, 'overlay', '#94a3b8')\n"
            "long_entry = (close > range_hi) & (volume > vol_avg)\n"
            "short_entry = (close < range_lo) & (volume > vol_avg)\n"
            "stop_atr_mult = 1.5\n"
            "tp_atr_mult = 2.5\n"
            "size_pct = 0.25\n"
        ),
    },
]
