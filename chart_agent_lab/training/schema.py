"""Output contract for the trading model: one JSON object of chart_agent_lab tool calls.

The assistant replies with
    {"analysis": str, "tool_calls": [{"name": <TOOLS name>, "arguments": {...}}, ...]}
where the drawings come first and the LAST call is exactly one terminal action:
``hold`` or ``open_paper_trade``. Arguments are validated against the same JSON schemas the lab
exposes to LLM agents (``chart_agent_lab.backend.llm.TOOLS``).
"""

from __future__ import annotations

import json
from typing import Any

import jsonschema

from chart_agent_lab.backend.llm import TOOLS, parse_json_fallback

TOOL_SCHEMAS: dict[str, dict[str, Any]] = {t["function"]["name"]: t["function"]["parameters"] for t in TOOLS}
DRAWING_TOOLS = {"draw_level", "draw_zone", "draw_trendline", "draw_fib", "draw_measure", "draw_note"}
TERMINAL_TOOLS = {"hold", "open_paper_trade"}
MAX_CALLS = 8

SYSTEM_PROMPT = (
    "You are Qwen2.5-7B-Trading, a disciplined crypto day-trading agent inside Chart Agent Lab (paper trading only). "
    "You receive ONE closed-bar observation built strictly from bars <= now by the lab's causal tools: indicators, "
    "candlestick/structure patterns, higher-timeframe context, ESTIMATED orderflow (OHLCV delta, not real tape) and "
    "recalled memory of earlier trades. Fills happen at the next bar open and every round trip costs ~30 bps "
    "(10 bps fee + 5 bps slippage per side), so only trade setups whose reward clearly exceeds costs; otherwise hold. "
    "Reply with ONE JSON object and nothing else: "
    '{"analysis": "<one or two sentences>", "tool_calls": [{"name": "<tool>", "arguments": {...}}]}. '
    "Allowed tools: draw_level, draw_zone, draw_trendline, draw_fib, draw_measure, draw_note (at most 3 drawings), "
    "then exactly one final action: hold {reason} or open_paper_trade {side: long|short, size_pct 0.05-0.5, "
    "stop_loss, take_profit, reason}. A long needs stop_loss < price < take_profit; a short the reverse."
)

ROW_SCHEMA_SFT = {
    "type": "object",
    "required": ["messages", "meta"],
    "properties": {
        "messages": {
            "type": "array",
            "minItems": 3,
            "maxItems": 3,
            "items": {
                "type": "object",
                "required": ["role", "content"],
                "properties": {
                    "role": {"enum": ["system", "user", "assistant"]},
                    "content": {"type": "string", "minLength": 1},
                },
            },
        },
        "meta": {
            "type": "object",
            "required": ["symbol", "interval", "split", "decision_time", "label_end_time", "label"],
        },
    },
}

ROW_SCHEMA_DPO = {
    "type": "object",
    "required": ["prompt", "chosen", "rejected", "meta"],
    "properties": {
        "prompt": {
            "type": "array",
            "minItems": 2,
            "maxItems": 2,
            "items": {
                "type": "object",
                "required": ["role", "content"],
                "properties": {"role": {"enum": ["system", "user"]}},
            },
        },
        "chosen": {
            "type": "array",
            "minItems": 1,
            "maxItems": 1,
            "items": {
                "type": "object",
                "required": ["role", "content"],
                "properties": {"role": {"const": "assistant"}},
            },
        },
        "rejected": {
            "type": "array",
            "minItems": 1,
            "maxItems": 1,
            "items": {
                "type": "object",
                "required": ["role", "content"],
                "properties": {"role": {"const": "assistant"}},
            },
        },
        "meta": {
            "type": "object",
            "required": [
                "symbol",
                "interval",
                "split",
                "decision_time",
                "label_end_time",
                "chosen_label",
                "rejected_label",
            ],
        },
    },
}


def validate_reply(obj: Any, price: float | None = None) -> list[str]:
    """Return schema errors for a parsed assistant reply (empty list = valid)."""
    errs: list[str] = []
    if not isinstance(obj, dict):
        return ["reply is not a JSON object"]
    if not isinstance(obj.get("analysis"), str):
        errs.append("analysis must be a string")
    calls = obj.get("tool_calls")
    if not isinstance(calls, list) or not calls:
        return errs + ["tool_calls must be a non-empty list"]
    if len(calls) > MAX_CALLS:
        errs.append("too many tool calls")
    for i, call in enumerate(calls):
        if (
            not isinstance(call, dict)
            or not isinstance(call.get("name"), str)
            or not isinstance(call.get("arguments"), dict)
        ):
            errs.append(f"call {i} malformed")
            continue
        name = call["name"]
        if name not in TOOL_SCHEMAS or name not in DRAWING_TOOLS | TERMINAL_TOOLS:
            errs.append(f"call {i}: tool {name!r} not allowed")
            continue
        try:
            jsonschema.validate(call["arguments"], TOOL_SCHEMAS[name])
        except jsonschema.ValidationError as exc:
            errs.append(f"call {i} ({name}): {exc.message}")
        is_last = i == len(calls) - 1
        if (name in TERMINAL_TOOLS) != is_last:
            errs.append("exactly one terminal action (hold/open_paper_trade) must be the last call")
    if errs:
        return errs
    final = calls[-1]
    if final["name"] == "open_paper_trade":
        a = final["arguments"]
        size = a.get("size_pct")
        if not isinstance(size, int | float) or not (0.0 < float(size) <= 1.0):
            errs.append("size_pct must be in (0, 1]")
        sl, tp = a.get("stop_loss"), a.get("take_profit")
        if sl is None or tp is None:
            errs.append("stop_loss and take_profit are required")
        elif price is not None:
            if a["side"] == "long" and not (sl < price < tp):
                errs.append("long requires stop_loss < price < take_profit")
            if a["side"] == "short" and not (tp < price < sl):
                errs.append("short requires take_profit < price < stop_loss")
    return errs


def parse_reply(text: str, price: float | None = None) -> tuple[dict[str, Any] | None, list[str]]:
    """Parse model text -> (final action dict or None, errors). Invalid replies are treated as hold."""
    obj = parse_json_fallback(text)
    if obj is None:
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end > start:
            try:
                obj = json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                obj = None
    if obj is None:
        return None, ["not valid JSON"]
    errs = validate_reply(obj, price)
    if errs:
        return None, errs
    final = obj["tool_calls"][-1]
    if final["name"] == "hold":
        return {"action": "hold", "reason": final["arguments"].get("reason", "")}, []
    a = final["arguments"]
    return {
        "action": a["side"],
        "size_pct": float(a["size_pct"]),
        "stop_loss": float(a["stop_loss"]),
        "take_profit": float(a["take_profit"]),
        "reason": a.get("reason", ""),
    }, []


def validate_sft_row(row: dict[str, Any]) -> list[str]:
    try:
        jsonschema.validate(row, ROW_SCHEMA_SFT)
    except jsonschema.ValidationError as exc:
        return [exc.message]
    roles = [m["role"] for m in row["messages"]]
    if roles != ["system", "user", "assistant"]:
        return ["roles must be system,user,assistant"]
    price = json.loads(row["messages"][1]["content"]).get("price")
    reply = json.loads(row["messages"][2]["content"])
    return validate_reply(reply, price)


def validate_dpo_row(row: dict[str, Any]) -> list[str]:
    try:
        jsonschema.validate(row, ROW_SCHEMA_DPO)
    except jsonschema.ValidationError as exc:
        return [exc.message]
    price = json.loads(row["prompt"][1]["content"]).get("price")
    errs = []
    for key in ("chosen", "rejected"):
        errs += [f"{key}: {e}" for e in validate_reply(json.loads(row[key][0]["content"]), price)]
    if row["chosen"][0]["content"] == row["rejected"][0]["content"]:
        errs.append("chosen == rejected")
    return errs
