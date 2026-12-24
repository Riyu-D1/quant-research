"""OpenAI-compatible async client with deterministic tool-call parsing."""
from __future__ import annotations

import json
import os
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

import httpx


class LLMConfigurationError(RuntimeError):
    pass


@dataclass
class LLMSettings:
    base_url: str = os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")
    api_key: str = os.getenv("LLM_API_KEY", "")
    model: str = os.getenv("LLM_MODEL", "llama3.2")
    timeout_seconds: float = float(os.getenv("LLM_TIMEOUT_SECONDS", "8"))

    @property
    def local(self) -> bool:
        return "localhost" in self.base_url or "127.0.0.1" in self.base_url

    def validate(self) -> None:
        if not self.local and not self.api_key:
            raise LLMConfigurationError("LLM_API_KEY is required for non-local LLM_BASE_URL; mock mode remains available.")


TOOLS = [{"type": "function", "function": {"name": name, "description": description, "parameters": schema}} for name, description, schema in [
    ("get_candles", "Read closed candles up to the current replay bar.", {"type": "object", "properties": {"limit": {"type": "integer"}}, "required": []}),
    ("get_htf_context", "Read strictly aligned completed higher-timeframe trend and levels.", {"type": "object", "properties": {"factor": {"type": "integer"}}, "required": []}),
    ("get_higher_timeframe_context", "Read strictly causal multi-timeframe confluence (closed HTF bars only: trend, swing S/R, FVGs, order blocks, alignment score -1..+1).", {"type": "object", "properties": {"exec_interval": {"type": "string"}, "htf_intervals": {"type": "array", "items": {"type": "string"}}}, "required": []}),
    ("get_indicators", "Read causal indicators for the current bar.", {"type": "object", "properties": {}, "required": []}),
    ("get_patterns", "Read detected candlestick patterns, market structure, zones, squeeze, VWAP deviation, and HTF context.", {"type": "object", "properties": {"htf_factor": {"type": "integer"}}, "required": []}),
    ("get_market_structure", "Read causal LuxAlgo-grade PAC structure: HH/HL/LH/LL swings, internal+swing BOS/CHoCH/CHoCH+/MSS, volumetric Order Blocks & Breakers, auto-trimmed FVGs & Inverse FVGs, BSL/SSL/EQH/EQL liquidity, PDH/PDL/Midnight Open, Premium/Discount/OTE Fib (0.62/0.705/0.79), auto trendlines, and classical patterns.", {"type": "object", "properties": {}, "required": []}),
    ("recall_memory", "Retrieve top-K similar past closed trade episodes with recency decay.", {"type": "object", "properties": {"query_regime": {"type": "object"}}, "required": []}),
    ("draw_level", "Draw a horizontal price level on the shared chart.", {"type": "object", "properties": {"price": {"type": "number"}, "label": {"type": "string"}}, "required": ["price", "label"]}),
    ("draw_zone", "Draw a shaded supply/demand/FVG zone on the shared chart.", {"type": "object", "properties": {"low": {"type": "number"}, "high": {"type": "number"}, "label": {"type": "string"}}, "required": ["low", "high", "label"]}),
    ("draw_trendline", "Draw a trendline between two bar timestamps and prices.", {"type": "object", "properties": {"t1": {"type": "integer"}, "p1": {"type": "number"}, "t2": {"type": "integer"}, "p2": {"type": "number"}, "label": {"type": "string"}}, "required": ["t1", "p1", "t2", "p2", "label"]}),
    ("draw_fib", "Draw a Fibonacci retracement between two points.", {"type": "object", "properties": {"t1": {"type": "integer"}, "p1": {"type": "number"}, "t2": {"type": "integer"}, "p2": {"type": "number"}, "label": {"type": "string"}}, "required": ["t1", "p1", "t2", "p2", "label"]}),
    ("draw_measure", "Draw a range/RR measurement box.", {"type": "object", "properties": {"t1": {"type": "integer"}, "p1": {"type": "number"}, "t2": {"type": "integer"}, "p2": {"type": "number"}, "label": {"type": "string"}}, "required": ["t1", "p1", "t2", "p2", "label"]}),
    ("draw_note", "Draw a text/pattern annotation on the shared chart.", {"type": "object", "properties": {"time": {"type": "integer"}, "price": {"type": "number"}, "text": {"type": "string"}}, "required": ["time", "price", "text"]}),
    ("hold", "Do not trade and explain why.", {"type": "object", "properties": {"reason": {"type": "string"}}, "required": ["reason"]}),
    ("open_paper_trade", "Queue a paper trade for the next bar open.", {"type": "object", "properties": {"side": {"type": "string", "enum": ["long", "short"]}, "size_pct": {"type": "number"}, "stop_loss": {"type": ["number", "null"]}, "take_profit": {"type": ["number", "null"]}, "reason": {"type": "string"}}, "required": ["side", "size_pct", "reason"]}),
]]


def parse_json_fallback(content: str) -> dict[str, Any] | None:
    text = content.strip()
    if text.startswith("```"):
        text = text.strip("`").replace("json", "", 1).strip()
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, dict) else None


class OpenAICompatibleClient:
    def __init__(self, settings: LLMSettings | None = None, client: httpx.AsyncClient | None = None) -> None:
        self.settings = settings or LLMSettings()
        self.client = client or httpx.AsyncClient(timeout=self.settings.timeout_seconds)

    async def close(self) -> None:
        await self.client.aclose()

    async def chat(
        self,
        messages: list[dict[str, Any]],
        model: str | None = None,
        max_tokens: int = 220,
        temperature: float = 0.2,
    ) -> str:
        """Plain chat completion without tools (used for Quant commentary narration)."""
        self.settings.validate()
        response = await self.client.post(
            self.settings.base_url.rstrip("/") + "/chat/completions",
            headers={"Authorization": f"Bearer {self.settings.api_key}"} if self.settings.api_key else {},
            json={
                "model": model or self.settings.model,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
            },
        )
        response.raise_for_status()
        data = response.json()
        choices = data.get("choices") or []
        if not choices:
            return ""
        message = choices[0].get("message") or {}
        return str(message.get("content") or "").strip()

    async def complete(self, messages: list[dict[str, Any]], model: str | None = None) -> dict[str, Any]:
        self.settings.validate()
        response = await self.client.post(
            self.settings.base_url.rstrip("/") + "/chat/completions",
            headers={"Authorization": f"Bearer {self.settings.api_key}"} if self.settings.api_key else {},
            json={"model": model or self.settings.model, "messages": messages, "tools": TOOLS, "tool_choice": "auto"},
        )
        response.raise_for_status()
        return response.json()

    async def run_tool_loop(self, system: str, observation: dict[str, Any], execute: Callable[[str, dict[str, Any]], Awaitable[dict[str, Any]]], model: str | None = None, max_turns: int = 6) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = [{"role": "system", "content": system}, {"role": "user", "content": json.dumps(observation, sort_keys=True)}]
        trace: list[dict[str, Any]] = []
        for _ in range(max_turns):
            payload = await self.complete(messages, model)
            choice = payload.get("choices", [{}])[0].get("message", {})
            tool_calls = choice.get("tool_calls") or []
            content = choice.get("content") or ""
            if not tool_calls:
                fallback = parse_json_fallback(content)
                trace.append({"type": "final", "content": fallback or content})
                return trace
            messages.append(choice)
            for call in tool_calls:
                name = call.get("function", {}).get("name", "")
                args = json.loads(call.get("function", {}).get("arguments", "{}"))
                result = await execute(name, args)
                trace.append({"type": "tool", "name": name, "args": args, "result": result})
                messages.append({"role": "tool", "tool_call_id": call.get("id", name), "content": json.dumps(result)})
        trace.append({"type": "error", "content": "max tool turns reached"})
        return trace
