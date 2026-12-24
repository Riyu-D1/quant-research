"""Tests for Chart Agent Lab v10: LuxAlgo-grade PAC engine, Quant drawings, and broker level edits."""
from __future__ import annotations

import math
from dataclasses import dataclass

from fastapi.testclient import TestClient

from chart_agent_lab.backend.app import app
from chart_agent_lab.backend.patterns import analyze_bar, build_pac_drawings, detect_market_structure


@dataclass
class _C:
    open_time: int
    open: float
    high: float
    low: float
    close: float
    volume: float


def _synthetic_candles(n: int = 120) -> list[_C]:
    base_ts = 1_700_000_000_000
    out: list[_C] = []
    price = 100.0
    for i in range(n):
        wave = math.sin(i / 4.5) * 2.2 + (i * 0.12)
        o = price
        c = 100.0 + wave + math.cos(i / 2.2) * 0.6
        # Inject occasional displacement candle for OB/FVG detection
        if i in (45, 78, 98):
            c = o + 3.6
        elif i in (62, 88):
            c = o - 3.4
        h = max(o, c) + 0.7
        lo = min(o, c) - 0.7
        vol = 100.0 + (i % 7) * 18.0 + (120.0 if i in (45, 78, 98) else 0.0)
        out.append(_C(open_time=base_ts + i * 3_600_000, open=o, high=h, low=lo, close=c, volume=vol))
        price = c
    return out


def test_v10_pac_structure_fields() -> None:
    candles = _synthetic_candles(120)
    st = detect_market_structure(candles, len(candles) - 1, lookback=100)
    for key in (
        "swing_labels",
        "internal_structure",
        "structure_events",
        "breaker_blocks",
        "inverse_fvgs",
        "equal_highs",
        "equal_lows",
        "buyside_liquidity",
        "sellside_liquidity",
        "key_levels",
        "premium_discount",
        "ote_fib",
        "trendlines",
        "classical_patterns",
    ):
        assert key in st, f"missing PAC key: {key}"

    kl = st["key_levels"]
    assert kl["pdh"] >= kl["pdl"]
    assert "midnight_open" in kl

    pd_info = st["premium_discount"]
    assert pd_info["zone"] in ("premium", "equilibrium", "discount")
    assert 0.0 <= pd_info["position_pct"] <= 100.0

    ote = st["ote_fib"]
    assert ote["fib_62"] > 0 and ote["fib_705"] > 0 and ote["fib_79"] > 0


def test_v10_build_pac_drawings_deterministic() -> None:
    candles = _synthetic_candles(120)
    st = detect_market_structure(candles, len(candles) - 1, lookback=100)
    drawings = build_pac_drawings(st, candles[-1].open_time, atr=float(st.get("atr14", 1.0)))
    assert len(drawings) > 0
    layers = {d["layer"] for d in drawings}
    assert "key_levels" in layers
    assert "structure" in layers
    # Confirm deterministic output across repeated calls
    assert drawings == build_pac_drawings(st, candles[-1].open_time, atr=float(st.get("atr14", 1.0)))


def test_v10_analyze_bar_includes_pac_tags() -> None:
    candles = _synthetic_candles(120)
    snap = analyze_bar(candles, len(candles) - 1)
    assert "structure" in snap
    assert "pattern_tags" in snap
    assert isinstance(snap["pattern_tags"], list)


def test_v10_pac_short_windows_do_not_crash() -> None:
    # Empty / out-of-range windows must return an empty structure, never raise IndexError.
    assert detect_market_structure([], 0) == {}
    one = _synthetic_candles(1)
    assert detect_market_structure(one, -1) == {}
    assert detect_market_structure(one, 5) == {}

    st_one = detect_market_structure(one, 0, lookback=80)
    assert st_one["key_levels"]["pdh"] >= st_one["key_levels"]["pdl"]
    assert st_one["key_levels"]["midnight_open"] is not None

    two = _synthetic_candles(2)
    st_two = detect_market_structure(two, 1, lookback=80)
    assert st_two["key_levels"]["pdh"] >= st_two["key_levels"]["pdl"]
    assert st_two["key_levels"]["midnight_open"] == two[1].open


def test_v10_quant_analyze_endpoint_e2e() -> None:
    client = TestClient(app)
    resp = client.post(
        "/api/quant/analyze",
        json={
            "symbol": "BTCUSDT",
            "interval": "5m",
            "limit": 120,
            "source": "synthetic",
            "prompt": "Analyze my chart using ICT concepts and draw me a trade idea",
        },
    )
    assert resp.status_code == 200, resp.text
    data = resp.json()
    assert data["paper_only"] is True
    assert data["focus"] == "smc"
    assert data["llm_used"] is False
    assert len(data["drawings"]) > 0

    trade_boxes = [d for d in data["drawings"] if d.get("type") == "trade_box"]
    assert len(trade_boxes) == 1
    box = trade_boxes[0]
    for key in ("entry", "stop", "target", "rr"):
        assert isinstance(box[key], (int, float))
    assert box["rr"] > 0
    assert box["stop"] != box["entry"] and box["target"] != box["entry"]

    prop = data["proposal"]
    assert prop["side"] in ("long", "short")
    assert prop["rr_ratio"] > 0
    assert prop["expires_at_ms"] - prop["created_at_ms"] == 180_000
    assert isinstance(prop["passed_gate"], bool)
    assert isinstance(prop["gate_reasons"], list)


def test_v10_quant_analyze_focus_llm_fallback_and_auto_trade() -> None:
    client = TestClient(app)

    # Regime explanation focus
    regime = client.post(
        "/api/quant/analyze",
        json={
            "symbol": "BTCUSDT",
            "interval": "5m",
            "limit": 100,
            "source": "synthetic",
            "prompt": "Explain current regime & why flat",
        },
    )
    assert regime.status_code == 200, regime.text
    assert regime.json()["focus"] == "regime"

    # Support / resistance focus draws SR cluster levels
    sr = client.post(
        "/api/quant/analyze",
        json={
            "symbol": "BTCUSDT",
            "interval": "5m",
            "limit": 100,
            "source": "synthetic",
            "prompt": "Mark key support and resistance levels",
        },
    )
    assert sr.status_code == 200, sr.text
    assert sr.json()["focus"] == "sr"

    # Breakout chip adds 20-bar breakout levels
    brk = client.post(
        "/api/quant/analyze",
        json={
            "symbol": "BTCUSDT",
            "interval": "5m",
            "limit": 100,
            "source": "synthetic",
            "prompt": "Mark key S/R + breakout levels",
        },
    )
    assert brk.status_code == 200, brk.text
    assert brk.json()["focus"] == "breakout"
    labels = {d.get("label") for d in brk.json()["drawings"]}
    assert "20-bar High" in labels and "20-bar Low" in labels

    # Unreachable LLM model falls back to the Algo PAC engine with an explicit notice
    fallback = client.post(
        "/api/quant/analyze",
        json={
            "symbol": "BTCUSDT",
            "interval": "5m",
            "limit": 100,
            "source": "synthetic",
            "model": "ollama:does-not-exist",
        },
    )
    assert fallback.status_code == 200, fallback.text
    fb = fallback.json()
    assert fb["llm_used"] is False
    assert fb["llm_notice"]
    assert "fell back" in fb["llm_notice"] or "unavailable" in fb["llm_notice"]
    assert "Notice:" in fb["summary"]

    # auto_execute path stays paper-only and respects gates
    auto = client.post(
        "/api/quant/analyze",
        json={
            "symbol": "BTCUSDT",
            "interval": "5m",
            "limit": 120,
            "source": "synthetic",
            "auto_execute": True,
        },
    )
    assert auto.status_code == 200, auto.text
    ad = auto.json()
    assert ad["paper_only"] is True
    assert ad["auto_trade"] is not None
    assert isinstance(ad["auto_trade"]["executed"], bool)
    if ad["auto_trade"]["executed"]:
        close = client.post(
            "/api/broker/positions/BTCUSDT/close",
            json={"fraction": 1.0, "price": ad["proposal"]["entry"]},
        )
        assert close.status_code == 200
