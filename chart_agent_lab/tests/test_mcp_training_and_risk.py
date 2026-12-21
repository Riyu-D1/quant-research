"""Tests for Chart Agent Lab v5: native MCP server, QLoRA dataset validator, risk kill-switch, and Trade Autopsy."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from chart_agent_lab.backend import app as app_mod
from chart_agent_lab.backend.api import set_active_candles
from chart_agent_lab.backend.engine import synthetic_candles
from chart_agent_lab.backend.memory import Episode, TradeMemory
from chart_agent_lab.backend.risk_guard import GlobalRiskGuard, build_trade_autopsy_snapshot
from chart_agent_lab.training.train_lora_kaggle import (
    DatasetValidationError,
    TemporalLeakageError,
    generate_modelfile,
    load_and_split_dataset,
    verify_temporal_split,
)


def _rpc(client: TestClient, method: str, params: dict | None = None, headers: dict | None = None, req_id: int = 1):
    return client.post(
        "/mcp/messages",
        json={"jsonrpc": "2.0", "id": req_id, "method": method, "params": params or {}},
        headers=headers or {},
    )


def test_mcp_tools_list_invocation_and_auth(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("LAB_API_TOKEN", raising=False)
    candles = synthetic_candles(120)
    set_active_candles(candles)
    app_mod.risk_guard = GlobalRiskGuard(tmp_path / "mcp_risk.db")

    client = TestClient(app_mod.app)

    # 1. Tool listing via REST & JSON-RPC
    r_tools = client.get("/mcp/tools")
    assert r_tools.status_code == 200
    tool_names = {t["name"] for t in r_tools.json()["tools"]}
    for required in (
        "get_candles",
        "get_htf_context",
        "get_indicators",
        "get_patterns",
        "get_orderflow_state",
        "get_orderbook_walls",
        "recall_memory",
        "get_swarm_status",
        "get_account_state",
        "draw_level",
        "draw_zone",
        "draw_trendline",
        "draw_fib",
        "draw_measure",
        "draw_note",
        "move_cursor",
        "clear_my_drawings",
        "open_paper_trade",
        "close_paper_trade",
        "hold",
    ):
        assert required in tool_names

    r_rpc_list = _rpc(client, "tools/list")
    assert r_rpc_list.status_code == 200
    assert len(r_rpc_list.json()["result"]["tools"]) == len(tool_names)

    # 2. Core read + draw + paper trade tool invocations
    r_c = _rpc(client, "tools/call", {"name": "get_candles", "arguments": {"limit": 15}})
    assert r_c.status_code == 200
    assert r_c.json()["result"]["structuredContent"]["count"] == 15

    r_of = _rpc(client, "tools/call", {"name": "get_orderflow_state", "arguments": {}})
    assert r_of.status_code == 200
    of_out = r_of.json()["result"]["structuredContent"]
    assert "delta" in of_out and "cvd" in of_out and "session_poc" in of_out

    r_draw = _rpc(
        client,
        "tools/call",
        {"name": "draw_level", "arguments": {"price": candles[-1].close, "label": "mcp_lvl", "agent": "cursor_bot"}},
    )
    assert r_draw.status_code == 200
    assert r_draw.json()["result"]["structuredContent"]["drawn"] is True

    r_cur = _rpc(
        client,
        "tools/call",
        {"name": "move_cursor", "arguments": {"price": candles[-1].close, "action": "long_scan", "agent": "cursor_bot"}},
    )
    assert r_cur.status_code == 200
    assert r_cur.json()["result"]["structuredContent"]["moved"] is True

    r_open = _rpc(
        client,
        "tools/call",
        {
            "name": "open_paper_trade",
            "arguments": {"side": "long", "size_pct": 0.2, "reason": "mcp_breakout", "agent": "cursor_bot"},
        },
    )
    assert r_open.status_code == 200
    open_res = r_open.json()["result"]["structuredContent"]
    assert open_res["opened"] is True
    assert open_res["position"]["paper_only"] is True

    # 3. Auth token enforcement when LAB_API_TOKEN is configured
    monkeypatch.setenv("LAB_API_TOKEN", "mcp-secret-123")
    assert client.get("/mcp/tools").status_code == 401
    assert _rpc(client, "tools/list").status_code == 401
    assert client.get("/mcp/tools", headers={"Authorization": "Bearer mcp-secret-123"}).status_code == 200
    assert _rpc(client, "tools/list", headers={"Authorization": "Bearer mcp-secret-123"}).status_code == 200


def test_training_dry_run_temporal_split_and_modelfile(tmp_path: Path) -> None:
    sft_path = tmp_path / "winners_sft.jsonl"
    rows = []
    for i in range(10):
        obs = {"bar_index": i, "open_time": 1_700_000_000_000 + i * 300_000, "close": 100.0 + i}
        act = {"action": "long", "size_pct": 0.2, "reason": f"setup_{i}"}
        rows.append({
            "messages": [
                {"role": "user", "content": json.dumps(obs)},
                {"role": "assistant", "content": json.dumps(act)},
            ],
            "outcome": 5.0 + i,
        })
    sft_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    # Valid chronological split
    split = load_and_split_dataset(sft_path, fmt="sft", val_ratio=0.2)
    assert split["ok"] is True
    assert split["train_count"] == 8 and split["val_count"] == 2
    assert split["temporal_check"]["leakage_free"] is True
    assert split["temporal_check"]["max_train_ts"] < split["temporal_check"]["min_val_ts"]

    # Leakage detection: future timestamp in train fails loudly
    leaked_train = split["train_rows"] + [split["val_rows"][-1]]
    with pytest.raises(TemporalLeakageError):
        verify_temporal_split(leaked_train, split["val_rows"][:1], fmt="sft")

    # Unsorted input JSONL fails loudly
    bad_order = tmp_path / "shuffled_sft.jsonl"
    bad_order.write_text("\n".join(json.dumps(r) for r in reversed(rows)) + "\n", encoding="utf-8")
    with pytest.raises(TemporalLeakageError):
        load_and_split_dataset(bad_order, fmt="sft")

    # Bad schema (non-JSON assistant response) fails loudly
    bad_schema = tmp_path / "bad_sft.jsonl"
    bad_schema.write_text(
        json.dumps({"messages": [{"role": "user", "content": "{}"}, {"role": "assistant", "content": "not-json"}]}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(DatasetValidationError):
        load_and_split_dataset(bad_schema, fmt="sft")

    # CLI --dry-run + --emit-modelfile works with zero GPU
    out_dir = tmp_path / "lora_out"
    proc = subprocess.run(
        [
            sys.executable,
            "chart_agent_lab/training/train_lora_kaggle.py",
            "--dataset",
            str(sft_path),
            "--format",
            "sft",
            "--dry-run",
            "--emit-modelfile",
            "--output-dir",
            str(out_dir),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    summary = json.loads(proc.stdout)
    assert summary["dry_run"] is True and summary["ok"] is True
    mf = out_dir / "Modelfile"
    assert mf.exists()
    mf_text = mf.read_text(encoding="utf-8")
    assert "FROM " in mf_text and "SYSTEM" in mf_text

    # Direct Modelfile helper
    custom_mf = generate_modelfile("/tmp/model.gguf", temperature=0.1)
    assert "FROM /tmp/model.gguf" in custom_mf and "PARAMETER temperature 0.1" in custom_mf


def test_global_risk_guard_limits_and_kill_switch(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("LAB_API_TOKEN", raising=False)
    rg = GlobalRiskGuard(
        tmp_path / "risk.db",
        max_daily_drawdown_pct=3.0,
        max_concurrent_positions=2,
        max_trade_risk_pct=2.0,
        initial_equity=10_000.0,
    )

    # Open up to max_concurrent_positions (2)
    p1 = rg.open_position(agent="a1", side="long", market_price=100.0, size_pct=0.2, stop_loss=96.0)
    p2 = rg.open_position(agent="a2", side="short", market_price=100.0, size_pct=0.2, stop_loss=104.0)
    assert p1["position_id"] != p2["position_id"]
    assert rg.status()["open_count"] == 2

    # 3rd concurrent position must be blocked
    with pytest.raises(PermissionError, match="Max concurrent positions"):
        rg.open_position(agent="a3", side="long", market_price=100.0, size_pct=0.2)

    # Kill-switch flattens all open positions, pauses, and logs to SQLite
    ks = rg.kill_switch(market_price=101.0, fee_bps=10.0, slippage_bps=5.0)
    assert ks["paused"] is True
    assert ks["flattened_count"] == 2
    assert ks["total_fees"] > 0
    assert rg.status()["open_count"] == 0
    assert any(ev["event_type"] == "kill_switch" for ev in rg.recent_events(10))

    # Opening while emergency paused must be blocked
    with pytest.raises(PermissionError, match="Emergency pause"):
        rg.open_position(agent="a4", side="long", market_price=100.0, size_pct=0.1)

    # Resume and test daily drawdown breach
    rg.resume()
    rg.record_realized_pnl(-350.0)  # 3.5% > 3.0% limit
    with pytest.raises(PermissionError, match="Daily drawdown limit"):
        rg.open_position(agent="a4", side="long", market_price=100.0, size_pct=0.1)

    # HTTP kill-switch + resume endpoints
    app_mod.risk_guard = GlobalRiskGuard(tmp_path / "risk_http.db")
    set_active_candles(synthetic_candles(60))
    app_mod.risk_guard.open_position(agent="http_bot", side="long", market_price=100.0, size_pct=0.2)
    client = TestClient(app_mod.app)
    r_ks = client.post("/api/risk/kill-switch", json={})
    assert r_ks.status_code == 200
    assert r_ks.json()["flattened_count"] == 1
    assert r_ks.json()["paused"] is True
    assert app_mod.swarm_manager.paused is True

    r_res = client.post("/api/risk/resume")
    assert r_res.status_code == 200
    assert r_res.json()["status"]["emergency_paused"] is False
    assert app_mod.swarm_manager.paused is False


def test_trade_autopsy_snapshot_endpoint(tmp_path: Path) -> None:
    candles = synthetic_candles(100)
    set_active_candles(candles)
    mem = TradeMemory(tmp_path / "autopsy_mem.db")
    mem.add(
        Episode(
            agent="smc_alpha",
            regime={"trend": 1.0, "rsi": 0.55, "atr_pct": 0.01},
            setup="bos_pullback",
            lesson="Require positive delta confirmation on pullback.",
            pnl_pct=0.014,
            r_multiple=1.8,
            fee_drag=2.5,
            created_at=time.time(),
            patterns=["bos_bull"],
        )
    )
    drawings = [
        {"kind": "level", "values": {"price": candles[35].low, "label": "demand"}, "agent": "smc_alpha", "index": 38},
        {"kind": "level", "values": {"price": candles[70].high, "label": "future_ignore"}, "agent": "smc_alpha", "index": 70},
    ]
    committee_decisions = [
        {"bar_index": 39, "time": candles[39].open_time, "verdict": "approve", "reason": "Confluence approved"},
    ]
    trade = {
        "side": "long",
        "entry": candles[40].open,
        "exit": candles[55].close,
        "size_pct": 0.25,
        "pnl": 42.5,
        "pnl_pct": 0.017,
        "r_multiple": 1.9,
        "fee": 3.1,
        "reason": "bos_bull + cvd_ok",
    }

    snap = build_trade_autopsy_snapshot(
        candles,
        agent="smc_alpha",
        opened_index=40,
        closed_index=55,
        trade=trade,
        drawings=drawings,
        committee_decisions=committee_decisions,
        memory=mem,
    )
    assert snap["decision_index"] == 39
    assert snap["opened_index"] == 40
    assert snap["closed_index"] == 55
    # Causal drawings only (index <= 40 excludes index 70)
    assert len(snap["drawings"]) == 1
    assert snap["drawings"][0]["values"]["label"] == "demand"
    assert snap["committee_decision"] is not None
    assert snap["committee_decision"]["verdict"] == "approve"
    assert len(snap["retrieved_memories"]) == 1
    assert "delta" in snap["orderflow"] and "cvd" in snap["orderflow"]
    assert snap["trade"]["fee_drag"] == 3.1

    # HTTP /api/autopsy/snapshot endpoint
    app_mod.memory = mem
    client = TestClient(app_mod.app)
    r = client.post(
        "/api/autopsy/snapshot",
        json={
            "agent": "smc_alpha",
            "opened_index": 40,
            "closed_index": 55,
            "trade": trade,
            "drawings": drawings,
            "committee_decisions": committee_decisions,
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["decision_index"] == 39
    assert len(body["drawings"]) == 1
    assert body["trade"]["pnl"] == 42.5


def test_review_regressions_short_fee_daily_rollover_sl_tp_and_auth(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # 1. Short exit fee uses buyback notional (exit_price / entry_price), not notional + gross_pnl
    rg = GlobalRiskGuard(tmp_path / "reg_risk.db", max_daily_drawdown_pct=2.0, initial_equity=10_000.0)
    pos = rg.open_position(
        agent="short_bot",
        side="short",
        market_price=100.0,
        size_pct=0.2,
        fee_bps=100.0,
        slippage_bps=0.0,
        symbol="BTCUSDT",
    )
    closed = rg.close_position(pos["position_id"], 80.0, fee_bps=100.0, slippage_bps=0.0)
    assert closed is not None
    # Notional 2000, buyback at 80 -> exit_notional 1600 -> 1% fee = 16.0 (not 24.0)
    assert abs(closed["exit_fee"] - 16.0) < 1e-3

    # 2. UTC day rollover clears daily drawdown lock
    rg.record_realized_pnl(-700.0)
    ok_same_day, _ = rg.check_can_open("short_bot", 0.1)
    assert ok_same_day is False
    rg._pnl_day = "2020-01-01"
    ok_next_day, _ = rg.check_can_open("short_bot", 0.1)
    assert ok_next_day is True

    # 3. process_candle executes stop-loss on open MCP positions
    pos_sl = rg.open_position(
        agent="sl_bot",
        side="long",
        market_price=100.0,
        size_pct=0.1,
        stop_loss=95.0,
        take_profit=110.0,
        symbol="BTCUSDT",
    )
    triggered = rg.process_candle("BTCUSDT", high=102.0, low=94.0, close=96.0)
    assert len(triggered) == 1
    assert triggered[0]["position_id"] == pos_sl["position_id"]
    assert triggered[0]["close_reason"] == "stop_loss"

    # 4. Token auth on /api/settings/ollama-models, /api/risk/status, and /api/autopsy/snapshot
    client = TestClient(app_mod.app)
    monkeypatch.setenv("LAB_API_TOKEN", "strict-tok")
    assert client.get("/api/settings/ollama-models").status_code == 401
    assert client.get("/api/risk/status").status_code == 401
    assert client.post("/api/autopsy/snapshot", json={"agent": "committee", "opened_index": 5}).status_code == 401
    assert client.get("/api/risk/status", headers={"Authorization": "Bearer strict-tok"}).status_code == 200

