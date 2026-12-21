"""Tests for live-time multi-agent swarms, expectancy-weighted consensus, persistent config, and desktop health."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from chart_agent_lab.backend.app import app
from chart_agent_lab.backend.config_store import MASK_SENTINEL, ConfigStore, get_data_dir, get_db_path
from chart_agent_lab.backend.engine import synthetic_candles
from chart_agent_lab.backend.learner import PatternRegimeLearner
from chart_agent_lab.backend.swarm import SwarmManager, compute_swarm_consensus


def test_swarm_launch_6_plus_and_lifecycle():
    mgr = SwarmManager(concurrency=4)
    state = mgr.load_preset("scalping_6")
    assert state["agent_count"] == 6
    assert state["running_count"] == 6

    # Add an agent
    added = mgr.add_agent(name="extra_smc", persona="structure_smc", engine="algo")
    assert len(mgr.agents) == 7
    assert added.name == "extra_smc"

    # Clone an agent twice — names must stay unique so accounts never collide
    cloned = mgr.clone_agent(added.id)
    cloned2 = mgr.clone_agent(added.id)
    assert len(mgr.agents) == 9
    assert cloned.persona == "structure_smc"
    assert cloned.name != cloned2.name
    assert mgr.remove_agent(cloned2.id) is True
    assert len(mgr.agents) == 8

    # Pause single agent
    paused = mgr.set_agent_status(added.id, "paused")
    assert paused.status == "paused"
    assert mgr.state()["running_count"] == 7

    # Pause and resume entire swarm
    s_paused = mgr.set_swarm_paused(True)
    assert s_paused["paused"] is True
    assert s_paused["running_count"] == 0
    s_resumed = mgr.set_swarm_paused(False)
    assert s_resumed["paused"] is False
    assert s_resumed["running_count"] == 8

    # Remove agent
    assert mgr.remove_agent(cloned.id) is True
    assert len(mgr.agents) == 7
    assert mgr.remove_agent("nonexistent") is False


def test_swarm_concurrent_execution_and_semaphore():
    mgr = SwarmManager(concurrency=3)
    mgr.launch_custom(count=8, llm_count=0)
    assert len(mgr.agents) == 8
    candles = synthetic_candles(90)

    result = asyncio.run(
        mgr.run_swarm_async(
            candles,
            fee_bps=10.0,
            slippage_bps=5.0,
            enable_committee=True,
        )
    )
    # 8 swarm agents + committee + buy_and_hold
    assert "committee" in result["agents"]
    assert "buy_and_hold" in result["agents"]
    assert len(result["agents"]) == 10
    assert result["swarm"]["agent_count"] == 8
    assert result["swarm"]["concurrency"] == 3
    assert result["consensus"]["direction"] in {"bullish", "bearish", "neutral"}
    assert 0.0 <= result["consensus"]["conviction_pct"] <= 100.0


def test_expectancy_weighted_consensus_math():
    learner = PatternRegimeLearner()
    # Train agent_good with strong positive expectancy on bos_bull
    for i in range(6):
        learner.record_closed_trade(
            agent="agent_good",
            patterns=["bos_bull"],
            regime="trend_normal_vol",
            net_pnl_pct=0.025,
            r_multiple=2.0,
            fee_drag=0.001,
            bar_index=i,
        )
    # Train agent_bad with negative expectancy on bos_bear
    for i in range(6):
        learner.record_closed_trade(
            agent="agent_bad",
            patterns=["bos_bear"],
            regime="trend_normal_vol",
            net_pnl_pct=-0.02,
            r_multiple=-1.5,
            fee_drag=0.001,
            bar_index=i,
        )

    proposals = [
        {"agent": "agent_good", "side": "long", "patterns": ["bos_bull"], "regime": "trend_normal_vol"},
        {"agent": "agent_bad", "side": "short", "patterns": ["bos_bear"], "regime": "trend_normal_vol"},
    ]
    consensus = compute_swarm_consensus(proposals, learner, total_active=2)
    assert consensus.direction == "bullish"
    assert consensus.long_votes == 1
    assert consensus.short_votes == 1
    assert consensus.participating == 2
    assert consensus.weighted_score > 0
    good_weight = next(b["weight"] for b in consensus.breakdown if b["agent"] == "agent_good")
    bad_weight = next(b["weight"] for b in consensus.breakdown if b["agent"] == "agent_bad")
    assert good_weight > bad_weight


def test_persistent_config_store_masking_and_reload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("CHART_LAB_DATA_DIR", str(tmp_path))
    assert get_data_dir() == tmp_path.resolve()
    assert get_db_path() == tmp_path.resolve() / "lab.db"

    store = ConfigStore()
    secret_key = "sk-test-super-secret-value-9999"
    token = "lab-secret-token-7777"

    pub = store.save(
        {
            "llm_base_url": "https://api.openai.com/v1",
            "llm_api_key": secret_key,
            "llm_model": "gpt-4o-mini",
            "lab_api_token": token,
            "swarm_concurrency": 6,
            "default_fee_bps": 8.0,
            "default_slippage_bps": 4.0,
        },
        sync_env=False,
    )

    # Public response must NEVER contain raw secret
    pub_json = json.dumps(pub)
    assert secret_key not in pub_json
    assert token not in pub_json
    assert pub["llm_api_key_set"] is True
    assert MASK_SENTINEL in pub["llm_api_key_masked"]
    assert pub["lab_api_token_set"] is True
    assert pub["swarm_concurrency"] == 6

    # Reload from fresh ConfigStore instance — sending back masked sentinel preserves existing secret
    store2 = ConfigStore()
    pub2 = store2.save(
        {
            "llm_base_url": "https://api.openai.com/v1",
            "llm_api_key": MASK_SENTINEL,
            "llm_model": "gpt-4.1-mini",
        },
        sync_env=False,
    )
    assert pub2["llm_model"] == "gpt-4.1-mini"
    assert pub2["llm_api_key_set"] is True
    assert secret_key not in json.dumps(pub2)
    assert store2.load_raw()["llm_api_key"] == secret_key

    # Test LLM connection rejects missing key for non-local endpoint and never leaks saved key to a different URL
    res = store2.test_llm_connection({"llm_base_url": "https://attacker.example/v1", "llm_api_key": "", "llm_model": "gpt-4o-mini"})
    assert res["ok"] is False
    assert secret_key not in json.dumps(res)


def test_api_health_settings_swarm_and_ws_broadcast(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("CHART_LAB_DATA_DIR", str(tmp_path))
    client = TestClient(app)

    # 1. /api/health
    health = client.get("/api/health")
    assert health.status_code == 200
    hdata = health.json()
    assert hdata["status"] == "ok"
    assert hdata["paper_only"] is True
    assert hdata["data_dir"] == str(tmp_path.resolve())
    assert hdata["swarm_agents"] >= 1

    # 2. Settings API masking
    raw_secret = "sk-api-endpoint-secret-1234"
    post_cfg = client.post(
        "/api/settings",
        json={
            "llm_base_url": "http://127.0.0.1:11434/v1",
            "llm_api_key": raw_secret,
            "llm_model": "llama3.1",
            "swarm_concurrency": 5,
            "default_fee_bps": 10.0,
            "default_slippage_bps": 5.0,
        },
    )
    assert post_cfg.status_code == 200
    assert raw_secret not in post_cfg.text
    get_cfg = client.get("/api/settings")
    assert get_cfg.status_code == 200
    assert raw_secret not in get_cfg.text
    assert MASK_SENTINEL in get_cfg.json()["llm_api_key_masked"]

    # 3. Swarm preset + replay API
    preset_res = client.post("/api/swarm/preset", json={"preset_id": "scalping_6"})
    assert preset_res.status_code == 200
    assert preset_res.json()["agent_count"] == 6

    replay_res = client.get("/api/swarm/replay?symbol=BTCUSDT&interval=5m&limit=90&source=synthetic")
    assert replay_res.status_code == 200
    rdata = replay_res.json()
    assert rdata["swarm"]["agent_count"] == 6
    assert "consensus" in rdata
    assert "direction" in rdata["consensus"]

    # 4. Live WS broadcasts swarm + consensus in connected event
    with client.websocket_connect("/ws/live?symbol=BTCUSDT&interval=5m&swarm=true") as ws:
        msg = ws.receive_json()
        assert msg["event"] == "connected"
        assert msg["paper_only"] is True
        assert "swarm" in msg["snapshot"]
        assert "consensus" in msg["snapshot"]
        assert msg["snapshot"]["swarm"]["agent_count"] == 6
