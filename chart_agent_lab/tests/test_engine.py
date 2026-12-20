import json

from chart_agent_lab.backend import app as app_module
from chart_agent_lab.backend.app import closed_candles
from chart_agent_lab.backend.engine import (
    AgentTools,
    AuditLog,
    Candle,
    PaperBroker,
    run_replay,
    synthetic_candles,
)


def test_no_lookahead_tools_only_return_history():
    candles = synthetic_candles(12)
    tools = AgentTools("mock", candles, 5, PaperBroker(), [], AuditLog())
    assert len(tools.get_candles(100)) == 6
    assert tools.measure_range(0, 100)["bar_count"] == 6


def test_fee_and_slippage_apply_at_both_fills_and_stress_is_more_conservative():
    broker = PaperBroker(fee_bps=10, slippage_bps=5)
    broker.queue_trade("long", 1.0, None, None, "test")
    broker.process_bar(Candle(0, 100, 101, 99, 100, 1), 0)
    broker.queue_close("test close")
    broker.process_bar(Candle(1, 100, 101, 99, 110, 1), 1)
    assert broker.trades[0].fee > 0
    assert broker.metrics()["net_return"] < 0.1
    assert broker.metrics(2.0)["net_sharpe"] <= broker.metrics()["net_sharpe"]


def test_stop_loss_and_take_profit_fill_on_next_bar():
    broker = PaperBroker()
    broker.queue_trade("long", 1.0, 95, 105, "test")
    broker.process_bar(Candle(0, 100, 101, 99, 100, 1), 0)
    broker.process_bar(Candle(1, 100, 106, 99, 104, 1), 1)
    assert broker.position is None
    assert broker.trades[0].reason.endswith("take_profit")


def test_end_to_end_mock_replay_has_agents_and_baseline_data():
    result = run_replay(synthetic_candles(80))
    assert set(result["agents"]) == {"structure_smc", "orderflow_momentum", "mean_reversion_vol", "committee", "buy_and_hold"}
    assert all("metrics" in agent and "stress_2x" in agent for agent in result["agents"].values())
    json.dumps(result, allow_nan=False)


def test_unfinished_candles_are_not_published_as_closed():
    candles = [Candle(0, 100, 101, 99, 100, 1), Candle(300_000, 100, 101, 99, 100, 1)]
    assert len(closed_candles(candles, "5m", now_ms=300_000)) == 1


def test_sample_replay_keeps_requested_closed_window(monkeypatch):
    candles = [Candle(i * 300_000, 100, 101, 99, 100, 1) for i in range(3)]
    monkeypatch.setattr(app_module, "fetch_binance", lambda symbol, interval, limit: candles)
    monkeypatch.setattr(app_module.time, "time", lambda: 600.0)
    result = app_module.sample_replay(limit=2)
    assert len(result["candles"]) == 2
