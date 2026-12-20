import time

import pytest

from chart_agent_lab.backend.api import router
from chart_agent_lab.backend.llm import LLMConfigurationError, LLMSettings, parse_json_fallback
from chart_agent_lab.backend.memory import Episode, SelfHealingGuard, TradeMemory


def test_llm_json_fallback_and_configuration_guard():
    assert parse_json_fallback('```json {"side":"long"} ```') == {"side": "long"}
    with pytest.raises(LLMConfigurationError):
        LLMSettings(base_url="https://api.example.test/v1", api_key="").validate()


def test_memory_similarity_forgetting_and_guard():
    memory = TradeMemory(); now = time.time()
    memory.add(Episode("a", {"trend": 1, "vol": 0.2}, "breakout", "hold winners", 0.1, 1.2, 1.0, now))
    memory.add(Episode("a", {"trend": -1, "vol": 2}, "fade", "reduce size", -0.1, -1.0, 1.0, now - 90 * 86400))
    assert memory.retrieve({"trend": 1, "vol": 0.2}, "a")[0]["setup"] == "breakout"
    assert SelfHealingGuard(max_drawdown=.05, losing_streak=2).status([-0.04, -0.04])["paused"]


def test_router_has_external_agent_routes():
    routes = {route.path for route in router.routes}
    assert "/api/agents/register" in routes
    assert "/api/agents/{agent_id}/paper-trades" in routes
