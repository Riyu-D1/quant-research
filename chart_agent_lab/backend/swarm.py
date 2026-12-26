"""Live-time multi-agent swarm manager with parallel execution and expectancy-weighted consensus."""
from __future__ import annotations

import asyncio
import json
import logging
import secrets
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

logger = logging.getLogger(__name__)

from .config_store import ConfigStore
from .engine import (
    AuditLog,
    Candle,
    Drawing,
    PaperBroker,
    RiskVetoCommittee,
    _build_dataset_event,
    _decide_persona_bar,
    _record_post_trade,
)
from .learner import PatternRegimeLearner
from .llm import LLMConfigurationError, LLMSettings, OpenAICompatibleClient
from .memory import SelfHealingGuard, TradeMemory
from .orderflow import (
    LiveOrderflowCollector,
    compute_orderflow_series,
    estimate_orderbook_walls_from_candles,
)
from .patterns import analyze_bar, regime_bucket

SWARM_PALETTE = [
    "#38bdf8", "#a78bfa", "#f59e0b", "#f43f5e", "#10b981",
    "#ec4899", "#22d3ee", "#fb923c", "#84cc16", "#c084fc",
    "#14b8a6", "#facc15", "#60a5fa", "#fb7185", "#34d399", "#818cf8",
]

PERSONA_STYLES = [
    "structure_smc",
    "orderflow_momentum",
    "mean_reversion_vol",
]

SWARM_PRESETS: dict[str, dict[str, Any]] = {
    "scalping_6": {
        "id": "scalping_6",
        "name": "Scalping Swarm (6 agents)",
        "description": "Six fast intraday personas balancing orderflow momentum, mean reversion, and micro-structure.",
        "agents": [
            {"name": "scalp_flow_1", "persona": "orderflow_momentum", "engine": "algo", "risk_scale": 1.0},
            {"name": "scalp_flow_2", "persona": "orderflow_momentum", "engine": "algo", "risk_scale": 0.75},
            {"name": "scalp_mr_1", "persona": "mean_reversion_vol", "engine": "algo", "risk_scale": 1.0},
            {"name": "scalp_mr_2", "persona": "mean_reversion_vol", "engine": "algo", "risk_scale": 0.8},
            {"name": "scalp_smc_1", "persona": "structure_smc", "engine": "algo", "risk_scale": 1.0},
            {"name": "scalp_smc_2", "persona": "structure_smc", "engine": "algo", "risk_scale": 0.7},
        ],
    },
    "smc_orderflow_5": {
        "id": "smc_orderflow_5",
        "name": "SMC + Orderflow Swarm (5 agents)",
        "description": "Five structural & orderflow agents hunting BOS, FVG, Order Blocks, and volume-delta breakouts.",
        "agents": [
            {"name": "smc_alpha", "persona": "structure_smc", "engine": "algo", "risk_scale": 1.0},
            {"name": "smc_liquidity", "persona": "structure_smc", "engine": "algo", "risk_scale": 0.85},
            {"name": "flow_delta", "persona": "orderflow_momentum", "engine": "algo", "risk_scale": 1.0},
            {"name": "flow_squeeze", "persona": "orderflow_momentum", "engine": "algo", "risk_scale": 0.8},
            {"name": "vwap_anchor", "persona": "mean_reversion_vol", "engine": "algo", "risk_scale": 0.75},
        ],
    },
    "hybrid_llm_algo_8": {
        "id": "hybrid_llm_algo_8",
        "name": "Full Hybrid LLM + Algo Swarm (8 agents)",
        "description": "Eight-agent swarm pairing 5 deterministic algo personas with 3 LLM-capable specialists (falls back safely to algo if LLM unconfigured).",
        "agents": [
            {"name": "algo_smc_1", "persona": "structure_smc", "engine": "algo", "risk_scale": 1.0},
            {"name": "algo_smc_2", "persona": "structure_smc", "engine": "algo", "risk_scale": 0.8},
            {"name": "algo_flow_1", "persona": "orderflow_momentum", "engine": "algo", "risk_scale": 1.0},
            {"name": "algo_flow_2", "persona": "orderflow_momentum", "engine": "algo", "risk_scale": 0.85},
            {"name": "algo_mr_1", "persona": "mean_reversion_vol", "engine": "algo", "risk_scale": 0.9},
            {"name": "llm_smc_lead", "persona": "structure_smc", "engine": "llm", "risk_scale": 1.0},
            {"name": "llm_flow_scout", "persona": "orderflow_momentum", "engine": "llm", "risk_scale": 0.85},
            {"name": "llm_vol_critic", "persona": "mean_reversion_vol", "engine": "llm", "risk_scale": 0.8},
        ],
    },
}


@dataclass
class SwarmAgentConfig:
    id: str
    name: str
    persona: str = "structure_smc"
    engine: str = "algo"  # "algo" | "llm"
    model_override: str = ""
    risk_scale: float = 1.0
    status: str = "running"  # "running" | "paused"
    color: str = "#38bdf8"
    last_pattern: str = ""
    last_action: str = "scan"
    last_pnl_pct: float = 0.0
    trade_count: int = 0
    win_rate: float = 0.0
    guard_state: str = "active"
    drawings_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "persona": self.persona,
            "engine": self.engine,
            "model_override": self.model_override,
            "risk_scale": round(self.risk_scale, 3),
            "status": self.status,
            "color": self.color,
            "last_pattern": self.last_pattern,
            "last_action": self.last_action,
            "last_pnl_pct": round(self.last_pnl_pct, 5),
            "trade_count": self.trade_count,
            "win_rate": round(self.win_rate, 4),
            "guard_state": self.guard_state,
            "drawings_count": self.drawings_count,
        }


@dataclass
class SwarmConsensus:
    direction: str = "neutral"  # "bullish" | "bearish" | "neutral"
    conviction_pct: float = 0.0
    weighted_score: float = 0.0
    participating: int = 0
    total_active: int = 0
    long_votes: int = 0
    short_votes: int = 0
    hold_votes: int = 0
    top_patterns: list[str] = field(default_factory=list)
    breakdown: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "direction": self.direction,
            "conviction_pct": round(self.conviction_pct, 1),
            "weighted_score": round(self.weighted_score, 4),
            "participating": self.participating,
            "total_active": self.total_active,
            "long_votes": self.long_votes,
            "short_votes": self.short_votes,
            "hold_votes": self.hold_votes,
            "top_patterns": self.top_patterns,
            "breakdown": self.breakdown,
        }


def compute_swarm_consensus(
    proposals: list[dict[str, Any]],
    learner: PatternRegimeLearner,
    total_active: int,
) -> SwarmConsensus:
    """Compute expectancy-weighted swarm consensus from agent proposals."""
    if total_active <= 0:
        return SwarmConsensus()

    long_weight = 0.0
    short_weight = 0.0
    long_votes = 0
    short_votes = 0
    pattern_counts: dict[str, int] = {}
    breakdown: list[dict[str, Any]] = []

    for prop in proposals:
        agent = str(prop.get("agent", ""))
        side = str(prop.get("side", ""))
        patterns = list(prop.get("patterns") or [])
        regime = str(prop.get("regime_label") or prop.get("regime") or "unknown")
        score = learner.score_setup(agent, patterns, regime)
        exp_pct = float(score.get("expectancy_pct", 0.0))
        conf = float(score.get("confidence", 0.5))
        # Positive learned expectancy increases vote weight; negative expectancy shrinks it.
        weight = max(0.15, min(2.5, (0.6 + exp_pct * 30.0) * max(0.2, conf)))
        if side == "long":
            long_weight += weight
            long_votes += 1
        elif side == "short":
            short_weight += weight
            short_votes += 1
        for tag in patterns:
            pattern_counts[tag] = pattern_counts.get(tag, 0) + 1
        breakdown.append({
            "agent": agent,
            "side": side,
            "weight": round(weight, 3),
            "expectancy_pct": round(exp_pct, 5),
            "confidence": round(conf, 3),
        })

    participating = long_votes + short_votes
    hold_votes = max(0, total_active - participating)
    total_weight = long_weight + short_weight
    if total_weight <= 1e-9:
        return SwarmConsensus(
            direction="neutral",
            conviction_pct=0.0,
            weighted_score=0.0,
            participating=0,
            total_active=total_active,
            hold_votes=hold_votes,
        )

    net = (long_weight - short_weight) / total_weight
    participation_factor = min(1.0, participating / max(1.0, total_active * 0.5))
    conviction = abs(net) * participation_factor * 100.0
    if net > 0.15:
        direction = "bullish"
    elif net < -0.15:
        direction = "bearish"
    else:
        direction = "neutral"

    top_patterns = [p for p, _ in sorted(pattern_counts.items(), key=lambda kv: -kv[1])[:4]]
    return SwarmConsensus(
        direction=direction,
        conviction_pct=conviction,
        weighted_score=net,
        participating=participating,
        total_active=total_active,
        long_votes=long_votes,
        short_votes=short_votes,
        hold_votes=hold_votes,
        top_patterns=top_patterns,
        breakdown=breakdown,
    )


class SwarmManager:
    """Manages a live roster of 3..16 concurrent trading agents."""

    def __init__(self, concurrency: int = 4, llm_timeout_s: float = 30.0, llm_rate_limit_s: float = 0.25) -> None:
        self.concurrency = max(1, min(16, int(concurrency)))
        self.llm_timeout_s = llm_timeout_s
        self.llm_rate_limit_s = llm_rate_limit_s
        self.preset_id: str = "smc_orderflow_5"
        self.paused: bool = False
        self.agents: list[SwarmAgentConfig] = []
        self.last_consensus: SwarmConsensus = SwarmConsensus()
        self._last_llm_call_ts: float = 0.0
        self.load_preset("smc_orderflow_5")

    def _next_color(self) -> str:
        return SWARM_PALETTE[len(self.agents) % len(SWARM_PALETTE)]

    def set_concurrency(self, limit: int) -> None:
        self.concurrency = max(1, min(16, int(limit)))

    def load_preset(self, preset_id: str) -> dict[str, Any]:
        if preset_id not in SWARM_PRESETS:
            raise ValueError(f"Unknown swarm preset: {preset_id}")
        spec = SWARM_PRESETS[preset_id]
        self.preset_id = preset_id
        self.paused = False
        self.agents = []
        for idx, item in enumerate(spec["agents"]):
            self.agents.append(
                SwarmAgentConfig(
                    id=f"sw_{secrets.token_hex(4)}",
                    name=str(item["name"]),
                    persona=str(item["persona"]),
                    engine=str(item.get("engine", "algo")),
                    model_override=str(item.get("model_override", "")),
                    risk_scale=float(item.get("risk_scale", 1.0)),
                    status="running",
                    color=SWARM_PALETTE[idx % len(SWARM_PALETTE)],
                )
            )
        return self.state()

    def launch_custom(
        self,
        count: int = 6,
        llm_count: int = 0,
        personas: list[str] | None = None,
        model_override: str = "",
    ) -> dict[str, Any]:
        total = max(3, min(16, int(count)))
        n_llm = max(0, min(total, int(llm_count)))
        styles = [p for p in (personas or PERSONA_STYLES) if p in PERSONA_STYLES] or PERSONA_STYLES
        self.preset_id = "custom"
        self.paused = False
        self.agents = []
        for i in range(total):
            persona = styles[i % len(styles)]
            engine = "llm" if i >= (total - n_llm) else "algo"
            prefix = "llm" if engine == "llm" else "algo"
            self.agents.append(
                SwarmAgentConfig(
                    id=f"sw_{secrets.token_hex(4)}",
                    name=f"{prefix}_{persona.split('_')[0]}_{i + 1}",
                    persona=persona,
                    engine=engine,
                    model_override=model_override if engine == "llm" else "",
                    risk_scale=round(0.7 + 0.3 * ((i % 3) / 2.0), 2),
                    status="running",
                    color=SWARM_PALETTE[i % len(SWARM_PALETTE)],
                )
            )
        return self.state()

    def _unique_name(self, base: str) -> str:
        existing = {a.name for a in self.agents}
        if base not in existing:
            return base
        n = 2
        while f"{base}_{n}" in existing:
            n += 1
        return f"{base}_{n}"

    def add_agent(
        self,
        name: str | None = None,
        persona: str = "structure_smc",
        engine: str = "algo",
        model_override: str = "",
        risk_scale: float = 1.0,
    ) -> SwarmAgentConfig:
        if len(self.agents) >= 16:
            raise ValueError("Swarm capacity reached (max 16 agents)")
        p = persona if persona in PERSONA_STYLES else "structure_smc"
        e = engine if engine in {"algo", "llm"} else "algo"
        raw_name = (name or f"{e}_{p.split('_')[0]}_{len(self.agents) + 1}").strip()
        agent = SwarmAgentConfig(
            id=f"sw_{secrets.token_hex(4)}",
            name=self._unique_name(raw_name),
            persona=p,
            engine=e,
            model_override=model_override.strip(),
            risk_scale=max(0.25, min(1.5, float(risk_scale))),
            status="running",
            color=self._next_color(),
        )
        self.agents.append(agent)
        return agent

    def clone_agent(self, agent_id: str) -> SwarmAgentConfig:
        src = self._find(agent_id)
        return self.add_agent(
            name=f"{src.name}_copy",
            persona=src.persona,
            engine=src.engine,
            model_override=src.model_override,
            risk_scale=src.risk_scale,
        )

    def remove_agent(self, agent_id: str) -> bool:
        before = len(self.agents)
        self.agents = [a for a in self.agents if a.id != agent_id]
        return len(self.agents) < before

    def set_agent_status(self, agent_id: str, status: str) -> SwarmAgentConfig:
        agent = self._find(agent_id)
        agent.status = "paused" if status == "paused" else "running"
        return agent

    def set_swarm_paused(self, paused: bool) -> dict[str, Any]:
        self.paused = bool(paused)
        for a in self.agents:
            a.status = "paused" if self.paused else "running"
        return self.state()

    def _find(self, agent_id: str) -> SwarmAgentConfig:
        for a in self.agents:
            if a.id == agent_id:
                return a
        raise KeyError(f"Agent not found: {agent_id}")

    def state(self) -> dict[str, Any]:
        active_count = sum(1 for a in self.agents if a.status == "running")
        return {
            "preset_id": self.preset_id,
            "active_preset": self.preset_id,
            "paused": self.paused,
            "concurrency": self.concurrency,
            "total_agents": len(self.agents),
            "active_agents": active_count,
            "agent_count": len(self.agents),
            "running_count": active_count,
            "agents": [a.to_dict() for a in self.agents],
            "consensus": self.last_consensus.to_dict(),
            "presets": [
                {
                    "id": p["id"],
                    "name": p["name"],
                    "description": p["description"],
                    "count": len(p["agents"]),
                    "agent_count": len(p["agents"]),
                }
                for p in SWARM_PRESETS.values()
            ],
        }

    async def _evaluate_single_agent_async(
        self,
        sem: asyncio.Semaphore,
        agent: SwarmAgentConfig,
        candle: Candle,
        index: int,
        candles: list[Candle],
        broker: PaperBroker,
        drawings: list[Drawing],
        audit: AuditLog,
        memory: TradeMemory,
        analysis: dict[str, Any],
        learner: PatternRegimeLearner,
        g_state: dict[str, Any],
        orderflow_collector: LiveOrderflowCollector | None = None,
        allow_llm: bool = True,
    ) -> tuple[SwarmAgentConfig, dict[str, Any] | None, str, str, list[dict[str, Any]]]:
        from .engine import AgentTools

        async with sem:
            tools = AgentTools(agent.name, candles, index, broker, drawings, audit, memory)
            tools._orderflow_collector = orderflow_collector
            ind = tools.get_indicators()
            recalled = tools.recall_memory({
                "trend": 1.0 if candle.close >= candle.open else -1.0,
                "volatility": (candle.high - candle.low) / max(candle.close, 1e-9),
                "rsi": (ind.get("rsi14") or 50.0) / 100.0,
            })

            # Optional LLM call only when agent.engine == "llm" and LLM credentials are valid
            llm_proposal: dict[str, Any] | None = None
            llm_action: str | None = None
            llm_msg: str | None = None
            if allow_llm and agent.engine == "llm":
                try:
                    saved_cfg = ConfigStore().load_raw()
                    base_url = str(saved_cfg.get("llm_base_url") or "")
                    settings = LLMSettings(
                        base_url=base_url,
                        api_key=str(saved_cfg.get("llm_api_key") or ""),
                        model=agent.model_override or str(saved_cfg.get("llm_model") or "gpt-4o-mini"),
                        timeout_seconds=self.llm_timeout_s if self.llm_timeout_s > 0 else 0.0,
                    )
                    settings.validate()
                    # Rate-limit guard for free-tier endpoints
                    now = time.monotonic()
                    wait_s = self.llm_rate_limit_s - (now - self._last_llm_call_ts)
                    if wait_s > 0:
                        await asyncio.sleep(wait_s)
                    self._last_llm_call_ts = time.monotonic()

                    client = OpenAICompatibleClient(settings)
                    try:
                        reg_label = regime_bucket(analysis["structure"], analysis["htf"])
                        atr = max(float(ind.get("atr14") or candle.close * 0.008), candle.close * 0.002)
                        regime_vec = {
                            "trend": 1.0 if candle.close >= candle.open else -1.0,
                            "volatility": round(atr / max(candle.close, 1e-9), 5),
                            "rsi": round((ind.get("rsi14") or 50.0) / 100.0, 4),
                        }
                        obs = {
                            "agent": agent.name,
                            "persona": agent.persona,
                            "close": candle.close,
                            "patterns": analysis["pattern_tags"][:5],
                            "trend": analysis["structure"].get("trend"),
                            "htf_trend": analysis["htf"].get("trend"),
                            "rsi14": ind.get("rsi14"),
                        }

                        async def _exec(tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
                            nonlocal llm_proposal, llm_action, llm_msg
                            if tool_name == "get_patterns":
                                return {"patterns": analysis["pattern_tags"]}
                            if tool_name == "get_orderflow_state":
                                return tools.get_orderflow_state()
                            if tool_name == "get_orderbook_walls":
                                return tools.get_orderbook_walls()
                            if tool_name == "place_paper_order":
                                side = "long" if str(args.get("side", "long")).lower() == "long" else "short"
                                raw_sz = float(args.get("size_pct", 0.25)) * agent.risk_scale * float(g_state["size_multiplier"])
                                sz = round(max(0.05, min(0.5, raw_sz)), 4)
                                sl = float(args.get("stop_loss") or (candle.close - 1.5 * atr if side == "long" else candle.close + 1.5 * atr))
                                tp = float(args.get("take_profit") or (candle.close + 2.4 * atr if side == "long" else candle.close - 2.4 * atr))
                                reason = str(args.get("reason", "llm order"))[:160]
                                tools.place_paper_order(
                                    side,
                                    sz,
                                    sl,
                                    tp,
                                    reason,
                                    patterns=analysis["pattern_tags"][:4],
                                    regime_label=reg_label,
                                    regime_vector=regime_vec,
                                    signal_index=index,
                                )
                                llm_proposal = {
                                    "agent": agent.name,
                                    "side": side,
                                    "size_pct": sz,
                                    "stop_loss": sl,
                                    "take_profit": tp,
                                    "reason": reason,
                                    "patterns": analysis["pattern_tags"][:4],
                                    "regime_label": reg_label,
                                    "regime_vector": regime_vec,
                                }
                                llm_action = f"llm_{side}"
                                llm_msg = f"LLM {side}: {reason}"
                                return {"ok": True, "queued": side, "size_pct": sz}
                            if tool_name == "hold":
                                reason = str(args.get("reason", "llm hold"))[:160]
                                llm_action = "hold"
                                llm_msg = f"LLM hold: {reason}"
                                return tools.hold(reason)
                            return {"ok": True}

                        await asyncio.wait_for(
                            client.run_tool_loop(
                                f"You are {agent.name} ({agent.persona}) trading paper-only crypto charts. Use tools concisely.",
                                obs,
                                _exec,
                                model=agent.model_override or None,
                                max_turns=2,
                            ),
                            timeout=self.llm_timeout_s,
                        )
                    finally:
                        await client.close()
                except (LLMConfigurationError, TimeoutError, httpx.HTTPError, OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
                    logger.debug("Swarm agent %s falling back to causal persona: %s", agent.name, exc)

            if llm_proposal is not None or llm_action == "hold":
                return agent, llm_proposal, llm_action or "hold", llm_msg or "LLM decision", tools.tool_calls

            proposal, action, msg = _decide_persona_bar(
                agent.persona,
                candle,
                index,
                candles,
                tools,
                ind,
                analysis,
                learner,
                g_state,
                recalled,
                learner_agent=agent.name,
                risk_scale=agent.risk_scale,
            )
            if proposal is not None:
                proposal["agent"] = agent.name
            return agent, proposal, action, msg, tools.tool_calls

    async def run_swarm_async(
        self,
        candles: list[Candle],
        fee_bps: float = 10.0,
        slippage_bps: float = 5.0,
        enable_committee: bool = True,
        liquidate_open: bool = True,
        db_path: str = ":memory:",
        orderflow_collector: LiveOrderflowCollector | None = None,
        llm_latest_bar_only: bool = False,
    ) -> dict[str, Any]:
        """Run the active swarm over candles using asyncio.gather + concurrency semaphore."""
        if not candles:
            return {"agents": {}, "swarm": self.state(), "consensus": self.last_consensus.to_dict()}

        memory = TradeMemory(db_path)
        learner = PatternRegimeLearner()
        guard = SelfHealingGuard()
        audit = AuditLog(db_path)
        sem = asyncio.Semaphore(self.concurrency)

        roster = list(self.agents)
        brokers = {a.name: PaperBroker(fee_bps=fee_bps, slippage_bps=slippage_bps) for a in roster}
        stress_brokers = {a.name: PaperBroker(fee_bps=fee_bps * 2.0, slippage_bps=slippage_bps * 2.0) for a in roster}
        drawings_by_agent: dict[str, list[Drawing]] = {a.name: [] for a in roster}
        reasoning_by_agent: dict[str, list[dict[str, Any]]] = {a.name: [] for a in roster}
        cursors_by_agent: dict[str, list[dict[str, Any]]] = {a.name: [] for a in roster}

        committee = RiskVetoCommittee()
        committee_broker = PaperBroker(fee_bps=fee_bps, slippage_bps=slippage_bps)
        committee_stress = PaperBroker(fee_bps=fee_bps * 2.0, slippage_bps=slippage_bps * 2.0)
        committee_drawings: list[Drawing] = []
        committee_reasoning: list[dict[str, Any]] = []
        committee_cursors: list[dict[str, Any]] = []

        tool_calls_feed: list[dict[str, Any]] = []
        reflections_feed: list[dict[str, Any]] = []
        pattern_events: list[dict[str, Any]] = []
        dataset_events: list[dict[str, Any]] = []

        last_consensus = SwarmConsensus()

        for index, candle in enumerate(candles):
            for a in roster:
                closed = brokers[a.name].process_bar(candle, index)
                stress_brokers[a.name].process_bar(candle, index)
                if closed is not None:
                    reflections_feed.append(_record_post_trade(a.name, closed, index, learner, memory))
                    dataset_events.append(_build_dataset_event(a.name, closed))

            if enable_committee:
                c_closed = committee_broker.process_bar(candle, index)
                committee_stress.process_bar(candle, index)
                if c_closed is not None:
                    reflections_feed.append(_record_post_trade("committee", c_closed, index, learner, memory))

            analysis = analyze_bar(candles, index)
            if analysis["pattern_tags"]:
                pattern_events.append({
                    "bar_index": index,
                    "time": candle.open_time,
                    "price": candle.close,
                    "tags": analysis["pattern_tags"],
                })

            active_agents = [a for a in roster if a.status == "running" and not self.paused]
            guard_states = {
                a.name: guard.status(brokers[a.name].trade_returns, agent=a.name, bar_index=index)
                for a in roster
            }

            # Live/Autopilot paths keep LLM calls on the latest closed bar so a
            # 180-bar warmup cannot stall overnight paper trading on remote models.
            allow_llm = (not llm_latest_bar_only) or index == len(candles) - 1
            # Evaluate all active swarm agents concurrently under semaphore
            coros = [
                self._evaluate_single_agent_async(
                    sem,
                    a,
                    candle,
                    index,
                    candles,
                    brokers[a.name],
                    drawings_by_agent[a.name],
                    audit,
                    memory,
                    analysis,
                    learner,
                    guard_states[a.name],
                    orderflow_collector,
                    allow_llm=allow_llm,
                )
                for a in active_agents
            ]
            results = await asyncio.gather(*coros) if coros else []

            bar_proposals: list[dict[str, Any]] = []
            for a, proposal, action, msg, calls in results:
                tool_calls_feed.extend(calls)
                reasoning_by_agent[a.name].append({
                    "index": index,
                    "time": candle.open_time,
                    "action": action,
                    "patterns": analysis["pattern_tags"][:4],
                    "message": msg,
                })
                cursors_by_agent[a.name].append({
                    "index": index,
                    "time": candle.open_time,
                    "price": round(candle.close, 4),
                    "action": action,
                    "pattern": analysis["pattern_tags"][0] if analysis["pattern_tags"] else "",
                })
                a.last_action = action
                a.last_pattern = analysis["pattern_tags"][0] if analysis["pattern_tags"] else ""
                if proposal is not None:
                    bar_proposals.append(proposal)
                    stress_brokers[a.name].queue_trade(
                        proposal["side"],
                        proposal["size_pct"],
                        proposal["stop_loss"],
                        proposal["take_profit"],
                        proposal["reason"],
                        proposal["patterns"],
                        proposal["regime_label"],
                        proposal["regime_vector"],
                        signal_index=index,
                    )

            consensus = compute_swarm_consensus(bar_proposals, learner, len(active_agents))
            if consensus.participating > 0 or index == len(candles) - 1:
                last_consensus = consensus

            # Feed real swarm agent proposals into the Risk/Veto Committee so opposing votes and per-agent expectancy are preserved
            if enable_committee:
                c_guard = guard.status(committee_broker.trade_returns, agent="committee", bar_index=index)
                decision = committee.evaluate(
                    bar_proposals, index, candle.open_time, committee_broker, c_guard, learner, guard_states
                )
                c_action = "watch"
                c_msg = f"Swarm consensus: {consensus.direction} ({consensus.conviction_pct:.0f}%, {consensus.participating}/{consensus.total_active} votes)."
                if decision is not None:
                    decision["consensus_direction"] = consensus.direction
                    decision["consensus_conviction_pct"] = consensus.conviction_pct
                    if decision["verdict"] == "approve":
                        c_action = f"approve_{decision['side']}"
                        c_msg = f"[{consensus.direction} {consensus.conviction_pct:.0f}%] {decision['reason']}"
                        committee_broker.queue_trade(
                            decision["side"],
                            decision["size_pct"],
                            decision["stop_loss"],
                            decision["take_profit"],
                            decision["reason"],
                            decision["patterns"],
                            decision["regime_label"],
                            decision["regime_vector"],
                            signal_index=index,
                        )
                        committee_stress.queue_trade(
                            decision["side"],
                            decision["size_pct"],
                            decision["stop_loss"],
                            decision["take_profit"],
                            decision["reason"],
                            decision["patterns"],
                            decision["regime_label"],
                            decision["regime_vector"],
                            signal_index=index,
                        )
                        committee_drawings.append(
                            Drawing("note", {"price": candle.close, "text": f"SWARM {decision['side'].upper()} ({consensus.conviction_pct:.0f}%)"}, "committee", index, candle.open_time)
                        )
                    else:
                        c_action = "veto"
                        c_msg = f"VETO: {decision['reason']}"
                        committee_drawings.append(
                            Drawing("note", {"price": candle.high, "text": "VETO"}, "committee", index, candle.open_time)
                        )
                committee_reasoning.append({
                    "index": index,
                    "time": candle.open_time,
                    "action": c_action,
                    "patterns": consensus.top_patterns[:3],
                    "message": c_msg,
                })
                committee_cursors.append({
                    "index": index,
                    "time": candle.open_time,
                    "price": round(candle.close, 4),
                    "action": c_action,
                    "pattern": consensus.direction,
                })

        self.last_consensus = last_consensus

        # Finalize results & update live roster telemetry
        last_candle = candles[-1]
        last_idx = len(candles) - 1
        result_agents: dict[str, Any] = {}
        for a in roster:
            closed = brokers[a.name].finalize(last_candle.close, last_idx, last_candle.open_time) if liquidate_open else None
            if liquidate_open:
                stress_brokers[a.name].finalize(last_candle.close, last_idx, last_candle.open_time)
            if closed is not None:
                reflections_feed.append(_record_post_trade(a.name, closed, last_idx, learner, memory))
                dataset_events.append(_build_dataset_event(a.name, closed))
            metrics = brokers[a.name].metrics()
            final_guard = guard.status(brokers[a.name].trade_returns, agent=a.name, bar_index=last_idx)
            a.last_pnl_pct = float(metrics.get("net_return", 0.0))
            a.trade_count = int(metrics.get("trade_count", 0))
            a.win_rate = float(metrics.get("win_rate", 0.0))
            a.guard_state = str(final_guard.get("state", "active"))
            a.drawings_count = len(drawings_by_agent[a.name])
            result_agents[a.name] = {
                "metrics": metrics,
                "stress_2x": stress_brokers[a.name].metrics(),
                "equity_curve": [round(v, 2) for v in brokers[a.name].equity],
                "trades": [t.__dict__ for t in brokers[a.name].trades],
                "drawings": [d.__dict__ for d in drawings_by_agent[a.name]],
                "cursors": cursors_by_agent[a.name],
                "reasoning": reasoning_by_agent[a.name],
                "memory": memory.episodes(a.name, limit=25),
                "learning": learner.learning_curve(a.name),
                "guard": final_guard,
                "color": a.color,
            }

        if enable_committee:
            c_closed = committee_broker.finalize(last_candle.close, last_idx, last_candle.open_time) if liquidate_open else None
            if liquidate_open:
                committee_stress.finalize(last_candle.close, last_idx, last_candle.open_time)
            if c_closed is not None:
                reflections_feed.append(_record_post_trade("committee", c_closed, last_idx, learner, memory))
            c_guard_final = guard.status(committee_broker.trade_returns, agent="committee", bar_index=last_idx)
            result_agents["committee"] = {
                "metrics": committee_broker.metrics(),
                "stress_2x": committee_stress.metrics(),
                "equity_curve": [round(v, 2) for v in committee_broker.equity],
                "trades": [t.__dict__ for t in committee_broker.trades],
                "drawings": [d.__dict__ for d in committee_drawings],
                "cursors": committee_cursors,
                "reasoning": committee_reasoning,
                "memory": memory.episodes("committee", limit=25),
                "learning": learner.learning_curve("committee"),
                "guard": c_guard_final,
                "decisions": committee.decisions[-50:],
            }

        # Passive Buy-and-Hold benchmark
        closes = [c.close for c in candles]
        bh_equity = [round(10_000.0 * (c / closes[0]), 2) for c in closes] if closes else [10_000.0]
        bh_return = (closes[-1] / closes[0] - 1.0) if closes and closes[0] else 0.0
        peak = bh_equity[0]
        bh_mdd = 0.0
        for eq in bh_equity:
            peak = max(peak, eq)
            bh_mdd = min(bh_mdd, (eq - peak) / peak if peak else 0.0)
        result_agents["buy_and_hold"] = {
            "metrics": {
                "net_return": round(bh_return, 6),
                "net_sharpe": 0.0,
                "max_drawdown": round(bh_mdd, 6),
                "win_rate": 1.0 if bh_return > 0 else 0.0,
                "profit_factor": None,
                "trade_count": 1,
                "fee_drag": 0.0,
            },
            "stress_2x": {"net_return": round(bh_return, 6), "net_sharpe": 0.0, "max_drawdown": round(bh_mdd, 6)},
            "equity_curve": bh_equity,
            "trades": [],
            "drawings": [],
            "cursors": [],
            "reasoning": [],
            "memory": [],
            "learning": {"total_closed": 0, "early_expectancy_pct": 0.0, "recent_expectancy_pct": 0.0, "improvement_pct": 0.0, "rolling_sharpe": [], "cumulative_expectancy": [], "pattern_table": []},
            "guard": {"paused": False, "size_multiplier": 1.0, "state": "active", "drawdown": 0.0, "losing_streak": 0, "events": []},
        }

        if orderflow_collector is not None:
            orderflow_payload = orderflow_collector.orderflow_snapshot(candles)
        else:
            orderflow_payload = compute_orderflow_series(candles)
            orderflow_payload["orderbook"] = estimate_orderbook_walls_from_candles(candles, last_idx)

        return {
            "candles": [c.__dict__ for c in candles],
            "agents": result_agents,
            "patterns_feed": pattern_events[-60:],
            "tool_calls": tool_calls_feed[-120:],
            "reflections": reflections_feed[-40:],
            "committee_decisions": committee.decisions[-50:],
            "guard_events": guard.events[-40:],
            "dataset_events": dataset_events,
            "orderflow": orderflow_payload,
            "swarm": self.state(),
            "consensus": last_consensus.to_dict(),
            "config": {"fee_bps": fee_bps, "slippage_bps": slippage_bps, "committee": enable_committee, "mode": "swarm"},
        }
