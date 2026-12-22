"""Strictly online Bayesian/EWMA pattern & regime expectancy learner."""
from __future__ import annotations

import math
import threading
from dataclasses import dataclass, field
from typing import Any


@dataclass
class SetupStats:
    trades: int = 0
    wins: int = 0
    losses: int = 0
    alpha: float = 2.0
    beta: float = 2.0
    ewma_r: float = 0.0
    ewma_net_pnl_pct: float = 0.0
    sum_r: float = 0.0
    sum_net_pnl_pct: float = 0.0
    sum_fee_drag: float = 0.0

    @property
    def posterior_win_rate(self) -> float:
        return self.alpha / (self.alpha + self.beta)

    @property
    def avg_r(self) -> float:
        return self.sum_r / self.trades if self.trades else 0.0

    @property
    def expectancy_pct(self) -> float:
        return self.sum_net_pnl_pct / self.trades if self.trades else 0.0

    def update(self, net_pnl_pct: float, r_multiple: float, fee_drag: float, ewma_alpha: float = 0.3) -> None:
        self.trades += 1
        if net_pnl_pct > 0:
            self.wins += 1
            self.alpha += 1.0
        else:
            self.losses += 1
            self.beta += 1.0
        if self.trades == 1:
            self.ewma_r = r_multiple
            self.ewma_net_pnl_pct = net_pnl_pct
        else:
            self.ewma_r = ewma_alpha * r_multiple + (1.0 - ewma_alpha) * self.ewma_r
            self.ewma_net_pnl_pct = ewma_alpha * net_pnl_pct + (1.0 - ewma_alpha) * self.ewma_net_pnl_pct
        self.sum_r += r_multiple
        self.sum_net_pnl_pct += net_pnl_pct
        self.sum_fee_drag += fee_drag

    def to_dict(self) -> dict[str, Any]:
        return {
            "trades": self.trades,
            "wins": self.wins,
            "losses": self.losses,
            "win_rate": round(self.wins / self.trades, 4) if self.trades else 0.0,
            "posterior_win_rate": round(self.posterior_win_rate, 4),
            "avg_r": round(self.avg_r, 4),
            "ewma_r": round(self.ewma_r, 4),
            "expectancy_pct": round(self.expectancy_pct, 5),
            "ewma_expectancy_pct": round(self.ewma_net_pnl_pct, 5),
            "fee_drag": round(self.sum_fee_drag, 4),
        }


@dataclass
class ClosedTradeRecord:
    bar_index: int
    agent: str
    patterns: list[str]
    regime: str
    net_pnl_pct: float
    r_multiple: float
    fee_drag: float


@dataclass
class PatternRegimeLearner:
    """Online learner updated strictly after trades close (zero future leakage)."""

    ewma_alpha: float = 0.3
    max_kelly_fraction: float = 0.5
    min_size_multiplier: float = 0.15
    prior_strength: float = 6.0
    regime_decay: float = 0.96
    _by_agent_pattern: dict[str, dict[str, SetupStats]] = field(default_factory=dict)
    _by_agent_pattern_regime: dict[str, dict[tuple[str, str], SetupStats]] = field(default_factory=dict)
    _by_agent_session_regime: dict[str, dict[tuple[str, str], SetupStats]] = field(default_factory=dict)
    _history: dict[str, list[ClosedTradeRecord]] = field(default_factory=dict)
    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False, compare=False)

    def record_closed_trade(
        self,
        agent: str,
        patterns: list[str],
        regime: str,
        net_pnl_pct: float,
        r_multiple: float,
        fee_drag: float,
        bar_index: int = 0,
    ) -> None:
        tags = list(dict.fromkeys(patterns)) or ["unclassified"]
        agent_pats = self._by_agent_pattern.setdefault(agent, {})
        agent_pr = self._by_agent_pattern_regime.setdefault(agent, {})
        for tag in tags:
            stats = agent_pats.setdefault(tag, SetupStats())
            stats.update(net_pnl_pct, r_multiple, fee_drag, self.ewma_alpha)
            pr_stats = agent_pr.setdefault((tag, regime), SetupStats())
            pr_stats.update(net_pnl_pct, r_multiple, fee_drag, self.ewma_alpha)
        self._history.setdefault(agent, []).append(
            ClosedTradeRecord(
                bar_index=bar_index,
                agent=agent,
                patterns=tags,
                regime=regime,
                net_pnl_pct=net_pnl_pct,
                r_multiple=r_multiple,
                fee_drag=fee_drag,
            )
        )

    def score_setup(self, agent: str, patterns: list[str], regime: str) -> dict[str, Any]:
        """Compute online confidence and Kelly-capped size multiplier from past closed trades only."""
        tags = list(dict.fromkeys(patterns)) or ["unclassified"]
        agent_pats = self._by_agent_pattern.get(agent, {})
        agent_pr = self._by_agent_pattern_regime.get(agent, {})

        win_rates: list[float] = []
        ewma_rs: list[float] = []
        expectancies: list[float] = []

        for tag in tags:
            pr_stats = agent_pr.get((tag, regime))
            p_stats = agent_pats.get(tag)
            chosen = pr_stats if (pr_stats and pr_stats.trades >= 2) else p_stats
            if chosen and chosen.trades > 0:
                win_rates.append(chosen.posterior_win_rate)
                ewma_rs.append(chosen.ewma_r)
                expectancies.append(chosen.ewma_net_pnl_pct)

        tag_set = set(tags)
        sample_count = sum(1 for rec in self._history.get(agent, []) if tag_set.intersection(rec.patterns))

        if sample_count == 0 or not win_rates:
            return {
                "samples": 0,
                "posterior_win_rate": 0.5,
                "ewma_r": 0.0,
                "expectancy_pct": 0.0,
                "confidence": 0.5,
                "kelly_size_multiplier": 0.55,
                "downweighted": False,
            }

        p_win = sum(win_rates) / len(win_rates)
        avg_r = sum(ewma_rs) / len(ewma_rs)
        exp_pct = sum(expectancies) / len(expectancies)

        # Conservative half-Kelly sizing capped to [min_size_multiplier, 1.0]
        # Positive expectancy scales up; negative after-fee expectancy sharply downweights.
        if exp_pct <= 0.0 or avg_r <= -0.15:
            # Losing after fees: shrink size aggressively
            penalty = max(0.0, min(1.0, abs(avg_r) * 0.5 + (0.5 - p_win)))
            size_mult = max(self.min_size_multiplier, 0.55 * (1.0 - penalty))
            confidence = max(0.05, min(0.45, p_win * 0.8))
            downweighted = True
        else:
            payoff_ratio = max(0.5, min(3.0, 1.0 + avg_r))
            raw_kelly = p_win - (1.0 - p_win) / payoff_ratio
            half_kelly = max(0.0, min(self.max_kelly_fraction, raw_kelly * 0.5))
            # Map [0, max_kelly_fraction] -> [0.55, 1.0]
            size_mult = min(1.0, 0.55 + (half_kelly / self.max_kelly_fraction) * 0.45)
            confidence = max(0.5, min(0.95, p_win + min(0.2, avg_r * 0.1)))
            downweighted = False

        return {
            "samples": sample_count,
            "posterior_win_rate": round(p_win, 4),
            "ewma_r": round(avg_r, 4),
            "expectancy_pct": round(exp_pct, 5),
            "confidence": round(confidence, 4),
            "kelly_size_multiplier": round(size_mult, 4),
            "downweighted": downweighted,
        }

    def pattern_table(self, agent: str) -> list[dict[str, Any]]:
        agent_pats = self._by_agent_pattern.get(agent, {})
        rows = [{"pattern": pat, **stats.to_dict()} for pat, stats in agent_pats.items()]
        rows.sort(key=lambda r: (-r["trades"], -r["expectancy_pct"]))
        return rows

    def learning_curve(self, agent: str) -> dict[str, Any]:
        records = self._history.get(agent, [])
        n = len(records)
        if n == 0:
            return {
                "total_closed": 0,
                "early_expectancy_pct": 0.0,
                "recent_expectancy_pct": 0.0,
                "improvement_pct": 0.0,
                "rolling_sharpe": [],
                "cumulative_expectancy": [],
                "pattern_table": [],
            }
        mid = max(1, n // 2)
        early = records[:mid]
        recent = records[mid:] or early
        early_exp = sum(r.net_pnl_pct for r in early) / len(early)
        recent_exp = sum(r.net_pnl_pct for r in recent) / len(recent)

        rolling_sharpe: list[dict[str, Any]] = []
        cum_exp: list[dict[str, Any]] = []
        running_sum = 0.0
        for i, rec in enumerate(records):
            running_sum += rec.net_pnl_pct
            cum_exp.append({"trade": i + 1, "bar_index": rec.bar_index, "expectancy_pct": round(running_sum / (i + 1), 5)})
            win = [r.net_pnl_pct for r in records[max(0, i - 9) : i + 1]]
            mean = sum(win) / len(win)
            var = sum((x - mean) ** 2 for x in win) / max(1, len(win) - 1) if len(win) > 1 else 0.0
            sr = (mean / math.sqrt(var) * math.sqrt(len(win))) if var > 1e-12 else 0.0
            rolling_sharpe.append({"trade": i + 1, "bar_index": rec.bar_index, "sharpe": round(sr, 3)})

        return {
            "total_closed": n,
            "early_expectancy_pct": round(early_exp, 5),
            "recent_expectancy_pct": round(recent_exp, 5),
            "improvement_pct": round(recent_exp - early_exp, 5),
            "rolling_sharpe": rolling_sharpe,
            "cumulative_expectancy": cum_exp,
            "pattern_table": self.pattern_table(agent),
            "regime_weights": self.regime_weights_table(agent),
        }

    # --- v7 Session x Volatility-Regime Weight Adaptation (with decay & prior shrinkage) ---

    def record_session_regime_trade(
        self,
        agent: str,
        session: str,
        regime: str,
        net_pnl_pct: float,
        r_multiple: float,
        fee_drag: float = 0.0,
        persist_broker: Any | None = None,
    ) -> float:
        """Update per-(session, regime) stats with exponential decay and return updated weight."""
        with self._lock:
            key = (session or "Off-hours", regime or "Low-Vol Range")
            buckets = self._by_agent_session_regime.setdefault(agent, {})
            stats = buckets.setdefault(key, SetupStats(alpha=2.0, beta=2.0))
            # Exponential decay toward Beta(2, 2) prior to adapt to shifting markets without overfitting
            if stats.trades > 0:
                stats.alpha = 2.0 + (stats.alpha - 2.0) * self.regime_decay
                stats.beta = 2.0 + (stats.beta - 2.0) * self.regime_decay
            stats.update(net_pnl_pct, r_multiple, fee_drag, self.ewma_alpha)
            weight = self.get_regime_weight(agent, key[0], key[1])
            if persist_broker is not None and hasattr(persist_broker, "save_learner_weight"):
                persist_broker.save_learner_weight(
                    agent=agent,
                    session=key[0],
                    regime=key[1],
                    trades=stats.trades,
                    wins=stats.wins,
                    alpha=stats.alpha,
                    beta=stats.beta,
                    ewma_r=stats.ewma_r,
                    ewma_pnl=stats.ewma_net_pnl_pct,
                    weight=weight,
                )
            return weight

    def get_regime_weight(self, agent: str, session: str, regime: str) -> float:
        """Return shrunk agent weight in [0.25, 2.0] for `(session, regime)` (prior = 1.0)."""
        key = (session or "Off-hours", regime or "Low-Vol Range")
        stats = self._by_agent_session_regime.get(agent, {}).get(key)
        if stats is None or stats.trades == 0:
            return 1.0
        # Empirical performance signal centered at 1.0
        win_edge = (stats.posterior_win_rate - 0.5) * 1.6
        r_edge = math.tanh(stats.ewma_r * 0.75) * 0.65
        raw_weight = max(0.25, min(2.0, 1.0 + win_edge + r_edge))
        # Shrinkage toward prior 1.0 for small sample counts
        shrink = stats.trades / (stats.trades + self.prior_strength)
        return round(1.0 + shrink * (raw_weight - 1.0), 4)

    def regime_weights_table(self, agent: str | None = None) -> list[dict[str, Any]]:
        """Return all per-(session, regime) adapted weights for one agent or all agents."""
        agents = [agent] if agent else sorted(self._by_agent_session_regime.keys())
        rows: list[dict[str, Any]] = []
        for ag in agents:
            for (sess, reg), st in sorted(self._by_agent_session_regime.get(ag, {}).items()):
                rows.append({
                    "agent": ag,
                    "session": sess,
                    "regime": reg,
                    "weight": self.get_regime_weight(ag, sess, reg),
                    **st.to_dict(),
                })
        return rows

    def load_from_broker(self, broker: Any) -> int:
        """Hydrate per-(session, regime) learner weights from ProPaperBroker SQLite table."""
        if not hasattr(broker, "load_learner_weights"):
            return 0
        rows = broker.load_learner_weights()
        for r in rows:
            ag = str(r["agent"])
            key = (str(r["session"]), str(r["regime"]))
            st = SetupStats(
                trades=int(r["trades"]),
                wins=int(r["wins"]),
                losses=max(0, int(r["trades"]) - int(r["wins"])),
                alpha=float(r["alpha"]),
                beta=float(r["beta"]),
                ewma_r=float(r["ewma_r"]),
                ewma_net_pnl_pct=float(r["ewma_pnl"]),
            )
            self._by_agent_session_regime.setdefault(ag, {})[key] = st
        return len(rows)

    # --- v9 Bayesian Self-Pruning ---

    def prune_status(self, agent: str, *, min_trades: int = 8) -> dict[str, Any]:
        """Evaluate whether `agent` should be auto-paused by Bayesian self-pruning.

        Aggregates all session/regime stats for `agent` and checks if posterior
        after-fee expectancy is negative after at least `min_trades` closed trades.
        """
        with self._lock:
            buckets = self._by_agent_session_regime.get(agent, {})
            total_trades = sum(st.trades for st in buckets.values())
            total_wins = sum(st.wins for st in buckets.values())
            total_sum_pnl = sum(st.sum_net_pnl_pct for st in buckets.values())
            total_sum_r = sum(st.sum_r for st in buckets.values())

            # Also fall back to pattern history if session_regime buckets are empty
            if total_trades == 0 and agent in self._history:
                hist = self._history[agent]
                total_trades = len(hist)
                total_wins = sum(1 for h in hist if h.net_pnl_pct > 0)
                total_sum_pnl = sum(h.net_pnl_pct for h in hist)
                total_sum_r = sum(h.r_multiple for h in hist)

            post_wr = (2.0 + total_wins) / (4.0 + total_trades)
            avg_pnl = total_sum_pnl / total_trades if total_trades else 0.0
            avg_r = total_sum_r / total_trades if total_trades else 0.0
            shrink = total_trades / (total_trades + self.prior_strength) if total_trades else 0.0
            posterior_exp = avg_pnl * shrink

            pruned = bool(total_trades >= min_trades and posterior_exp < 0.0 and avg_r < 0.0)
            reason = (
                f"Auto-paused after {total_trades} trades: posterior expectancy {posterior_exp * 100:.2f}%, "
                f"avg {avg_r:+.2f}R, posterior WR {post_wr * 100:.0f}%."
                if pruned
                else ""
            )
            return {
                "agent": agent,
                "pruned": pruned,
                "trades": total_trades,
                "min_trades": min_trades,
                "posterior_win_rate": round(post_wr, 4),
                "posterior_expectancy_pct": round(posterior_exp, 5),
                "avg_r": round(avg_r, 4),
                "reason": reason,
            }

    def should_prune(self, agent: str, *, min_trades: int = 8) -> bool:
        return bool(self.prune_status(agent, min_trades=min_trades)["pruned"])

    def list_pruned_agents(self, *, min_trades: int = 8) -> list[dict[str, Any]]:
        with self._lock:
            agents = sorted(set(self._by_agent_session_regime.keys()) | set(self._history.keys()))
            return [
                st
                for ag in agents
                if (st := self.prune_status(ag, min_trades=min_trades))["pruned"]
            ]
