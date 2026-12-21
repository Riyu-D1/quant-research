"""Local episodic memory with cosine retrieval, reflections, and self-healing drift guard."""
from __future__ import annotations

import json
import math
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Episode:
    agent: str
    regime: dict[str, float]
    setup: str
    lesson: str
    pnl_pct: float
    r_multiple: float
    fee_drag: float
    created_at: float
    patterns: list[str] = field(default_factory=list)
    drawings_summary: str = ""
    reasoning: str = ""
    regime_label: str = "unknown"


def build_deterministic_lesson(
    setup: str,
    patterns: list[str],
    pnl_pct: float,
    r_multiple: float,
    fee_drag: float,
    close_reason: str = "",
) -> str:
    """Concise, honest deterministic post-trade reflection for mock mode."""
    pat_text = ", ".join(patterns[:3]) if patterns else "no confirmed pattern"
    if pnl_pct > 0:
        if fee_drag > 0 and pnl_pct < 0.002:
            return f"Setup '{setup}' ({pat_text}) won +{pnl_pct * 100:.2f}% ({r_multiple:+.2f}R), but thin edge was mostly eaten by ${fee_drag:.2f} fees; require wider target."
        return f"Setup '{setup}' ({pat_text}) paid +{pnl_pct * 100:.2f}% ({r_multiple:+.2f}R) via {close_reason or 'exit'}; retain priority in this regime."
    if "stop_loss" in close_reason:
        return f"Setup '{setup}' ({pat_text}) hit stop ({pnl_pct * 100:.2f}%, {r_multiple:+.2f}R); down-weight pattern or widen invalidation."
    return f"Setup '{setup}' ({pat_text}) lost {pnl_pct * 100:.2f}% ({r_multiple:+.2f}R) after ${fee_drag:.2f} fees; reduce size until expectancy recovers."


class TradeMemory:
    def __init__(self, path: str | Path = ":memory:", half_life_days: float = 30.0, top_k: int = 3) -> None:
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.half_life_days, self.top_k = half_life_days, top_k
        self.conn.execute(
            """CREATE TABLE IF NOT EXISTS episodes (
                id INTEGER PRIMARY KEY,
                agent TEXT,
                regime TEXT,
                setup TEXT,
                lesson TEXT,
                pnl_pct REAL,
                r_multiple REAL,
                fee_drag REAL,
                created_at REAL,
                patterns TEXT DEFAULT '[]',
                drawings_summary TEXT DEFAULT '',
                reasoning TEXT DEFAULT '',
                regime_label TEXT DEFAULT 'unknown'
            )"""
        )
        self.conn.commit()

    def add(self, episode: Episode) -> None:
        self.conn.execute(
            """INSERT INTO episodes(
                agent, regime, setup, lesson, pnl_pct, r_multiple, fee_drag, created_at,
                patterns, drawings_summary, reasoning, regime_label
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                episode.agent,
                json.dumps(episode.regime),
                episode.setup,
                episode.lesson,
                episode.pnl_pct,
                episode.r_multiple,
                episode.fee_drag,
                episode.created_at,
                json.dumps(episode.patterns),
                episode.drawings_summary,
                episode.reasoning,
                episode.regime_label,
            ),
        )
        self.conn.commit()

    def retrieve(self, regime: dict[str, float], agent: str | None = None, top_k: int | None = None) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            """SELECT agent, regime, setup, lesson, pnl_pct, r_multiple, fee_drag, created_at,
                      patterns, drawings_summary, reasoning, regime_label
               FROM episodes WHERE agent = ? OR ? IS NULL""",
            (agent, agent),
        ).fetchall()
        now = time.time()
        q = list(regime.values())
        qnorm = math.sqrt(sum(x * x for x in q)) or 1.0
        scored = []
        for row in rows:
            vector = json.loads(row[1])
            if regime:
                values = [float(vector.get(k, 0.0)) for k in regime]
                norm = math.sqrt(sum(x * x for x in values)) or 1.0
                cosine = sum(a * b for a, b in zip(q, values)) / (qnorm * norm)
            else:
                cosine = 1.0
            recency = 0.5 ** (max(0.0, now - row[7]) / (self.half_life_days * 86400))
            score = cosine * recency
            scored.append((
                score,
                {
                    "agent": row[0],
                    "regime": vector,
                    "setup": row[2],
                    "lesson": row[3],
                    "pnl_pct": row[4],
                    "r_multiple": row[5],
                    "fee_drag": row[6],
                    "created_at": row[7],
                    "patterns": json.loads(row[8] or "[]"),
                    "drawings_summary": row[9] or "",
                    "reasoning": row[10] or "",
                    "regime_label": row[11] or "unknown",
                    "similarity": round(score, 4),
                },
            ))
        k = top_k or self.top_k
        return [item for _, item in sorted(scored, key=lambda item: item[0], reverse=True)[:k]]

    def episodes(self, agent: str | None = None, limit: int = 50) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            """SELECT agent, regime, setup, lesson, pnl_pct, r_multiple, fee_drag, created_at,
                      patterns, drawings_summary, reasoning, regime_label
               FROM episodes
               WHERE agent = ? OR ? IS NULL
               ORDER BY id DESC LIMIT ?""",
            (agent, agent, limit),
        ).fetchall()
        return [
            {
                "agent": row[0],
                "regime": json.loads(row[1]),
                "setup": row[2],
                "lesson": row[3],
                "pnl_pct": row[4],
                "r_multiple": row[5],
                "fee_drag": row[6],
                "created_at": row[7],
                "patterns": json.loads(row[8] or "[]"),
                "drawings_summary": row[9] or "",
                "reasoning": row[10] or "",
                "regime_label": row[11] or "unknown",
            }
            for row in rows
        ]


class SelfHealingGuard:
    """Two-stage drift guard: halves size on warning, pauses agent on breach, logs every event."""

    def __init__(
        self,
        max_drawdown: float = 0.08,
        losing_streak: int = 3,
        warn_drawdown: float | None = None,
        warn_streak: int | None = None,
    ) -> None:
        self.max_drawdown = max_drawdown
        self.losing_streak = losing_streak
        self.warn_drawdown = warn_drawdown if warn_drawdown is not None else max_drawdown * 0.5
        self.warn_streak = warn_streak if warn_streak is not None else max(2, losing_streak - 1)
        self.events: list[dict[str, Any]] = []
        self._last_state: dict[str, str] = {}

    def status(self, returns: list[float], agent: str = "default", bar_index: int | None = None) -> dict[str, Any]:
        peak = 1.0
        equity = 1.0
        drawdown = 0.0
        streak = 0
        for value in returns:
            equity *= 1.0 + value
            peak = max(peak, equity)
            drawdown = min(drawdown, equity / peak - 1.0)
            streak = streak + 1 if value < 0 else 0

        paused = drawdown <= -self.max_drawdown or streak >= self.losing_streak
        halved = (not paused) and (drawdown <= -self.warn_drawdown or streak >= self.warn_streak)
        if paused:
            state = "paused"
            size_mult = 0.0
            reason = f"drawdown {drawdown * 100:.2f}% / streak {streak} breached pause threshold"
        elif halved:
            state = "size_halved"
            size_mult = 0.5
            reason = f"drawdown {drawdown * 100:.2f}% / streak {streak} triggered half-size drift guard"
        else:
            state = "active"
            size_mult = 1.0
            reason = None

        prev = self._last_state.get(agent, "active")
        if state != prev:
            self._last_state[agent] = state
            if state != "active" or prev != "active":
                self.events.append({
                    "agent": agent,
                    "bar_index": bar_index,
                    "state": state,
                    "size_multiplier": size_mult,
                    "drawdown": round(drawdown, 5),
                    "losing_streak": streak,
                    "reason": reason or "recovered to active",
                })

        return {
            "state": state,
            "paused": paused,
            "size_multiplier": size_mult,
            "drawdown": round(drawdown, 5),
            "losing_streak": streak,
            "reason": reason,
            "events": [e for e in self.events if e["agent"] == agent],
        }
