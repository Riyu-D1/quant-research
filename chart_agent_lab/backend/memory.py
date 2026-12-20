"""Local episodic memory with cosine retrieval and a drawdown guard."""
from __future__ import annotations

import json
import math
import sqlite3
import time
from dataclasses import dataclass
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


class TradeMemory:
    def __init__(self, path: str | Path = ":memory:", half_life_days: float = 30.0, top_k: int = 3) -> None:
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.half_life_days, self.top_k = half_life_days, top_k
        self.conn.execute("CREATE TABLE IF NOT EXISTS episodes (id INTEGER PRIMARY KEY, agent TEXT, regime TEXT, setup TEXT, lesson TEXT, pnl_pct REAL, r_multiple REAL, fee_drag REAL, created_at REAL)")
        self.conn.commit()

    def add(self, episode: Episode) -> None:
        self.conn.execute("INSERT INTO episodes(agent, regime, setup, lesson, pnl_pct, r_multiple, fee_drag, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)", (episode.agent, json.dumps(episode.regime), episode.setup, episode.lesson, episode.pnl_pct, episode.r_multiple, episode.fee_drag, episode.created_at))
        self.conn.commit()

    def retrieve(self, regime: dict[str, float], agent: str | None = None) -> list[dict[str, Any]]:
        rows = self.conn.execute("SELECT agent, regime, setup, lesson, pnl_pct, r_multiple, fee_drag, created_at FROM episodes WHERE agent = ? OR ? IS NULL", (agent, agent)).fetchall()
        now = time.time(); q = list(regime.values()); qnorm = math.sqrt(sum(x * x for x in q)) or 1.0
        scored = []
        for row in rows:
            vector = json.loads(row[1]); values = [float(vector.get(k, 0.0)) for k in regime]
            norm = math.sqrt(sum(x * x for x in values)) or 1.0
            cosine = sum(a * b for a, b in zip(q, values)) / (qnorm * norm)
            recency = 0.5 ** (max(0.0, now - row[7]) / (self.half_life_days * 86400))
            scored.append((cosine * recency, {"agent": row[0], "regime": vector, "setup": row[2], "lesson": row[3], "pnl_pct": row[4], "r_multiple": row[5], "fee_drag": row[6], "similarity": cosine * recency}))
        return [item for _, item in sorted(scored, key=lambda item: item[0], reverse=True)[: self.top_k]]

    def episodes(self, agent: str | None = None) -> list[dict[str, Any]]:
        return self.retrieve({}, agent) if agent else [{"agent": row[0], "setup": row[1], "lesson": row[2], "pnl_pct": row[3]} for row in self.conn.execute("SELECT agent, setup, lesson, pnl_pct FROM episodes ORDER BY id DESC").fetchall()]


class SelfHealingGuard:
    def __init__(self, max_drawdown: float = 0.08, losing_streak: int = 3) -> None:
        self.max_drawdown, self.losing_streak = max_drawdown, losing_streak

    def status(self, returns: list[float]) -> dict[str, Any]:
        peak = 1.0; equity = 1.0; drawdown = 0.0; streak = 0
        for value in returns:
            equity *= 1 + value; peak = max(peak, equity); drawdown = min(drawdown, equity / peak - 1); streak = streak + 1 if value < 0 else 0
        paused = drawdown <= -self.max_drawdown or streak >= self.losing_streak
        return {"paused": paused, "size_multiplier": 0.0 if paused else 1.0, "drawdown": drawdown, "losing_streak": streak, "reason": "drawdown_or_losing_streak" if paused else None}
