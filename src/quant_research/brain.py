"""Phase-18 memory that adapts — brain-style tiers, testable without an LLM
(configs/experiments/phase18_us.yaml `memory`, docs/PHASE18_EDGE_HUNT.md).

L0 working     `working_pack`: the current regime and the top active rules,
               rebuilt per decision (what an LLM proposer would be shown).
L1 episodic    one episode per monthly decision: regime label, every
               sleeve's return to the next decision, the base mix's return,
               surprise z. A stub (strength 0.5) unless the surprise is over
               2 sigma or the base mix lost money (full, 1.0). Strength decays
               as exp(-age / half_life); risk-tagged (loss) episodes keep
               twice the half-life and get a 1.5x recall weight in a
               high-volatility regime. Forgotten below prune_strength.
L2 semantic    rules "sleeve s beats the base mix in scope g" with a Beta
               confidence from strength-weighted outcomes. Distilled only in
               `sleep` (consolidation): promoted to active when the training
               part is confident, supported, AND the newest 25% of the
               scope's episodes (held out) agree. A used rule is
               reconsolidated by its outcome: confirmation doubles its
               evidence's half-life (capped); repeated contradiction
               supersedes it (archived; only newer episodes can rebuild it).
L3 procedural  the decision parameters (tilt, caps) live in the config and
               change only by a reviewed PR.

Point in time: an episode is written when its outcome is known (the next
decision close); recall reads only what was written. Rules gain confidence
only from realised outcomes, never from model text. The shuffled control
stores each episode under a label drawn from the labels seen so far, so it
keeps the same machinery and label frequencies without the regime link.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

SCOPES = ("fine", "coarse")


def label(reg: dict) -> tuple[str, str] | None:
    if any(reg.get(k) is None for k in ("trend", "vol", "rates")):
        return None
    return f"{reg['trend']}|{reg['vol']}|{reg['rates']}", str(reg["trend"])


class Brain:
    def __init__(self, sleeves: list[str], base: dict[str, float], cfg: dict, cash: str | None = None,
                 rng: np.random.Generator | None = None):
        self.S, self.base, self.c, self.cash, self.rng = list(sleeves), dict(base), cfg, cash, rng
        self.ts, self.fine, self.coarse, self.vol = [], [], [], []
        self.win, self.ret, self.base_ret = [], [], []
        self.s0, self.hl, self.risk, self.z, self.alive = [], [], [], [], []
        self.rules: dict[tuple, dict] = {}
        self.since: dict[tuple, pd.Timestamp] = {}
        self.archive: list[dict] = []
        self.seen: list[tuple[str, str]] = []
        self.brier: list[tuple[float, int, float]] = []

    # -- L1 -----------------------------------------------------------------

    def _bw(self) -> np.ndarray:
        return np.array([self.base.get(s, 0.0) for s in self.S])

    def _strength(self, now: pd.Timestamp, boost_vol: str | None = None) -> np.ndarray:
        if not self.ts:
            return np.zeros(0)
        age = np.array([(now - t).days for t in self.ts], float)
        s = np.array(self.s0) * np.exp(-age / np.array(self.hl)) * np.array(self.alive)
        if boost_vol == "high":
            s = s * np.where(np.array(self.risk), 1.5, 1.0)
        return s

    def write(self, ts: pd.Timestamp, reg: dict, rets: dict[str, float], now: pd.Timestamp) -> dict | None:
        lab = label(reg)
        if lab is None:
            return None
        self.seen.append(lab)
        if self.rng is not None:
            lab = self.seen[int(self.rng.integers(len(self.seen)))]
        e = self.c["episodes"]
        r = np.array([rets[s] for s in self.S])
        b = float(self._bw() @ r)
        past = np.array(self.base_ret)
        z = 0.0
        if len(past) >= e["min_hist"] and past.std() > 0:
            st = self._strength(now)
            m = np.array(self.fine) == lab[0]
            pred = float(np.average(past[m], weights=st[m])) if m.any() and st[m].sum() > 0 else float(past.mean())
            z = (b - pred) / float(past.std(ddof=1))
        full = abs(z) > e["surprise_z"] or b < 0
        risk = b <= e["risk_loss"]
        self.ts.append(pd.Timestamp(ts))
        self.fine.append(lab[0])
        self.coarse.append(lab[1])
        self.vol.append(reg["vol"])
        self.ret.append(r)
        self.base_ret.append(b)
        self.win.append((r > b).astype(float))
        self.s0.append(1.0 if full else e["stub_strength"])
        self.hl.append(e["half_life_days"] * (2.0 if risk else 1.0))
        self.risk.append(bool(risk))
        self.z.append(z)
        self.alive.append(True)
        return {"base": b, "z": z, "full": full, "risk": risk}

    # -- consolidation ("sleep") -------------------------------------------

    def _mask(self, kind: str, g: str, s: str) -> np.ndarray:
        L = np.array(self.fine if kind == "fine" else self.coarse)
        m = (L == g) & np.array(self.alive)
        since = self.since.get((kind, g, s))
        if since is not None:
            m &= np.array([t > since for t in self.ts])
        return m

    def sleep(self, now: pd.Timestamp, vol_now: str | None = None) -> dict:
        """Decay + forget, then distil and test rules. Deterministic."""
        if not self.ts:
            return {"episodes": 0, "active": 0}
        e, rc = self.c["episodes"], self.c["rules"]
        raw = self._strength(now)
        gone = (raw < e["prune_strength"]) & np.array(self.alive)
        for i in np.where(gone)[0]:
            self.alive[i] = False
        w = self._strength(now, vol_now)
        W = np.array(self.win)
        ts = self.ts
        for kind in rc["scopes"]:
            labs = sorted(set(np.array(self.fine if kind == "fine" else self.coarse)[np.array(self.alive)]))
            for g in labs:
                for j, s in enumerate(self.S):
                    key = (kind, g, s)
                    m = self._mask(kind, g, s)
                    idx = np.where(m)[0]
                    n = len(idx)
                    if n < 3:
                        continue
                    h = max(2, math.ceil(rc["holdout_frac"] * n))
                    tr, ho = idx[:n - h], idx[n - h:]
                    wt, yt = w[tr], W[tr, j]
                    n_eff = float(wt.sum())
                    mean_tr = (1 + float(wt @ yt)) / (2 + n_eff)
                    hit_ho = float(W[ho, j].mean())
                    a, b = 1 + float(w[idx] @ W[idx, j]), 1 + float(w[idx] @ (1 - W[idx, j]))
                    support = n_eff if rc.get("support", "weighted") == "weighted" else float(len(tr))
                    ok = support >= rc["min_support"] and mean_tr >= rc["promote_conf"] and hit_ho >= 0.5
                    r = self.rules.get(key)
                    if r is None:
                        r = self.rules[key] = {"status": "candidate", "created": None, "confirms": 0, "contra_run": 0,
                                               "n_used": 0, "n_contra": 0}
                    if r["status"] == "candidate" and ok:
                        r.update(status="active", created=now)
                    elif r["status"] == "active" and a / (a + b) < 0.5:
                        r["status"] = "contested"
                    elif r["status"] == "contested" and ok:
                        r["status"] = "active"
                    r.update(conf=a / (a + b), n_eff=n_eff, hold_hit=hit_ho, n=n, last_episode=ts[idx[-1]],
                             last_tested=now)
        for key, r in list(self.rules.items()):
            if r["status"] in ("active", "contested") and (now - r["last_episode"]).days > rc["expire_days"]:
                self._retire(key, "expired", now)
        return {"episodes": int(np.sum(self.alive)), "forgotten": int(gone.sum()),
                "active": sum(r["status"] == "active" for r in self.rules.values())}

    def _retire(self, key: tuple, why: str, now: pd.Timestamp) -> None:
        r = self.rules.pop(key)
        self.archive.append({"scope": key[0], "label": key[1], "sleeve": key[2], "status": why, "at": now,
                             **{k: v for k, v in r.items() if k != "status"}})
        self.since[key] = now

    # -- recall and decide (L0 + L3) -----------------------------------------

    def recall(self, reg: dict) -> list[tuple[tuple, dict]]:
        lab = label(reg)
        if lab is None:
            return []
        for kind, g in zip(SCOPES, lab):
            hits = [(k, r) for k, r in self.rules.items() if k[0] == kind and k[1] == g and r["status"] == "active"]
            if hits:
                return sorted(hits, key=lambda kr: (-kr[1]["conf"], kr[0][2]))
        return []

    def decide(self, reg: dict) -> tuple[dict[str, float], tuple | None]:
        d = self.c["decide"]
        hits = self.recall(reg)
        if not hits:
            return dict(self.base), None
        key, _ = hits[0]
        w = {s: (1 - d["tilt"]) * self.base.get(s, 0.0) for s in self.S}
        w[key[2]] += d["tilt"]
        if self.cash and w.get(self.cash, 0.0) > d["cash_cap"]:
            extra = w[self.cash] - d["cash_cap"]
            w[self.cash] = d["cash_cap"]
            tot = sum(self.base.values())
            for s, x in self.base.items():
                w[s] += extra * x / tot
        return {s: x for s, x in w.items() if x > 1e-12}, key

    def feedback(self, key: tuple | None, rets: dict[str, float], now: pd.Timestamp) -> None:
        """Reconsolidate the rule a decision used, from its realised outcome."""
        if key is None or key not in self.rules:
            return
        r = self.rules[key]
        b = float(sum(self.base.get(s, 0.0) * rets[s] for s in self.S))
        y = int(rets[key[2]] > b)
        past = np.array(self.win)[:, self.S.index(key[2])] if self.win else np.zeros(0)
        self.brier.append((float(r["conf"]), y, float(past.mean()) if len(past) else 0.5))
        r["n_used"] += 1
        if y:
            r["confirms"] += 1
            r["contra_run"] = 0
            e = self.c["episodes"]
            for i in np.where(self._mask(*key))[0]:
                self.hl[i] = min(self.hl[i] * e["confirm_mult"], e["half_life_cap_days"])
        else:
            r["n_contra"] += 1
            r["contra_run"] += 1
            if r["contra_run"] >= self.c["rules"]["supersede_after"]:
                self._retire(key, "superseded", now)

    def working_pack(self, reg: dict, now: pd.Timestamp, k: int = 5, max_chars: int = 1500) -> dict:
        """L0: what a proposer sees — regime, top-k active rules, sizes."""
        rules = [{"scope": kk[0], "label": kk[1], "sleeve": kk[2], "conf": round(r["conf"], 3),
                  "n_eff": round(r["n_eff"], 1), "confirms": r["confirms"]} for kk, r in self.recall(reg)[:k]]
        pack = {"now": str(pd.Timestamp(now).date()), "regime": reg, "rules": rules,
                "episodes": int(np.sum(self.alive)) if self.alive else 0}
        while len(str(pack)) > max_chars and pack["rules"]:
            pack["rules"].pop()
        return pack

    def brier_scores(self) -> dict:
        if not self.brier:
            return {"n": 0}
        p, y, p0 = (np.array(x, float) for x in zip(*self.brier))
        return {"n": len(p), "brier_rule": float(np.mean((p - y) ** 2)), "brier_base": float(np.mean((p0 - y) ** 2)),
                "hit": float(y.mean())}

    # -- persistence (live service: a webdata.Store-like backend) -------------

    def frames(self) -> dict[str, pd.DataFrame]:
        ep = pd.DataFrame({"ts": [str(t.date()) for t in self.ts], "fine": self.fine, "coarse": self.coarse,
                           "vol": self.vol, "base_ret": self.base_ret, "s0": self.s0, "half_life": self.hl,
                           "risk": self.risk, "z": self.z, "alive": self.alive,
                           **{f"ret_{s}": [r[j] for r in self.ret] for j, s in enumerate(self.S)}})
        ru = pd.DataFrame([{"scope": k[0], "label": k[1], "sleeve": k[2], **r} for k, r in self.rules.items()])
        return {"brain_episodes": ep, "brain_rules": ru, "brain_archive": pd.DataFrame(self.archive)}


# ---------------------------------------------------------------------------
# the four-way ablation driver (offline, point in time)


def period_returns(R: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
    """Compounded sleeve returns over (days[i-1], days[i]] (row i)."""
    lv = (1 + R.fillna(0.0)).cumprod().reindex(days)
    return (lv / lv.shift(1) - 1).iloc[1:]


def run_arm(arm: str, R: pd.DataFrame, regs: pd.DataFrame, cfg: dict, base: dict[str, float],
            equity: list[str], tc: str, cash: str | None, seed: int | None = None) -> dict:
    """Monthly targets for arm A (static base), B (memory), C (shuffled
    memory, `seed`) or D (trend rule). At decision i the outcome of decision
    i-1 is known (sleeve returns to close i) and is written first."""
    days = regs.index
    pr = period_returns(R, days)
    S = list(R.columns)
    brain = Brain(S, base, cfg, cash, np.random.default_rng(seed) if arm == "C" else None) if arm in "BC" else None
    targets, used, stats = {}, None, []
    for i, d in enumerate(days):
        reg = regs.loc[d].to_dict()
        if brain is not None:
            if i > 0:
                rets = pr.loc[d].to_dict()
                brain.feedback(used, rets, d)
                brain.write(days[i - 1], regs.loc[days[i - 1]].to_dict(), rets, d)
            st = brain.sleep(d, reg.get("vol"))
            w, used = brain.decide(reg)
            stats.append({"day": d, **st, "rule": "|".join(used) if used else ""})
        elif arm == "A":
            w = dict(base)
        elif arm == "D":
            w = dict(base) if reg.get("trend") is None else (
                {s: 1 / len(equity) for s in equity} if reg["trend"] == "up" else {tc: 1.0})
        else:
            raise ValueError(arm)
        targets[d] = {s: x for s, x in w.items() if s != cash}
    out = {"targets": targets}
    if brain is not None:
        out.update(stats=pd.DataFrame(stats), brier=brain.brier_scores(), archive=len(brain.archive),
                   rules=brain.frames()["brain_rules"])
    return out
