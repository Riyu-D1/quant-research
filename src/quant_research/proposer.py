"""Phase-18 LLM proposer — SHADOW ONLY (configs/meta_services.yaml
`llm_shadow`, enabled: false; docs/PHASE18_EDGE_HUNT.md stream 4).

The LLM only proposes; deterministic code decides. Flow per collect run:
  pack      L0 working memory: held positions (symbol, weight), regime and
            the top distilled rules, under a character budget
  propose   one chat completion; the answer must be one JSON object
            {"proposals": [{symbol, action, frac, confidence, reason}]}
  validate  unknown keys ignored; action in hold / trim / veto; the model
            cannot name a new symbol, a size above max_trim, a buy, a short
            or leverage
  gate      hard limits in code: held names only, trim <= max_trim of the
            position, total trimmed weight <= max_total_trim, nothing if the
            kill switch is on. In shadow mode `applied` is always False.
  record    every proposal (valid or not) is written to the ledger table
            `llm_shadow` with the model id, its release date, the prompt
            sha256 and `eval_ok` (decision date after release + margin).
`evaluate` scores vetoed/trimmed names against kept ones over the next
horizon sessions, after costs, ONLY on eval_ok rows; with fewer than
min_events it returns "untestable".
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
import requests

ACTIONS = ("hold", "trim", "veto")


def naive(t) -> pd.Timestamp:
    t = pd.Timestamp(t)
    return t.tz_convert(None) if t.tzinfo is not None else t


def pack(held: dict[str, float], regime: dict, rules: list[dict], now: pd.Timestamp, max_chars: int) -> dict:
    p = {"now": str(pd.Timestamp(now).date()), "held": {s: round(float(w), 4) for s, w in sorted(held.items())},
         "regime": regime, "rules": list(rules)}
    while len(json.dumps(p)) > max_chars and p["rules"]:
        p["rules"].pop()
    return p


def messages(p: dict) -> list[dict]:
    return [{"role": "system", "content": "You review a long-only paper portfolio. You may only propose to hold, "
                                          "trim (sell part) or veto (do not add) names it already holds. "
                                          "Answer with one JSON object and nothing else."},
            {"role": "user", "content": "Context:\n" + json.dumps(p, sort_keys=True) +
             '\nReturn {"proposals": [{"symbol": str, "action": "hold"|"trim"|"veto", "frac": 0..1, '
             '"confidence": 0..1, "reason": str}]}.'}]


def validate(raw: str, held: set[str], max_trim: float) -> list[dict]:
    try:
        d = json.loads(raw)
        items = d["proposals"]
        if not isinstance(items, list):
            return []
    except (ValueError, TypeError, KeyError):
        return []
    out = []
    for it in items:
        try:
            s, a = str(it["symbol"]).upper(), str(it["action"])
            f, c = float(it.get("frac", 0.0)), float(it.get("confidence", 0.0))
        except (TypeError, ValueError, KeyError, AttributeError):
            continue
        if s not in held or a not in ACTIONS or not (np.isfinite(f) and np.isfinite(c)):
            continue
        out.append({"symbol": s, "action": a, "frac": round(min(max(f, 0.0), max_trim), 4) if a == "trim" else 0.0,
                    "confidence": round(min(max(c, 0.0), 1.0), 4), "reason": str(it.get("reason", ""))[:200]})
    return out


def gate(props: list[dict], held: dict[str, float], lim: dict, kill_switch: bool = False) -> list[dict]:
    """Hard limits; shadow mode never applies anything."""
    left, out = float(lim["max_total_trim"]), []
    for p in sorted(props, key=lambda p: (-p["confidence"], p["symbol"])):
        g = {**p, "allowed": False, "applied": False, "why": ""}
        if kill_switch:
            g["why"] = "kill switch"
        elif p["action"] == "trim":
            amt = min(p["frac"] * held[p["symbol"]], left)
            g.update(allowed=amt > 0, trim_weight=round(amt, 6), why="" if amt > 0 else "total trim cap")
            left -= amt
        else:
            g["allowed"] = True
        out.append(g)
    return out


def chat(c: dict, msgs: list[dict], post=requests.post, token: str = "") -> str:
    """One chat completion. A route counts only if it returns a chat
    completion (GitHub Models answers anything with a plain 'OK')."""
    hdr = {"Authorization": f"Bearer {token}"} if token else {}
    r = post(f"{c['base_url']}/chat/completions", timeout=c["timeout_s"], headers=hdr,
             json={"model": c["model"], "temperature": 0, "max_tokens": 400, "messages": msgs})
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def shadow_run(c: dict, held: dict[str, float], regime: dict, rules: list[dict], now: pd.Timestamp,
               post=requests.post, token: str = "", kill_switch: bool = False) -> list[dict]:
    """One record-only proposal round -> ledger rows (never orders)."""
    p = pack(held, regime, rules, now, c["max_chars"])
    msgs = messages(p)
    sha = hashlib.sha256(json.dumps(msgs, sort_keys=True).encode()).hexdigest()
    base = {"now": str(now), "model": c["model"], "model_release": c["model_release"], "prompt_sha256": sha,
            "eval_ok": bool(naive(now) > pd.Timestamp(c["model_release"]) + pd.Timedelta(days=c["margin_days"]))}
    try:
        raw = chat(c, msgs, post, token)
    except (requests.RequestException, KeyError, IndexError, TypeError, ValueError) as e:
        return [{**base, "status": "route_error", "error": f"{type(e).__name__}: {e}"[:160]}]
    props = validate(raw, set(held), c["max_trim"])
    if not props:
        return [{**base, "status": "no_valid_proposal", "raw": raw[:300]}]
    return [{**base, "status": "ok", **g} for g in gate(props, held, c, kill_switch)]


def evaluate(rows: pd.DataFrame, close: pd.DataFrame, horizon: int, min_events: int, cost_bps: float) -> dict:
    """Vetoed / trimmed names vs kept ones over the next `horizon` sessions
    (entry the session after the proposal), eval_ok rows only."""
    if rows.empty:
        return {"verdict": "untestable", "n": 0, "why": "no shadow proposals recorded"}
    r = rows[(rows.get("status") == "ok") & rows["eval_ok"].astype(str).isin(["True", "true", "1"])].copy()
    out = []
    for x in r.itertuples():
        d = naive(x.now)
        i = close.index.searchsorted(d.normalize(), side="right")
        if x.symbol not in close or i + horizon >= len(close):
            continue
        fwd = close[x.symbol].iloc[i + horizon] / close[x.symbol].iloc[i] - 1
        out.append({"action": x.action, "fwd": float(fwd)})
    df = pd.DataFrame(out)
    neg = df[df["action"].isin(["trim", "veto"])] if len(df) else df
    if len(neg) < min_events:
        return {"verdict": "untestable", "n": len(neg), "why": f"fewer than {min_events} post-cutoff events"}
    kept = df[df["action"] == "hold"]["fwd"]
    gap = float(kept.mean() - neg["fwd"].mean()) if len(kept) else float("nan")
    return {"verdict": "edge" if gap > 2 * cost_bps / 1e4 else "no edge", "n": len(neg), "gap": gap}
