"""Phase-15 meta-learner: split one book across expert sub-books.

One rule, used identically by the live META bot and the walk-forward
replay (configs/meta_bot.yaml, `meta:` and `regime:`):

  * every expert is a sub-account whose value moves with that expert's
    realised after-cost daily return;
  * at the first decision close of each ISO week the learner re-scores the
    experts on their weekly log returns in excess of SPY (discounted Hedge,
    shrunk toward SPY, per-expert cap) and re-splits the sub-accounts,
    paying `transfer_bps` per unit of one-way turnover;
  * regime families (0/1 states known at the decision close) give
    state-conditioned allocations; a second Hedge over {base, families},
    scored on the realised weekly gain of each family's allocation over the
    base allocation, mixes them — families that do not help lose weight;
  * a drawdown brake moves the whole book to SPY (or SPY/T-bills) while the
    book trails SPY by more than `brake.lag` over `brake.window` sessions.

Timing: the split used for day i's return is decided at the close of day
i-1 from returns and states on days <= i-1 only. `run` loops once more
after the last day, so `next` is the split for the next session.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def hedge(score: pd.Series, prior: pd.Series, eta: float) -> pd.Series:
    """p ∝ prior * exp(eta * score)."""
    z = np.log(prior.clip(lower=1e-12)) + eta * score.reindex(prior.index).fillna(0.0)
    z = np.exp(z - z.max())
    return z / z.sum()


def finalize(p: pd.Series, m: dict, core: str) -> pd.Series:
    """Shrink toward the core, cap every other expert at max_weight; the
    capped excess goes to the core."""
    w = p * (1.0 - m["shrink_to_spy"])
    w[core] = w.get(core, 0.0) + m["shrink_to_spy"]
    over = (w.drop(core) - m["max_weight"]).clip(lower=0.0)
    w[over.index] -= over
    w[core] += over.sum()
    return w


def week(d: pd.Timestamp) -> tuple[int, int]:
    return tuple(pd.Timestamp(d).isocalendar()[:2])


def regime_states(series: dict[str, pd.Series], days: pd.DatetimeIndex, fams: dict) -> pd.DataFrame:
    """days x families of 0/1 (NaN = unknown). Row d uses only values dated
    strictly before d (one-session publication lag); medians are trailing
    over the series' own observations."""
    out = {}
    for f, c in fams.items():
        s = series.get(c["series"])
        if s is None or s.dropna().empty:
            continue
        s = s.dropna().sort_index()
        if c["rule"] == "below":
            st = (s < c["threshold"]).astype(float)
        else:
            med = s.rolling(c["window"], min_periods=c["window"] // 2).median()
            st = ((s > med) if c["rule"] == "above_median" else (s < med)).astype(float).where(med.notna())
        prev = pd.merge_asof(pd.DataFrame({"d": days}), st.rename("v").rename_axis("t").reset_index(),
                             left_on="d", right_on="t", allow_exact_matches=False)
        out[f] = pd.Series(prev["v"].values, index=days)
    return pd.DataFrame(out, index=days)


def run(R: pd.DataFrame, cfg: dict, states: pd.DataFrame | None = None,
        core: str = "SPY", cash: str = "CASH") -> dict:
    """R: days x experts daily after-cost returns (NaN before an expert
    exists). states: days x families (row d known at close d)."""
    m, rg = cfg["meta"], cfg.get("regime") or {}
    days, E = R.index, list(R.columns)
    fams = [] if states is None else [f for f in states.columns if states[f].notna().any()]
    gam = 0.5 ** (1.0 / m["halflife_weeks"])
    Rv = R.values
    seen = np.zeros(len(E), dtype=bool)
    weeks = pd.Series(0, index=E)
    S = pd.Series(0.0, index=E)
    Sf = {f: {0: pd.Series(0.0, index=E), 1: pd.Series(0.0, index=E)} for f in fams}
    C = pd.Series(0.0, index=["base"] + fams)
    fam_prior = pd.Series([rg.get("base_prior", 0.5)] + [(1 - rg.get("base_prior", 0.5)) / max(len(fams), 1)] * len(fams),
                          index=C.index)
    growth = np.ones(len(E))
    v, cand, prev_state, last_week = None, None, {}, None
    brake, applied = False, None
    r_out, c_out, wlog = [], [], {}
    spy = R[core].fillna(0.0).values

    def learner(t: int) -> tuple[pd.Series, dict, pd.Series]:
        act = [e for e, s in zip(E, seen) if s] or list(E)
        act = list(dict.fromkeys([core] + act))
        prior = pd.Series(1.0 / len(act), index=act)
        ok = weeks.reindex(act) >= m["min_weeks"]

        def alloc(score: pd.Series) -> pd.Series:
            return finalize(hedge(score.reindex(act).where(ok, 0.0), prior, m["eta"]), m, core).reindex(E).fillna(0.0)

        cands = {"base": alloc(S)}
        for f in fams:
            x = states[f].iloc[t] if t >= 0 else np.nan
            cands[f] = alloc(Sf[f][int(x)]) if np.isfinite(x) else cands["base"]
        a = hedge(C, fam_prior, rg.get("eta_family", 0.0))
        w = sum(a[k] * cands[k] for k in cands)
        return w, cands, a

    close_shares = None
    for i in range(len(days) + 1):
        t = i - 1                                    # decision close
        if i == len(days) and v is not None:
            close_shares = pd.Series(v / v.sum(), index=E)     # end of the last day, before its decision
        upd = last_week is None or (t >= 0 and week(days[t]) != last_week)
        if upd and t >= 0:
            g = np.log(growth) - np.log(growth[E.index(core)])
            if cand is not None:
                rj = {k: float(w_ @ (growth - 1.0)) for k, w_ in cand.items()}
                C = C * gam + pd.Series({k: rj[k] - rj["base"] for k in C.index})
            S = S * gam + pd.Series(g, index=E)
            for f in fams:
                for s_ in (0, 1):
                    Sf[f][s_] = Sf[f][s_] * gam
                if np.isfinite(prev_state.get(f, np.nan)):
                    Sf[f][int(prev_state[f])] += pd.Series(g, index=E)
            weeks[seen] += 1
            growth = np.ones(len(E))
        if upd:
            learned, cand, a = learner(t)
            prev_state = {f: states[f].iloc[t] if t >= 0 else np.nan for f in fams}
            last_week = week(days[max(t, 0)]) if len(days) else (0, 0)
        # drawdown brake, every decision close
        flip = False
        if t + 1 >= m["brake"]["window"]:
            win = slice(t + 1 - m["brake"]["window"], t + 1)
            lag = float(np.prod(1 + np.array(r_out[win])) - np.prod(1 + spy[win]))
            on = lag < -m["brake"]["lag"] if not brake else lag < -m["brake"]["release"]
            flip, brake = on != brake, on
        if brake:
            up = t + 1 < m["brake"]["window"] or np.prod(1 + spy[t + 1 - m["brake"]["window"]:t + 1]) >= 1
            tgt = cfg["meta"]["brake_target"]["up" if up else "down"]
            tgt = tgt if all(k in E for k in tgt) else {core: 1.0}
            target = pd.Series(tgt).reindex(E).fillna(0.0)
        else:
            target = learned
        resplit = upd or flip or (brake and applied is not None and not np.allclose(target.values, applied.values))
        tot = 1.0 if v is None else float(v.sum())
        tc = 0.0
        if resplit:
            drift = target.values if v is None else v / tot
            tc = 0.0 if v is None else cfg["costs"]["transfer_bps"] / 1e4 * 0.5 * float(np.abs(target.values - drift).sum())
            v = target.values * tot * (1 - tc)
            applied = target
            key = days[t] if t >= 0 else (days[0] - pd.offsets.BDay(1) if len(days) else pd.Timestamp.now())
            wlog[f"{key:%Y-%m-%d}"] = {
                "applied": {e: round(float(x), 6) for e, x in zip(E, target.values)},
                "learner": {e: round(float(x), 6) for e, x in learned.items()},
                "families": {k: round(float(x), 6) for k, x in a.items()},
                "family_gain": {k: round(float(x), 6) for k, x in C.items()},
                "brake": bool(brake), "update": bool(upd)}
        if i == len(days):
            break
        r = np.nan_to_num(Rv[i], nan=0.0)
        seen |= np.isfinite(Rv[i])
        growth *= 1 + r
        v = v * (1 + r)
        r_out.append(float(v.sum()) / tot - 1.0)
        c_out.append(tc)
    shares = pd.Series(v / v.sum(), index=E)          # after the last decision: the next session's split
    return {"daily": pd.Series(r_out, index=days, dtype=float), "transfer_cost": pd.Series(c_out, index=days, dtype=float),
            "log": wlog, "shares": shares, "close_shares": shares if close_shares is None else close_shares, "brake": brake, "family_weights": a, "family_gain": C}


def mix(R: pd.DataFrame, parts: dict[str, float]) -> tuple[pd.Series, pd.DataFrame]:
    """Sub-accounts of `parts`, re-split on each calendar year's first day
    (the phase-12 mix_result convention). Returns (daily return, end-of-day
    shares)."""
    w = pd.Series(parts, dtype=float)
    X = R[list(parts)].fillna(0.0)
    out, sh, v, yr = [], [], None, None
    for d, row in X.iterrows():
        if v is None or d.year != yr:
            v, yr = w.values * (1.0 if v is None else v.sum()), d.year
        prev = v.sum()
        v = v * (1 + row.values)
        out.append(v.sum() / prev - 1)
        sh.append(v / v.sum())
    return pd.Series(out, index=R.index, dtype=float), pd.DataFrame(sh, index=R.index, columns=list(parts))


def net_weights(shares: dict[str, float], books: dict[str, dict[str, float]]) -> dict[str, float]:
    """Net symbol weights of the META book: sum_e share_e * w_e,sym."""
    out: dict[str, float] = {}
    for e, s in shares.items():
        for sym, x in books.get(e, {}).items():
            out[sym] = out.get(sym, 0.0) + s * x
    return {k: v for k, v in out.items() if v > 1e-9}


def overlay_weights(ic: pd.DataFrame, cfg: dict, halflife_weeks: float) -> pd.Series:
    """Online weights over {base, feature families} from their weekly
    out-of-sample rank ICs (rows = weeks, oldest first)."""
    fam = ["base"] + list(cfg["families"])
    prior = pd.Series([cfg["base_prior"]] + [(1 - cfg["base_prior"]) / len(cfg["families"])] * len(cfg["families"]),
                      index=fam)
    if ic.empty:
        return prior
    gam = 0.5 ** (1.0 / halflife_weeks)
    disc = gam ** np.arange(len(ic))[::-1]
    score = ic.reindex(columns=fam).fillna(0.0).mul(disc, axis=0).sum()
    return hedge(score, prior, cfg["eta"])
