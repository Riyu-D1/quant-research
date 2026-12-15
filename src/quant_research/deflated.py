"""Deflated Sharpe statistics shared by research and product code."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd


def deflated_sharpe(daily_ret: pd.Series, n_trials: int,
                    trial_sharpes: list[float], periods_per_year: float = 252.0) -> dict:
    """DSR: probability that the candidate's Sharpe exceeds E[max Sharpe]
    of n_trials independent trials with the same variance.

    trial_sharpes: annualized Sharpes of the evaluated candidates (used only
    for their cross-sectional variance, per the paper's sigma-hat)."""
    from scipy.stats import norm
    r = daily_ret.dropna()
    t = len(r)
    sr_d = float(r.mean() / r.std())           # per-period Sharpe
    skew = float(r.skew())
    kurt = float(r.kurt()) + 3.0               # pandas gives excess kurtosis
    n = max(int(n_trials), 2)
    sig = float(np.std(trial_sharpes, ddof=1)) if len(trial_sharpes) > 1 \
        else 1.0 / math.sqrt(t - 1)
    sig_d = sig / math.sqrt(periods_per_year)  # trial SRs are annualized
    g = 0.5772156649015329                     # Euler–Mascheroni
    emax = sig_d * ((1 - g) * norm.ppf(1 - 1 / n)
                    + g * norm.ppf(1 - 1 / (n * math.e)))
    den = math.sqrt(max(1e-12, 1 - skew * sr_d + (kurt - 1) / 4 * sr_d * sr_d))
    dsr = float(norm.cdf((sr_d - emax) * math.sqrt(t - 1) / den))
    return {"DSR": dsr, "SR_daily": sr_d, "SR_ann": sr_d * math.sqrt(periods_per_year),
            "SR_star": emax * math.sqrt(periods_per_year), "n_trials": n,
            "skew": skew, "kurtosis": kurt, "T": t}
