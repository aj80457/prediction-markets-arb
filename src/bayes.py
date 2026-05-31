"""Bayesian combination of two prediction-market prices for the same event.

Given two markets quoting probabilities $p_A, p_B$ of the same event, the
naive average ignores that the two markets have different liquidity,
information sets, and trader-cost structures. A precision-weighted
combination in log-odds space generalises the standard normal-conjugate
update and yields a probability estimate with smaller mean-squared error
than either market alone whenever the two error processes are not
perfectly correlated.

Let $\\ell_i = \\text{logit}(p_i)$ and suppose $\\ell_i = \\ell^* + \\varepsilon_i$
with $\\varepsilon_i \\sim N(0, \\tau_i^{-1})$ independent. The MAP estimate is

$$\\ell^* = \\frac{\\tau_A \\ell_A + \\tau_B \\ell_B}{\\tau_A + \\tau_B}, \\quad
   \\text{Var}(\\ell^*) = \\frac{1}{\\tau_A + \\tau_B}.$$

We proxy the precisions with volume (or 1/spread²) — both monotone in
the information content the market has aggregated.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def logit(p: float | np.ndarray) -> float | np.ndarray:
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def inv_logit(x: float | np.ndarray) -> float | np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def precision_weighted_combination(
    p_a: pd.Series, p_b: pd.Series,
    tau_a: pd.Series | float, tau_b: pd.Series | float,
) -> pd.Series:
    """Combine two probability series into one precision-weighted estimate."""
    p_a, p_b = p_a.align(p_b, join="inner")
    if isinstance(tau_a, pd.Series):
        tau_a = tau_a.reindex(p_a.index).fillna(method="ffill").fillna(0.0)
    if isinstance(tau_b, pd.Series):
        tau_b = tau_b.reindex(p_a.index).fillna(method="ffill").fillna(0.0)
    la, lb = logit(p_a.values), logit(p_b.values)
    tau_a_arr = np.asarray(tau_a, dtype=float)
    tau_b_arr = np.asarray(tau_b, dtype=float)
    if tau_a_arr.ndim == 0:
        tau_a_arr = np.full_like(la, float(tau_a_arr))
    if tau_b_arr.ndim == 0:
        tau_b_arr = np.full_like(la, float(tau_b_arr))
    denom = tau_a_arr + tau_b_arr
    safe = denom > 0
    out = np.where(safe, (tau_a_arr * la + tau_b_arr * lb) / np.where(safe, denom, 1.0), 0.5 * (la + lb))
    return pd.Series(inv_logit(out), index=p_a.index, name="p_combined")


def basis(p_a: pd.Series, p_b: pd.Series) -> pd.Series:
    """Cross-platform basis = $p_A - p_B$ aligned to common timestamps."""
    a, b = p_a.align(p_b, join="inner")
    return (a - b).rename("basis")
