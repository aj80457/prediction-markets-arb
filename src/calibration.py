r"""Calibration analysis for binary-event prediction markets.

A market is *calibrated* if, conditional on a quoted probability $p$,
the realized outcome happens with frequency $p$. Calibration is the
single most direct empirical test of whether market prices can be
interpreted as Bayesian beliefs. We measure:

* Reliability curve: empirical $P(Y=1 \mid \hat p)$ binned over $\hat p$.
* Brier score and its three-component decomposition.
* Long-shot bias: regression of log-odds residual on $\hat p$.

References
----------
Brier (1950); Murphy (1973) on decomposition; Wolfers & Zitzewitz (2004)
on prediction-market calibration; Snowberg & Wolfers (2010) on long-shot
bias in sports books.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def reliability_curve(probs: pd.Series, outcomes: pd.Series, n_bins: int = 10) -> pd.DataFrame:
    """Empirical hit rate per probability bin.

    Returns one row per bin with the bin midpoint, mean predicted
    probability, mean realized outcome, count, and a 95% Wilson interval
    on the realized hit rate.
    """
    p, y = probs.align(outcomes, join="inner")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = np.clip(np.digitize(p, edges, right=True) - 1, 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        mask = bins == b
        n = int(mask.sum())
        if n == 0:
            continue
        p_mean = float(p[mask].mean())
        y_mean = float(y[mask].mean())
        # Wilson 95% CI on the binomial proportion.
        z = 1.96
        denom = 1 + z ** 2 / n
        centre = (y_mean + z ** 2 / (2 * n)) / denom
        half = (z * np.sqrt(y_mean * (1 - y_mean) / n + z ** 2 / (4 * n ** 2))) / denom
        rows.append({
            "bin_left": float(edges[b]), "bin_right": float(edges[b + 1]),
            "p_mean": p_mean, "y_mean": y_mean,
            "ci_low": float(centre - half), "ci_high": float(centre + half), "n": n,
        })
    return pd.DataFrame(rows)


def brier_score(probs: pd.Series, outcomes: pd.Series) -> float:
    p, y = probs.align(outcomes, join="inner")
    return float(((p - y) ** 2).mean())


def brier_decomposition(probs: pd.Series, outcomes: pd.Series, n_bins: int = 10) -> dict:
    """Murphy (1973) decomposition: BS = Reliability - Resolution + Uncertainty.

    * Reliability ≥ 0, smaller = better-calibrated.
    * Resolution ≥ 0, larger = the model's bins separate outcomes more.
    * Uncertainty = Var(y), an irreducible base rate term.
    """
    p, y = probs.align(outcomes, join="inner")
    n = len(p)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = np.clip(np.digitize(p, edges, right=True) - 1, 0, n_bins - 1)
    y_bar = float(y.mean())

    reliability = 0.0
    resolution = 0.0
    for b in range(n_bins):
        mask = bins == b
        nk = int(mask.sum())
        if nk == 0:
            continue
        p_k = float(p[mask].mean())
        y_k = float(y[mask].mean())
        reliability += nk / n * (p_k - y_k) ** 2
        resolution += nk / n * (y_k - y_bar) ** 2
    uncertainty = y_bar * (1 - y_bar)
    bs = brier_score(probs, outcomes)
    # Murphy's algebraic identity holds exactly when the forecast takes
    # a finite set of values equal to each bin's mean. For continuous
    # forecasts the gap to the strict identity is reported as
    # `binning_residual`; it vanishes when forecasts are quantised.
    binned_brier = reliability - resolution + uncertainty
    binning_residual = bs - binned_brier
    return {
        "brier": bs,
        "reliability": reliability,
        "resolution": resolution,
        "uncertainty": uncertainty,
        "binned_brier": binned_brier,
        "binning_residual": binning_residual,
    }


def long_shot_bias(probs: pd.Series, outcomes: pd.Series) -> dict:
    """Regress (y - p) on p to detect systematic over/under-pricing.

    Negative slope ⇒ long-shot bias (low-p contracts overpriced relative
    to their realization rate); positive slope ⇒ favorite-longshot reversal.
    The intercept tests for an overall bias toward Yes or No.
    """
    p, y = probs.align(outcomes, join="inner")
    p = p.values
    y = y.values
    resid = y - p
    n = len(p)
    x = np.vstack([np.ones(n), p]).T
    coef, *_ = np.linalg.lstsq(x, resid, rcond=None)
    yhat = x @ coef
    e = resid - yhat
    sigma2 = float((e ** 2).sum() / (n - 2)) if n > 2 else float("nan")
    xtx_inv = np.linalg.inv(x.T @ x)
    se = np.sqrt(np.diag(sigma2 * xtx_inv))
    t = coef / se
    p_two = 2 * (1 - stats.norm.cdf(np.abs(t)))
    return {
        "intercept": float(coef[0]), "intercept_se": float(se[0]),
        "intercept_t": float(t[0]), "intercept_p": float(p_two[0]),
        "slope": float(coef[1]), "slope_se": float(se[1]),
        "slope_t": float(t[1]), "slope_p": float(p_two[1]),
        "n": int(n),
    }


def calibration_summary(probs: pd.Series, outcomes: pd.Series, n_bins: int = 10) -> dict:
    """One-call wrapper returning Brier decomposition + long-shot bias regression."""
    bd = brier_decomposition(probs, outcomes, n_bins=n_bins)
    lb = long_shot_bias(probs, outcomes)
    return {**bd, **{f"lsbias_{k}": v for k, v in lb.items()}}
