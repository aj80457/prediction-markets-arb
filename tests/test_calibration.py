"""Unit tests for calibration metrics and Bayesian combination."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.bayes import inv_logit, logit, precision_weighted_combination
from src.calibration import (
    brier_decomposition, brier_score, long_shot_bias, reliability_curve,
)
from src.costs import ArbCosts, break_even_basis, round_trip_cost


def test_brier_score_of_perfect_forecast_is_zero():
    p = pd.Series([1.0, 0.0, 1.0, 0.0])
    y = pd.Series([1, 0, 1, 0])
    assert abs(brier_score(p, y)) < 1e-12


def test_brier_decomposition_identity_holds():
    rng = np.random.default_rng(0)
    n = 500
    p = pd.Series(rng.uniform(0, 1, n))
    y = pd.Series(rng.binomial(1, p.values))
    d = brier_decomposition(p, y, n_bins=10)
    # Algebraic Murphy identity: binned_brier == reliability − resolution + uncertainty (exact).
    assert abs(d["binned_brier"] - (d["reliability"] - d["resolution"] + d["uncertainty"])) < 1e-12
    # Continuous BS equals binned BS plus the binning residual (definitional).
    assert abs(d["brier"] - (d["binned_brier"] + d["binning_residual"])) < 1e-12

def test_brier_decomposition_strict_identity_with_discrete_forecasts():
    # When forecasts are quantised to bin midpoints, binning_residual = 0 and
    # the Murphy identity holds for the continuous BS too.
    rng = np.random.default_rng(0)
    n = 2000
    edges = np.linspace(0, 1, 11)
    mids = (edges[:-1] + edges[1:]) / 2
    p = pd.Series(rng.choice(mids, size=n))
    y = pd.Series(rng.binomial(1, p.values))
    d = brier_decomposition(p, y, n_bins=10)
    # The discretised forecasts collapse the binning residual to numerical noise.
    assert abs(d["binning_residual"]) < 1e-12


def test_long_shot_bias_recovers_known_slope():
    # Construct outcomes drawn from a *biased* model so the regression
    # of (y − p) on p has a known non-zero slope.
    rng = np.random.default_rng(0)
    n = 4000
    p = pd.Series(rng.uniform(0.05, 0.95, n))
    # True P(Y=1) = p − 0.1 * (p − 0.5)  ⇒  residual = −0.1*(p − 0.5) = -0.1*p + 0.05
    true_p = p - 0.1 * (p - 0.5)
    y = pd.Series(rng.binomial(1, true_p.values))
    out = long_shot_bias(p, y)
    assert abs(out["slope"] - (-0.1)) < 0.025
    assert abs(out["intercept"] - 0.05) < 0.025


def test_reliability_curve_perfectly_calibrated_signal():
    # If outcomes are drawn from the predicted probabilities, hit rate per bin
    # converges to bin-mean p.
    rng = np.random.default_rng(0)
    n = 20_000
    p = pd.Series(rng.uniform(0, 1, n))
    y = pd.Series(rng.binomial(1, p.values))
    rel = reliability_curve(p, y, n_bins=10)
    diff = (rel["y_mean"] - rel["p_mean"]).abs().max()
    assert diff < 0.03  # tight enough to catch a bug, loose enough for Monte Carlo noise


def test_logit_round_trip():
    xs = np.array([0.01, 0.1, 0.5, 0.9, 0.99])
    assert np.allclose(inv_logit(logit(xs)), xs)


def test_precision_weighted_collapses_to_equal_average_when_taus_equal():
    p_a = pd.Series([0.2, 0.5, 0.8])
    p_b = pd.Series([0.4, 0.5, 0.6])
    out = precision_weighted_combination(p_a, p_b, tau_a=1.0, tau_b=1.0)
    # Equal precision => geometric mean in log-odds.
    expected = inv_logit((logit(p_a.values) + logit(p_b.values)) / 2)
    assert np.allclose(out.values, expected)


def test_precision_weighted_extreme_tau_picks_one_market():
    p_a = pd.Series([0.3, 0.7])
    p_b = pd.Series([0.6, 0.6])
    out = precision_weighted_combination(p_a, p_b, tau_a=1e9, tau_b=1.0)
    assert np.allclose(out.values, p_a.values, atol=1e-6)


def test_costs_break_even_equals_round_trip_cost():
    c = ArbCosts()
    assert abs(break_even_basis(c) - round_trip_cost(c)) < 1e-12
