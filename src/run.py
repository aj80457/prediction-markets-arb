"""End-to-end research pipeline.

Steps:
    1. Pull a pooled sample of resolved Polymarket binary markets.
    2. Calibration analysis: reliability curve, Brier decomposition,
       long-shot-bias regression.
    3. Pull the Fed-decision contracts on both Polymarket and Kalshi for
       a handful of matched FOMC meetings.
    4. Cross-platform basis series + Bayesian combined estimate.
    5. Write CSV / PNG / JSON results.

Usage:
    python -m src.run
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .bayes import basis, precision_weighted_combination
from .calibration import (
    brier_decomposition, calibration_summary, long_shot_bias, reliability_curve,
)
from .costs import ArbCosts, break_even_basis, round_trip_cost
from .kalshi import fetch_event_markets as fetch_kalshi_event_markets
from .kalshi import fetch_events_under_series, fetch_market_history as fetch_kalshi_history
from .matching import PAIRS
from .polymarket import fetch_event_markets as fetch_poly_event_markets
from .polymarket import fetch_price_history, fetch_resolved_markets_sample

RESULTS = Path(__file__).resolve().parents[1] / "results"


def _poly_calibration(df: pd.DataFrame) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    df = df.copy()
    # Use the pre-resolution price (last mid-price observed before settlement)
    # as the market's terminal probabilistic forecast. The Gamma API field
    # `lastTradePrice` is the *post-settlement* fill price and is useless
    # for calibration — see polymarket.fetch_resolved_markets_sample().
    df = df.dropna(subset=["pre_resolution_p", "resolved_yes"])
    df["p_yes"] = df["pre_resolution_p"].clip(0, 1)
    df["y"] = df["resolved_yes"].astype(int)
    summary = calibration_summary(df["p_yes"], df["y"])
    rel = reliability_curve(df["p_yes"], df["y"], n_bins=10)
    return summary, rel, df


def _poly_get_market(event_slug: str, market_slug: str) -> pd.Series | None:
    df = fetch_poly_event_markets(event_slug)
    hit = df[df["slug"] == market_slug]
    if hit.empty:
        # graceful fallback: pick the first sub-market in the event
        if df.empty:
            return None
        hit = df.iloc[[0]]
    return hit.iloc[0]


def _kalshi_pick_market(event_ticker: str, market_keyword: str) -> str | None:
    """Pick the Kalshi market within an event whose subtitle matches a keyword."""
    df = fetch_kalshi_event_markets(event_ticker)
    if df.empty:
        return None
    df["combined"] = (df["yes_subtitle"].fillna("") + " " + df["subtitle"].fillna("")
                      + " " + df["title"].fillna("")).str.lower()
    keyword = market_keyword.lower()
    hits = df[df["combined"].str.contains(keyword)]
    if hits.empty:
        return df.iloc[0]["ticker"]
    return hits.iloc[0]["ticker"]


def _cross_platform_pair(pair) -> dict | None:
    """Pull both legs' price series for a single matched pair."""
    poly_row = _poly_get_market(pair.polymarket_event_slug, pair.polymarket_market_slug)
    if poly_row is None:
        return None
    poly_hist = fetch_price_history(poly_row["yes_token"])
    if poly_hist.empty:
        return None
    poly_series = poly_hist["price"].astype(float).rename("polymarket_yes")

    kalshi_ticker = pair.kalshi_market_ticker
    if kalshi_ticker is None:
        # Locate the matching sub-market via subtitle keyword (e.g. "25 bps", "no change").
        keyword = pair.polymarket_market_slug.replace("-", " ").split(" in ")[0]
        kalshi_ticker = _kalshi_pick_market(pair.kalshi_event_ticker, keyword)
    if kalshi_ticker is None:
        return None
    kalshi_hist = fetch_kalshi_history(kalshi_ticker, series_ticker=pair.kalshi_series_ticker)
    if kalshi_hist.empty or "price_close" not in kalshi_hist.columns:
        return None
    # `price_close` is already in dollars (e.g. 0.97 == 97c == 97% prob of YES).
    # Fall back to mid of bid/ask when a candle had no trades.
    kalshi_mid = kalshi_hist[["yes_bid_close", "yes_ask_close"]].mean(axis=1)
    kalshi_series = kalshi_hist["price_close"].fillna(kalshi_mid).rename("kalshi_yes")

    # Align to a common daily index for a clean basis series.
    daily = pd.concat([
        poly_series.resample("1D").last(),
        kalshi_series.resample("1D").last(),
    ], axis=1).dropna()
    if daily.empty:
        return None
    daily["basis"] = daily["polymarket_yes"] - daily["kalshi_yes"]
    daily["p_combined"] = precision_weighted_combination(
        daily["polymarket_yes"], daily["kalshi_yes"], tau_a=1.0, tau_b=1.0,
    ).values
    return {
        "label": pair.label,
        "poly_market_slug": poly_row["slug"],
        "kalshi_ticker": kalshi_ticker,
        "daily": daily,
        "mean_basis": float(daily["basis"].mean()),
        "abs_mean_basis": float(daily["basis"].abs().mean()),
        "max_abs_basis": float(daily["basis"].abs().max()),
        "n_obs": int(len(daily)),
    }


def main() -> dict:
    RESULTS.mkdir(parents=True, exist_ok=True)
    print("1) Pulling resolved Polymarket markets + pre-resolution prices...")
    sample = fetch_resolved_markets_sample(
        n_events=40, min_volume=500_000, max_markets=250,
        attach_pre_resolution_price=True,
    )
    print(f"   {len(sample)} resolved markets passed liquidity filter")
    sample.to_csv(RESULTS / "polymarket_resolved_sample.csv", index=False)

    print("2) Calibration analysis on the pooled sample...")
    summary, rel, scored = _poly_calibration(sample)
    rel.to_csv(RESULTS / "reliability_curve.csv", index=False)

    # Plot reliability curve.
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, alpha=0.6, label="perfect calibration")
    ax.errorbar(rel["p_mean"], rel["y_mean"],
                yerr=[rel["y_mean"] - rel["ci_low"], rel["ci_high"] - rel["y_mean"]],
                fmt="o-", capsize=3, label="Polymarket (pooled)")
    for _, r in rel.iterrows():
        ax.annotate(f"n={r['n']}", (r["p_mean"], r["y_mean"]),
                    textcoords="offset points", xytext=(5, -10), fontsize=8, alpha=0.7)
    ax.set_xlabel("Predicted probability (last trade)")
    ax.set_ylabel("Empirical hit rate")
    ax.set_title(f"Polymarket reliability ({len(scored)} resolved markets)")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(RESULTS / "reliability_curve.png", dpi=120); plt.close(fig)

    # Plot residual scatter for long-shot bias visual.
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(scored["p_yes"], scored["y"] - scored["p_yes"], alpha=0.35, s=12)
    ax.axhline(0, color="black", lw=0.8)
    xs = np.linspace(0, 1, 100)
    lb = long_shot_bias(scored["p_yes"], scored["y"])
    ax.plot(xs, lb["intercept"] + lb["slope"] * xs, color="red", lw=1.5,
            label=f"OLS: a={lb['intercept']:.3f} (t={lb['intercept_t']:.2f}), b={lb['slope']:.3f} (t={lb['slope_t']:.2f})")
    ax.set_xlabel("Predicted probability"); ax.set_ylabel("Residual (y − p̂)")
    ax.set_title("Long-shot-bias residual scatter"); ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(RESULTS / "longshot_bias.png", dpi=120); plt.close(fig)

    print("3) Cross-platform basis on matched FOMC contracts...")
    pair_results = []
    for pair in PAIRS:
        try:
            r = _cross_platform_pair(pair)
        except Exception as e:
            print(f"   skip {pair.label}: {e}")
            r = None
        if r is None:
            print(f"   could not match: {pair.label}")
            continue
        pair_results.append(r)
        # Include both event and sub-market slugs so multiple pairs from the
        # same event don't overwrite each other.
        safe_label = pair.label.lower().replace(" ", "_").replace(":", "").replace("+", "plus")
        out_csv = RESULTS / f"pair_{safe_label}_basis.csv"
        r["daily"].to_csv(out_csv)
        print(f"   {pair.label}: n={r['n_obs']}, mean_basis={r['mean_basis']:+.3f}, "
              f"|basis|_max={r['max_abs_basis']:.3f}")

    if pair_results:
        fig, axes = plt.subplots(len(pair_results), 1, figsize=(11, 3.5 * len(pair_results)), sharex=False)
        if len(pair_results) == 1:
            axes = [axes]
        for ax, r in zip(axes, pair_results):
            r["daily"][["polymarket_yes", "kalshi_yes", "p_combined"]].plot(ax=ax)
            ax.set_title(r["label"])
            ax.set_ylabel("Prob(Yes)"); ax.set_ylim(-0.05, 1.05); ax.grid(alpha=0.3)
        fig.tight_layout(); fig.savefig(RESULTS / "cross_platform_pairs.png", dpi=120); plt.close(fig)

    print("4) Transaction cost summary...")
    costs = ArbCosts()
    cost_summary = {
        "round_trip_cost_dollars": round_trip_cost(costs),
        "break_even_basis": break_even_basis(costs),
        "components": costs.__dict__,
    }

    out = {
        "n_resolved_markets": int(len(scored)),
        "calibration": summary,
        "cross_platform_pairs": [
            {k: v for k, v in p.items() if k != "daily"} for p in pair_results
        ],
        "costs": cost_summary,
    }
    (RESULTS / "summary.json").write_text(json.dumps(out, indent=2, default=str))
    return out


if __name__ == "__main__":
    s = main()
    print(json.dumps({k: v for k, v in s.items() if k != "cross_platform_pairs"}, indent=2, default=str))
