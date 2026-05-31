"""Transaction-cost model for a Polymarket × Kalshi arbitrage.

A naïve view treats the basis $p_A - p_B$ as direct PnL. In practice an
arbitrageur must:

1. Cross the bid-ask on each leg.
2. Pay gas on the Polymarket (Polygon) leg.
3. Pay exchange fees on the Kalshi leg (USD-settled).
4. Carry the position from trade entry through resolution.
5. Bear delivery risk (one leg can resolve before the other, requiring
   re-hedging, and one platform can void where the other does not).

The arithmetic below is intentionally simple — first-order, before
slippage at size and before any cross-leg correlation in resolution
outcomes — so the model can be sanity-checked against publicly reported
fee schedules without hiding the assumptions.

Sources for cost defaults (read on 2024 / early 2025; see README for
versioned snapshots):

* Polymarket: maker rebate / taker fee, ~$0.01 gas on Polygon at current
  prices, no withdrawal fee for USDC.
* Kalshi: 0–2% taker fee depending on tier; no fee on maker fills below
  certain levels.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ArbCosts:
    """Round-trip cost components for a $1-notional cross-platform arb."""
    poly_half_spread_dollars: float = 0.005    # half-spread crossed on Polymarket
    kalshi_half_spread_dollars: float = 0.005  # half-spread crossed on Kalshi
    poly_taker_fee_dollars: float = 0.0        # currently 0 on Polymarket
    kalshi_taker_fee_dollars: float = 0.01     # ~1% taker on small notional
    poly_gas_dollars: float = 0.05             # Polygon transaction cost
    settlement_carry_dollars: float = 0.0      # opportunity cost of locked capital


def round_trip_cost(c: ArbCosts = ArbCosts()) -> float:
    return (
        c.poly_half_spread_dollars + c.kalshi_half_spread_dollars
        + c.poly_taker_fee_dollars + c.kalshi_taker_fee_dollars
        + c.poly_gas_dollars / 100.0  # gas amortised over $100 notional
        + c.settlement_carry_dollars
    )


def break_even_basis(c: ArbCosts = ArbCosts()) -> float:
    """Minimum |basis| that pays for one round-trip of costs."""
    return round_trip_cost(c)


def arb_pnl_per_dollar(basis_abs: float, c: ArbCosts = ArbCosts()) -> float:
    """Net PnL per $1 notional given a realized absolute basis."""
    return basis_abs - round_trip_cost(c)
