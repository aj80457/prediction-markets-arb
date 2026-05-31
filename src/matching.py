"""Hand-curated cross-platform contract pairs.

Automated semantic matching across prediction-market platforms is hard
and not the value of this project. We instead lean on a small set of
explicitly mapped contracts where both platforms ran the same event
under (very nearly) identical resolution rules. Each entry is the
result of hand inspection of the platforms' resolution clauses.

Curation rules
--------------
* Both platforms ran a binary contract on the *same realized event*.
* Resolution criteria are identical or differ only in micro-mechanics
  (e.g. settlement timestamp). Where rules differ materially the pair
  is dropped.
* Liquidity on both sides was meaningful at the time of trading.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ContractPair:
    label: str
    description: str
    polymarket_event_slug: str
    polymarket_market_slug: str
    kalshi_series_ticker: str
    kalshi_event_ticker: str
    kalshi_market_ticker: str | None = None


PAIRS: list[ContractPair] = [
    ContractPair(
        label="FOMC Apr 2026: no change",
        description=(
            "Both platforms ran a binary contract on whether the FOMC "
            "would leave the federal funds target range unchanged at "
            "the April 2026 meeting. Resolved YES on both sides."
        ),
        polymarket_event_slug="fed-decision-in-april",
        polymarket_market_slug="will-there-be-no-change-in-fed-interest-rates-after-the-april-2026-meeting",
        kalshi_series_ticker="KXFEDDECISION",
        kalshi_event_ticker="KXFEDDECISION-26APR",
        kalshi_market_ticker="KXFEDDECISION-26APR-H0",
    ),
    ContractPair(
        label="FOMC Apr 2026: 25 bp cut",
        description=(
            "Whether the FOMC would cut the federal funds target range "
            "by 25 basis points at the April 2026 meeting. Resolved NO."
        ),
        polymarket_event_slug="fed-decision-in-april",
        polymarket_market_slug="will-the-fed-decrease-interest-rates-by-25-bps-after-the-april-2026-meeting",
        kalshi_series_ticker="KXFEDDECISION",
        kalshi_event_ticker="KXFEDDECISION-26APR",
        kalshi_market_ticker="KXFEDDECISION-26APR-C25",
    ),
    ContractPair(
        label="FOMC Apr 2026: 50+ bp cut",
        description=(
            "Whether the FOMC would cut by 50 bps or more at the April "
            "2026 meeting. Resolved NO."
        ),
        polymarket_event_slug="fed-decision-in-april",
        polymarket_market_slug="will-the-fed-decrease-interest-rates-by-50-bps-after-the-april-2026-meeting",
        kalshi_series_ticker="KXFEDDECISION",
        kalshi_event_ticker="KXFEDDECISION-26APR",
        kalshi_market_ticker="KXFEDDECISION-26APR-C26",
    ),
]
