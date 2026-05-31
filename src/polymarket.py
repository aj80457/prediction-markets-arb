"""Polymarket data ingestion via the public Gamma and CLOB APIs.

Gamma is the metadata service (events, markets, resolutions). The CLOB
service exposes historical mid-price time series per token. No auth
required for read-only queries; results are cached to parquet so reruns
are deterministic and offline-friendly.
"""
from __future__ import annotations

import ast
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd
import requests

GAMMA = "https://gamma-api.polymarket.com"
CLOB = "https://clob.polymarket.com"
CACHE_DIR = Path(__file__).resolve().parents[1] / "results" / "cache"


@dataclass(frozen=True)
class MarketRow:
    """Lightweight view over a single binary Polymarket market."""
    id: str
    slug: str
    question: str
    yes_token: str
    no_token: str
    end_date: str | None
    closed: bool
    resolved_yes: int | None  # 1, 0, or None if unresolved / void
    last_trade_price: float | None
    volume: float
    spread: float | None


def _get(url: str, params: dict, retries: int = 3) -> dict | list:
    for attempt in range(retries):
        r = requests.get(url, params=params, timeout=30)
        if r.status_code == 200:
            return r.json()
        time.sleep(0.5 * (attempt + 1))
    r.raise_for_status()
    return r.json()


def _parse_outcome_prices(s: str | None) -> tuple[int | None, list[float]]:
    """Return (resolved_yes_indicator, [yes_settle, no_settle])."""
    if not s:
        return None, []
    parsed = ast.literal_eval(s)
    floats = [float(x) for x in parsed]
    if len(floats) == 2 and {floats[0], floats[1]} == {0.0, 1.0}:
        return int(floats[0]), floats
    return None, floats


def _row_from_market(m: dict) -> MarketRow | None:
    tokens = ast.literal_eval(m.get("clobTokenIds", "[]"))
    if len(tokens) != 2:
        return None
    resolved_yes, _ = _parse_outcome_prices(m.get("outcomePrices"))
    return MarketRow(
        id=str(m.get("id")),
        slug=m.get("slug", ""),
        question=m.get("question", ""),
        yes_token=tokens[0],
        no_token=tokens[1],
        end_date=m.get("endDate"),
        closed=bool(m.get("closed")),
        resolved_yes=resolved_yes,
        last_trade_price=float(m["lastTradePrice"]) if m.get("lastTradePrice") is not None else None,
        volume=float(m.get("volume") or 0),
        spread=float(m["spread"]) if m.get("spread") is not None else None,
    )


def fetch_top_events(limit: int = 50, closed: bool = True, use_cache: bool = True) -> pd.DataFrame:
    """Highest-volume events on Polymarket. Each event groups related markets."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = CACHE_DIR / f"events_top{limit}_closed{closed}.parquet"
    if use_cache and cache.exists():
        return pd.read_parquet(cache)
    evs = _get(f"{GAMMA}/events", {
        "limit": limit, "closed": str(closed).lower(),
        "order": "volume", "ascending": "false",
    })
    rows = [{
        "slug": e.get("slug"), "title": e.get("title"),
        "volume": float(e.get("volume") or 0),
        "n_markets": len(e.get("markets", [])),
        "category": e.get("category", {}).get("label") if isinstance(e.get("category"), dict) else None,
        "start_date": e.get("startDate"), "end_date": e.get("endDate"),
    } for e in evs]
    df = pd.DataFrame(rows)
    df.to_parquet(cache)
    return df


def fetch_event_markets(slug: str, use_cache: bool = True) -> pd.DataFrame:
    """All binary sub-markets within a single event slug."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = CACHE_DIR / f"event_{slug}.parquet"
    if use_cache and cache.exists():
        return pd.read_parquet(cache)
    evs = _get(f"{GAMMA}/events", {"slug": slug})
    if not evs:
        raise ValueError(f"No event found for slug {slug!r}")
    rows = []
    for m in evs[0].get("markets", []):
        r = _row_from_market(m)
        if r is None:
            continue
        rows.append(r.__dict__)
    df = pd.DataFrame(rows)
    df.to_parquet(cache)
    return df


def fetch_resolved_markets_sample(
    n_events: int = 30,
    min_volume: float = 50_000,
    max_markets: int | None = None,
    attach_pre_resolution_price: bool = True,
) -> pd.DataFrame:
    """Resolved binary markets pooled across the top n_events events.

    Filters out markets with insufficient liquidity, since calibration
    estimates from thin markets are dominated by the noise floor of
    Polymarket's bid-ask spread.

    When `attach_pre_resolution_price` is True (default), for each kept
    market we fetch its YES-token price history and attach the last
    observed mid-price *before* resolution — the field `pre_resolution_p`.
    This is the right quantity for a calibration study; the gamma API's
    `lastTradePrice` field reads as a post-settlement price and is
    therefore useless for measuring forecast quality.
    """
    events = fetch_top_events(limit=n_events, closed=True)
    pieces: list[pd.DataFrame] = []
    for slug in events["slug"].dropna().tolist():
        try:
            sub = fetch_event_markets(slug)
        except Exception as e:
            print(f"  skip {slug}: {e}")
            continue
        sub["event_slug"] = slug
        pieces.append(sub)
    if not pieces:
        return pd.DataFrame()
    df = pd.concat(pieces, ignore_index=True)
    df = df[df["closed"] & df["resolved_yes"].notna() & (df["volume"] >= min_volume)]
    df = df.sort_values("volume", ascending=False).reset_index(drop=True)
    if max_markets is not None:
        df = df.head(max_markets).reset_index(drop=True)
    if attach_pre_resolution_price:
        prices: list[float | None] = []
        for token in df["yes_token"].tolist():
            try:
                hist = fetch_price_history(token, fidelity_minutes=1440)
                prices.append(float(hist["price"].iloc[-1]) if not hist.empty else None)
            except Exception:
                prices.append(None)
        df["pre_resolution_p"] = prices
        df = df[df["pre_resolution_p"].notna()].reset_index(drop=True)
    return df


def fetch_price_history(token: str, fidelity_minutes: int = 1440, use_cache: bool = True) -> pd.DataFrame:
    """Daily mid-price time series for a single Polymarket token (Yes or No)."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = CACHE_DIR / f"hist_{token[:24]}_{fidelity_minutes}.parquet"
    if use_cache and cache.exists():
        return pd.read_parquet(cache)
    h = _get(f"{CLOB}/prices-history", {
        "market": token, "interval": "max", "fidelity": str(fidelity_minutes),
    })
    points = h.get("history", []) if isinstance(h, dict) else []
    df = pd.DataFrame(points)
    if not df.empty:
        df["t"] = pd.to_datetime(df["t"], unit="s", utc=True)
        df = df.rename(columns={"t": "timestamp", "p": "price"}).set_index("timestamp")
    df.to_parquet(cache)
    return df


def fetch_histories(tokens: Iterable[str], fidelity_minutes: int = 1440) -> dict[str, pd.DataFrame]:
    return {tok: fetch_price_history(tok, fidelity_minutes) for tok in tokens}
