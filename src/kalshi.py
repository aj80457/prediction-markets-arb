"""Kalshi public-API ingestion for series, events, and resolved markets.

The Kalshi schema is series → events → markets. Each market is a single
binary contract resolving to YES or NO. We focus on event-level pulls for
matched cross-platform comparisons (Fed decisions, sports finals).
"""
from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import requests

API = "https://api.elections.kalshi.com/trade-api/v2"
CACHE_DIR = Path(__file__).resolve().parents[1] / "results" / "cache"


def _get(url: str, params: dict, retries: int = 3) -> dict:
    for attempt in range(retries):
        r = requests.get(url, params=params, timeout=30)
        if r.status_code == 200:
            return r.json()
        time.sleep(0.5 * (attempt + 1))
    r.raise_for_status()
    return r.json()


def fetch_events_under_series(series_ticker: str, limit: int = 100, use_cache: bool = True) -> pd.DataFrame:
    """All events grouped under a Kalshi series ticker (e.g. KXFEDDECISION)."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = CACHE_DIR / f"kalshi_events_{series_ticker}.parquet"
    if use_cache and cache.exists():
        return pd.read_parquet(cache)
    j = _get(f"{API}/events", {"series_ticker": series_ticker, "limit": limit})
    evs = j.get("events", [])
    df = pd.DataFrame([{
        "event_ticker": e.get("event_ticker"),
        "title": e.get("title"),
        "category": e.get("category"),
        "series_ticker": e.get("series_ticker"),
    } for e in evs])
    df.to_parquet(cache)
    return df


def fetch_event_markets(event_ticker: str, use_cache: bool = True) -> pd.DataFrame:
    """All markets within a single Kalshi event.

    The `/events/{ticker}` endpoint returns an empty markets list for
    historical events; the workaround is to call `/markets` with the
    `event_ticker` filter, which returns the full market list including
    finalized ones.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = CACHE_DIR / f"kalshi_evmarkets_{event_ticker}.parquet"
    if use_cache and cache.exists():
        return pd.read_parquet(cache)
    j = _get(f"{API}/markets", {"event_ticker": event_ticker, "limit": 100})
    markets = j.get("markets", [])
    df = pd.DataFrame([{
        "ticker": m.get("ticker"),
        "event_ticker": m.get("event_ticker") or event_ticker,
        "title": m.get("title"),
        "subtitle": m.get("subtitle"),
        "yes_subtitle": m.get("yes_sub_title"),
        "status": m.get("status"),
        "last_price_cents": m.get("last_price"),
        "result": m.get("result"),  # 'yes', 'no', or '' (unresolved)
        "open_time": m.get("open_time"),
        "close_time": m.get("close_time"),
        "expiration_time": m.get("expiration_time"),
        "volume_24h": m.get("volume_24h"),
        "volume": m.get("volume"),
    } for m in markets])
    df.to_parquet(cache)
    return df


def fetch_market_history(
    ticker: str,
    series_ticker: str | None = None,
    period_interval: int = 1440,
    days_back: int = 180,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Daily candlestick history for a single Kalshi market.

    Uses the `/series/{series}/markets/{ticker}/candlesticks` endpoint,
    which exposes daily / hourly / minute bars without authentication.
    The fields `yes_bid` / `yes_ask` / `price` each contain `close_dollars`
    strings; we parse them into floats in dollars (so 0.99 == 99 cents).
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = CACHE_DIR / f"kalshi_hist_{ticker}_{period_interval}.parquet"
    if use_cache and cache.exists():
        return pd.read_parquet(cache)
    if series_ticker is None:
        series_ticker = ticker.split("-", 1)[0]
    import time as _time
    end_ts = int(_time.time())
    start_ts = end_ts - days_back * 86400
    j = _get(
        f"{API}/series/{series_ticker}/markets/{ticker}/candlesticks",
        {"start_ts": start_ts, "end_ts": end_ts, "period_interval": period_interval},
    )
    candles = j.get("candlesticks", [])

    def _f(d, k):
        v = (d or {}).get(k)
        try:
            return float(v) if v is not None else None
        except (TypeError, ValueError):
            return None

    df = pd.DataFrame([{
        "timestamp": pd.to_datetime(c["end_period_ts"], unit="s", utc=True),
        "yes_bid_close": _f(c.get("yes_bid"), "close_dollars"),
        "yes_ask_close": _f(c.get("yes_ask"), "close_dollars"),
        "price_close": _f(c.get("price"), "close_dollars"),
        "volume": _f(c, "volume_fp"),
        "open_interest": _f(c, "open_interest_fp"),
    } for c in candles])
    if not df.empty:
        df = df.set_index("timestamp").sort_index()
    df.to_parquet(cache)
    return df
