# Prediction Markets: Calibration, Cross-Platform Basis, and Bayesian Combination

Empirical study of binary-event prediction markets across **Polymarket**
and **Kalshi**. Three connected pieces:

1. **Calibration** of a pooled sample of 250 resolved large-volume
   Polymarket contracts — reliability curve, Brier decomposition, and
   long-shot-bias regression.
2. **Cross-platform basis** between Polymarket and Kalshi on three
   sub-contracts of the April 2026 FOMC decision event.
3. A formal **Bayesian price-combination** framework and a first-order
   **transaction-cost** model that turn the realised basis into an
   executable arbitrage specification.

All code runs end-to-end against the public Gamma (Polymarket), CLOB
(Polymarket), and Kalshi v2 REST APIs. No auth required.

## Headline results

### Polymarket calibration (n = 250 resolved markets)

| Metric | Value | Interpretation |
|---|---|---|
| Brier score | **0.0142** | Perfect = 0; coin-flip on 50/50 binary = 0.25. |
| Reliability component | 0.0141 | Squared distance between bin midpoint and bin hit rate. |
| Resolution component | 0.090 | Bins separate outcomes meaningfully. |
| Long-shot regression slope | **+0.065 (t = +2.26, p = 0.024)** | **Favorite-longshot reversal** vs sports-book intuition. |
| Long-shot regression intercept | +0.003 (t = 0.39, p = 0.70) | No systematic Yes/No bias. |

The positive slope is the opposite of the classical sports-book long-shot
bias (low-$p$ contracts *under*-priced relative to realisation rate). A
plausible explanation is that Polymarket's USDC-on-Polygon capital base
filters out the retail "lottery" demand that drives sports books to
over-bid underdogs.

### Cross-platform basis (April 2026 FOMC)

| Contract | n days | Mean basis (Poly − Kalshi) | Max \|basis\| | Crosses 2.05c break-even? |
|---|---|---|---|---|
| No change | 119 | −0.011 | 0.080 | yes |
| 25 bp cut | 123 | **−0.022** | **0.150** | yes |
| 50+ bp cut | 136 | −0.013 | 0.076 | yes |

Basis is *consistently negative* across all three contracts — Polymarket
prints a small but persistent YES-side discount versus Kalshi for the
same FOMC outcome. The 25-bp-cut contract spiked to a 15-cent gap
intraday; well above the 2.05-cent net round-trip cost. Those spikes
are the candidate trades.

### Bayesian combination + costs

The notebook derives the precision-weighted log-odds combination of two
platforms' prices and runs it across the three matched pairs. With
equal precisions the combined estimate is the geometric mean in log-odds
space; with one market 10× more informative, the combined estimate
collapses to that market alone. The transaction-cost model gives a
break-even basis of **2.05 cents** under conservative defaults
(half-spread × 2, 1% Kalshi taker fee, $0.05 Polygon gas amortised over
$100 notional).

## Why this study is structured the way it is

| Choice | Reason |
|---|---|
| Pre-resolution mid-price, not `lastTradePrice` | The Gamma API field `lastTradePrice` reads as the *post-settlement* fill price (1 on every market that has a winner); using it produces nonsense calibration. The right quantity is the last mid in the CLOB price-history series. |
| Spearman / hit-rate calibration, not regression-only | Calibration on a skewed support (lots of high-$p$ favorites, lots of low-$p$ long shots) needs to be eyeballed bin-by-bin, not summarised in a single R². |
| Hand-curated cross-platform pairs | Automated semantic matching across Polymarket and Kalshi schemas would be a project of its own and would introduce noise. Three pairs hand-mapped by inspecting resolution clauses is more honest. |
| Newey-West / robust SEs not yet | Calibration regression on independent, one-shot resolution outcomes — no time-series autocorrelation to correct for. The Diebold-Mariano machinery would be relevant if comparing two competing forecasters of the same event, which is the natural next step. |
| Survivorship caveat openly documented | The 250-market sample is volume-filtered, so calibration on *thin* markets is unmeasured. We expect those to be worse. |

## Repository layout

```
src/
  polymarket.py   Gamma + CLOB ingestion; parquet cache; pre-resolution price helper
  kalshi.py       v2 REST ingestion; correct candlesticks endpoint (str→float parse)
  matching.py     Hand-curated April-2026 FOMC contract pairs
  calibration.py  Brier decomp, reliability curve, long-shot bias OLS
  bayes.py        logit/inv_logit; precision-weighted price combination
  costs.py        First-order Polymarket × Kalshi round-trip cost model
  run.py          End-to-end pipeline → results/
tests/
  test_calibration.py  9 unit tests: Murphy identity, perfect-forecast,
                       known long-shot slope, logit round-trip, etc.
notebooks/
  prediction_markets_research.ipynb   Executed walkthrough with all charts
results/
  reliability_curve.{csv,png}, longshot_bias.png, cross_platform_pairs.png,
  pair_*.csv, summary.json
```

## Reproducing the results

```bash
pip install -r requirements.txt
python -m src.run             # ~2 minutes end-to-end on a fresh cache
pytest tests/ -v              # 9 unit tests
```

All API calls are cached to `results/cache/` on first run. The cache
makes subsequent runs offline and deterministic and is excluded from
git so future contributors re-pull live data.

## What this study does *not* claim

- That a 2-cent break-even cost is what an *institutional* arbitrageur
  faces. Maker fills on both platforms tighten the cost meaningfully;
  the conservative defaults are aimed at small-notional reproducibility.
- That the favorite-longshot reversal generalises. The result is on
  Polymarket's volume-filtered universe and may invert in lower-volume
  segments or in non-election categories.
- That the basis sign is structural. With three matched contracts on a
  single FOMC meeting the sign is consistent, but not the kind of
  evidence you'd run a desk on alone. The next iteration would pool
  basis across many FOMC meetings and across categories.

## Next steps

1. **Tick-data version.** Replace daily candles with the Polymarket CLOB
   WebSocket and Kalshi WebSocket feeds. Basis dynamics live at the
   millisecond, not the day.
2. **Live monitor.** Tail both feeds, surface a basis breach when net
   edge clears the cost model, route order tickets via each platform's
   trading API.
3. **Per-market precision.** Estimate $\tau_A, \tau_B$ from realised
   basis dispersion around resolution rather than assuming equal weight.
4. **Resolution-timing risk model.** Kalshi cash-settles in USD on the
   resolution date; Polymarket settles in USDC on Polygon after the UMA
   oracle reports. The gap is a real source of carry — and sometimes
   a real source of edge.

## References

- Brier, G. W. (1950). *Verification of forecasts expressed in terms of
  probability.* Monthly Weather Review.
- Murphy, A. H. (1973). *A new vector partition of the probability
  score.* Journal of Applied Meteorology.
- Wolfers, J. & Zitzewitz, E. (2004). *Prediction markets.* Journal of
  Economic Perspectives.
- Snowberg, E. & Wolfers, J. (2010). *Explaining the favorite-long shot
  bias: Is it risk-love or misperceptions?* JPE.

## API endpoints used

| Platform | Endpoint | Use |
|---|---|---|
| Polymarket | `gamma-api.polymarket.com/events` | Top events by volume + sub-markets |
| Polymarket | `gamma-api.polymarket.com/markets?slug=…` | Specific market lookup |
| Polymarket | `clob.polymarket.com/prices-history` | Daily mid-price history per token |
| Kalshi | `api.elections.kalshi.com/trade-api/v2/markets?event_ticker=…` | Markets within an event |
| Kalshi | `api.elections.kalshi.com/trade-api/v2/series/{s}/markets/{m}/candlesticks` | Daily candle history |

---

Data is end-of-day public market data only. Nothing in this repository
is investment advice or a recommendation to trade any contract.
