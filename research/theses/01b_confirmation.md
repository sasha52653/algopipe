# Thesis 1b: confirmation on 2026

Written 2026-12-06 after 1b's development test (market cascades: +0.98% over 12h, t 2.78; +0.42% over 4h, t 2.05)
and before looking at any 2026 data for it. Same definitions as 01b_cascades_hourly.md, unchanged. Window:
Hyperliquid 2026-01-01 to 2026-09-14 (complete archive days; open interest is missing on most later hours).

## Predictions
- K1: after a market cascade, the equal-weight market return over the next 12 hours (entry at the close of the hour
  after the event) is positive with t >= 2, OR over the next 4 hours positive with t >= 2.
- K2: the 12-hour mean after market cascades is above the 12-hour mean over all hours.
- K3: coin cascades in the third with the largest open-interest drop have a positive next-hour raw return.

## Verdict rule
Confirmed if K1 holds and at least one of K2, K3. Then one strategy is built (buy the market after a market cascade,
hold about 12 hours). Otherwise dropped.
