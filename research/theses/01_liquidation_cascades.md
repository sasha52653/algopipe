# Thesis 1: liquidation cascades overshoot

Written 2026-12-06, before any test. Data: Hyperliquid 4h, 2023-07-01 to 2026-01-01 only (2026 is not touched).

## Mechanism
Leveraged longs are liquidated when price falls through their margin. The exchange closes them at market, whatever the
price. That selling pushes price down further and liquidates the next layer. The selling is forced, not informed, so
price ends below where willing sellers would have taken it, and recovers once the forced flow stops.

## Who loses, and why it persists
The liquidated traders lose (they sell the low). Whoever provides liquidity during the cascade earns the rebound. It
persists because leverage is the product: new leveraged traders keep arriving, and liquidity providers need
compensation for catching a falling market, so the overshoot cannot be fully competed away.

## Definitions (fixed)
- Universe: coins with 7-day average dollar volume >= $1M at the bar.
- sigma: standard deviation of 4h log returns over the previous 84 bars (14 days), ending one bar earlier.
- Cascade (long liquidation): 4h return <= -2.5 sigma AND open interest (coins) falls by >= 5% over the same bar.
- Control drop: 4h return <= -2.5 sigma AND open interest change > -1% (a sharp fall without forced closing).
- Squeeze (short liquidation): 4h return >= +2.5 sigma AND open interest falls by >= 5%.
- Outcome: the coin's log return over the next 6 and 18 bars (1 and 3 days) minus the equal-weight mean of the
  universe over the same bars (so a market-wide rebound is not counted), measured from the event bar's close, and
  again from one bar later (a tradable entry).
- Statistics: events averaged within each day, t-statistic across days (cascades cluster in time).

## Predictions
- P1: after a cascade, the market-adjusted return over the next 1 and 3 days is positive.
- P2: it is larger than after a control drop (the forced part is what overshoots).
- P3: dose-response: among cascades, larger open-interest drops (terciles) are followed by larger rebounds.
- P4: mirror: after a squeeze, the market-adjusted return is negative.
- P5: the rebound is larger when the perp's premium to its oracle price is in the lowest third of cascade events
  (forced selling concentrated on the perp).

## Verdict rule
The mechanism is taken as visible if P1 holds with t >= 2 at the tradable entry on at least one horizon, and at
least two of P2-P5 point the predicted way. Otherwise the thesis stops here: no strategy is built.
