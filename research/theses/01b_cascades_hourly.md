# Thesis 1b: liquidation cascades overshoot, measured at hourly resolution

Written 2026-12-06 as a declared revision of thesis 1, which found nothing on 4h bars (t -1.0). The likely reason is
resolution: a cascade and its rebound can finish within one 4h bar, and thesis 1 removed the market's move, while
cascades are usually market-wide. This revision changes only those two things. Development data only
(2023-07-01 to 2026-01-01); hourly bars from the S3 archive (mark price and open interest at each hour's last
1-minute snapshot).

## Definitions (fixed)
- Universe: coins with 24h traded volume >= $1M at the hour.
- sigma: standard deviation of 1h log returns over the previous 336 hours (14 days), ending one hour earlier.
- Coin cascade: 1h return <= -3 sigma AND open interest (coins) falls >= 3% in the same hour.
- Coin control drop: 1h return <= -3 sigma AND open interest change > -0.5%.
- Market cascade: the hour's median coin return <= -1.5% AND the total open interest in dollars at constant prices
  (sum of coins x previous price) falls >= 2%, with at least 20 coins in the universe.
- Outcomes (tradable entry: from the close of the hour AFTER the event): for coin events, the coin's raw return and its
  return minus the universe mean, over the next 1, 4 and 12 hours; for market events, the equal-weight universe return
  over the next 1, 4 and 12 hours.
- Statistics: events grouped by day (mean per day), t across days.

## Predictions
- P1: after a coin cascade, the raw 4h return is positive (t >= 2 at 1h or 4h or 12h).
- P2: after a market cascade, the market's next 4h return is positive.
- P3: coin cascades rebound more than coin control drops (raw 4h).
- P4: the rebound is larger in the third of coin cascades with the largest open-interest drop.

## Verdict rule
Visible if P1 or P2 holds with t >= 2, and at least one of P3, P4 points the predicted way. Otherwise dropped.
