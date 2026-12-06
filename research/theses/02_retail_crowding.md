# Thesis 2: crowded leveraged positions underperform

Written 2026-12-06, before any test. Data: Hyperliquid 4h, 2023-07-01 to 2026-01-01 only (2026 is not touched).

## Mechanism
Retail traders chase coins that have risen, with leverage, on perps. Their buying pushes the perp above spot, funding
rises, and open interest grows. A position that is crowded, levered and expensive to hold is fragile: the marginal
buyer is already in, the carry bleeds, and any dip forces exits. So the most crowded longs underperform. The mirror
holds for crowded shorts (very negative funding with rising open interest).

## Who loses, and why it persists
The late leveraged trend-chasers lose (funding plus the unwind). It persists because the behaviour is stable (attention
and extrapolation), and because the other side must hold a short in a rising coin and wear the squeeze risk.

## Definitions (fixed)
- Universe: coins with 7-day average dollar volume >= $1M at the bar; measured once a day (the 00:00 bar).
- Funding level: funding summed over the previous 18 bars (3 days), ranked across the universe at the bar.
- Rising open interest: open interest (coins) up over the previous 42 bars (7 days).
- Crowded long: funding rank in the top 10% AND open interest rising.
- Crowded short: funding rank in the bottom 10% AND open interest rising.
- Outcome: log return over the next 18 and 42 bars (3 and 7 days) minus the universe's equal-weight mean, and the
  same net of the funding paid or received over those bars.
- Statistics: one observation per day (the mean over that day's crowded coins), t-statistic across days, using every
  3rd / 7th day for the 3 / 7 day horizons so observations do not overlap.

## Predictions
- P1: crowded longs have a negative market-adjusted return over the next 3 and 7 days.
- P2: it is more negative than for high funding without rising open interest (crowding, not funding alone).
- P3: crowded shorts have a positive market-adjusted return.
- P4: dose-response: the return falls monotonically across funding-rank quintiles among coins with rising open interest.
- P5: among crowded longs, the third with the highest premium (perp richest to oracle) does worst.

## Verdict rule
The mechanism is taken as visible if P1 or P3 holds with t >= 2 on at least one horizon and at least two of the other
predictions point the predicted way. Otherwise the thesis stops here.
