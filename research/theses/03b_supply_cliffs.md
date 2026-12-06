# Thesis 3b: scheduled supply cliffs are sold ahead, whoever receives them

Written 2026-12-06 after thesis 3's development test, which it comes from: before cliff unlocks of >= 1% of supply,
prices fell vs the market over the prior 14 days (insider cliffs -3.03%, t -3.87, median -3.07%; larger unlocks
-4.64%; other recipients' cliffs -4.59%, t -3.34), with no further fall after the date and no change in funding. So
the decline is not specific to insiders and does not run through perp hedging. Development cannot test this again; it
gets ONE confirmation on 2026 events.

## Mechanism (revised)
A scheduled cliff adds a known block of supply on a known date. Whoever receives it (insiders, airdrop recipients,
ecosystem funds, sale buyers), a share will be sold, and traders sell or stay away ahead of the date, so the price
absorbs the expected selling before the unlock.

## Definitions (thesis 3's, unchanged, except that the two kinds are pooled)
- Events: DefiLlama cliff/scheduled unlocks in categories insiders, privateSale, ecosystem, airdrop, publicSale,
  community, farming, staking, liquidity; same token and day summed across these categories; size = tokens released /
  tokens unlocked the day before; size >= 1%.
- Matching, returns (simple, minus the equal-weight Hyperliquid universe), windows (pre: close of day -15 to close of
  day -1; post: close of day -1 to close of day +14) and statistics (events on a day averaged, t across days): as in
  03_token_unlocks.md.
- Confirmation window: events dated 2026-01-16 to 2026-11-15 (so every window lies in 2026-01-01..2026-11-30).

## Predictions
- V1: the pre-window market-adjusted return is negative with t <= -2.
- V2: the largest third by size falls more than the smallest third.
- V3: the median event is negative (the effect is not carried by a few events).

## Verdict rule
Confirmed if V1 holds and at least one of V2, V3. Then one strategy: short each coin from 14 days before a cliff of
>= 1% of supply to the day before, hedged with the market, checked in a backtest and then paper traded.
