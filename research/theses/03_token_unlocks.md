# Thesis 3: insider token unlocks are sold ahead

Written 2026-12-06, before computing any return around unlocks. Data: DefiLlama's public emission datasets (unlock
events by allocation, daily schedules) and Hyperliquid daily bars; development period only (events from 2023-07-15
to 2025-12-15, so every window lies in 2023-07..2025-12).

## Mechanism
A cliff unlock releases a known block of tokens to insiders (team, early investors) on a known date. They want to
sell, and the market knows it. Before the date, recipients and those front-running them hedge or sell ahead; the only
practical hedge for most tokens is a short perp. So price drifts down before the unlock, funding turns more negative
as shorts pay to hedge, and by the unlock date the selling is largely priced in.

## Who loses, and why it persists
Holders who ignore the calendar, and longs collecting funding from the hedgers. It persists because supply schedules
are published but scattered, and because recipients' selling is real flow that someone must absorb.

## Definitions (fixed)
- Events: DefiLlama unlock events with unlockType "cliff" and kind "scheduled" (one-time releases, not gradual
  vesting), dated by UTC day; allocations on the same token and day are summed.
- Insider events: categories "insiders" or "privateSale". Other events: "ecosystem", "airdrop", "publicSale",
  "community", "farming", "staking", "liquidity".
- Size: tokens released that day / tokens unlocked just before it (sum of all allocations' cumulative unlocked in the
  token's daily schedule on the previous day). An event counts if size >= 1%.
- Matching: DefiLlama's CoinGecko id -> CoinGecko symbol -> the Hyperliquid perp of that symbol (k-prefixed coins
  for 1000x units); the coin must have daily bars over the whole window.
- Returns: simple returns from daily closes, minus the equal-weight simple return of the Hyperliquid universe (coins
  with 7-day dollar volume >= $1M) over the same days. Pre window: close of day -15 to close of day -1. Post window:
  close of day -1 to close of day +14 (day 0 is the unlock day).
- Statistics: events on the same day averaged; t across days.

## Predictions
- U1: insider events of size >= 1%: the pre-window market-adjusted return is negative with t <= -2.
- U2: the largest third of insider events by size has a lower pre-window return than the smallest third.
- U3: insider events have a lower pre-window return than other events of size >= 1%.
- U4: before insider events, funding over days -7 to -1 is lower than the coin's own funding over days -90 to -30.
- U5: the post window shows no further significant decline (|t| < 2), i.e. the selling is priced in by the date.

## Verdict rule
Visible if U1 holds and at least two of U2-U4 point the predicted way. Only then is a strategy considered (short
ahead of large insider unlocks, cover at the date), and it would be checked on 2026 events before paper trading.
