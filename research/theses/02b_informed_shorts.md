# Thesis 2b: shorts who pay to stay short are informed

Written 2026-12-06 AFTER thesis 2's development test, whose results suggested it (crowded shorts fell, t -3.5, on
2023-07..2025-12). So the development data cannot test it again. It gets ONE confirmation on data no test has used
for this question: Hyperliquid 2026-01-01 to 2026-09-14 (the asset-context archive is complete to mid-September;
later days are cut short, so open interest would be missing).

## Mechanism
Negative funding means shorts pay longs every hour. A trader who keeps a short open while paying, as more shorts
join (open interest rising), expects the price to fall by more than the funding costs. On many coins the perp is the
only practical way to short (no borrow on spot), so traders with negative information (unlocks, treasury or team
selling, failing fundamentals, exchange delisting risk) concentrate there. Their information arrives in the price over
the next days.

## Who loses, and why it persists
Longs who take the other side for the funding income lose the decline. It persists because the funding looks like free
yield to carry-seekers and arbitrage desks, and because the informed side's information is private.

## Definitions (fixed; the same as thesis 2's)
- Universe: coins with 7-day average dollar volume >= $1M; measured once a day (00:00 bar).
- Funding level: funding summed over the previous 18 bars (3 days), ranked across the universe.
- Rising open interest: open interest (coins) up over the previous 42 bars (7 days).
- Crowded short: funding rank in the bottom 10% AND open interest rising.
- Outcome: log return over the next 18 bars (3 days) minus the universe's equal-weight mean; also net of the funding
  a long would receive. One observation per day (mean over that day's crowded shorts), every 3rd day.

## Predictions for the confirmation window (2026-01-01 to 2026-09-14)
- C1: crowded shorts' 3-day market-adjusted return is negative with t <= -2.
- C2: it stays negative after the funding a long would receive.
- C3: the lowest funding quintile (open interest rising) has a lower 3-day return than the highest.
- C4: with open interest FALLING instead (shorts leaving), the bottom-decile-funding coins do not fall
  (mean above C1's), so it is the paying, growing short side that carries information.

## Verdict rule
Confirmed if C1 holds and at least two of C2-C4 hold. Only then is one simple strategy built. If it fails, the thesis
is dropped (no re-tests on other windows or definitions).
