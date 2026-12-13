# Audit handoff: an LLM-driven search for systematic crypto strategies

You are asked to audit a research pipeline, as an independent and sceptical reviewer. The people who built it want to know
where it is wrong, not where it is right. Nothing here is live money: the only thing running is paper trading.

Written 13 December 2026. The source files that matter are appended after this document, in full.

## 1. What the pipeline is

A deterministic backtester (`src/bt`) and, on top of it, a search (`src/pilot`) in which three language models from
different vendors (a "council") propose trading ideas and fixed code measures and judges them. No model decides what
passes. The target is Hyperliquid perpetual futures (about 60 coins above $2M daily volume); Binance perpetuals (about
300 such coins, history from 2020) are used for development and replication.

Costs in every test: taker fee 4.5 bps + 5.9 bps slippage per side, and funding on every position at the recorded rate.
Bars are 4h and 1d. A signal computed at a bar's close is traded at that close (`delay_bars: 0`); a robustness run trades
one bar late.

### 1.1 The unit of search: a claim

A member answers a typed task with a CLAIM: a mechanism (who is forced to trade, who takes the other side, why the
price has not adjusted) and 3 to 6 PREDICTIONS, each a formula in a small expression language with a small grid of
parameters and holding periods. Exactly one prediction is "main"; at least one is a placebo that must show nothing.
Two kinds of test (`mech.py`, `loop.ic_profile`, `mech.timing_profile`):

- **cross**: at each bar rank the coins by the formula, long the top fifth, short the bottom fifth, equal weight, hold h
  bars; costs on names replaced; t-statistic on non-overlapping holds.
- **timing**: the formula's sign is a position per coin per bar, held h bars; mean net return per trade, t clustered by
  blocks of max(h, one day) bars.

Every variant of the grid is measured and the MEDIAN variant is judged (never the best).

### 1.2 The checks, in order

1. **Development.** Main prediction: median t >= bar, at least 60% of variants positive after costs, and the effect
   before costs at least 2x its trading costs. Placebos must show nothing; at least half of the side predictions must
   hold. The bar is `z_needed(tries)` = inv_cdf(1 - 0.0228 / tries), i.e. 2.0, 2.28, 2.43 ...; a "counted" data query
   that looked at returns during the member's session counts as a try. In the latest campaign the bar is also at least
   the "luck bar" of the whole tree, inv_cdf(1 - 1/(N+1)) for N claims measured so far (`mech.luck_bar`).
2. **Replication** on the other exchange: the main prediction unchanged; median t >= 1 in the predicted direction.
3. **Confirmation** on a hidden window (Hyperliquid, 21 March to 24 November 2026): the main prediction, once; the
   council sees pass or fail only.
4. **Strategy judgement** on the same hidden window, once: the book of the main prediction, tuned walk-forward on
   development (re-picked every 61 days on the trailing 240 days). Pass = net > 0 with t >= 1, net > 0 with costs
   doubled and with trades one bar late, no coin above 35% of the profit.
5. **Paper trading** on live data.

### 1.3 Other parts

- **Machine screen** (`enumerate.py`): thousands of simple formulas x horizons, one Benjamini-Hochberg control at 10%;
  survivors are shown to the council as anomalies to explain, with a higher bar.
- **Observe mode** (`observe.py`): a member's turn is a session of queries against development data. "Free" queries
  never read later returns; "counted" ones do and raise the bar.
- **The learned model ("model C")**: LightGBM on 64 price/volume inputs, label = 3-day market-neutral forward return,
  retrained every 90 days on all earlier Binance and Hyperliquid data; long 5 / short 5 on Hyperliquid, held 3 days.
  Built before the council work; its books are the ones in paper trading.

## 2. What has been run, and what came out

| Campaign | Development venue | Claims | Coherent on development | Reached strategy judgement | Passed |
|---|---|---|---|---|---|
| Hyperliquid mechanism trees (2) | Hyperliquid 2023-26 / accounts 2025-26 | 256 | 22 | 5 validation looks | 0 |
| Joint 1 (no data access) | Hyperliquid 2024 to Mar 2026 | 217 | 6 | 2 | 0 |
| Joint 2 (observe mode) | same | 101 | 7 | 1 | 0 |
| Joint 3 (merged hidden window) | same | 151 | 1 | 0 | 0 |
| Spot-market tables | same | 120 | 2 | 2 | 0 |
| Order-book depth table | same | 119 | 0 | 0 | 0 |
| Binance-first | Binance Jun 2021 to Mar 2026 | 117 | 20 | 1 | 0 |

Total model spend on these campaigns about $250. Specific results an auditor should know:

- **Trend** (two-week momentum and relatives) was the only effect that repeatedly held on Hyperliquid development
  (t about 2 to 3). Three trend-type books lost on the hidden months on Hyperliquid. The same four trend signals,
  combined, earned +71%/yr (t 1.25) on BINANCE in the same hidden months.
- **Funding carry** (short high funding / rich perp-over-spot basis): 15 claims with t 2.4 to 4.8 on Binance over five
  years; absent on Hyperliquid (replication t between -0.95 and 1.0).
- **Weak-signal library** (`research/library/build.py`): 18 daily signals with the same sign on both venues, equal
  weight, nothing tuned. Binance development +57%/yr (t 4.29), Hyperliquid development +49% (t 3.53); hidden months on
  Hyperliquid -1.1% (t -0.05); on Binance in the same months +6.5% (t 0.16), made of -52% price return and +68% funding.
- **Model C walk-forward** (`research/modelc/features.py`), October 2024 to 24 November 2026, out-of-sample predictions:
  +67.9%/yr, t 3.33; by year 2024 Q4 -6%, 2025 +63% (t 1.70), 2026 +89% (t 3.71, Sharpe about 3.9, max drawdown 7.9%).
  Adding 13 spot/funding inputs made it worse (+42%, t 2.17). A grid of 24 book designs on fixed predictions chose the
  existing 5-name book.
- **Paper trading** since 4 December 2026 (9 days): the model books +6.5% to +8.2%, a hedged variant -2.2%.
- **Account-level study** (every Hyperliquid fill, 563 days): takers lose about 3 bps within a minute of a trade to
  resting orders; losing accounts' losses do not persist (rank correlation of timing skill month to month 0.06).
- **Maker execution** for the two slow signals did not help: fills come when the price is moving against the order.

## 3. What we already suspect is wrong or weak

1. **The hidden window is no longer clean.** 21 March to 24 November 2026 on Hyperliquid has now judged about 10
   strategies and confirmed or rejected about 25 claims. The council never saw numbers, but the pipeline's DESIGN was
   changed several times after seeing results there (window merged from 6+2 months to 8; pass thresholds changed).
2. **Selection in the library.** Its 18 signals were chosen from 91 on the same development years on which the combined
   book was then scored.
3. **Model C's 2026 Sharpe of about 4.** Predictions are walk-forward, but the model's design (inputs, label, hold,
   5 names) was settled late in 2026. We do not know how much of 2026 leaked into those choices.
4. **Power.** t is roughly Sharpe x sqrt(years): 2.2 development years on Hyperliquid cannot see a Sharpe below about
   1.35; the 8 hidden months cannot confirm one below about 1.2 at t >= 1.
5. **One venue's regime.** Everything failed on the same eight months. We cannot separate "false" from "bad period".
6. **Costs are a flat assumption** (10.4 bps a side for every coin and size). No market-impact or capacity model.
7. **The council clusters.** The duplicate check blocks identical formulas (numbers blanked), not relatives; one campaign
   spent most of its budget on fifteen versions of funding carry.

## 4. What we want from you

Please be concrete and adversarial. For every finding give: what is wrong, where (file and function), why it matters
for the conclusions in section 2, and how to test or fix it. Rank findings by how much they could change a conclusion.

A. **Look-ahead and leakage in the code.** Read the appended source for any path by which a signal, a universe filter,
   a label, a feature, a snapshot table, a tuning step or a model refit can see data from after the bar it trades.
   In particular: `ic_profile` and `timing_profile` (forward returns, funding, the universe mask), the expression
   evaluator's time-series and cross-section functions, external tables with `max_age_hours`, the walk-forward model
   training (purge between training labels and the test block, the label's horizon, features that use the full sample
   such as ranks, volatility buckets or betas), the walk-forward tuner, and `delay_bars: 0`.
B. **The statistics.** Is judging the median variant sound? Is the t on non-overlapping holds computed correctly? Is
   clustering in `timing_profile` adequate? Is the luck bar a reasonable multiple-testing control for a sequential,
   adaptive search, and what would you use instead? Is replication at t >= 1 too lax or too strict? What is the real
   false-positive and false-negative rate of the whole funnel, roughly?
C. **Model C.** Is a Sharpe near 4 for 2026 credible given the code? Where would you look for leakage first? Design a
   test that could falsify it with the data we hold (Binance and Hyperliquid bars and funding from 2020 / 2023).
D. **The search design.** Given that 708 claims produced nothing tradeable on Hyperliquid, is the design wrong, the venue
   wrong, or the question wrong? What would you change first? Is there a better use of the same budget?
E. **The Binance findings.** Carry and trend both look real on Binance. What should be checked before believing that
   (survivorship in the coin list, delisted contracts, funding conventions, the cost assumption on small coins)?
F. **Anything we did not ask.** Errors of reasoning in sections 2 and 3, things a practitioner would never do, missing
   controls.

Format: a ranked list of findings (most consequential first), then answers to A to F, then the three experiments you
would run next, each with a pass/fail rule fixed in advance. Say plainly where you could not verify something from the
source given. Do not soften conclusions.
