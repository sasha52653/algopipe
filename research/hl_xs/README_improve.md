# Improvement program for model C (Binance-trained ranking model for HL perps)

## What was tested
Nine development fits on Binance, 2021-06-01 to 2024-08-01 (current model plus eight changes):
the expanding window from 2020 was refit every 60 days, with training rows on every third 4h bar and 3 seeds.
The protocol (`out/improve_protocol.json`) was frozen before anything was fitted.

| id | change |
|---|---|
| E0 | current model (64 base features, 72h residual target, LightGBM 300 trees / 15 leaves) |
| E1 | squeeze-risk classifier; the 20% most squeeze-prone coins may not be shorted |
| E2a | + 8 funding features |
| E2b | + 18 Binance positioning features (OI, long/short ratios, taker ratio) |
| E2c | + funding features, target net of funding paid |
| E3 | rank blend of 24h / 72h / 7d models |
| E4a | bigger trees (63 leaves, depth 7, 500 trees) |
| E4b | LambdaRank objective (top- and bottom-focused rankers) |
| E5 | train on the top-200 universe, evaluate on the top-100 |

Decision rules:
- **Ranking changes:** adopted if the paired IC gain has t >= 2 and top-5 net is not below E0.
- **P&L changes (E1, E2c):** adopted if top-5 net is above E0, max drawdown is not above E0, and the change wins at least 3 of 4 periods.

## Outcome
No change passed, so model C stands. The protocol allows a confirmation run only for an adopted change, so none was run.
See `out/results_improve_dev.json` and `out/imp_evaldev.log`, or print the table with `python3 report_improve.py`.

## Extra test (outside the protocol)
E2c was tested on Binance 2024-08 to 2026-11 and on HL 2025-03 to 2026-11.
Its pass criteria were written to `out/extra_e2c_spec.json` before fitting.
The result is in `out/results_extra_e2c.json`.

| window | book | current net %/yr (max DD) | E2c net %/yr (max DD) | paired t |
|---|---|---|---|---|
| Binance recent | top-5 | 55.8 (72.9) | 96.9 (60.7) | 1.36 |
| Binance recent | neutral | 9.7 (16.4) | 29.7 (11.0) | 3.73 |
| HL | top-5 | 98.6 (21.8) | 83.5 (15.4) | -1.06 |
| HL | neutral | 21.2 (7.7) | 25.6 (7.8) | 0.94 |

Against the pre-set criteria:
- **Neutral book:** passes; it beats the current model on both windows.
- **Top-5 book:** fails; on HL its net is lower, though its drawdown is smaller.

## Diagnostic
`diag_ic_pnl.py` explains why IC and top-5 P&L disagree. The output is in `out/diag_ic_pnl.json`.

## Reproduce
```
python3 bhist.py list && python3 bhist.py klines && python3 bhist.py funding && python3 bhist.py funding_late
python3 bmetrics.py 0 2 & python3 bmetrics.py 1 2          # Binance 5-min positioning archive -> 4h bars
python3 improve.py prep && python3 improve.py prep200 && python3 improve.py preppos
python3 improve.py fit E0_baseline                          # ... one per experiment (see run_dev.sh)
python3 improve.py evaldev
python3 confirm.py spec && python3 confirm.py fit binance && python3 confirm.py fit hl && python3 confirm.py eval
python3 confirm.py fit binance --extra e2c && python3 confirm.py fit hl --extra e2c && python3 confirm.py eval --extra e2c
```

## Rebalancing mechanics (exploratory, no refits)
`rebal.py` takes the same predictions and builds positions in different ways, on all three windows; results are in `out/results_rebal.json`.
- **Staggering:** a staggered 72h book is exactly the average of the 18 possible all-at-once schedules, with the same costs. All at once, results swing widely with the start bar and drawdowns roughly double.
- **Batching:** trading every 12h gives the same results as every 4h.
- **Hold length:** 24–48h holds earn more in two of three windows but cost 2–3x as much; 5–7 day holds have the smallest drawdowns.
- **Buffer rules:** worse on HL.

## Parameter sweep (`sweep.py`, protocol `out/sweep_protocol.json`, frozen before fitting)
- **Screening:** 52 setups (30 random LightGBM settings and 21 training-setup changes), screened on Binance 2021–24. Results are in `out/sweep/screen.json`.
- **Finals:** two finalists were re-run at full settings (`out/sweep/final.json`). No model change beat the current model on both books, so the model is unchanged.
- **Book settings** (`out/sweep/book.json`): the top-5 book stays at 5 coins, equal weight. The neutral book's candidate is dollar-neutral only, dropping the BTC/alt beta projection.
- **Confirmation** (`out/results_sweep_confirm.json`): the dollar-neutral neutral book beat the current one on both windows:
  - Binance 2024–26: 9.8 → 12.5 %/yr, max DD 16.4 → 12.8;
  - HL: 21.2 → 25.8 %/yr, max DD 7.8 → 8.1.

  On HL, part of the gain is a small short-alt tilt (beta −0.08).

## Tokenized equities on HL (`equities.py`; spec `out/equities_spec.json` frozen before fitting)
- **Universe:** trade.xyz HIP-3 markets passing the liquidity filter, excluding commodities, FX, bonds and 3x ETFs, with XYZ100 as the factor. The test runs 2026-01-14 to 2026-11-25, with 17 to 63 eligible names.
- **Model C applied as-is:** no predictive power over the full window (IC −0.009). Top-5 book +7.0 %/yr at 7.5 bps and −4.5 at 15 bps; neutral book +1.7 at 7.5 bps and −9.6 at 15 bps. It fails the pre-set criteria.
- **Equities-only model and simple reversal or momentum rules:** also fail.
- **After the fact:** from mid-June (35–63 names), model C's top-5 book made +50 %/yr, but with IC t of only 1.2, and a plain one-week reversal rule made +45. Treat this as a lead to re-test, not as evidence.
- Results are in `out/results_equities.json`.

## Drawdown control for the top-5 book (exploratory; already-used windows; no refits)
- **Causes** (`dd_attrib.py`, results in `out/dd_attrib.json`): in 2 of 3 windows, the worst drawdown came from short squeezes plus funding paid on crowded shorts; on Binance 2025, MYX and PIPPIN alone cost 63 points. On HL it came from a market crash in which the long picks fell more than the shorts.
- **Overlays** (`dd.py`, results in `out/results_dd.json`): most cut drawdown roughly in proportion to the return they give up. Removing BTC/alt beta made it worse everywhere.
- **Stop-losses** (`dd2.py`, results in `out/results_dd2.json`): closing a short after a 2.5-sigma 3-day adverse move gave the same or higher net and a higher Sharpe in all three windows. Drawdown fell on both Binance windows and rose slightly on HL.

## Short stop + net-of-funding target together (`combo_stop.py`, results in `out/results_combo_stop.json`)
- **Top-5 book:**
  - Binance 2021–24: 76.6 vs 74.1 %/yr (max DD 13.9 vs 16.1).
  - Binance 2024–26: 110.6 vs 55.0 (max DD 42.5 vs 72.9).
  - HL: 82.3 vs 96.7 (max DD 17.1 vs 21.8), with Sharpe 3.08 vs 3.09.
  - The pre-set bar (higher Sharpe and lower drawdown on all three windows) was missed only on HL Sharpe.
- **Neutral book:** the net-of-funding target was better on all three windows.

## Tail-focused training and new information (`tails.py`, protocol `out/tails_protocol.json`, frozen before fitting)
Developed on Binance 2021–24 against the current model (IC 0.050, top-5 74.7 %/yr, neutral 27.0). Results are in `out/results_tails_dev.json`.
- **Wider clip (±6, none):** IC and top-5 both lower (71.8 and 69.9). With ±2 also worse on top-5, ±4 is the best tested clip.
- **Weighting rows by move size:** much worse (IC 0.014, top-5 55.3).
- **Tail classifiers (top/bottom 10%):** IC 0.071 but top-5 54.8.
- **5-minute intrabar features** (`b5m.py`, 24 features): IC unchanged, top-5 70.8, neutral 30.6 (paired t 1.9).
- **Listing age:** worse (top-5 52.6).
- Nothing passed, so no confirmation was run.

## Neural net and ensemble (`nn.py`, protocol `out/nn_protocol.json`, frozen before fitting)
- **Setup:** MLP on the same 64 features and target, developed on Binance 2021–24. Results are in `out/results_nn_dev.json`.
- **MLP alone:** IC 0.043 vs 0.050; top-5 40.4 vs 74.7 %/yr; neutral 18.1 vs 27.0.
- **50/50 rank ensemble with the trees:** IC 0.050, unchanged; top-5 55.4; neutral 24.4.
- **Overlap:** the MLP's rankings correlate 0.70 with the trees'.
- Neither passed, so no confirmation was run.

## Sequence model on raw bars (`seq.py`, `evalseq.py`, protocol `out/seq_protocol.json`; run on a RunPod RTX 4090)
- **Setup:** a transformer over the last 84 4h bars of 9 raw channels, on the same rows (checksum-verified), target and walk-forward. Results are in `out/results_seq_dev.json`.
- **Raw bars only:** IC 0.023; top-5 9.7 %/yr (max DD 83); neutral 0.2.
- **Raw bars plus the 64 features:** IC 0.028; top-5 41.5; neutral 16.8.
- **50/50 ensemble with the trees:** IC 0.045; top-5 45.1; neutral 20.4.
- **Current model (refit on the pod):** IC 0.050; top-5 74.7; neutral 27.0.
- Nothing passed.

## Cross-asset sequence model with pretraining (`seq2.py`, `evalseq2.py`, protocol `out/seq2_protocol.json`; RunPod RTX 4090)
- **Results:** in `out/results_seq2_dev.json`.
- **X1, cross-asset attention:** IC 0.016; top-5 11.1 %/yr.
- **X2, plus masked-patch pretraining:** IC 0.021; top-5 −11.1.
- **X3, plus the 64 features:** IC 0.029; top-5 28.5.
- **Ensemble with the trees:** IC 0.045; top-5 49.1.
- **Current model:** IC 0.050; top-5 74.7.
- Nothing passed. Every deep variant made money only in 2021 and lost or stalled in 2023–24.

## New kinds of data (`bnew.py`, `newdata.py`, protocol `out/newdata_protocol.json`, frozen before fitting)
- **Data:** Binance perp premium index (4h, all 710 coins), Binance spot markets (463 coins have one), Crypto Fear & Greed (daily).
- **Development (Binance 2021–24; `out/results_newdata_dev.json`):** none passed the rule.

  | variant | IC (t of gain) | top-5 %/yr | neutral %/yr |
  |---|---|---|---|
  | current | 0.050 | 74.7 | 27.0 |
  | + premium | 0.053 (1.1) | 72.3 | 33.3 (t 2.3) |
  | + spot | 0.049 (−0.5) | 71.0 | 28.1 |
  | + Fear & Greed | 0.049 (−0.3) | 65.7 | 29.7 |
  | all | 0.054 (1.0) | 62.5 | 33.7 |

- **Extra test (outside the protocol):** premium for the neutral book; criteria in `out/newdata_extra_spec.json`, results in `out/results_newdata_extra.json`.
  - Binance 2024–26: neutral 9.3 vs 9.7; IC gain t 2.7; top-5 59.0 vs 55.8.
  - HL: neutral 15.1 vs 21.2; top-5 66.0 vs 98.6.
  - Funding paid rose instead of falling. The test fails.

## Funding carry (long spot, short perp; `carry.py`, `hlcarry.py`; results in `out/carry/`)
- **Binance, 2020–2026 (`carry.py`):**
  - Static BTC+ETH: 12.2 %/yr on notional, Sharpe 8.7, max DD 2.2%. By year: 20.7, 34.0, 2.4, 7.8, 12.5, 5.0, 2.0.
  - Rotating daily into the highest-funding altcoins loses money (costs, plus the perp–spot gap closing).
  - Sticky altcoin rotation: about 9–10 %/yr, but negative in 2025–26.
- **HL perp vs Binance spot, 2024-08..2026-11 (`hlcarry.py`):**

  | setup | HL net %/yr | Binance perp, same window |
  |---|---|---|
  | static BTC+ETH | 9.3 (Sharpe 10.1, max DD 0.2%) | 4.6 |
  | sticky top-10 alts (enter 7d funding > 20%, exit < 5%) | 8.1 on all capital, 17.4 on deployed (46% deployed) | 0.7 |

  - HL funding is about twice Binance's: BTC 10.3 vs 5.0 %/yr, ETH 9.3 vs 4.8.
  - Last four quarters: HL static BTC+ETH about 6 %/yr on notional, Binance about 3.
- **Data fix:** HL BTC funding history (`data/funding/BTC.json`) was incomplete (2025-03..2026-08) and was re-downloaded in full.

### Hedging the high-funding coins (`hlcarry2.py`, `hlspot.py`; results in `out/carry/results_hl2.json`, `results_hlspot.json`)
- **Where high HL funding sits** (coins whose past-week funding is above 20 %/yr):

  | hedge available | share of funding | average funding while high |
  |---|---|---|
  | liquid Binance spot | 63% | 35 %/yr |
  | Binance perp only, no spot | 26% | 40 %/yr |
  | no Binance listing (HYPE, LAUNCHCOIN, CASHCAT, PURR, MNT…) | 11% | 49 %/yr |

- **Hedging with a Binance perp instead of spot** (you earn the HL minus Binance funding spread):
  - All coins: 6.0 %/yr, Sharpe 3.6.
  - Coins without Binance spot only: 2.3 %/yr. Binance funding on those coins is high too, so the spread is small.
- **HL spot as the hedge, same exchange:**
  - HYPE: 19.9 %/yr, Sharpe 8.0, max DD 0.8%, about 9 %/yr in the last four quarters, $98M/day spot volume.
  - PURR: 29.6 %/yr but max DD 20% and only about $2M/day volume.
- **Coins with no hedge, BTC beta hedge only:** −2.9 %/yr, max DD 32%. The coin's own price moves swamp the funding.

### Worked case: a coin paying 1%/day to shorts (`fund1pct.py`; results in `out/carry/results_1pct.json`, `events_1pct.csv`)
- **Setup:** Binance perp plus Binance spot, 2020–2026, 209 events on 107 coins. Entry when the past 24h funding is at least 1%; exit when it falls below 0.1%/day; 0.3% round-trip costs.
- **Frequency:** 187 of the events were in 2021; only 9 in 2024–26.
- **Outcome:** median hold 4.8 days; funding collected 2.0% median (3.6% mean); net 1.85% median (3.2% mean); 88% of events profitable.
- **Funding fades fast:** the first day already pays only 0.44% (median).
- **Moves against the short leg:** median 19%; over 50% in 22% of events; over 100% in 8%.
- **Basis tail:** −30% on ALPACA (2025, around its delisting) and AMB.
- **On HL:** 47 such events since 2024-08 (still about 18 a year), but median perp volume is $0.9M/day, funding is 1.1% median over 2.3 days, and most have no spot hedge.

### Three more ways to collect funding (specs written before each run, in `out/carry/`)
**6. Funding as a factor, no spot hedge (`ffactor.py`, `results_ffactor.json`): fails.**
- Books ranked on minus trailing funding (3, 7 or 30 days), same rules and costs as the model books.
- The top-5 version collects 33–178 %/yr of funding but loses more than that on price in all three windows (net −5 to −74 %/yr, max DD 68–206%).
- The neutral version nets about zero on Binance 2021–24 and on HL, and +13 to +24 %/yr on Binance 2024–26 only.
- A 50/50 rank blend with the model is worse than the model for the top-5 book everywhere. For the neutral book it is better only on Binance 2024–26 (22.9 vs 9.7) and worse on the other two.

**7. Predicting funding (`fundpred.py`, `results_fundpred.json`): better forecast, no better trade.**
- LightGBM, walk-forward by year, predicting the next 24h of funding on Binance: R2 0.38 vs 0.20 for "same as the past 24h"; the premium-formula estimate is worse than both.
- Past funding overstates the next day in the tail: when the past 24h paid at least 0.5%, the next 24h paid 0.55% on average against 0.75% just paid.
- Fresh spikes are not predictable: in 2024–26 the model flagged 12% of them.
- Trade with entry on the forecast at 0.5%/day: 357 events vs 636, mean net 4.6% vs 3.0%, total net lower (1,640 vs 1,923 points). The forecast never reaches 1%/day.
- Since 2022 the trade is poor on either signal: past-funding entry at 0.5% made 0.6% per event (55 events); at 1% there were 4 completed events averaging −12% (delisting-related price gaps).

**8. Tokenized-stock perps on HL vs the real share (`eqfetch.py`, `eqcarry.py`, `results_eqcarry.json`): works, modest.**
- 73 US-listed names, 2025-10 to 2026-11; daily marks at the US close; stock prices and dividends from Yahoo.
- Funding averaged 8.7 %/yr across names and was negative on 6.6% of name-days.
- All names equal-weight: 7.6 %/yr net at 7.5 bps (6.2 at 15 bps).
- Eight mega-caps and indices: 7.3 %/yr.
- Sticky top-10 by funding: 9.9 %/yr on all capital, 13.6 on deployed capital.
- With exact hourly marks (2026-05 onwards): Sharpe 4.6–6.6, max DD 0.3–0.5%. Before that the perp is marked up to 1h before the stock close, which inflates daily noise but not totals.
- Recent months: about 0.35–0.5% a month.
- While the stock market is closed, the perp rose more than 11.7% in 1% of name-nights (max 29%).

**6 + 7 combined (`fcombo.py`, spec `out/carry/fc_spec.json`, results `out/carry/results_fcombo.json`).**
- **Signal:** model forecast minus forecast 72h funding, in the model's units (funding divided by sigma x sqrt(18)). The funding forecast is either the past 72h or a walk-forward LightGBM forecast (correlation with realised 72h funding: 0.58 on Binance, 0.55 on HL).
- **Neutral book** (predicted funding, weight 1) against the model:

  | window | adjusted net %/yr (Sharpe) | model net %/yr (Sharpe) | paired t |
  |---|---|---|---|
  | Binance 2021–24 | 27.9 (2.76) | 27.0 (2.67) | 0.4 |
  | Binance 2024–26 | 16.2 (1.31) | 9.7 (0.80) | 1.1 |
  | HL | 22.0 (1.91) | 21.2 (1.72) | 0.1 |

  It meets the pre-set bar (better net and Sharpe on all three), but no gain is statistically clear. The net-of-funding target (E2c) did better on the two later windows: 29.7 and 25.6.
- **Top-5 book:** not better. 74.4 vs 74.7, 56.1 vs 55.8, and 72.6 vs 98.6 on HL.
- **Past vs predicted funding:** predicted is better for the top-5 book in all three windows; for the neutral book it is better in two of three.
- **Funding forecast alone, no model:** loses, the same as test 6.

### Spread convergence: perp above spot (`spread.py`; results in `out/carry/results_spread.json`, `events_spread.csv`)
- **Setup:** Binance perp vs Binance spot on 4h closes, both markets trading and over $1M/day. Short perp and long spot when the perp is at least X% above spot; exit when the gap is under 0.1% or after 30 days; 0.3% round-trip cost.
- **Gap of 0.5% or more:** 2,315 events, 97.5% closed, median half a day, mean net +0.84%. By year: 2020 +0.65, 2021 +1.19, 2022 +0.03, 2023 +0.69, 2024 +0.09, 2025 −0.53, 2026 +0.48.
- **Since 2022:** 628 events, mean net +0.27% (−0.03% at 0.6% cost); funding during the hold averaged −0.13%.
- **Gap of 1% or more, since 2022:** 118 events, mean net 0.0%.
- **Worst cases:** −25% to −46% (HFT, AMB, FLOW), where spot and perp stopped tracking each other.
- **Caveat:** 4h closes miss short-lived intrabar gaps.

### ML model for the perp-spot spread (`spreadml.py`, spec `out/carry/sm_spec.json`, results `out/carry/results_spreadml.json`)
- **Setup:** LightGBM forecast of the next-24h P&L of short perp + long spot (convergence + funding); 30 features; Binance, 311 coins; walk-forward by year.
- **Forecast quality, 2022–2026:** correlation 0.76 with the realised 24h P&L; 0.57 for the convergence part alone (0.05 for the naive "gap closes fully"). Forecasts of 0.5% or more averaged 0.74% and realised 0.62%.
- **Trade, 2022–2026** (enter at forecast >= 0.5%, exit below 0.1%, 0.3% round-trip cost): 605 trades, mean net +0.34%, total +203 points, against +167 for the gap rule and −60 for the funding rule.
  - At 0.6% cost: total +21.
  - Executed one 4h bar late: total −339.
  - Net per day held: 0.57%, against 0.68% for the gap rule.
  - Funding contributes 0.06% per trade; the median hold is 4 hours.
  - Worst trade: −45.6%.
- **Outcome:** fails the pre-set bar (one-bar-late and per-day tests). The predictable convergence happens inside the first 4 hours, so 4h bars cannot trade it.

### 1-minute perp-spot spread model (`out/carry/m1spread.py`, spec `m1_spec.json`, summary `results_m1.json`; RunPod 32-vCPU CPU pod)
- **Data:** Binance perp + spot 1-minute bars and funding, 2024-01..2026-10. Ex-ante quarterly universe (284 coins); 3.7M candidate minutes (gap of 0.15% or more, or a funding settlement within the hour).
- **Model:** LightGBM forecast of the 60-minute P&L, refit quarterly; test from 2024-07. Correlation 0.21 (the naive gap 0.01). Forecasts of 0.5% or more realised 0.37%, against 0.67% predicted.
- **Trade at forecast >= 0.5%, 0.3% cost:** 18,813 trades, median hold 3 minutes.

  | delay | mean net per trade |
  |---|---|
  | 1 min | +0.30% |
  | 2 min | +0.18% |
  | 5 min | −0.04% |

  The gap rule loses at 0.3% cost even with a 1-minute delay. Funding contributes nothing.
- **Fails the pre-set bar:** negative at 5-minute delay; 2024H2 was not positive.
- **Why the profit is not real:**
  - Median spot volume in the hour before entry was $7k.
  - 97% of the profit came in 2026 Q1–Q3, and one third from TRU alone (with GTC, ATA, HFT next): thin spot markets with stale last-trade prices.
  - With at least $100k of spot volume in the prior hour: 468 trades in 2.3 years.

## Four strategies related to the top-5 book (`strat4.py`, `strat4_diag.py`; spec `out/strat4_spec.json`, frozen before running)
Results are in `out/results_strat4_t12.json`, `out/results_strat4_t34.json` and `out/results_strat4_diag.json`. The current books reproduce the earlier numbers (top-5: 74.7 / 55.8 / 98.6 %/yr).

**1. One side of the top-5 book, with a hedge: fails.** Net %/yr (Sharpe):

| book | Binance 21–24 | Binance 24–26 | HL |
|---|---|---|---|
| current long/short | 74.7 (2.97) | 55.8 (1.03) | 98.6 (3.15) |
| long-5 + BTC hedge | 20.0 (0.70) | 33.7 (0.93) | 59.3 (2.07) |
| long-5 + majors | 24.9 (1.13) | 39.5 (1.11) | 36.3 (1.55) |
| short-5 + BTC hedge | 53.1 (1.80) | 21.0 (0.39) | 36.8 (1.19) |
| short-5 + majors | 47.4 (2.09) | 14.4 (0.29) | 60.9 (2.35) |

- Which side earns varies by window. The two sides together beat either one alone.

**2. Ranking within return-correlation groups (Ward, K=6): fails.**
- Neutral book: better on Binance 21–24 (32.4 vs 27.0) and HL (24.9 vs 21.2), worse on Binance 24–26 (6.9 vs 9.7).
- Top-5 book: worse on all three windows.

**3. Residual reversal at 4–24h: fails.**
- Best gross return was +18–23 %/yr (4h lookback, 12h hold), but costs were 89–100 %/yr at a turnover of about 3.5x a day.
- No setting was net positive in development, so nothing went to confirmation.

**4. Short basket of new listings: passes.**
- Selected setting: listing age 1–30 days, BTC hedge, 40% 3-day stop.

| window | net %/yr | Sharpe | max DD | worst day | alpha after BTC and alt factors | corr. with top-5 book |
|---|---|---|---|---|---|---|
| Binance 21–24 (dev) | 76.8 | 1.46 | 41.1% | −14% | 71 %/yr, t 2.7 | — |
| Binance 24–26 | 58.2 | 1.21 | 59.2% | −14% | 45 %/yr, t 1.6 | 0.05 |
| HL | 123.4 | 1.91 | 56.3% | −23% | 131 %/yr, t 2.8 | 0.04 |

- A plain short-alt-index / long-BTC book makes 12, 17 and −1 %/yr on the same windows, so most of the return is specific to new listings.
- **HL caveats:** 2.3 names on average, active 57% of the time; profits are concentrated in 2025 Q2 and Q4, and 2026 is flat to slightly negative.
- **Sizing:** a −0.5 short with +0.5 BTC gives drawdowns of 56–59%; halve the size for about half the drawdown.

### Reversal with maker execution (`maker.py`, spec `out/maker_spec.json`, results `out/results_maker.json`): fails
- **Execution model:** limit orders at the decision close ± c·sigma, filled only if the next 4h bar trades through the price by 5 bps (sensitivity at 0 and 20 bps). Maker fee 2 bps; optional taker fallback after 2 unfilled bars.
- **Simulator check:** in taker mode it reproduces the existing simulator exactly.
- **First run discarded:** the taker fallback had lookahead (it traded at the decision close after seeing the next bar miss the limit), which produced Sharpe 14–17. Fixed and fully rerun; the buggy log is kept in `out/maker_buggy_fallback.log`.
- **Development (108 settings):** only 3 net positive. The best was 6.2 %/yr at Sharpe 0.17 (4h lookback, 12h hold, top-5, c = 0.5).
- **Confirmation:**

  | window | net %/yr | Sharpe |
  |---|---|---|
  | Binance 2024–26 | −38.0 | −0.68 |
  | HL | −68.9 | −2.06 |

- **The result depends on the fill rule.** Development net was +57 %/yr when fills count on a touch, +6 at 5 bps through and −134 at 20 bps through. Fills happen mostly when the price keeps moving against the order (adverse selection).
- **Even the upper bound loses:** with every order filled at the close at the maker fee, net was −9 / −62 / +15 %/yr. At about 3.5x daily turnover, 2 bps fees alone cost about 26 %/yr, more than the gross reversal return.

## Validation of the surviving pieces (`valid.py`, `hlbook.py`, `lev.py`, `okxfetch.py`, `okxtest.py`; spec `out/valid_spec.json`)
**1. HL vs Binance on the same dates, 2025-03..2026-11** (`out/results_valid_decomp.json`):

| book | net %/yr | Sharpe | max DD |
|---|---|---|---|
| (b) Binance universe | 78.3 | 1.31 | 72.9 |
| (c) Binance signal, HL-listed coins only | 43.8 | 1.71 | 31.1 |
| (d) HL picks at Binance prices and funding (85% mapped) | 87.9 | 2.87 | 15.5 |
| (a) HL as traded | 98.6 | 3.15 | 21.8 |

- HL's prices and funding explain little (d vs a). Most of the gap is which coins get picked (c vs d).
- The Binance-only small caps add return but also the drawdowns and the funding (−74 %/yr).

**2. Portfolio** (`out/results_valid_portfolio.json`): HL 2025–26 with a fixed 40/30/15/15 split (top-5 + stop, net-of-funding neutral book, listing short, BTC+ETH carry):
- 68 %/yr, Sharpe 4.0, max DD 8.5%; scaled to 20% volatility, 80 %/yr with max DD 10%.
- The top-5 + stop book alone at 20% volatility: 69 %/yr, max DD 15.7%.
- Correlations: listing and carry about 0.03 with everything; top-5 vs neutral 0.57.
- Binance 2024–26 without carry: 54 %/yr, Sharpe 1.93, max DD 27.8%; equal-risk weights 41 %/yr, Sharpe 2.43, max DD 14.8%.
- Equal-risk weights on HL are not meaningful: carry is so low-volatility that it takes 91% of the weight.

**3. Costs and capacity** (`out/results_hlbook.json`; one HL order-book snapshot on a Saturday):
- **Top-5 book:** about 10.4 bps per side up to roughly $250k (7.5 assumed); 13 at $500k, 17 at $1M, 23 at $2.5M. At 0.43x daily turnover that costs about −5, −9, −14 and −24 %/yr against the backtest.
- **Listing short:** 70+ bps per side even at small size. These coins are now past their first month and thinner than when they were held.
- 9 coins are currently at HL's open-interest cap.

**4. Leverage** (`out/results_valid_leverage.json`): HL top-5 book, maintenance margin 1/(2 × max leverage) per coin, about 10.5% of gross.
- Survives about 3.1x gross on 4h marks and 2.97x with the worst days re-marked at 1 minute (Binance 1m prices, used only where they agree with HL over the bar; 63% of gross covered).
- Intraday lows on the worst days were 0–2 points below the 4h-close lows. About 1.5x keeps a 2x buffer.

**5. Luck haircut** (`out/results_valid_luck.json`): probability the true Sharpe is above zero, at N = 100 / 450 trials.

| strategy | N = 100 | N = 450 |
|---|---|---|
| HL top-5 | 0.95 | 0.87 |
| HL top-5 + stop | 0.98 | 0.94 |
| Binance 2024–26 top-5 | 0.14 | 0.06 |
| Binance 2024–26 top-5 + stop | 0.33 | 0.17 |
| neutral E2c, Binance | 0.84 | 0.68 |
| neutral E2c, HL | 0.64 | 0.46 |
| listing, Binance | 0.25 | 0.12 |
| listing, HL | 0.54 | 0.35 |
| carry | 1.00 | 1.00 |

**6. Maker execution for the top-5 book** (`out/results_maker_top5.json`): fails.
- Selected on development: c = 0.25, fallback after 2 bars (79.0 vs 74.7 taker).
- Binance 2024–26: 57.8 vs 55.8. HL: 92.7 vs 98.6 (only 26% of orders filled as maker).

**7. Listing short on OKX** (`out/results_valid_okx.json`): passes.
- 2024-08..2026-11: 104 %/yr, Sharpe 1.55, max DD 56.5%, 3.1 names on average; 2025 +131, 2026 +109.
- 2021–24 is not meaningful: only live instruments are available, 0.8 names on average.
- **Why HL went flat in 2026:** almost no new HL listings met the volume filter (basket entries per quarter 3, 0, 8, 7, against 15–25 in 2025). The strategy was mostly not invested, rather than losing.
