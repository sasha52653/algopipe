# Status of the outside audit's findings

The audit (GPT-6.3 Astra, 13 December 2026, `docs/AUDIT_HANDOFF.md` was its input) listed 20 findings.
This file records what was done about each one. "Fixed" means changed in code with a test; "measured" means the
size of the effect was checked on the data; "open" means nothing was changed.

| # | Finding | Status | What was done |
|---|---|---|---|
| 1 | Panel fill looks ahead | Fixed, measured | The fill uses past bars only; a close is carried a day at most; a new position needs a reported bar. On the data it touched no bar inside any Hyperliquid coin's history and 3 of 3.5 million on Binance. |
| 2 | Vanished coins dropped from tests | Fixed | A trade whose coin stops trading is kept and closed at its last price, as the engine does. |
| 3 | Trades at the signal's close | Partly | The trade-rule test enters at the next bar's open. Ranking and timing tests still trade at the close; every judged strategy must also be profitable one bar late. The learned model loses 3.5 points a year one bar late. |
| 4 | Ranking t is before costs | Fixed, measured | The t is after costs, measured for each side. Of 59 close Hyperliquid claims, 41 had t >= 2 before and 22 after. |
| 5.1 | Replication data can be queried | Partly | A campaign can set `replicate_private`; the trade-rule campaign did. Earlier trees were built with it queryable. |
| 5.2-5.4 | Hidden window reused | Open | The window 21 March to 24 November 2026 has been read about a dozen times across campaigns and scripts. Only new data or forward trading restores a clean test. |
| 6 | Confirmation gate fails open | Fixed | An unmeasured or failed check closes the claim; no route to a strategy without a pass on record. The user-requested route from a confirmed claim straight to judgement is kept. |
| 7 | Interval tables ignore availability time | Fixed | A row counts in the bar where it became known; rows from before the grid are left out. Coverage is still decided for the table as a whole, not per coin. Unlock schedules are still taken as known in advance. |
| 8 | Measurements read past their window | Fixed | A trade must end inside the window; a test replaces everything after the window's end with wild values and requires identical results. |
| 9 | "Low" timing t has the wrong sign of costs | Fixed | The opposite trade is measured with its own costs; placebos are judged before costs. |
| 10 | Claim book differs from strategy book | Partly | The fifths now hold equal numbers of names. The claim test (fifths) and the judged strategy (10 names a side, tuned) remain different books. |
| 11 | No global multiple-testing guarantee | Open | The tree-wide trial bar raises the bar with the number of claims; it is not a guarantee across campaigns. |
| 12 | Free queries can measure predictiveness | Open | A lagged signal related to a later return is a predictive test under another name. Not prevented. |
| 13 | Screen's half-split was broken | Fixed | `rank()` is centred, so the halves are `> 0` and `< 0`. Earlier screens tested "nearly everything" and "nothing" instead of two halves. |
| 14 | Funding coverage and conventions | Measured, partly fixed | Binance funding April to November 2026: no duplicate settlements, 72 same-minute collisions in 589,000 rows, settlement counts match the 8h/4h/1h schedules. A run with no funding applied no longer reports full coverage. Hyperliquid has a known gap in August 2024 (60% covered). Missing settlements inside a day are still read as zero. |
| 15 | Holding fixed notionals is free | Fixed as an option, measured | Execution `charge_rebalance` charges the trades that hold each weight fixed. On a 4h momentum book held 18 bars on Hyperliquid (October 2024 to March 2026) it costs 4.6 %/yr with 5 names a side and 4.2 with 10. Off by default; not yet measured on the learned model itself. |
| 16 | Paper trading is a separate implementation | Open | The paper books are frozen by the user's instruction. Backfilled and live rows are not yet reported separately. |
| 17 | Tuner does not simulate a tradable adaptive policy | Open | Design limit, recorded. |
| 18 | Per-year statistics defined differently | Fixed | One helper: cumulative return (not annualized), the same annualized, and a t on daily returns. Earlier per-year figures were cumulative for the part of the year measured, with a t on 4h bars. |
| 19 | Intrabar stop costs | Partly | A share stopped inside a bar and rebought at the close now pays both legs. Funding inside a bar where a maker order fills or a stop fires is still charged on the whole bar. |
| 20 | Coherence does not prove the mechanism | Open | A placebo that "shows nothing" is a failure to reject. Recorded as a limit of the method. |

## Results re-measured after the fixes

- Learned model (5 long, 5 short, walk-forward October 2024 to 24 November 2026): +54 to +64 %/yr across four pairs
  of training seeds (t 2.8 to 3.4); +51.8 one bar late; +38.2 with costs doubled.
- Weak-signal library, selected again: daily book of 9 signals. Hyperliquid hidden months -10.4 %/yr (t -0.48).
  Binance hidden months +75.4 %/yr (t 1.65), of which funding +69.8. The 4h book has 2 signals and is not judged.
- Binance carry claims as one Binance book (7 distinct signals of 16 with t >= 2): development +34.2 %/yr (t 4.11);
  hidden months -11.7 %/yr (t -0.30): funding +69.6, prices -73.9. Not passed.
- Trade rules with managed exits (198 claims, 1h bars): one coherent on development, none replicated.

## Known gap after these changes

- The learned model's walk-forward no longer fits under the server's memory guard: building its training rows leaves
  0.8 to 1.2 GB free where the guard needs 1.2. It ran on 13 December (seed check) and was stopped twice on 14 December.
  The row builder needs trimming before the model is measured again.
