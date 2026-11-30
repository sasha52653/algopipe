# algopipe

Strategy research pipeline. The first module is `bt`, a deterministic backtester that runs strategies given as JSON files,
for both historical tests and paper trading.

Status: phases 1 (data), 2 (core engine), 3 (strategy JSON) and 4 (validation) built and accepted on 2026-11-30. Phases 5 (event engine) and 6 (paper, portfolio) are not started.

## Quick start

```bash
pip install -e ".[dev]" && pytest -q                  # unit tests
export BT_STORE=/path/to/store
bt data sync --source hyperliquid_api --tables instruments,bars,funding --bar 4h
bt data sync --source binance_archive --tables bars,funding --bar 4h --instruments SOLUSDT --month-from 2026-09 --month-to 2026-10
bt data snapshot my-snapshot                          # freeze the store; runs name a snapshot
bt data check my-snapshot --venue hyperliquid --bar 4h
bt check specs/hl_4h.json                             # validate a spec file against its schema

bt scores import preds.npz --prefix hl:perp:          # external predictions -> scores_id for a strategy file
bt run specs/strategies/hl_top5_modelC.json --data specs/hl_4h.json --exec specs/exec/research.json \
       --from "2025-03-12 04:00" --report             # one backtest; writes runs/<run_id>/ and a line in runs/registry.jsonl
bt report <run_id>                                    # runs/<run_id>/report/report.html (+ daily.csv, monthly.csv)
bt registry list | show <run_id> | trials <family>
bt model import seed0.txt seed1.txt --features portable64 --trained-through "2026-11-22 08:00"   # -> model_id

bt validate specs/strategies/listing_short_base.json --exec specs/exec/research.json --scheme specs/validation/listing_study.json \
    --data binance_dev=specs/data/binance_dev_research.json --data binance_confirm=specs/data/binance_confirm_research.json \
    --data hl=specs/data/hl_4h_research.json       # exit 0 pass, 1 fail, 3 refused (unfrozen spec, vault)
bt vault reserve --venue hyperliquid --from "2026-09-01"     # lock a holdout; bt vault release <id> --note "..." opens it once

bt validate ideas/ --campaign ideas-1 --data ... --exec ... --scheme ...   # a batch: panels and features built once
bt registry campaign --campaign ideas-1        # every validation re-judged at the campaign's final trial count
bt registry import-trials --count 450 --campaign research-2026 --note "research phase"   # trials made before the module
bt report <validation run_id>                  # HTML page for a validation
```

Strategy files (`specs/strategies/`) hold everything a strategy is: universe, signal (a formula, a stored model, stored
predictions, or none), portfolio (`top_bottom`, `bucket_neutral`, `basket`, `pair`, `fixed_weights`) and risk rules.
Examples: `hl_top5_modelC.json` (stored predictions), `hl_top5_frozen_modelC.json` (model bundle),
`hl_reversal_expr.json` (formula), `hl_listing_short.json` (basket), `hl_carry_btc_eth.json` (pair across venues,
with `specs/data/hl_4h_joined.json` and `specs/exec/carry.json`).

Every command prints one JSON object. Exit codes: 0 ok, 1 pass rule failed, 2 invalid input, 3 refused by governance,
4 internal error. `ops/vps_setup.sh` installs the store and the scheduled Hyperliquid collector on a server.

## Phase 1 acceptance

`scripts/accept_phase1.py` builds panels from the `research-2026-11-30` snapshot and compares them with the research
panels: 17/17 checks hold with zero difference (HL: 226 instruments x 5,000 bars; Binance: 911 x 15,115 bars; prices,
volumes, funding, eligibility). Live downloads from both adapters equal the imported history on every overlapping row.

## Phase 2 acceptance

`scripts/accept_phase2.py` runs the top-5 and neutral books from the stored research predictions through the engine.
With research conventions every per-bar net return equals the research code to 1e-16, and all figures match:
top-5 74.7 / 55.8 / 98.6 %/yr, neutral 27.0 / 9.7 / 21.2 %/yr (Binance 2021-24, Binance 2024-26, HL 2025-26).
With the module's default of rounding funding settlement times to the minute, Binance top-5 becomes 75.0 and 57.5
(funding stamped a few ms after the hour had been charged one bar late); Hyperliquid is unchanged.
`tests/` holds golden ledgers on a fixed 12-instrument, 90-day dataset, determinism (rerun and shuffled load), lookahead
(poison) and truncation tests, and adapter tests on recorded API responses. `scripts/bench_engine.py`: five years of 4h
bars x 100 instruments in 0.5 s (top-5) and 1.5 s (neutral) after the panel is built; the target is 10 s.

## Phase 3 acceptance

`scripts/accept_phase3.py`, 11/11 checks, all from JSON files only:
the 64 portable features equal the research features exactly (Binance dev window and Hyperliquid); the frozen model C
bundle gives the same predictions as the research boosters on 345,027 rows (difference 0); the listing short gives
76.8 / 58.2 / 123.4 %/yr per bar equal to research; carry BTC / ETH / BTC+ETH gives 9.8 / 8.8 / 9.3 %/yr with funding,
basis, costs and drawdown equal to hlcarry; the residual reversal written as a formula equals strat4 test 3 per bar.

## Validation (phase 4)

A scheme (`specs/validation/*.json`, schema `validation/1`) names a split (`dev_confirm`, `holdout`, `walk_forward`,
`purged_kfold`, `regimes`; windows can use different data specs and per-window overrides), an optional search (grid or
list of dotted-path overrides, the windows it may use, a selection rule), refits for model_spec signals, robustness
variants (`delay_bars`, `cost_multiplier`, `universe_sample`, `bootstrap`), a baseline, and a pass rule such as
`all(confirm, net > 0 and sharpe >= 1) and robust(delay_bars=1).net > 0`.

Governance is enforced: the first validation of a strategy + scheme registers a frozen spec; a pass rule cannot hold on
windows where the strategy's family already had results before that (verdict `unfrozen`, exit 3); every configuration
tried is a trial and the deflated Sharpe uses that count; vault windows need a recorded, single-use release; runs from
uncommitted code cannot pass.

`scripts/accept_phase4.py`: the listing study from one strategy file and one scheme selects the research setting
(age 1-30 days, BTC hedge, 40% guard) and gives 76.8 / 58.2 / 123.4 %/yr; the training rows equal the research rows
(1,345,725 Binance and 345,203 HL rows, difference 0); 21 monthly walk-forward refits of model C reproduce the research
predictions bit for bit (269,044 rows; the last three bars differ because the research flow files end earlier) and the
top-5 book's 98.6 %/yr. Both validations pass from committed code; the walk-forward one reruns in seconds from the
prediction cache.

## Agreed decisions for version 1

- Strategy JSON holds formulas and model references; Python plugins need manual registration.
- Bars from 1 minute upward; no tick or order-book engine yet.
- Crypto perps and spot on Binance and Hyperliquid.
- Model training inside the module only as walk-forward refits of registered model types.
- pandas and PyArrow throughout; Polars was not needed.
- P&L charts and an HTML report per run (`bt report`): cumulative net, drawdown, monthly bars, tables.

## Build phases

1. Data: store, snapshots, Binance and HL adapters, symbol map, quality checks.
2. Core engine: vectorized engine, taker costs, funding, metrics, manifests, CLI, basic charts.
3. Strategy JSON: schemas, expression language, feature library, model references, portfolio types.
4. Validation: splits, refits, search, robustness variants, pass rules, registry, frozen specs.
5. Event engine: stops, maker fills, impact costs, margin; reconciliation and lookahead tests.
6. Paper and portfolio: paper step, ledger, replay check, portfolio layer, holdout vault.
