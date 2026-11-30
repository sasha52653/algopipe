# algopipe

Strategy research pipeline. The first module is `bt`, a deterministic backtester that runs strategies given as JSON files,
for both historical tests and paper trading.

Status: phase 1 (data layer) built and accepted on 2026-11-30. Phases 2-4 next.

## Quick start

```bash
pip install -e ".[dev]" && pytest -q                  # unit tests
export BT_STORE=/path/to/store
bt data sync --source hyperliquid_api --tables instruments,bars,funding --bar 4h
bt data sync --source binance_archive --tables bars,funding --bar 4h --instruments SOLUSDT --month-from 2026-09 --month-to 2026-10
bt data snapshot my-snapshot                          # freeze the store; runs name a snapshot
bt data check my-snapshot --venue hyperliquid --bar 4h
bt check specs/hl_4h.json                             # validate a spec file against its schema
```

Every command prints one JSON object. Exit codes: 0 ok, 1 pass rule failed, 2 invalid input, 3 refused by governance,
4 internal error. `ops/vps_setup.sh` installs the store and the scheduled Hyperliquid collector on a server.

## Phase 1 acceptance

`scripts/accept_phase1.py` builds panels from the `research-2026-11-30` snapshot and compares them with the research
panels: 17/17 checks hold with zero difference (HL: 226 instruments x 5,000 bars; Binance: 911 x 15,115 bars; prices,
volumes, funding, eligibility). Live downloads from both adapters equal the imported history on every overlapping row.

## Agreed decisions for version 1

- Strategy JSON holds formulas and model references; Python plugins need manual registration.
- Bars from 1 minute upward; no tick or order-book engine yet.
- Crypto perps and spot on Binance and Hyperliquid.
- Model training inside the module only as walk-forward refits of registered model types.
- pandas in the engine, Polars only in the data layer.
- Static P&L charts and an HTML report per run (`bt report`).

## Build phases

1. Data: store, snapshots, Binance and HL adapters, symbol map, quality checks.
2. Core engine: vectorized engine, taker costs, funding, metrics, manifests, CLI, basic charts.
3. Strategy JSON: schemas, expression language, feature library, model references, portfolio types.
4. Validation: splits, refits, search, robustness variants, pass rules, registry, frozen specs.
5. Event engine: stops, maker fills, impact costs, margin; reconciliation and lookahead tests.
6. Paper and portfolio: paper step, ledger, replay check, portfolio layer, holdout vault.
