# algopipe

Strategy research pipeline. The first module is `bt`, a deterministic backtester that runs strategies given as JSON files,
for both historical tests and paper trading.

Status: architecture agreed (2026-11-30), implementation not started.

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
