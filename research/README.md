# Research reference (read-only)

Code and result files from the November 2026 research on the Hyperliquid cross-sectional strategies. They are the
reference the `bt` package is ported from and checked against. Nothing here is imported by `bt`.

- `hl_xs/` research scripts, `README_improve.md` (what each study found), `out/` result JSON files, `symbol_map.json`.
- `hl_paper/` the standalone paper-test step with the frozen model C (3 LightGBM seeds).

Not included: market data, training rows and prediction arrays (several GB; kept outside git).
