# What is frozen

- **Model C:** LightGBM, 64 portable features, 72h residual vol-scaled target; pooled Binance + HL rows with labels known up to 2026-11-22; 3 seeds averaged (`model/`).
  - It is not refit during the test.
- **Features:** built from HL 4h candles (100 days of history each run) plus Binance USD-M 4h klines for the flow features (`model/map.json` maps HL coins to Binance symbols).
- **Books:** top5, top5_stop (2.5-sigma short stop), neutral, listing (age 1–30 days, 24h volume >= $1M, BTC hedge, 40%/3-day stop), carry (BTC+ETH perp short vs Binance spot). Code in `core.py` is copied unchanged from the research code.
- **Accounting:** HL close-to-close returns, HL funding, costs on turnover at 7.5 and 10.4 bps per side.

# Pre-freeze checks (`verify.py`, `state/verify.json`)

- `core.py` reproduces the research features and books exactly (max feature difference 0).
- Live API data plus the frozen model against the research walk-forward predictions on the last 180 bars: rank correlation 0.94, top-5 picks overlap 80%.

# Not modelled

- Fills at the 4h close (runs start about 10 minutes after the close).
- Open-interest caps are logged (`held_at_oi_cap`) but not enforced.
- No leverage or margin.
