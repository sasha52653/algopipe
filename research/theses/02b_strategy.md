# Thesis 2b strategy (fixed before its backtest)

The confirmed mechanism, traded as directly as possible: at every 4h close, the coins in the bottom 10% of the
universe by 3-day funding whose open interest rose over 7 days are shorted, equal weight, each lot held 18 bars
(3 days, staggered), with the same gross long in the 10 most liquid coins (the majors) so the book has little market
exposure. File: specs/strategies/thesis2b_informed_shorts.json. One variant only: the hedge in BTC alone (factor).

Costs as everywhere: 4.5 bps fee + 5.9 bps slippage per trade, funding on every position (the short side receives the
negative funding that defines the signal; the majors' long pays theirs).

The backtest on development (2023-07..2025-12) and 2026 (01..11) checks sizing, costs and drawdowns, not the
mechanism (2026 already confirmed it). Next step if the backtest is sane (positive after costs in both periods, no
single coin dominating): paper trading as a thesis book.
