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

## Result of the plain version, and one risk-managed variant (fixed before its test)

Plain version: development -21%/yr (majors hedge), 2026 +105%/yr. The diagnosis (per crowded-short event, short
side, 3 days, after funding): median +1.74%, mean +0.03%, 5th percentile -19%; the loss sits in a few squeezes
(JELLY alone cost more than the whole sample earned) and in funding spikes (mean funding paid -0.67%, median -0.16%).
The event study used log returns, which understate a short's loss in a squeeze; in simple returns the development
edge is about zero on average. The thesis said the edge persists because the other side wears squeeze risk; this is
that risk.

One variant, fixed before testing (specs/strategies/thesis2b_protected.json): coins with 7-day volume >= $5M (thin
coins are the squeezable ones), skip coins whose 3-day funding is already below -1.5% (a squeeze in progress), a 15%
stop on each short (at a 4h close), and no coin above 10% of the book. Same hedge (majors). If it is positive after
costs on development with t >= 1.5 and on 2026, it goes to paper trading; otherwise 2b is not tradable as a
standalone book and stays a known effect (useful as an input or a filter).
