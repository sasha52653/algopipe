"""Vectorized engine for bar-close strategies without path-dependent rules.

Conventions (identical to the research code):
  * A sub-book decided at the close of bar t is filled at the close of bar t + delay_bars and held for hold_bars bars;
    the held weight W[t] is the mean of the last hold_bars sub-books (staggered books).
  * Weights are on a fixed capital of 1.0; P&L adds up and is not compounded.
  * Ledger row t covers the holding period (t-1, t]: gross = W[t-1] . ret[t]; costs of the trades made at the close of
    t-1 (to move from W[t-2] to W[t-1]); funding settled in (t-1, t] on W[t-1] (positive rate: longs pay).
  * A missing price contributes a zero return; positions are not traded on it because signals exist only for
    universe members, which need a live price.
  * The measured window is [start, end). Decisions begin hold_bars + delay_bars + 1 bars before start, so at the
    first measured bar the book is complete and its cost is that of rebalancing a running book, not of building one.
    Those earlier ledger rows are marked phase 'build' and left out of metrics.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np, pandas as pd


@dataclass(frozen=True)
class Ledger:
    bars: pd.DataFrame          # per bar: time, phase, gross, fees, slippage, funding, net, gross_exposure, net_exposure, turnover, funding_cov
    positions: pd.DataFrame     # per bar x instrument held over (t-1, t]: time, instrument, weight, price
    fills: pd.DataFrame         # time, instrument, qty, price, fee, slippage, kind
    by_instrument: pd.DataFrame  # measured rows only: instrument, gross, cost, funding, net
    orders: pd.DataFrame | None = None     # event engine, maker fills: limit orders posted at each close (time, instrument, qty, limit)
    decisions: pd.DataFrame | None = None  # event engine: each sub-book as queued at its decision close (time, instrument, weight)


def overlap(Wt: np.ndarray, H: int) -> np.ndarray:
    """Mean of the last H rows of Wt (fewer at the start, still divided by H)."""
    T = len(Wt)
    cs = np.cumsum(np.vstack([np.zeros((1, Wt.shape[1])), Wt]), axis=0)
    lo = np.maximum(np.arange(T) + 1 - H, 0)
    return (cs[np.arange(T) + 1] - cs[lo]) / H


def simulate(Wt: np.ndarray, hold_bars: int, times: np.ndarray, instruments, close: np.ndarray, ret: np.ndarray,
             funding: np.ndarray | None, fee: np.ndarray, slip: np.ndarray, start: int, end: int, delay: int = 0, impact=None,
             rebalance: bool = False) -> Ledger:
    """impact(t_index_array, abs_trade) -> impact cost of the taker trades at close t (taker_impact fills); booked with
    the other costs of that trade in row t + 1.
    A weight is a fixed notional: after a bar's move the position is worth W x (1 + r), and holding W again means trading
    |W x r| back. The returns here are those of that policy; its trades are free unless rebalance is set, which charges
    them as taker trades in the bar that caused them (execution "charge_rebalance")."""
    T, N = Wt.shape
    m0 = start; start = max(0, m0 - hold_bars - delay - 1)                 # first decision bar
    D = np.zeros_like(Wt); D[start:end] = Wt[start:end]
    if delay:
        D = np.vstack([np.zeros((delay, N)), D[:-delay]])
    W = overlap(D, hold_bars)
    W[np.abs(W) < 1e-12] = 0.0                                             # cumulative-sum dust on flat bars is no position
    Wp = np.vstack([np.zeros((1, N)), W[:-1]])                            # weight held over (t-1, t]
    dWp = np.abs(np.diff(Wp, axis=0, prepend=np.zeros((1, N))))          # trade made at close t-1, booked in row t
    r = np.nan_to_num(ret)
    g_i = Wp * r
    fee_i, slip_i = dWp * fee[None, :], dWp * slip[None, :]
    if rebalance:
        back = np.abs(g_i); fee_i = fee_i + back * fee[None, :]; slip_i = slip_i + back * slip[None, :]; dWp = dWp + back
    dW = np.diff(W, axis=0, prepend=np.zeros((1, N)))                      # trade at close t
    imp = impact(np.arange(T), np.abs(dW)) if impact is not None else None
    if imp is not None:
        slip_i = slip_i.copy(); slip_i[1:] += imp[:-1]
    if funding is not None:
        f_i = -Wp * np.nan_to_num(funding)
        known = np.isfinite(funding)
    else:
        f_i = np.zeros_like(Wp); known = np.zeros_like(Wp, bool)             # no funding applied is no funding covered
    rows = slice(start, end)
    gexp = np.abs(Wp).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        cov = np.where(gexp > 0, (np.abs(Wp) * known).sum(1) / np.maximum(gexp, 1e-12), np.nan)
    bars = pd.DataFrame({"time": times[rows], "phase": np.where(np.arange(start, end) >= m0, "measure", "build"),
                         "gross": g_i.sum(1)[rows], "fees": -fee_i.sum(1)[rows], "slippage": -slip_i.sum(1)[rows], "funding": f_i.sum(1)[rows]})
    bars["net"] = bars["gross"] + bars["fees"] + bars["slippage"] + bars["funding"]
    bars["gross_exposure"] = gexp[rows]; bars["net_exposure"] = Wp.sum(1)[rows]; bars["turnover"] = dWp.sum(1)[rows]; bars["funding_cov"] = cov[rows]
    ins = np.array(instruments, dtype=object)
    ti, ii = np.nonzero(Wp[rows] != 0); ti = ti + start
    positions = pd.DataFrame({"time": times[ti], "instrument": ins[ii], "weight": Wp[ti, ii], "price": close[ti, ii]})
    ti, ii = np.nonzero(dW[start:end] != 0); ti = ti + start
    fills = pd.DataFrame({"time": times[ti], "instrument": ins[ii], "qty": dW[ti, ii], "price": close[ti, ii],
                          "fee": np.abs(dW[ti, ii]) * fee[ii], "slippage": np.abs(dW[ti, ii]) * slip[ii] + (imp[ti, ii] if imp is not None else 0.0), "kind": "taker"})
    ms = slice(m0, end)
    bi = pd.DataFrame({"instrument": ins, "gross": g_i[ms].sum(0), "cost": -(fee_i + slip_i)[ms].sum(0), "funding": f_i[ms].sum(0)})
    bi["net"] = bi["gross"] + bi["cost"] + bi["funding"]
    bi = bi[(bi[["gross", "cost", "funding"]] != 0).any(axis=1)].reset_index(drop=True)
    return Ledger(bars, positions, fills, bi)
