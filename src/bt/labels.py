"""Labels: what a model learns to predict. Labels read future data, so they exist only for the trainer and never
reach a strategy through features or formulas.

fwd_ret(bars, vol_scaled, demean_within, clip): the forward log return, optionally scaled, demeaned and clipped.
resid2_fwd(bars, vol_scaled, demean_within, clip): the forward log return over `bars` bars minus two-factor betas x
  (factor forward return, alt-index forward return), in the universe only; divided by sigma x sqrt(bars) when
  vol_scaled; demeaned within volatility buckets; clipped to +-clip. This is model C's label (research neutral.targets2).
"""
from __future__ import annotations
import warnings
import numpy as np, pandas as pd
from .features import Context

LABELS = {}


def label(name):
    def deco(fn):
        LABELS[name] = fn
        return fn
    return deco


def horizon(spec: dict) -> int:
    """Bars of future data the label reads (the purge between training rows and a test block is horizon + 1)."""
    return int(spec["bars"])


def compute(cx: Context, spec: dict) -> np.ndarray:
    """shuffle_seed (any label): the finished labels are permuted across instruments within each bar. The model then
    trains on targets that have nothing to do with its features: a strategy built on it must show no edge. A test of
    the pipeline, not a way to train."""
    p = {k: v for k, v in spec.items() if k not in ("name", "shuffle_seed")}
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        y = LABELS[spec["name"]](cx, **p)
    if spec.get("shuffle_seed") is not None:
        rng = np.random.default_rng(int(spec["shuffle_seed"])); y = y.copy()
        for t in range(y.shape[0]):
            j = np.flatnonzero(np.isfinite(y[t]))
            if len(j) > 1:
                y[t, j] = y[t, rng.permutation(j)]
    return y


def _finish(cx, z, demean_within, clip):
    if demean_within:
        by = cx.get(demean_within["feature"], **demean_within.get("params", {}))
        out = np.full(z.shape, np.nan)
        for k in range(int(np.nanmax(by)) + 1 if np.isfinite(by).any() else 0):
            m = (by == k) & np.isfinite(z)
            out = np.where(m, z - np.nanmean(np.where(m, z, np.nan), axis=1, keepdims=True), out)
        z = out
    return np.clip(z, -clip, clip) if clip is not None else z


@label("fwd_ret")
def fwd_ret(cx: Context, bars: int, vol_scaled: bool = False, demean_within: dict | None = None, clip: float | None = None) -> np.ndarray:
    """Forward log return over `bars` bars, in the universe only; optionally / (sigma x sqrt(bars)), bucket-demeaned, clipped."""
    lc = np.log(pd.DataFrame(cx.panel["close"]))
    z = (lc.shift(-bars) - lc).where(pd.DataFrame(cx.universe))
    if vol_scaled:
        z = z / (pd.DataFrame(cx.get("sigma")) * np.sqrt(bars))
    return _finish(cx, z.to_numpy(), demean_within, clip)


@label("resid2_fwd")
def resid2_fwd(cx: Context, bars: int, vol_scaled: bool = True, demean_within: dict | None = None, clip: float | None = None,
               net_of_funding: bool = False) -> np.ndarray:
    """net_of_funding: less the funding a long pays over the same bars (t, t + bars] (a short receives it), so the label
    is what a position earns after funding, not before."""
    H = bars
    lc = np.log(pd.DataFrame(cx.panel["close"]))
    fwd = lc.shift(-H) - lc
    fwd_f = fwd[cx.fi]
    a = pd.Series(np.log1p(cx.get("alt_ret")))
    prev = np.vstack([np.zeros((1, cx.universe.shape[1]), bool), cx.universe[:-1]])
    a[prev.sum(1) < 15] = np.nan
    fwd_a = a.rolling(H, min_periods=H).sum().shift(-H)
    bf, ba = pd.DataFrame(cx.get("beta_btc2")), pd.DataFrame(cx.get("beta_alt2"))
    res = (fwd - bf.mul(fwd_f, axis=0) - ba.mul(fwd_a, axis=0)).where(pd.DataFrame(cx.universe))
    if net_of_funding:
        if "funding" not in cx.panel.fields:
            raise ValueError("net_of_funding needs funding in the training data (tables: funding)")
        cf = pd.DataFrame(np.nan_to_num(np.asarray(cx.panel["funding"], float))).cumsum()
        res = res - (cf.shift(-H) - cf)
    z = (res / (pd.DataFrame(cx.get("sigma")) * np.sqrt(H))) if vol_scaled else res
    z = z.to_numpy()
    if demean_within:
        by = cx.get(demean_within["feature"], **demean_within.get("params", {}))
        out = np.full(z.shape, np.nan)
        for k in range(int(np.nanmax(by)) + 1 if np.isfinite(by).any() else 0):
            m = (by == k) & np.isfinite(z)
            zz = np.where(m, z, np.nan)
            out = np.where(m, z - np.nanmean(zz, axis=1, keepdims=True), out)
        z = out
    if clip is not None:
        z = np.clip(z, -clip, clip)
    return z
