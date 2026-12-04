"""Features: causal whole-panel transforms, computed once per run and cached in a Context.

Row t of every feature uses data with availability time <= times[t] only. Phase 2 ships the features the portfolio
rules need (returns, volatility, volatility buckets, factor betas); phase 3 adds the full library and expressions.
Definitions follow the research code (study.Panel, neutral.extend) exactly.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np, pandas as pd
from ..util import BAR_NS

DAY_NS = 86400 * 10**9
FEATURES: dict = {}


def feature(name: str, version: int = 1):
    def deco(fn):
        FEATURES[name] = {"fn": fn, "version": version}
        return fn
    return deco


@dataclass
class Context:
    """One panel, its universe mask and the factor instrument; features are cached by (name, params)."""
    panel: object
    universe: np.ndarray                  # bool (n_times, n_instruments)
    factor: str                           # instrument id of the market factor (the hedge leg; in the universe like any coin unless excluded)
    cache: dict = field(default_factory=dict)

    @property
    def bpd(self) -> int:
        return DAY_NS // BAR_NS[self.panel.bar]

    @property
    def fi(self) -> int:
        return list(self.panel.instruments).index(self.factor)

    def get(self, _feature: str, **params) -> np.ndarray:
        if _feature not in FEATURES:
            raise KeyError(f"unknown feature {_feature!r}")
        key = (_feature, tuple(sorted(params.items())))
        if key not in self.cache:
            import warnings
            with warnings.catch_warnings(), np.errstate(all="ignore"):
                warnings.simplefilter("ignore", RuntimeWarning)          # log(0), all-NaN windows: NaN or -inf by design
                self.cache[key] = FEATURES[_feature]["fn"](self, **params)
        return self.cache[key]

    def df(self, a: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(a)


@feature("ret")
def ret(cx: Context) -> np.ndarray:
    """Simple return over the bar ending at t; NaN where the instrument has no price at t-1 or t."""
    return cx.df(cx.panel["close"]).pct_change(fill_method=None).to_numpy()


@feature("lret")
def lret(cx: Context) -> np.ndarray:
    return np.log(cx.df(cx.panel["close"])).diff().to_numpy()


@feature("factor_ret")
def factor_ret(cx: Context) -> np.ndarray:
    """Return of the factor instrument, 0 where missing; shape (n_times,)."""
    return np.nan_to_num(cx.get("ret")[:, cx.fi])


@feature("alt_ret")
def alt_ret(cx: Context) -> np.ndarray:
    """Equal-weight return of the instruments that were in the universe at t-1; 0 where none; shape (n_times,)."""
    prev = np.vstack([np.zeros((1, cx.universe.shape[1]), bool), cx.universe[:-1]])
    r = np.where(prev, cx.get("ret"), np.nan)
    with np.errstate(invalid="ignore"):
        n = np.isfinite(r).sum(1)
        m = np.where(n > 0, np.nansum(r, 1) / np.maximum(n, 1), 0.0)
    return m


@feature("sigma")
def sigma(cx: Context, days: int = 14, min_days: int = 7, floor_of_median: float = 0.25) -> np.ndarray:
    """Rolling std of log returns, floored at a share of the universe median at the same bar."""
    b = cx.bpd
    s = cx.df(cx.get("lret")).rolling(days * b, min_periods=min(min_days, days) * b).std()   # sigma(days=3): 3 days needed
    med = s.where(cx.universe).median(axis=1)
    return s.clip(lower=floor_of_median * med, axis=0).to_numpy()


@feature("vol_bucket")
def vol_bucket(cx: Context, n: int = 5) -> np.ndarray:
    """Volatility bucket 0..n-1 by cross-sectional rank of sigma among universe members; NaN outside the universe."""
    r = cx.df(cx.get("sigma")).where(cx.universe).rank(axis=1, pct=True)
    return (np.ceil(r * n).clip(1, n) - 1).to_numpy()


@feature("beta_factor")
def beta_factor(cx: Context, days: int = 30) -> np.ndarray:
    """One-factor beta to the factor's log return, clipped to [0, 3]; 1 for the factor itself."""
    W = days * cx.bpd; lr = cx.df(cx.get("lret")); f = lr[cx.fi]
    b = lr.rolling(W, min_periods=W // 2).cov(f).div(f.rolling(W, min_periods=W // 2).var(), axis=0).clip(0.0, 3.0).to_numpy(copy=True)
    b[:, cx.fi] = 1.0
    return b


def _two_factor(cx: Context, days: int):
    k = ("_two_factor", days)
    if k not in cx.cache:
        cx.cache[k] = _two_factor_calc(cx, days)
    return cx.cache[k]


def _two_factor_calc(cx: Context, days: int):
    W = days * cx.bpd; mp = W // 2
    lr = cx.df(cx.get("lret")); f = lr[cx.fi]
    a = pd.Series(np.log1p(cx.get("alt_ret")))
    prev = np.vstack([np.zeros((1, cx.universe.shape[1]), bool), cx.universe[:-1]])
    a[prev.sum(1) < 15] = np.nan
    cif, cia = lr.rolling(W, min_periods=mp).cov(f), lr.rolling(W, min_periods=mp).cov(a)
    vf, va, cfa = f.rolling(W, min_periods=mp).var(), a.rolling(W, min_periods=mp).var(), f.rolling(W, min_periods=mp).cov(a)
    D = vf * va - cfa ** 2
    bf = (cif.mul(va, axis=0) - cia.mul(cfa, axis=0)).div(D, axis=0).clip(-2, 3).to_numpy()
    ba = (cia.mul(vf, axis=0) - cif.mul(cfa, axis=0)).div(D, axis=0).clip(-1, 3).to_numpy()
    return bf, ba


@feature("beta_btc2")
def beta_btc2(cx: Context, days: int = 30) -> np.ndarray:
    """Beta to the factor in a two-factor regression on (factor, equal-weight alt index), clipped to [-2, 3]."""
    return _two_factor(cx, days)[0]


@feature("beta_alt2")
def beta_alt2(cx: Context, days: int = 30) -> np.ndarray:
    """Beta to the equal-weight alt index in the same regression, clipped to [-1, 3]."""
    return _two_factor(cx, days)[1]
