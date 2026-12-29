"""flow_book.measure: the trade's result in units against the hedge and the flow z, on made-up hourly bars."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "research", "newsbook"))
import flow_book as F


def frame(n=900, seed=0, buy=.5):
    r = np.random.default_rng(seed); t = np.arange(n) * 60 + 60; c = 100 * np.cumprod(1 + r.normal(0, .01, n)); v = r.uniform(900, 1100, n); return pd.DataFrame({"close": c, "vol": v, "tb": v * (buy + r.normal(0, .02, n))}, index=t)


def test_unit_and_result():
    x = frame(); e, T = x.index[-11], x.index[-1]; hed = pd.Series(0.0, index=x.index); u, f = F.measure(x, hed, e, T, 1.0); unit = x.close.pct_change().rolling(720, min_periods=168).std()[e] * 24 ** .5
    assert abs(u - (x.close[T] / x.close[e] - 1) / unit) < 1e-12 and f is not None
    u2, f2 = F.measure(x, hed, e, T, -1.0); assert abs(u + u2) < 1e-12 and abs(f + f2) < 1e-12


def test_hedge_is_taken_off():
    x = frame(); e, T = x.index[-11], x.index[-1]; hed = pd.Series(.001, index=x.index); u0, _ = F.measure(x, pd.Series(0.0, index=x.index), e, T, 1.0); u1, _ = F.measure(x, hed, e, T, 1.0); unit = x.close.pct_change().rolling(720, min_periods=168).std()[e] * 24 ** .5
    assert abs((u0 - u1) * unit - (1.001 ** 10 - 1)) < 1e-12


def test_flow_sign():
    x = frame(); x.loc[x.index[-12:], "tb"] = x.vol.iloc[-12:] * .2; e, T = x.index[-20], x.index[-1]; _, f = F.measure(x, pd.Series(0.0, index=x.index), e, T, 1.0)
    assert f < -3                                                              # heavy selling: against a long
    _, g = F.measure(x, pd.Series(0.0, index=x.index), e, T, -1.0); assert g > 3


def test_no_measure_without_history():
    x = frame(n=100); e, T = x.index[-11], x.index[-1]; assert F.measure(x, pd.Series(0.0, index=x.index), e, T, 1.0) == (None, None)
