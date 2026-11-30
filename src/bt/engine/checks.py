"""Lookahead check for engines and execution models (the poison test).

Every input row after a cut is replaced by noise: prices follow a random walk from the cut, funding and volatility
are redrawn, later sub-books are random. A causal simulation gives the same ledger rows, positions and fills up to and
including the cut; anything that changes there read data from after the cut. Maker fills booked in row cut + 1 may
change: they happen during that bar."""
from __future__ import annotations
import numpy as np, pandas as pd


def poison(arrays: dict, cut: int, rng: np.random.Generator) -> dict:
    """arrays: name -> (n_times, n) array (close, open, high, low, funding, sigma, Wt, ...). Returns poisoned copies;
    ret is recomputed from the poisoned close if present."""
    out = {}
    walk = None
    for k, v in arrays.items():
        if v is None or k == "ret":
            out[k] = v; continue
        v = np.array(v, dtype=float, copy=True); n = v[cut + 1:].shape
        if k in ("close", "open", "high", "low"):
            if walk is None:
                walk = np.exp(np.cumsum(rng.normal(0, 0.05, n), axis=0))
            base = arrays["close"][cut]
            v[cut + 1:] = base * walk * (1 + {"close": 0, "open": 0, "high": 0.03, "low": -0.03}[k])
        elif k == "funding":
            v[cut + 1:] = rng.normal(0, 0.002, n)
        elif k == "sigma":
            v[cut + 1:] = rng.uniform(0.002, 0.2, n)
        elif k == "Wt":
            v[cut + 1:] = np.where(rng.uniform(size=n) < 0.2, rng.normal(0, 0.1, n), 0.0)
        else:
            v[cut + 1:] = rng.normal(0, 1, n)
        out[k] = v
    if "ret" in arrays:
        out["ret"] = pd.DataFrame(out["close"]).pct_change(fill_method=None).to_numpy()
    return out


def first_difference(a, b, t_cut: int) -> str | None:
    """Ledgers a and b (bars, positions, fills) compared on rows with time <= t_cut; None if identical."""
    for name in ("bars", "positions", "fills"):
        x, y = getattr(a, name), getattr(b, name)
        x = x[x["time"] <= t_cut].reset_index(drop=True); y = y[y["time"] <= t_cut].reset_index(drop=True)
        try:
            pd.testing.assert_frame_equal(x, y, check_exact=True)
        except AssertionError as e:
            return f"{name}: {str(e).splitlines()[0]}"
    return None
