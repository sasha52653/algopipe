"""Portfolio rules: turn one score per instrument per bar into the weights of the book opened at that bar.

Every rule returns Wt (n_times, n_instruments): the target weights of a new sub-book decided at each bar close.
Staggering (hold_bars) is applied by the engine: the held position is the mean of the last hold_bars sub-books.
"""
from __future__ import annotations
import numpy as np


def top_bottom(score: np.ndarray, n_long: int = 5, n_short: int = 5, gross: float = 1.0, weight: str = "equal",
               min_names: int = 15, **_) -> np.ndarray:
    """Long the n_long highest scores, short the n_short lowest, equal weights summing to gross/2 per side.
    No book on bars with fewer than min_names scored instruments. Ties broken by instrument order (stable sort)."""
    if weight != "equal":
        raise ValueError("top_bottom: only weight 'equal' in this version")
    T, N = score.shape; Wt = np.zeros((T, N))
    for t in range(T):
        ids = np.nonzero(np.isfinite(score[t]))[0]
        if len(ids) < max(min_names, n_long + n_short):
            continue
        o = ids[np.argsort(score[t, ids], kind="stable")]
        if n_long:
            Wt[t, o[-n_long:]] = gross / 2 / n_long
        if n_short:
            Wt[t, o[:n_short]] = -gross / 2 / n_short
    return Wt


def bucket_neutral(score: np.ndarray, bucket: np.ndarray, sigma: np.ndarray, exposures: dict, share_per_side: float = 0.2,
                   weight: str = "inverse_vol", neutral_to=("dollar", "btc", "alt"), gross: float = 1.0,
                   min_names: int = 15, min_per_bucket: int = 4, min_held: int = 8, **_) -> np.ndarray:
    """Long the top and short the bottom share_per_side inside every bucket, inverse-volatility weights scaled to
    +0.5 / -0.5, then the exposures listed in neutral_to are projected out (least squares) and the book is scaled to gross."""
    if weight != "inverse_vol":
        raise ValueError("bucket_neutral: only weight 'inverse_vol' in this version")
    T, N = score.shape; Wt = np.zeros((T, N))
    nb = int(np.nanmax(bucket)) + 1 if np.isfinite(bucket).any() else 0
    E = [np.ones((T, N)) if k == "dollar" else np.nan_to_num(exposures[k]) for k in neutral_to]
    for t in range(T):
        ok = np.isfinite(score[t]) & np.isfinite(bucket[t])
        if ok.sum() < min_names:
            continue
        w = np.zeros(N)
        for k in range(nb):
            ids = np.nonzero(ok & (bucket[t] == k))[0]
            if len(ids) < min_per_bucket:
                continue
            o = ids[np.argsort(score[t, ids], kind="stable")]
            n = max(1, int(round(len(ids) * share_per_side)))
            w[o[-n:]] = 1.0 / sigma[t, o[-n:]]
            w[o[:n]] = -1.0 / sigma[t, o[:n]]
        held = np.nonzero(w)[0]
        if len(held) < min_held:
            continue
        lw, sw = w[held] > 0, w[held] < 0
        w0 = w[held].copy()
        w0[lw] *= 0.5 / w0[lw].sum(); w0[sw] *= -0.5 / w0[sw].sum()
        B = np.column_stack([e[t, held] for e in E])
        w1 = w0 - B @ np.linalg.lstsq(B, w0, rcond=None)[0]
        Wt[t, held] = gross * w1 / np.abs(w1).sum()
    return Wt
