"""Portfolio rules: turn one score per instrument per bar into the weights of the book opened at that bar.

Every rule returns Wt (n_times, n_instruments): the target weights of a new sub-book decided at each bar close.
Staggering (hold_bars) is applied by the engine: the held position is the mean of the last hold_bars sub-books.
"""
from __future__ import annotations
import numpy as np


def top_bottom(score: np.ndarray, n_long: int = 5, n_short: int = 5, gross: float = 1.0, weight: str = "equal",
               min_names: int = 15, keep: int = 0, **_) -> np.ndarray:
    """Long the n_long highest scores, short the n_short lowest, equal weights summing to gross/2 per side (gross on
    the one side of a one-sided book: n_long or n_short 0). No book on bars with fewer than min_names scored
    instruments. Ties broken by instrument order (stable sort).

    keep > 0 is a no-trade band: a name held in the previous bar's book stays while it still ranks within the top
    (bottom) n + keep, and only the places it leaves are filled from the top (bottom) of the ranking. The book holds the
    same number of names and trades only when a name has clearly left its side, which cuts turnover for a slow loss of
    signal. A bar without a book empties the memory."""
    if weight != "equal":
        raise ValueError("top_bottom: only weight 'equal' in this version")
    keep = int(keep or 0)
    if keep < 0:
        raise ValueError("top_bottom: keep must be 0 or more")
    T, N = score.shape; Wt = np.zeros((T, N)); held_l: list = []; held_s: list = []
    for t in range(T):
        ids = np.nonzero(np.isfinite(score[t]))[0]
        if len(ids) < max(min_names, n_long + n_short):
            held_l, held_s = [], []
            continue
        o = ids[np.argsort(score[t, ids], kind="stable")]
        side = gross / 2 if (n_long and n_short) else gross
        if not keep:
            longs = o[-n_long:] if n_long else o[:0]; shorts = o[:n_short] if n_short else o[:0]
        else:
            zone = set(o[-(n_long + keep):].tolist()) if n_long else set()
            longs = [i for i in held_l if i in zone]
            for i in o[::-1].tolist():
                if len(longs) >= n_long:
                    break
                if i not in longs:
                    longs.append(i)
            zone = set(o[:n_short + keep].tolist()) if n_short else set()
            shorts = [i for i in held_s if i in zone and i not in longs]
            for i in o.tolist():
                if len(shorts) >= n_short:
                    break
                if i not in shorts and i not in longs:
                    shorts.append(i)
            held_l, held_s = list(longs), list(shorts)
        if n_long:
            Wt[t, longs] = side / n_long
        if n_short:
            Wt[t, shorts] = -side / n_short
    return Wt


def bucket_neutral(score: np.ndarray, bucket: np.ndarray, sigma: np.ndarray, exposures: dict, share_per_side: float = 0.2,
                   weight: str = "inverse_vol", neutral_to=("dollar", "btc", "alt"), gross: float = 1.0,
                   min_names: int = 15, min_per_bucket: int = 4, min_held: int = 8, **_) -> np.ndarray:
    """Long the top and short the bottom share_per_side inside every bucket, inverse-volatility weights scaled to
    +0.5 / -0.5, then the exposures listed in neutral_to are projected out (least squares) and the book is scaled to gross."""
    if weight != "inverse_vol":
        raise ValueError("bucket_neutral: only weight 'inverse_vol' in this version")
    T, N = score.shape; Wt = np.zeros((T, N))
    if not 0 < share_per_side <= 0.5:
        raise ValueError("bucket_neutral: share_per_side must be in (0, 0.5]")
    fin = bucket[np.isfinite(bucket)]
    if len(fin) and (fin.min() < 0 or fin.max() >= 64 or (fin != np.round(fin)).any()):
        raise ValueError("bucket_neutral: buckets must be a bucket feature (whole numbers 0..63, e.g. vol_bucket), "
                         f"got values from {fin.min():g} to {fin.max():g}")
    nb = int(fin.max()) + 1 if len(fin) else 0
    E = [np.ones((T, N)) if k == "dollar" else np.nan_to_num(exposures[k]) for k in neutral_to]
    for t in range(T):
        ok = np.isfinite(score[t]) & np.isfinite(bucket[t]) & np.isfinite(sigma[t]) & (sigma[t] > 0)
        if ok.sum() < min_names:
            continue
        w = np.zeros(N)
        for k in range(nb):
            ids = np.nonzero(ok & (bucket[t] == k))[0]
            if len(ids) < min_per_bucket:
                continue
            o = ids[np.argsort(score[t, ids], kind="stable")]
            n = min(max(1, int(round(len(ids) * share_per_side))), len(ids) // 2)      # the two sides never share a name
            if n == 0:                                            # one name in the bucket: nothing to pair it with
                continue
            w[o[-n:]] = 1.0 / sigma[t, o[-n:]]
            w[o[:n]] = -1.0 / sigma[t, o[:n]]
        held = np.nonzero(w)[0]
        if len(held) < min_held:
            continue
        lw, sw = w[held] > 0, w[held] < 0
        w0 = w[held].copy()
        w0[lw] *= 0.5 / w0[lw].sum(); w0[sw] *= -0.5 / w0[sw].sum()
        if not lw.any() or not sw.any():
            continue
        if E:
            B = np.column_stack([e[t, held] for e in E])
            w1 = w0 - B @ np.linalg.lstsq(B, w0, rcond=None)[0]
        else:
            w1 = w0
        if not np.abs(w1).sum() > 1e-12:
            continue
        Wt[t, held] = gross * w1 / np.abs(w1).sum()
    return Wt


def basket(members: np.ndarray, close: np.ndarray, side: str = "short", gross: float = 0.5, weight: str = "equal",
           exclude_after_rise: dict | None = None, hedge: dict | None = None, factor_index: int | None = None,
           adv: np.ndarray | None = None, universe: np.ndarray | None = None, **_) -> np.ndarray:
    """Equal-weight basket of all members on one side (gross split equally), optionally hedged.

    exclude_after_rise {pct, bars}: a member whose price rose more than pct over the last `bars` bars (or since its first
      price in the panel when younger) is dropped for the rest of the panel: a squeeze guard for short baskets. It looks
      only at prices up to the bar, so it needs no position history.
    hedge {instrument: 'factor' | 'majors', ratio}: while the basket holds names, ratio x gross on the opposite side,
      in the factor or split over the 10 universe members with the highest ADV."""
    if weight != "equal":
        raise ValueError("basket: only weight 'equal' in this version")
    mem = members.copy()
    if exclude_after_rise:
        n = int(exclude_after_rise["bars"]); pct = float(exclude_after_rise["pct"])
        if n < 1:
            raise ValueError("basket exclude_after_rise bars must be at least 1")
        base = np.vstack([np.full((n, close.shape[1]), np.nan), close[:-n]]) if n < len(close) else np.full(close.shape, np.nan)
        c0 = close.copy()
        for j in range(close.shape[1]):                               # each column's first price in the panel (bfill)
            f = np.flatnonzero(np.isfinite(close[:, j]))
            c0[:, j] = close[f[0], j] if len(f) else np.nan
        base = np.where(np.isfinite(base), base, c0)
        with np.errstate(invalid="ignore"):
            hit = mem & (close / base - 1 > pct)
        mem &= ~np.maximum.accumulate(hit.astype(np.int8), axis=0).astype(bool)
    k = mem.sum(axis=1); sgn = -1.0 if side == "short" else 1.0
    Wt = np.where(mem, sgn * gross / np.maximum(k, 1)[:, None], 0.0)
    if hedge:
        on = k > 0; h = -sgn * gross * float(hedge.get("ratio", 1.0))
        if hedge.get("instrument", "factor") == "factor":
            Wt[:, factor_index] += h * on
        elif hedge["instrument"] == "majors":
            import pandas as pd
            rk = pd.DataFrame(adv).where(universe).rank(axis=1, ascending=False, method="first").to_numpy()
            top = rk <= 10; nm = top.sum(axis=1)                  # ties broken by column order; fewer than 10 names share the hedge
            Wt = Wt + np.where(top, h / np.maximum(nm, 1)[:, None], 0.0) * on[:, None]
        else:
            raise ValueError(f"basket hedge {hedge['instrument']!r}")
    return Wt


def pair(active: np.ndarray, partner_of: dict, instruments, main_side: float = -1.0, partner_side: float = 1.0,
         size: float = 1.0, n_listed: int | None = None, sign: np.ndarray | None = None, **_) -> np.ndarray:
    """Two legs per asset: main instrument and its partner (another venue or market of the same asset).
    Where active[t, i], the main leg holds main_side x w and the partner partner_side x w, w = size / n_listed
    (n_listed = number of main instruments the strategy lists, so an asset's size does not jump when another drops out)."""
    T, N = active.shape; Wt = np.zeros((T, N)); col = {c: j for j, c in enumerate(instruments)}
    if n_listed:
        w = np.full(T, size / n_listed)
    else:                                                     # assets active so far: no count of assets that become active later
        paired = np.array([ins in partner_of for ins in instruments], bool)   # only assets that can be traded as a pair count
        seen = np.maximum.accumulate(active & paired[None, :], axis=0).sum(axis=1)
        w = size / np.maximum(seen, 1)
    for i, ins in enumerate(instruments):
        if ins in partner_of and active[:, i].any():
            j = col[partner_of[ins]]; sg = 1.0 if sign is None else sign[:, i]   # sign: flips both legs per asset and bar
            Wt[:, i] += np.where(active[:, i], main_side * w * sg, 0.0)
            Wt[:, j] += np.where(active[:, i], partner_side * w * sg, 0.0)
    return Wt


def fixed_weights(weights: dict, instruments, T: int, live: np.ndarray, **_) -> np.ndarray:
    """Constant weights (benchmarks, hedges); an instrument without a price at the bar gets 0."""
    Wt = np.zeros((T, len(instruments))); col = {c: j for j, c in enumerate(instruments)}
    for ins, w in weights.items():
        if ins not in col:
            raise ValueError(f"fixed_weights: {ins} is not in the panel")
        Wt[:, col[ins]] = np.where(live[:, col[ins]], float(w), 0.0)
    return Wt


def apply_risk(Wt: np.ndarray, rules: list) -> np.ndarray:
    """Rules that act on each sub-book alone (no position history): max_weight, max_gross.
    stop, vol_target and kill_switch depend on the path of positions; the event engine applies them, so they are skipped here."""
    for r in rules or []:
        if r["rule"] in ("stop", "take_profit", "trailing_stop", "vol_target", "kill_switch"):
            continue
        if r["rule"] == "max_weight":
            Wt = np.clip(Wt, -r["per_instrument"], r["per_instrument"])
        elif r["rule"] == "max_gross":
            g = np.abs(Wt).sum(axis=1, keepdims=True)
            Wt = np.where(g > r["gross"], Wt * r["gross"] / np.maximum(g, 1e-300), Wt)
        else:
            raise ValueError(f"risk rule {r['rule']!r} needs the event engine (phase 5)")
    return Wt
