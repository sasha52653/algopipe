"""Drawdown control for the top-5 book, on the existing predictions (no refits), on all three windows.

Variants: more names, inverse-vol weights, 7-day hold, de-risking when the book's own volatility is high, volatility
targeting, halving exposure in a drawdown, removing BTC/alt beta from the top-5 book, and a 50/50 mix with the neutral
book.  All scaling rules use only the book's past P&L.  -> out/results_dd.json
"""
import gc, json, os
import numpy as np, pandas as pd
import study as S, neutral as N, bpanel as B, blong as L, sweep as W, rebal as R

HERE = os.path.dirname(os.path.abspath(__file__))
H = 18


def stats(P, Wm, a0, a1, Fd):
    st, nf = R.sim(P, Wm, a0, a1, Fd)
    idx = P.idx[a0 + R.WARM:a1]
    m = pd.Series(nf, index=idx).resample("MS").sum() * 100
    vol = nf.std() * np.sqrt(6 * 365) * 100
    return dict(net=round(st["net"], 1), sharpe=round(st["sharpe"], 2), maxdd=round(st["maxdd"], 1),
                calmar=round(st["net"] / st["maxdd"], 2), vol=round(float(vol), 1), worst_month=round(float(m.min()), 1),
                cost=round(st["cost"], 1), fund=round(st["fund"], 1)), nf


def beta_neutral_top5(P, Sg):
    T, Na = Sg.shape; Wt = np.zeros((T, Na))
    E = {"one": np.ones((T, Na)), "bf": np.nan_to_num(P.bf.values), "ba": np.nan_to_num(P.ba.values)}
    W5 = N.book_top5(P, Sg)
    for t in range(T):
        held = np.nonzero(W5[t])[0]
        if len(held) < 10:
            continue
        w0 = W5[t, held]; Bm = np.column_stack([E[k][t, held] for k in ("one", "bf", "ba")])
        w1 = w0 - Bm @ np.linalg.lstsq(Bm, w0, rcond=None)[0]
        Wt[t, held] = w1 / np.abs(w1).sum()
    return Wt


def scale_from_pnl(nf_full, mode, look=180):
    """nf_full: per-bar net P&L of the unscaled book (aligned to bars).  Returns k[t] for positions held after bar t,
    using P&L up to and including bar t."""
    s = pd.Series(nf_full)
    if mode in ("derisk", "target"):
        vol = s.rolling(look, min_periods=look).std()
        med = vol.expanding(min_periods=1).median()
        k = (med / vol)
        k = k.clip(upper=1.0) if mode == "derisk" else k.clip(0.5, 2.0)
        return k.fillna(1.0).values
    if mode == "dd_half":
        eq = s.fillna(0).cumsum(); dd = eq.cummax() - eq
        return np.where(dd > 0.10, 0.5, 1.0)
    raise ValueError(mode)


def full_pnl(P, Wm, Fd):
    """Per-bar net P&L over the whole panel for an overlapped weight matrix (same accounting as rebal.sim)."""
    ret = np.nan_to_num(P.ret.values); T = len(Wm)
    g, c, f = np.zeros(T), np.zeros(T), np.zeros(T)
    g[1:] = (Wm[:-1] * ret[1:]).sum(1)
    dW = np.abs(np.diff(Wm, axis=0, prepend=np.zeros((1, Wm.shape[1])))).sum(1)
    c[1:] = R.COST * dW[:-1]
    f[1:] = -(Wm[:-1] * np.nan_to_num(Fd[1:])).sum(1)
    return g - c + f


def run_window(P, Fd, raw, a0, a1):
    Sg = N.bucket_demean(P, raw)
    W5 = N.overlap(N.book_top5(P, Sg), H)
    Wn = N.overlap(N.book_bucketed(P, Sg), H)
    out = {}
    base_full = full_pnl(P, W5, Fd)
    base_full[:a0 + H] = np.nan                     # no P&L before the book exists
    variants = {
        "base: top-5, equal, 72h": W5,
        "8 names per side": N.overlap(W.book_topn(P, raw, 8, "equal", True), H),
        "10 names per side": N.overlap(W.book_topn(P, raw, 10, "equal", True), H),
        "top-5, inverse-vol weights": N.overlap(W.book_topn(P, raw, 5, "invvol", True), H),
        "8 names, inverse-vol weights": N.overlap(W.book_topn(P, raw, 8, "invvol", True), H),
        "7-day hold": N.overlap(N.book_top5(P, Sg), 42),
        "top-5, BTC/alt beta removed": N.overlap(beta_neutral_top5(P, Sg), H),
        "50/50 with neutral book": 0.5 * W5 + 0.5 * Wn,
    }
    for mode, lab in (("derisk", "cut exposure when book vol is above its norm"), ("target", "volatility targeting (0.5x-2x)"),
                      ("dd_half", "halve exposure in a >10-point drawdown")):
        k = scale_from_pnl(base_full, mode)
        variants[lab] = W5 * k[:, None]
    nfs = {}
    for lab, Wm in variants.items():
        out[lab], nfs[lab] = stats(P, Wm, a0, a1, Fd)
    b = nfs["base: top-5, equal, 72h"]; n_ = R.sim(P, Wn, a0, a1, Fd)[1]
    out["_corr_top5_vs_neutral_daily"] = round(float(np.corrcoef(N.day(b, 6), N.day(n_, 6))[0, 1]), 2)
    return out


def main():
    res = {}
    Wd = B.load_binance()
    for lab, path, a, z in (("binance_2021_2024", "predL_bfresh", L.F1_FROM, L.F1_TO), ("binance_2024_2026", "predL_bcont", L.F1_TO, None)):
        zc = np.load(f"{HERE}/out/{path}.npz", allow_pickle=False)
        end = z + pd.Timedelta(days=5) if z is not None else pd.Timestamp(int(zc["t"].max()), tz="UTC") + pd.Timedelta(hours=4)
        P = N.extend(B.BPanel(Wd, a - pd.Timedelta(days=45), end)); Fd = B.binance_funding(P)
        raw = L.to_wide(P, zc["t"], zc["sym"], zc["pred"])
        a0 = int(P.idx.get_indexer([a])[0]); a1 = int(P.idx.get_indexer([z])[0]) if z is not None else len(P.idx)
        res[lab] = run_window(P, Fd, raw, a0, a1); print(lab, "done", flush=True)
        del P, Fd, raw; gc.collect()
    del Wd; gc.collect()
    P = N.extend(S.Panel("native", "4h")); T = len(P.idx)
    t0 = np.nonzero(P.elig.any(axis=1).values)[0][0] + S.INIT_TRAIN_DAYS * P.bpd
    Fd, _ = N.load_funding(P)
    z = np.load(f"{HERE}/out/predL_C_pooled.npz", allow_pickle=False)
    res["hyperliquid_2025_2026"] = run_window(P, Fd, L.to_wide(P, z["t"], z["sym"], z["pred"]), t0, T); print("hyperliquid done", flush=True)
    json.dump(res, open(f"{HERE}/out/results_dd.json", "w"), indent=1)


if __name__ == "__main__":
    main()
