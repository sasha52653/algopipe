"""Rebalancing mechanics on the existing predictions (no refits): the same signal, turned into positions differently.

Windows: Binance 2021-06..2024-08 (Binance-trained model), Binance 2024-08..2026-11 (same, continued),
         Hyperliquid 2025-03..2026-11 (model C).  Costs 7.5 bps/side, actual funding.  All variants are scored on the
         same bars (from 7 days after the first prediction, so the longest hold is fully built).

  hold_H      : staggered sub-books opened every 4h, each held H bars (current = 72h)
  every_Xh    : one sub-book opened every X hours, each held 72h (fewer, larger trades); every_72h = one full book,
                rebalanced all at once -> reported as the mean / worst / best over the 18 possible start bars
  buffer_K    : one top-5 book updated every 4h; a coin stays until it drops out of the top/bottom K
                (buffer_5 = plain top-5 replaced every 4h)
-> out/results_rebal.json
"""
import gc, json, os
import numpy as np, pandas as pd
import study as S, neutral as N, bpanel as B, blong as L

HERE = os.path.dirname(os.path.abspath(__file__))
COST = 7.5e-4
WARM = 42


def sim(P, W, a0, a1, Fd):
    ret = np.nan_to_num(P.ret.values); T = len(W)
    g, c, f = np.zeros(T), np.zeros(T), np.zeros(T)
    g[1:] = (W[:-1] * ret[1:]).sum(1)
    dW = np.abs(np.diff(W, axis=0, prepend=np.zeros((1, W.shape[1])))).sum(1)
    c[1:] = COST * dW[:-1]
    f[1:] = -(W[:-1] * np.nan_to_num(Fd[1:])).sum(1)
    sl = slice(a0 + WARM, a1)
    nf = (g - c + f)[sl]; y = len(nf) / (6 * 365)
    eq = np.cumsum(nf)
    return dict(net=nf.sum() / y * 100, sharpe=nf.mean() / nf.std() * np.sqrt(6 * 365), maxdd=float((np.maximum.accumulate(eq) - eq).max() * 100),
                cost=c[sl].sum() / y * 100, fund=f[sl].sum() / y * 100, turn_day=dW[sl].mean() * 6), nf


def batched(Wt, k, H=18, o=0):
    """Sub-books opened every k bars (first at offset o), each held H bars; k=1 is the usual staggered book."""
    Z = np.zeros_like(Wt); Z[o::k] = Wt[o::k]
    cs = np.cumsum(np.vstack([np.zeros((1, Wt.shape[1])), Z]), axis=0)
    T = len(Wt); lo = np.maximum(np.arange(T) + 1 - H, 0)
    return (cs[np.arange(T) + 1] - cs[lo]) / (H / k)


def buffer_book(Sg, k_exit, n=5):
    T, Na = Sg.shape; W = np.zeros((T, Na)); longs, shorts = set(), set()
    for t in range(T):
        ids = np.nonzero(np.isfinite(Sg[t]))[0]
        if len(ids) < 15:
            longs, shorts = set(), set(); continue
        o = ids[np.argsort(-Sg[t, ids])]
        top_ok, bot_ok = set(o[:k_exit]), set(o[::-1][:k_exit])
        longs = {a for a in longs if a in top_ok}; shorts = {a for a in shorts if a in bot_ok}
        for a in o:
            if len(longs) >= n:
                break
            if a not in shorts:
                longs.add(a)
        for a in o[::-1]:
            if len(shorts) >= n:
                break
            if a not in longs:
                shorts.add(a)
        W[t, list(longs)] = 0.1; W[t, list(shorts)] = -0.1
    return W


def run_window(P, Fd, Sg, a0, a1):
    out = {}
    W5, Wn = N.book_top5(P, Sg), N.book_bucketed(P, Sg)
    rnd = lambda d: {k: round(float(v), 2) for k, v in d.items()}
    for bn, Wt in (("top5", W5), ("neutral", Wn)):
        for H, lab in ((1, "hold_4h"), (6, "hold_24h"), (12, "hold_48h"), (18, "hold_72h (current)"), (30, "hold_5d"), (42, "hold_7d")):
            out[f"{bn}|{lab}"] = rnd(sim(P, N.overlap(Wt, H), a0, a1, Fd)[0])
        for k, lab in ((3, "every_12h"), (6, "every_24h")):
            out[f"{bn}|{lab}"] = rnd(sim(P, batched(Wt, k), a0, a1, Fd)[0])
        runs = [sim(P, batched(Wt, 18, o=o), a0, a1, Fd)[0] for o in range(18)]
        nets = np.array([r["net"] for r in runs]); dds = np.array([r["maxdd"] for r in runs])
        out[f"{bn}|every_72h (full rebalance)"] = dict(net_mean=round(float(nets.mean()), 2), net_worst=round(float(nets.min()), 2),
                                                      net_best=round(float(nets.max()), 2), maxdd_mean=round(float(dds.mean()), 2),
                                                      maxdd_worst=round(float(dds.max()), 2), turn_day=round(float(np.mean([r["turn_day"] for r in runs])), 2),
                                                      cost=round(float(np.mean([r["cost"] for r in runs])), 2))
    for K in (5, 10, 15, 20, 30):
        out[f"top5|buffer_{K}"] = rnd(sim(P, buffer_book(Sg, K), a0, a1, Fd)[0])
    return out


def main():
    res = {}
    W = B.load_binance()
    for lab, path, a, z in (("binance_2021_2024", "predL_bfresh", L.F1_FROM, L.F1_TO), ("binance_2024_2026", "predL_bcont", L.F1_TO, None)):
        zc = np.load(f"{HERE}/out/{path}.npz", allow_pickle=False)
        end = z + pd.Timedelta(days=5) if z is not None else pd.Timestamp(int(zc["t"].max()), tz="UTC") + pd.Timedelta(hours=4)
        P = N.extend(B.BPanel(W, a - pd.Timedelta(days=45), end))
        Fd = B.binance_funding(P)
        Sg = N.bucket_demean(P, L.to_wide(P, zc["t"], zc["sym"], zc["pred"]))
        a0 = int(P.idx.get_indexer([a])[0]); a1 = int(P.idx.get_indexer([z])[0]) if z is not None else len(P.idx)
        res[lab] = run_window(P, Fd, Sg, a0, a1); print(lab, "done", flush=True)
        del P, Fd, Sg; gc.collect()
    del W; gc.collect()
    P = N.extend(S.Panel("native", "4h")); T = len(P.idx)
    t0 = np.nonzero(P.elig.any(axis=1).values)[0][0] + S.INIT_TRAIN_DAYS * P.bpd
    Fd, _ = N.load_funding(P)
    z = np.load(f"{HERE}/out/predL_C_pooled.npz", allow_pickle=False)
    Sg = N.bucket_demean(P, L.to_wide(P, z["t"], z["sym"], z["pred"]))
    res["hyperliquid_2025_2026"] = run_window(P, Fd, Sg, t0, T); print("hyperliquid done", flush=True)
    json.dump(res, open(f"{HERE}/out/results_rebal.json", "w"), indent=1)


if __name__ == "__main__":
    main()
