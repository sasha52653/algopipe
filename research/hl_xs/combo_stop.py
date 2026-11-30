"""Short stop-loss and net-of-funding target together (existing predictions, no refits), on all three windows.

Cells: {current target, net-of-funding target} x {no stop, short stop at 2.5 sigma over 3 days}, top-5 book;
the neutral book is shown for both targets for reference.  Same accounting and start bar as dd.py / dd2.py.
Criterion written before running: the combination is worth paper-trading if, on ALL three windows, it has a higher
Sharpe and a lower max drawdown than the current top-5 book.          -> out/results_combo_stop.json
"""
import gc, json, os
import numpy as np, pandas as pd
import study as S, neutral as N, bpanel as B, blong as L, dd as D, dd2

HERE = os.path.dirname(os.path.abspath(__file__))
PRED = {"binance_2021_2024": ("predL_bfresh", "imp_E2c_net_target"),
        "binance_2024_2026": ("predL_bcont", "extra_e2c_binance_main"),
        "hyperliquid_2025_2026": ("predL_C_pooled", "extra_e2c_hl_main")}


def wide(P, name):
    z = np.load(f"{HERE}/out/{name}.npz", allow_pickle=False)
    return L.to_wide(P, z["t"], z["sym"], z["pred"])


def cells(P, Fd, win, a0, a1):
    cur, net = (wide(P, n) for n in PRED[win])
    out, nfs = {}, {}
    for tlab, raw in (("current target", cur), ("net-of-funding target", net)):
        Sg = N.bucket_demean(P, raw)
        out[f"top5 | {tlab} | no stop"], nfs[(tlab, 0)] = D.stats(P, N.overlap(N.book_top5(P, Sg), 18), a0, a1, Fd)
        Wm, n = dd2.stopped_book(P, Sg, a0, a1, k=2.5, sides=("short",))
        st, nfs[(tlab, 1)] = D.stats(P, Wm, a0, a1, Fd)
        st["stops_per_week"] = round(n / ((a1 - a0) / 42), 2); out[f"top5 | {tlab} | short stop"] = st
        out[f"neutral | {tlab}"] = D.stats(P, N.overlap(N.book_bucketed(P, Sg), 18), a0, a1, Fd)[0]
    base = N.day(nfs[("current target", 0)], 6)
    for (tlab, stp), nf in nfs.items():
        if (tlab, stp) == ("current target", 0):
            continue
        d = N.day(nf, 6) - base
        out[f"top5 | {tlab} | {'short stop' if stp else 'no stop'}"]["paired_t_vs_current"] = round(float(d.mean() / d.std() * np.sqrt(len(d))), 2)
    return out


def main():
    res = {"criterion": "worth paper-trading if, on all three windows, higher Sharpe AND lower max drawdown than the current top-5 book"}
    Wd = B.load_binance()
    for win, a, z in (("binance_2021_2024", L.F1_FROM, L.F1_TO), ("binance_2024_2026", L.F1_TO, None)):
        zc = np.load(f"{HERE}/out/{PRED[win][0]}.npz", allow_pickle=False)
        end = z + pd.Timedelta(days=5) if z is not None else pd.Timestamp(int(zc["t"].max()), tz="UTC") + pd.Timedelta(hours=4)
        P = N.extend(B.BPanel(Wd, a - pd.Timedelta(days=45), end)); Fd = B.binance_funding(P)
        a0 = int(P.idx.get_indexer([a])[0]); a1 = int(P.idx.get_indexer([z])[0]) if z is not None else len(P.idx)
        res[win] = cells(P, Fd, win, a0, a1); print(win, "done", flush=True)
        del P, Fd; gc.collect()
    del Wd; gc.collect()
    P = N.extend(S.Panel("native", "4h")); T = len(P.idx)
    t0 = np.nonzero(P.elig.any(axis=1).values)[0][0] + S.INIT_TRAIN_DAYS * P.bpd
    Fd, _ = N.load_funding(P)
    res["hyperliquid_2025_2026"] = cells(P, Fd, "hyperliquid_2025_2026", t0, T); print("hyperliquid done", flush=True)
    c, b = "top5 | net-of-funding target | short stop", "top5 | current target | no stop"
    wins = [w for w in PRED]
    res["passes"] = all(res[w][c]["sharpe"] > res[w][b]["sharpe"] and res[w][c]["maxdd"] < res[w][b]["maxdd"] for w in wins)
    json.dump(res, open(f"{HERE}/out/results_combo_stop.json", "w"), indent=1)
    print("PASSES", res["passes"], flush=True)


if __name__ == "__main__":
    main()
