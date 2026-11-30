"""Where the top-5 book's worst drawdowns come from: long vs short leg, price vs funding vs costs, and which coins.
-> out/dd_attrib.json"""
import gc, json, os
import numpy as np, pandas as pd
import study as S, neutral as N, bpanel as B, blong as L

HERE = os.path.dirname(os.path.abspath(__file__))


def attrib(P, Fd, raw, a0, a1):
    Sg = N.bucket_demean(P, raw)
    s = N.simulate(P, N.book_top5(P, Sg), 18, a0, a1, Fd=Fd)
    Wm = s["W"]; ret = np.nan_to_num(P.ret.values); fd = np.nan_to_num(Fd)
    T = len(Wm)
    pl = np.zeros_like(Wm); fu = np.zeros_like(Wm)
    pl[1:] = Wm[:-1] * ret[1:]; fu[1:] = -Wm[:-1] * fd[1:]
    sl = slice(a0 + 18, a1)
    nf = s["gross"] - s["cost"] + s["fund"]
    eq = np.cumsum(nf); peak = np.maximum.accumulate(eq); dd = peak - eq
    j = int(np.argmax(dd)); i = int(np.argmax(eq[:j + 1]))
    lo, hi = a0 + 18 + i + 1, a0 + 18 + j + 1
    L_ = (Wm[lo - 1:hi - 1] > 0); S_ = (Wm[lo - 1:hi - 1] < 0)
    longp = float((pl[lo:hi] * L_).sum() * 100); shortp = float((pl[lo:hi] * S_).sum() * 100)
    longf = float((fu[lo:hi] * L_).sum() * 100); shortf = float((fu[lo:hi] * S_).sum() * 100)
    cost = float(-s["cost"][i + 1:j + 1].sum() * 100)
    by = pd.Series((pl[lo:hi] + fu[lo:hi]).sum(0) * 100, index=P.assets)
    alt = float((np.prod(1 + P.altret.values[lo:hi]) - 1) * 100); btc = float((np.prod(1 + P.fret.values[lo:hi]) - 1) * 100)
    return dict(from_=str(P.idx[lo - 1]), to=str(P.idx[hi - 1]), drawdown_points=round(float(dd[j] * 100), 1),
                long_price=round(longp, 1), short_price=round(shortp, 1), long_funding=round(longf, 1), short_funding=round(shortf, 1),
                costs=round(cost, 1), alt_index_move_pct=round(alt, 1), btc_move_pct=round(btc, 1),
                worst_coins={k: round(v, 1) for k, v in by.sort_values().head(6).items()},
                best_coins={k: round(v, 1) for k, v in by.sort_values().tail(3).items()})


def main():
    res = {}
    P = N.extend(S.Panel("native", "4h")); T = len(P.idx)
    t0 = np.nonzero(P.elig.any(axis=1).values)[0][0] + S.INIT_TRAIN_DAYS * P.bpd
    Fd, _ = N.load_funding(P); z = np.load(f"{HERE}/out/predL_C_pooled.npz", allow_pickle=False)
    res["hyperliquid_2025_2026"] = attrib(P, Fd, L.to_wide(P, z["t"], z["sym"], z["pred"]), t0, T)
    print(res["hyperliquid_2025_2026"], flush=True)
    del P; gc.collect()
    Wd = B.load_binance()
    for lab, path, a, zz in (("binance_2024_2026", "predL_bcont", L.F1_TO, None), ("binance_2021_2024", "predL_bfresh", L.F1_FROM, L.F1_TO)):
        zc = np.load(f"{HERE}/out/{path}.npz", allow_pickle=False)
        end = zz + pd.Timedelta(days=5) if zz is not None else pd.Timestamp(int(zc["t"].max()), tz="UTC") + pd.Timedelta(hours=4)
        P = N.extend(B.BPanel(Wd, a - pd.Timedelta(days=45), end)); Fd = B.binance_funding(P)
        a0 = int(P.idx.get_indexer([a])[0]); a1 = int(P.idx.get_indexer([zz])[0]) if zz is not None else len(P.idx)
        res[lab] = attrib(P, Fd, L.to_wide(P, zc["t"], zc["sym"], zc["pred"]), a0, a1)
        print(lab, res[lab], flush=True)
        del P; gc.collect()
    json.dump(res, open(f"{HERE}/out/dd_attrib.json", "w"), indent=1)


if __name__ == "__main__":
    main()
