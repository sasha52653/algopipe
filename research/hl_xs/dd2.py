"""Per-position stop-losses for the top-5 book (the worst drawdowns came from a few short squeezes and crash longs).

Each 72h sub-book position is closed early if it moves k x sigma x sqrt(18) against us since entry (checked on bar
closes, using the coin's volatility at entry).  Variant 'cool-off': after a stop, that coin cannot re-enter on the same
side for 7 days (the next-ranked coin takes the slot).  Same windows and accounting as dd.py.  -> out/results_dd2.json
"""
import gc, json, os
import numpy as np, pandas as pd
import study as S, neutral as N, bpanel as B, blong as L, rebal as R, dd as D

HERE = os.path.dirname(os.path.abspath(__file__))
H = 18


def stopped_book(P, Sg, a0, a1, k=2.5, cool_bars=0, sides=("long", "short")):
    T, Na = Sg.shape
    close = P.close.values; sig = P.sigma.values
    Wm = np.zeros((T, Na)); ban = {}                       # ban[(coin, side)] = list of (stop bar, last banned bar)
    n_stop = 0

    def banned(i, side, s):                                 # only stops that have already happened (stop bar < s) count
        return any(f < s <= t for f, t in ban.get((i, side), ()))
    for s in range(max(a0 - H, 0), a1):
        ids = np.nonzero(np.isfinite(Sg[s]))[0]
        if len(ids) < 15:
            continue
        o = ids[np.argsort(Sg[s, ids])]
        longs = [i for i in o[::-1] if not banned(i, "long", s)][:5]
        shorts = [i for i in o if not banned(i, "short", s) and i not in longs][:5]
        end = min(s + H, T)                               # sub-book holds bars s .. s+17
        for side, sel, sgn in (("long", longs, 1.0), ("short", shorts, -1.0)):
            for i in sel:
                w = sgn * 0.1 / H
                lim = k * sig[s, i] * np.sqrt(H) if np.isfinite(sig[s, i]) else np.inf
                stop_at = end
                if side in sides and np.isfinite(close[s, i]):
                    path = close[s + 1:end, i] / close[s, i] - 1
                    adverse = -path if sgn > 0 else path
                    hit = np.nonzero(adverse >= lim)[0]
                    if len(hit):
                        stop_at = s + 1 + hit[0]                  # exit at that bar's close
                        n_stop += 1
                        if cool_bars:
                            ban.setdefault((i, side), []).append((stop_at, stop_at + cool_bars))
                Wm[s:stop_at, i] += w
    return Wm, n_stop


def run_window(P, Fd, raw, a0, a1):
    Sg = N.bucket_demean(P, raw)
    out = {"base": D.stats(P, N.overlap(N.book_top5(P, Sg), H), a0, a1, Fd)[0]}
    for lab, kw in (("stop 2.5 sigma, both legs", dict(k=2.5)), ("stop 2.5 sigma, shorts only", dict(k=2.5, sides=("short",))),
                    ("stop 2.5 sigma + 7-day cool-off", dict(k=2.5, cool_bars=42)), ("stop 4 sigma + 7-day cool-off", dict(k=4.0, cool_bars=42))):
        Wm, n = stopped_book(P, Sg, a0, a1, **kw)
        out[lab] = D.stats(P, Wm, a0, a1, Fd)[0]; out[lab]["stops_per_week"] = round(n / ((a1 - a0) / 42), 2)
    return out


def main():
    res = {}
    Wd = B.load_binance()
    for lab, path, a, z in (("binance_2021_2024", "predL_bfresh", L.F1_FROM, L.F1_TO), ("binance_2024_2026", "predL_bcont", L.F1_TO, None)):
        zc = np.load(f"{HERE}/out/{path}.npz", allow_pickle=False)
        end = z + pd.Timedelta(days=5) if z is not None else pd.Timestamp(int(zc["t"].max()), tz="UTC") + pd.Timedelta(hours=4)
        P = N.extend(B.BPanel(Wd, a - pd.Timedelta(days=45), end)); Fd = B.binance_funding(P)
        a0 = int(P.idx.get_indexer([a])[0]); a1 = int(P.idx.get_indexer([z])[0]) if z is not None else len(P.idx)
        res[lab] = run_window(P, Fd, L.to_wide(P, zc["t"], zc["sym"], zc["pred"]), a0, a1); print(lab, json.dumps(res[lab]), flush=True)
        del P, Fd; gc.collect()
    del Wd; gc.collect()
    P = N.extend(S.Panel("native", "4h")); T = len(P.idx)
    t0 = np.nonzero(P.elig.any(axis=1).values)[0][0] + S.INIT_TRAIN_DAYS * P.bpd
    Fd, _ = N.load_funding(P); z = np.load(f"{HERE}/out/predL_C_pooled.npz", allow_pickle=False)
    res["hyperliquid_2025_2026"] = run_window(P, Fd, L.to_wide(P, z["t"], z["sym"], z["pred"]), t0, T)
    print("hyperliquid", json.dumps(res["hyperliquid_2025_2026"]), flush=True)
    json.dump(res, open(f"{HERE}/out/results_dd2.json", "w"), indent=1)


if __name__ == "__main__":
    main()
