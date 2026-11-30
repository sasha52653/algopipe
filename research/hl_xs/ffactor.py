"""Test 6: funding as a factor inside the market-neutral books (no spot hedge).
Signals: minus trailing funding (3d, 7d, 30d) and a 50/50 rank blend with the current model. Same books, costs and funding as before.
  python3 ffactor.py spec | run   -> out/carry/ff_spec.json, out/carry/results_ffactor.json
"""
import gc, json, sys
import numpy as np, pandas as pd
import study as S, neutral as N, bpanel as B, blong as L, improve as I

def spec():
    json.dump({"written": "2026-11-27, before running",
               "signals": {"F3/F7/F30": "minus trailing 3/7/30-day funding", "blend_F7": "average of the cross-sectional percentile ranks of the current model and of F7"},
               "windows": "Binance 2021-06..2024-08, Binance 2024-08..2026-11, HL 2025-03..2026-11 (all already used; exploratory)",
               "pass_standalone": "a funding-only book (top-5 or neutral) has net > 0 and Sharpe >= 1 on all three windows",
               "pass_blend": "blend beats the current model on net and Sharpe on all three windows, for that book"}, open("out/carry/ff_spec.json", "w"), indent=1)

def window(P, Fd, a0, a1, model):
    F = pd.DataFrame(Fd, index=P.idx, columns=P.assets)
    sig = {"model": model}
    for n, k in (("F3", 18), ("F7", 42), ("F30", 180)):
        sig[n] = (-F.rolling(k, min_periods=k // 2).sum()).values
    pr = lambda x: pd.DataFrame(x).where(P.elig.values).rank(axis=1, pct=True).values
    sig["blend_F7"] = (pr(model) + pr(sig["F7"])) / 2
    out, ref = {}, {}
    for name, raw in sig.items():
        Sg = N.bucket_demean(P, raw); r = {}
        for bn, Wt in (("top5", N.book_top5(P, Sg)), ("neutral", N.book_bucketed(P, Sg))):
            st, nf = L.book_stats(P, Wt, a0, a1, Fd); d = N.day(nf, 6)
            r[bn] = {"net": round(st["net"], 1), "gross": round(st["gross"], 1), "fund": round(st["fund"], 1), "cost": round(st["cost"], 1), "sharpe": round(st["sharpe"], 2), "maxdd": round(st["maxdd"], 1)}
            if name == "model": ref[bn] = d
            else: r[bn]["corr_with_model"] = round(float(np.corrcoef(d, ref[bn])[0, 1]), 2)
        out[name] = r; print(name, json.dumps(r), flush=True)
    return out

def run():
    res = {}
    W = B.load_binance()
    P = N.extend(B.BPanel(W, I.DEV_FROM - pd.Timedelta(days=45), I.DEV_TO + pd.Timedelta(days=5)))
    z = np.load("out/imp_E0_baseline.npz", allow_pickle=False)
    print("== binance 2021-24"); res["binance_2021_2024"] = window(P, B.binance_funding(P), int(P.idx.get_indexer([I.DEV_FROM])[0]), int(P.idx.get_indexer([I.DEV_TO])[0]), L.to_wide(P, z["t"], z["sym"], z["pred"]))
    del P; gc.collect()
    z = np.load("out/predL_bcont.npz", allow_pickle=False); end = pd.Timestamp(int(z["t"].max()), tz="UTC") + pd.Timedelta(hours=4)
    P = N.extend(B.BPanel(W, L.F1_TO - pd.Timedelta(days=45), end)); del W; gc.collect()
    print("== binance 2024-26"); res["binance_2024_2026"] = window(P, B.binance_funding(P), int(P.idx.get_indexer([L.F1_TO])[0]), len(P.idx), L.to_wide(P, z["t"], z["sym"], z["pred"]))
    del P; gc.collect()
    P = N.extend(S.Panel("native", "4h")); t0 = np.nonzero(P.elig.any(axis=1).values)[0][0] + S.INIT_TRAIN_DAYS * P.bpd
    Fd, _ = N.load_funding(P); z = np.load("out/predL_C_pooled.npz", allow_pickle=False)
    print("== hl"); res["hyperliquid_2025_2026"] = window(P, Fd, t0, len(P.idx), L.to_wide(P, z["t"], z["sym"], z["pred"]))
    ws = list(res.values()); dec = {}
    for bn in ("top5", "neutral"):
        for f in ("F3", "F7", "F30"):
            dec[f"{f}_{bn}_standalone"] = bool(all(w[f][bn]["net"] > 0 and w[f][bn]["sharpe"] >= 1 for w in ws))
        dec[f"blend_{bn}"] = bool(all(w["blend_F7"][bn]["net"] > w["model"][bn]["net"] and w["blend_F7"][bn]["sharpe"] > w["model"][bn]["sharpe"] for w in ws))
    res["decisions"] = dec; json.dump(res, open("out/carry/results_ffactor.json", "w"), indent=1); print("DECISIONS", dec, flush=True)

if __name__ == "__main__":
    {"spec": spec, "run": run}[sys.argv[1]]()
