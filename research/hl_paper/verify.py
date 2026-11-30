"""Pre-freeze checks: (1) core.py reproduces the research code exactly on stored data; (2) live API data + frozen model
reproduce the research model's recent picks closely."""
import json, sys, numpy as np, pandas as pd
sys.path.insert(0, "/home/claude/hl")
import study as S, neutral as N, bpanel as B, feats2 as FX, blong as L, dd2, strat4 as T
import core as C, paper as PA
# (1) exact parity on stored data
close, high, low, vol, _ = S.load_panel("4h"); keep = [c for c in close.columns if ":" not in c]
R = N.extend(S.Panel("native", "4h")); Lp = C.extend(C.LivePanel(close[keep], high[keep], low[keep], vol[keep]))
kl, _ = FX._load("klines", R); v, tb, cnt = (FX.wide(kl, c, R) for c in B.FLOW_SRC)
Fr, Fl = B.portable_features(R, v, tb, cnt), C.portable_features(Lp, v, tb, cnt)
diff = max(float(np.nanmax(np.abs(Fr[k].values - Fl[k].values))) for k in Fr)
z = np.load("/home/claude/hl/out/predL_C_pooled.npz"); model = L.to_wide(R, z["t"], z["sym"], z["pred"])
Sg = N.bucket_demean(R, model); a0, a1 = len(R.idx) - 300, len(R.idx)
same_books = all(np.allclose(x, y, equal_nan=True) for x, y in [
    (N.book_top5(R, Sg), C.book_top5(Lp, C.bucket_demean(Lp, model))),
    (N.book_bucketed(R, Sg), C.book_bucketed(Lp, C.bucket_demean(Lp, model))),
    (dd2.stopped_book(R, Sg, a0, a1, k=2.5, sides=("short",))[0], C.stopped_book(Lp, C.bucket_demean(Lp, model), a0, a1, k=2.5, sides=("short",))[0])])
print("(1) max feature difference", diff, "| books identical", same_books, flush=True)
# (2) live API data + frozen model vs research predictions on the same recent bars
now = pd.Timestamp.now(tz="UTC")
P = C.extend(C.LivePanel(*PA.load_market(now))); v2, tb2, cnt2 = PA.binance_flow(P); F = C.portable_features(P, v2, tb2, cnt2)
T_ = len(P.idx); lo = int(P.idx.get_indexer([pd.Timestamp(int(z["t"].max()), tz="UTC")])[0]) - 179
pred = PA.predictions(P, F, range(lo, T_))
res = L.to_wide(P, z["t"], z["sym"], z["pred"])
cors, ov = [], []
for t in range(lo, lo + 180):
    m = np.isfinite(pred[t]) & np.isfinite(res[t])
    if m.sum() < 20: continue
    cors.append(pd.Series(pred[t][m]).corr(pd.Series(res[t][m]), method="spearman"))
a = C.book_top5(P, C.bucket_demean(P, pred)); b = C.book_top5(P, C.bucket_demean(P, res))
for t in range(lo, lo + 180):
    if np.abs(b[t]).sum() > 0: ov.append(float(((a[t] > 0) & (b[t] > 0)).sum() + ((a[t] < 0) & (b[t] < 0)).sum()) / 10)
print("(2) bars", len(cors), "| rank corr live vs research", round(float(np.mean(cors)), 3), "| top-5 pick overlap", round(float(np.mean(ov)), 3),
      "| eligible coins live/research last bar", int(P.elig.values[lo + 179].sum()), flush=True)
json.dump({"feature_max_diff": diff, "books_identical": bool(same_books), "rank_corr": float(np.mean(cors)), "pick_overlap": float(np.mean(ov))}, open("state/verify.json", "w"), indent=1)
