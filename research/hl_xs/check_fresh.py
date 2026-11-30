"""Scrutiny of the fresh Binance test: concentration, blowups, independent P&L recomputation, legs, liquidity."""
import json, numpy as np, pandas as pd
import neutral as N, bpanel as B, blong as L

H = 18; b = 6; yr = b * 365; ann = np.sqrt(yr)
z = np.load("out/predL_bfresh.npz", allow_pickle=False)
W = B.load_binance()
P = N.extend(B.BPanel(W, L.F1_FROM - pd.Timedelta(days=45), L.F1_TO + pd.Timedelta(days=5)))
del W
Fd = B.binance_funding(P)
Sraw = L.to_wide(P, z["t"], z["sym"], z["pred"])
Sg = N.bucket_demean(P, Sraw)
a0 = int(P.idx.get_indexer([L.F1_FROM])[0]); a1 = int(P.idx.get_indexer([L.F1_TO])[0])
out = {}
ret = np.nan_to_num(P.ret.values); F0 = np.nan_to_num(Fd); alt = P.altret.values

for bn, fn in (("top5", N.book_top5), ("neutral", N.book_bucketed)):
    Wt = fn(P, Sg); Wh = N.overlap(Wt, H)
    contrib = (Wh[a0 + H - 1:a1 - 1] * (ret[a0 + H:a1] - F0[a0 + H:a1])).sum(axis=0) * 100      # % of gross, whole window
    o = np.argsort(contrib)
    r = {"best_names": [(P.assets[i], round(float(contrib[i]), 1)) for i in o[::-1][:8]],
         "worst_names": [(P.assets[i], round(float(contrib[i]), 1)) for i in o[:8]],
         "total_pct": round(float(contrib.sum()), 1),
         "share_from_top10_names": round(float(np.sort(contrib)[::-1][:10].sum() / contrib.sum()), 2)}
    s = N.simulate(P, Wt, H, a0, a1, Fd=Fd); nf = s["gross"] - s["cost"] + s["fund"]
    d = N.day(nf, b)
    r["worst_day_pct"], r["best_day_pct"] = round(float(d.min() * 100), 1), round(float(d.max() * 100), 1)
    r["net_ann_ex_10_best_days"] = round(float((d.sum() - np.sort(d)[-10:].sum()) / len(d) * 365 * 100), 1)
    m = pd.Series(nf, index=P.idx[a0 + H:a1]).resample("ME").sum()
    r["months_positive"] = f"{int((m > 0).sum())}/{len(m)}"
    # remove the famous blowups from the universe entirely and rebuild the book
    for drop in (["LUNAUSDT"], ["LUNAUSDT", "FTTUSDT", "SRMUSDT"], [P.assets[i] for i in o[::-1][:10]]):
        S2 = Sg.copy()
        for a in drop:
            if a in P.assets: S2[:, P.assets.index(a)] = np.nan
        s2 = N.simulate(P, fn(P, N.bucket_demean(P, np.where(np.isfinite(S2), Sraw, np.nan))), H, a0, a1, Fd=Fd)
        n2 = s2["gross"] - s2["cost"] + s2["fund"]
        key = "without_" + ("top10_contributors" if len(drop) == 10 else "+".join(x.replace("USDT", "") for x in drop))
        r[key] = dict(net=round(float(n2.sum() / (len(n2) / yr) * 100), 1), sharpe=round(float(n2.mean() / n2.std() * ann), 2))
    # legs against the alt index
    lg = (np.clip(Wh[a0 + H - 1:a1 - 1], 0, None) * (ret[a0 + H:a1] - alt[a0 + H:a1, None])).sum(axis=1)
    sh = (np.clip(Wh[a0 + H - 1:a1 - 1], None, 0) * (ret[a0 + H:a1] - alt[a0 + H:a1, None])).sum(axis=1)
    yrs = (a1 - a0 - H) / yr
    r["long_leg_vs_alt_ann"], r["short_leg_vs_alt_ann"] = round(float(lg.sum() / yrs * 100), 1), round(float(sh.sum() / yrs * 100), 1)
    # liquidity of what is held
    adv = np.nan_to_num(P.adv.values)
    held = np.abs(Wh[a0:a1]) > 0
    r["median_adv_held_musd"] = round(float(np.median(adv[a0:a1][held]) / 1e6), 1)
    r["median_adv_universe_musd"] = round(float(np.median(adv[a0:a1][P.elig.values[a0:a1]]) / 1e6), 1)
    r["p10_adv_held_musd"] = round(float(np.percentile(adv[a0:a1][held], 10) / 1e6), 1)
    out[bn] = r
    print(bn, json.dumps(r), flush=True)

# independent recomputation of the top-5 book with plain loops (no shared simulator code)
px = P.close.values; NA = px.shape[1]; books, pnl, cost, fund = [], [], [], []; prev = np.zeros(NA)
for t in range(a0, a1 - 1):
    s = Sg[t]; ids = np.nonzero(np.isfinite(s))[0]; w = np.zeros(NA)
    if len(ids) >= 15:
        o = ids[np.argsort(s[ids])]; w[o[-5:]] = 0.1; w[o[:5]] = -0.1
    books.append(w); held = np.sum(books[-H:], axis=0) / H
    r1 = px[t + 1] / px[t] - 1; r1[~np.isfinite(r1)] = 0
    if t + 1 >= a0 + H:
        pnl.append(float(held @ r1)); cost.append(7.5e-4 * np.abs(held - prev).sum()); fund.append(-float(held @ np.nan_to_num(Fd[t + 1])))
    prev = held
pnl, cost, fund = map(np.array, (pnl, cost, fund)); nf_i = pnl - cost + fund
s = N.simulate(P, N.book_top5(P, Sg), H, a0, a1, Fd=Fd); nf_s = (s["gross"] - s["cost"] + s["fund"])[:len(nf_i)]
out["independent_check"] = dict(bars=len(nf_i), net_ann_independent=round(float(nf_i.mean() * yr * 100), 2),
                                net_ann_simulator=round(float(nf_s.mean() * yr * 100), 2), max_abs_diff=float(np.abs(nf_i - nf_s).max()))
print("independent", out["independent_check"], flush=True)
json.dump(out, open("out/checks_fresh.json", "w"), indent=1)
