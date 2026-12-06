"""Thesis 1b: liquidation cascades at hourly resolution, development data only (see 01b_cascades_hourly.md)."""
import glob, json
import numpy as np, pandas as pd
x = pd.concat([pd.read_parquet(f, columns=["bar", "coin", "mark_px", "open_interest", "day_ntl_vlm", "n"]) for f in sorted(glob.glob("/home/sasha/hl-archive/hourly/*.parquet"))])
import sys
W0, W1 = (sys.argv[1], sys.argv[2]) if len(sys.argv) > 2 else ("2023-07-01", "2026-01-01")
x = x[(x["bar"] >= str(pd.Timestamp(W0) - pd.Timedelta(days=30))) & (x["bar"] < str(pd.Timestamp(W1) + pd.Timedelta(days=1))) & (x["n"] >= 30)]
px = x.pivot(index="bar", columns="coin", values="mark_px"); idx = pd.date_range(px.index.min(), px.index.max(), freq="h"); px = px.reindex(idx)
oi = x.pivot(index="bar", columns="coin", values="open_interest").reindex(idx); vol = x.pivot(index="bar", columns="coin", values="day_ntl_vlm").reindex(idx)
dev = (idx >= W0) & (idx < W1); day = idx.floor("D")
lr = np.log(px).diff(); uni = (vol >= 1e6) & px.notna() & lr.notna()
sig = lr.rolling(336, min_periods=168).std().shift(1); z = lr / sig
doi = np.log(oi.where(oi > 0)).diff()
def fwd(h, adj):
    lp = np.log(px); f = lp.shift(-(h + 1)) - lp.shift(-1)
    return (f.sub(f.where(uni).mean(axis=1), axis=0) if adj else f).to_numpy()
def stat(mask, y):
    m = np.asarray(mask) & np.isfinite(y) & dev[:, None]; rows = np.nonzero(m.any(1))[0]
    if not len(rows): return {"n": 0}
    per = pd.Series([y[i][m[i]].mean() for i in rows], index=day[rows]).groupby(level=0).mean()
    n = len(per); t = per.mean() / per.std(ddof=1) * np.sqrt(n) if n > 2 else float("nan")
    return {"events": int(m.sum()), "days": int(n), "mean_pct": round(100 * float(per.mean()), 3), "t": round(float(t), 2)}
U = uni.to_numpy(); Z = z.to_numpy(); D = doi.to_numpy()
cas = U & (Z <= -3) & (D <= np.log(0.97)); ctl = U & (Z <= -3) & (D > np.log(0.995))
# market cascade
med = lr.where(uni).median(axis=1); prev = px.shift(1)
oi_usd_now = (oi * prev).where(uni).sum(axis=1); oi_usd_before = (oi.shift(1) * prev).where(uni).sum(axis=1)
mkt = (med <= np.log(1 - 0.015)) & (np.log(oi_usd_now / oi_usd_before) <= np.log(0.98)) & (uni.sum(axis=1) >= 20)
ew = lr.where(uni).mean(axis=1)
def mstat(h):
    f = ew.shift(-1).rolling(h).sum().shift(-(h - 1)).to_numpy()   # equal-weight return over hours t+2 .. t+1+h
    m = mkt.to_numpy() & dev & np.isfinite(f); per = pd.Series(f[m], index=day[m]).groupby(level=0).mean()
    n = len(per); t = per.mean() / per.std(ddof=1) * np.sqrt(n) if n > 2 else float("nan")
    base = pd.Series(f[dev & np.isfinite(f)]).mean()
    return {"events": int(m.sum()), "days": int(n), "mean_pct": round(100 * float(per.mean()), 3), "t": round(float(t), 2), "all_hours_mean_pct": round(100 * float(base), 4)}
r = {}
for h in (1, 4, 12):
    yr, ya = fwd(h, False), fwd(h, True)
    q = np.nanquantile(D[cas & dev[:, None]], 1 / 3)
    r[f"h{h}"] = {"coin_cascade_raw": stat(cas, yr), "coin_cascade_adj": stat(cas, ya), "control_drop_raw": stat(ctl, yr),
                  "cascade_largest_oi_drop_raw": stat(cas & (D <= q), yr), "cascade_other_raw": stat(cas & (D > q), yr), "market_cascade": mstat(h)}
p1 = any(r[f"h{h}"]["coin_cascade_raw"].get("t", 0) >= 2 for h in (1, 4, 12)); p2 = any(r[f"h{h}"]["market_cascade"].get("t", 0) >= 2 for h in (1, 4, 12))
p3 = r["h4"]["coin_cascade_raw"].get("mean_pct", 0) > r["h4"]["control_drop_raw"].get("mean_pct", 0)
p4 = r["h4"]["cascade_largest_oi_drop_raw"].get("mean_pct", 0) > r["h4"]["cascade_other_raw"].get("mean_pct", 0)
r["verdict"] = {"P1": p1, "P2": p2, "P3": p3, "P4": p4, "visible": bool((p1 or p2) and (p3 or p4))}
print(json.dumps(r, indent=1))
json.dump(r, open(f"/home/sasha/algopipe-runs/tmp/thesis1b_{W0}_{W1}.json", "w"), indent=1)
