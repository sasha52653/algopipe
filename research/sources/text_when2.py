"""text_when.py minute by minute: the text net trained past-only on the first hour, against each stretch around the post. Minute m0 = the first full minute after publication (0 to 60 s later). Usage: text_when2.py EMBED_DIR"""
import os, sys
here = os.path.dirname(os.path.abspath(__file__)); src = open(f"{here}/why.py").read(); E_ = sys.argv[1]; sys.argv = ["x", "none", E_]; exec(src[:src.index("def look():")].replace("os.path.abspath(__file__)", repr(f"{here}/why.py")))
import pyarrow.parquet as pq, newsmodel as N; from bt.data.panel import asset_of; from concurrent.futures import ThreadPoolExecutor
D, n0 = data(); D = D.iloc[:n0]; fz = np.load(f"{OUT}/why_scores.npz")["frozen_react"][:n0]; MIN = 60 * 10**9; pub = D["pub"].to_numpy(); pm = -(-pub // MIN) * MIN; late = (pub >= W0) & (pub < END) & np.isfinite(fz); off = [-60, -5, -1, 0, 1, 2, 3, 5, 15, 60]; P = np.full((n0, len(off)), np.nan); B = P.copy(); a = D.asset.to_numpy()
def one(d):
    ix = np.flatnonzero(late & (pm // DAY == d)); o = []
    for q in (d - 1, d, d + 1):
        f = f"{N.RAW}/binance_archive/bars/1m/{pd.Timestamp(int(q) * DAY):%Y-%m-%d}.parquet"
        if os.path.exists(f): z = pq.read_table(f, columns=["time", "instrument", "close"]).to_pandas(); z = z[(z.time >= d * DAY - 70 * MIN) & (z.time <= (d + 1) * DAY + 70 * MIN)]; z["asset"] = z.instrument.map({i: asset_of(i, {}) for i in z.instrument.unique()}); o.append(z[z.asset.isin(set(a[ix]) | {"BTC"})])
    if not o or not len(ix): return
    z = pd.concat(o).drop_duplicates(["time", "asset"]).pivot(index="time", columns="asset", values="close")
    for k, m in enumerate(off): t = pm[ix] + m * MIN; r = z.index.get_indexer(t); c = z.columns.get_indexer(a[ix]); g = (r >= 0) & (c >= 0); P[ix[g], k] = z.to_numpy()[r[g], c[g]]; h = r >= 0; B[ix[h], k] = z["BTC"].to_numpy()[r[h]]
with ThreadPoolExecutor(4) as ex: list(ex.map(one, np.unique(pm[late] // DAY)))
vol = D.vol.to_numpy(); s = np.where(np.abs(fz) >= np.nanquantile(np.abs(fz[late]), .8), np.sign(fz), 0); jump = np.abs(np.load(f"{E}/combo_scores.npz")["jump"]) >= 2; print("posts", int((late & np.isfinite(P).all(1)).sum()))
for lab, m in (("all posts", late), ("posts with a jump of 2x", late & jump)):
    print(lab)
    for i, j in ((0, 1), (1, 2), (2, 3), (3, 4), (4, 6), (6, 8), (8, 9), (3, 9)): r = (P[:, j] / P[:, i] - 1) - np.where(a == "BTC", 0, B[:, j] / B[:, i] - 1); y = np.clip(r / (vol * ((off[j] - off[i]) / 240) ** .5), -8, 8); u = m & (s != 0) & np.isfinite(r); g = pd.Series(np.clip(s[u] * r[u], -.2, .2) * 1e4).groupby(pub[u] // DAY).mean(); print(f"  {off[i]:+d} to {off[j]:+d} min: rank corr {stat(rankprod(fz, D.assign(y=y), m))} | strongest fifth of the scores: {np.clip(s[u] * r[u], -.2, .2).mean() * 1e4:+.1f} bps (t {g.mean() / g.std() * len(g) ** .5:.1f}, {u.sum()} posts)")
