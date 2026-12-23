"""instant_protocol.json: entering within the first minutes after a post. Usage: instant.py EMBED_DIR"""
import json, os, sys
import numpy as np, pandas as pd, pyarrow.parquet as pq, glob
import fusion as F, newsmodel as N
from bt.data.panel import asset_of
E = os.path.expanduser(sys.argv[1]); D = f"{E}/bge_target"; MIN, DAY = F.MIN, N.DAY; W0, MID, END = F.W0, F.MID, F.END; R = pd.read_parquet(f"{D}/rows.parquet"); X = np.load(f"{D}/e.npy").astype(float); pub = R["pub"].to_numpy(); a = R.asset.to_numpy(); vol = R.vol.to_numpy(); hl = R.on_hl.to_numpy(); po = pd.read_parquet(f"{E}/bge/rows.parquet").post.to_numpy(); src = pd.read_parquet(f"{E}/bge/posts.parquet").source.to_numpy()[po]
hip = set().union(*[{i.split(":")[-1] for i in pq.read_table(f, columns=["instrument"]).column(0).unique().to_pylist() if i.startswith("hl:hip3:")} for f in glob.glob(f"{N.RAW}/hyperliquid_api/bars/4h/*.parquet")]); main_ = {asset_of(i, {}) for f in glob.glob(f"{N.RAW}/hyperliquid_s3/bars/4h/*.parquet") for i in pq.read_table(f, columns=["instrument"]).column(0).unique().to_pylist()}; stock = np.isin(a, list(hip - main_ - {"ANT", "BOT"})) & (pub >= pd.Timestamp("2025-06-01").value)
pm = -(-pub // MIN) * MIN; ENT, HO = [0, 1, 2, 3, 5], [5, 15, 60, 240]; off = sorted({-5} | set(ENT) | {e + h for e in ENT for h in HO}); Pc = {o: np.full(len(R), np.nan) for o in off}; Pb = {o: np.full(len(R), np.nan) for o in off}
b = pd.concat([pq.read_table(x, columns=["instrument"]).to_pandas().drop_duplicates() for x in sorted(glob.glob(f"{N.RAW}/binance_archive/bars/4h/*.parquet"))]); b = b[~b.instrument.str.contains("BUSD|USDC$|_")].drop_duplicates("instrument", keep="last"); sym = {asset_of(i, {}): i.split(":")[2] for i in b.instrument}; K = os.path.expanduser("~/algopipe-research/events/klines")
tm = np.stack([pm + o * MIN for o in off]); dd = tm // DAY
def put(dst, rows_, oi, lookup): dst[off[oi]][rows_] = lookup
for d in np.unique(dd):
    f = f"{N.RAW}/binance_archive/bars/1m/{pd.Timestamp(d * DAY):%Y-%m-%d}.parquet"
    if not os.path.exists(f): continue
    oi, ri = np.nonzero(dd == d); need = np.unique(tm[oi, ri]); q = pq.read_table(f, columns=["time", "instrument", "close"]).to_pandas(); q = q[q.time.isin(need)]; q["asset"] = q.instrument.map({i: asset_of(i, {}) for i in q.instrument.unique()}); M = q.pivot_table(index="time", columns="asset", values="close", aggfunc="last"); i, j = M.index.get_indexer(tm[oi, ri]), M.columns.get_indexer(a[ri]); V = M.to_numpy(); bt = M["BTC"].to_numpy()
    for k in np.unique(oi): w = oi == k; Pc[off[k]][ri[w]] = np.where((i[w] >= 0) & (j[w] >= 0), V[i[w], j[w]], np.nan); Pb[off[k]][ri[w]] = np.where(i[w] >= 0, bt[i[w]], np.nan)
def fill(dst, rows_, s):
    dy = sorted({f"{pd.Timestamp(x):%Y-%m-%d}" for x in tm[:, rows_].ravel()}); fs = [f"{K}/{s}-{x}.parquet" for x in dy if os.path.exists(f"{K}/{s}-{x}.parquet")]
    if not fs: return
    k = pd.concat([pd.read_parquet(f) for f in fs]).drop_duplicates("time"); se = pd.Series(k.open.to_numpy(float), index=k.time.astype("datetime64[ns]").astype("int64"))
    for z, o in enumerate(off): v = se.reindex(tm[z, rows_]).to_numpy(); dst[o][rows_] = np.where(np.isfinite(dst[o][rows_]), dst[o][rows_], v)
miss = np.flatnonzero(~np.isfinite(np.stack(list(Pc.values()))).all(0))
for s, ix in pd.Series(miss).groupby([sym[a[i]] for i in miss]): fill(Pc, ix.to_numpy(), s)
fill(Pb, np.flatnonzero(~np.isfinite(np.stack(list(Pb.values()))).all(0)), "BTCUSDT"); rel = lambda p, q: (Pc[q] / Pc[p] - 1) - (Pb[q] / Pb[p] - 1); yr = pd.to_datetime(pub).year; print("rows with a price at entry 1 and 60 min later, by year:", pd.Series(yr[np.isfinite(rel(1, 61))]).value_counts().sort_index().to_dict(), flush=True)
nrm = lambda m: vol * (m / 240) ** .5; te0 = (pub >= W0) & (pub < END) & ~stock; print("median absolute move against BTC, bps, 2024-26:", {f"{p}->{q}": round(float(np.nanmedian(np.abs(rel(p, q))[te0]) * 1e4), 1) for p, q in ((-5, 0), (0, 1), (1, 2), (2, 3), (1, 61))}); jump = np.abs(rel(-5, 3) / nrm(8)) >= 2; print("on posts with a jump, share of the -5..+3 min move already done at the end of minute 0 / 1 / 2:", [round(float(np.nanmedian((rel(-5, e) / rel(-5, 3))[te0 & jump])), 2) for e in (0, 1, 2)])
def wf(kind, h):
    y = np.clip(rel(1, 1 + h) / nrm(h), -6, 6); fin = np.isfinite(y) & ~stock; s = np.full(len(y), np.nan); lo, hi = s.copy(), s.copy(); tr0 = pub < W0; Z = (X - X[tr0].mean(0)) / X[tr0].std(); y = y - np.nanmean(y[tr0 & fin])
    for z in range(W0, END, N.Q):
        tr = np.flatnonzero(fin & (pub + (h + 5) * MIN < z)); te = np.flatnonzero((pub >= z) & (pub < min(z + N.Q, END))); cut = np.quantile(pub[tr], .8); A, B = tr[pub[tr] + (h + 5) * MIN <= cut], tr[pub[tr] > cut]
        if not len(te): continue
        if kind == "net": pv, p = F.net_fit(None, Z, y, A, B, tr, te)
        else: mu, ym, w = N.ridge(Z[A], y[A], N.LAM); l = min(N.LAM, key=lambda l: np.mean((y[B] - ym - (Z[B] - mu) @ w[l]) ** 2)); pv = (Z[B] - mu) @ w[l]; mu, ym, w = N.ridge(Z[tr], y[tr], [l]); p = (Z[te] - mu) @ w[l]
        m, sd = pv.mean(), pv.std() + 1e-9; s[te] = (p - m) / sd; lo[te], hi[te] = (np.quantile(pv, [.2, .8]) - m) / sd
    return s, lo, hi, y
w_ = .01 / vol; w_ = np.minimum(w_ / np.nanmean(w_), 3)
def judge(s, lo, hi, e, h, m=True, cost=30.):
    r = rel(e, e + h); p = np.where(s > hi, 1, np.where(s < lo, -1, 0)); u = te0 & np.isfinite(r) & (p != 0) & m; x = p * r * 1e4; f = lambda q, c: (round(float(np.average(x[q] - c, weights=w_[q])), 1), N.byday(np.where(q, w_ * (x - c), np.nan), pub)[1]); g, gt = f(u, 0); n, nt = f(u, cost); return {"n": int(u.sum()), "gross": g, "gross_t": gt, "net": n, "net_t": nt, "h1": f(u & (pub < MID), cost)[0], "h2": f(u & (pub >= MID), cost)[0], "hl": f(u & hl, cost)[0]}
res = {}; s, lo, hi, y = wf("net", 60); j = judge(s, lo, hi, 1, 60); q = te0 & np.isfinite(y) & np.isfinite(s); j["ic"] = round(float(pd.Series(s[q]).corr(pd.Series(y[q]), method="spearman")), 4); res["JUDGED net, entry 1 min, hold 60 min"] = j; print("JUDGED", j, flush=True)
ex = np.array([not v.startswith("tg:") or ("nnouncements" in v and "CoinMarketCap" not in v) for v in src]); print("   same, exchange notices only:", judge(s, lo, hi, 1, 60, ex)); print("   same, posts that turned out to be jumps:", judge(s, lo, hi, 1, 60, jump)); [print(f"   net model, entry {e}:", judge(s, lo, hi, e, 60)) for e in ENT]
print("ridge grid: gross bps a trade (t) | rows: hold, columns: entry minute", ENT)
for h in HO:
    s, lo, hi, y = wf("ridge", h); q = te0 & np.isfinite(y) & np.isfinite(s); L = [judge(s, lo, hi, e, h) for e in ENT]; res[f"ridge hold {h}"] = L; print(f"hold {h:3d} min, IC {pd.Series(s[q]).corr(pd.Series(y[q]), method='spearman'):+.4f}:", "  ".join(f"{v['gross']:+5.1f} ({v['gross_t']:+.1f})" for v in L), "| exchange notices, entry 0/1/3:", [(v["gross"], v["gross_t"]) for v in (judge(s, lo, hi, e, h, ex) for e in (0, 1, 3))], flush=True)
c = [j["net"] > 0 and j["net_t"] >= 2, min(j["h1"], j["h2"]) > 0, j["hl"] > 0]; res["checks"] = [bool(v) for v in c]; res["verdict"] = "PASS" if all(c) else "FAIL"; print(res["checks"], res["verdict"]); json.dump(res, open(f"{E}/instant.json", "w"), indent=1, default=float); print("INSTANT DONE")
