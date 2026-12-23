"""The live rule of protocol.json over the Hyperliquid minute archive with the walk-forward scores: the benchmark for the paper book.
Everything comes from Hyperliquid (mids, impact quotes, 24h volume, funding); jump2.py must have built EMBED_DIR/hlmin.
Usage: reference.py EMBED_DIR OUT.json"""
import glob, json, os, sys
import numpy as np, pandas as pd, pyarrow.parquet as pq
import fusion as F, newsmodel as N
from bt.data.panel import asset_of

E, OUT = os.path.expanduser(sys.argv[1]), os.path.expanduser(sys.argv[2]); D = f"{E}/bge_target"; O = f"{E}/hlmin"
MIN, DAY, H4 = F.MIN, N.DAY, N.H4; W0, MID, END = F.W0, F.MID, F.END; D0 = pd.Timestamp("2023-11-15").value // DAY; base = D0 * DAY
names = json.load(open(f"{O}/names.json")); col = {s: i for i, s in enumerate(names)}; nc = len(names)
mid, bid, ask = (np.load(f"{O}/{v}.npy", mmap_mode="r") for v in ("mid", "bid", "ask")); VL = np.load(f"{O}/vol24.npy")

# 4h closes, returns, market, volatility (known at each close), half spreads, funding paid over the next bar
gi = np.arange(0, len(mid), 240); T = len(gi); C = np.array(mid[gi], float)
# the archive's files stop early on many days (most of September-November 2026, parts of August-December 2024): closes from Hyperliquid's own 4h candles there
h = pd.concat([pq.read_table(x, columns=["time", "instrument", "close"]).to_pandas() for x in sorted(glob.glob(f"{N.RAW}/hyperliquid_api/bars/4h/*.parquet"))]); h = h[h.instrument.str.startswith("hl:perp:")]; h["time"] = pd.to_datetime(h.time, utc=True).astype("int64") if h.time.dtype != np.int64 else h.time
h["asset"] = h.instrument.map({i: asset_of(i, {}) for i in h.instrument.unique()}); K_ = h.drop_duplicates(["time", "asset"], keep="last").pivot(index="time", columns="asset", values="close").reindex(index=base + gi * MIN, columns=names).to_numpy(float); both = np.isfinite(C) & np.isfinite(K_); hole = ~np.isfinite(C[:, col["BTC"]])
print("closes without a snapshot:", int(hole.sum()), "of", T, "| candle close against mid where both exist, median gap bps", round(float(np.median(np.abs(K_[both] / C[both] - 1)) * 1e4), 2), "| one bar off would be", round(float(np.nanmedian(np.abs(K_[1:] / C[:-1] - 1)) * 1e4), 1), "| holes filled for BTC", int(np.isfinite(K_[hole, col["BTC"]]).sum()), flush=True)
C = np.where(np.isfinite(C), C, K_); C = pd.DataFrame(C).ffill(limit=6).to_numpy(); HS = pd.DataFrame((np.array(ask[gi], float) / np.array(bid[gi], float) - 1) / 2).ffill(limit=6).to_numpy()
r = np.clip(C[1:] / C[:-1] - 1, -.9, 3); el = VL[gi // 60] >= 1e6; el = pd.DataFrame(np.where(np.isfinite(VL[gi // 60]), el, np.nan).astype(float)).ffill(limit=6).fillna(0).to_numpy() > 0; mkt = np.nan_to_num(np.nanmean(np.where(el[:-1], r, np.nan), axis=1))
sv = pd.DataFrame(np.vstack([np.full(nc, np.nan), r])).rolling(180, min_periods=36).std().to_numpy()
f = pd.concat([pd.read_parquet(x, columns=["time", "instrument", "rate"]) for x in sorted(glob.glob(f"{N.RAW}/hyperliquid_api/funding/-/*.parquet"))]); f["time"] = pd.to_datetime(f.time, utc=True).astype("int64") if f.time.dtype != np.int64 else f.time
f = f[f.instrument.str.startswith("hl:perp:")]; f["asset"] = f.instrument.map({i: asset_of(i, {}) for i in f.instrument.unique()}); f = f[f.asset.isin(names)].drop_duplicates(["time", "asset"], keep="last")
k = -(-(f.time.to_numpy() - base + MIN // 2 - MIN) // H4) - 1; ok = (k >= 0) & (k < T - 1); FU = np.zeros((T - 1, nc)); np.add.at(FU, (k[ok], f.asset.map(col).to_numpy()[ok]), f.rate.to_numpy()[ok]); fm = np.nan_to_num(np.nanmean(np.where(el[:-1] & np.isfinite(r), FU, np.nan), axis=1))
print("funding rows", int(ok.sum()), "| mean 8h rate, bps", round(float(FU[el[:-1]].mean() / 4 * 8 * 1e4), 2), flush=True)

# posts: Hyperliquid jump at minute 3 against the equal-weighted Hyperliquid market
R = pd.read_parquet(f"{D}/rows.parquet"); R["s"] = np.load(f"{D}/rich_scores_24h.npz")["news"][:, 0]; pub = R["pub"].to_numpy(); R = R[(pub >= W0) & (pub < END) & np.isfinite(R.s) & R.asset.isin(names)].reset_index(drop=True)
pub = R["pub"].to_numpy(); z = np.clip(R.s.to_numpy(), -2, 2); ca = np.array([col[a] for a in R.asset]); pm = (-(-pub // MIN) * MIN - base) // MIN; i0 = (-(-(pub + 180 * 10**9) // H4) * H4 - base) // H4; t0 = (pub - base) // H4
a, b = pm - 5, pm + 3; m8 = np.empty(len(R))
for s in range(0, len(R), 2000): q = slice(s, s + 2000); m8[q] = np.nanmean(np.where(VL[a[q] // 60] >= 1e6, np.clip(mid[b[q]] / mid[a[q]] - 1, -.9, 3), np.nan), axis=1)
mv = mid[b, ca] / mid[a, ca] - 1 - m8; jump = mv / (sv[t0, ca] * (8 / 240) ** .5); gone = ~np.isfinite(mv); raw_n = int((np.abs(jump) >= 2).sum()); jump = np.where(gone, R.p_react.to_numpy(), jump); print("posts without Hyperliquid minutes (the Binance jump is used):", int(gone.sum()), "| jumps before filling", raw_n); vol_ok = np.nan_to_num(VL[pm // 60, ca]) >= 1e6; big = np.abs(jump) >= 2
print("posts", len(R), "| jumps", int(big.sum()), "| with $1M of Hyperliquid volume", int((big & vol_ok).sum()), flush=True)

dg = (gi[1:] - 1) // 1440 + D0; ds = np.arange(W0 // DAY, END // DAY); inw = (dg >= ds[0]) & (dg <= ds[-1]); yr = pd.to_datetime(ds * DAY).year.to_numpy(); W = np.nan_to_num(np.minimum(.01 / sv, 2)); hs = np.where(np.isfinite(HS), np.minimum(HS, .02), .0025); r0 = np.nan_to_num(r)
day = lambda v: np.bincount(dg[inw] - ds[0], v[inw], minlength=len(ds)); sh = lambda v: round(float(v.mean() / (v.std() + 1e-12) * 365 ** .5), 2)
def book(ok, hedge="market", z=z):
    ix = np.flatnonzero(ok); X, M = np.zeros((T + 8, nc)), np.zeros((T + 8, nc))
    for s, q in ((1, 0), (-1, 6)): np.add.at(X, (i0[ix] + q, ca[ix]), s * z[ix]); np.add.at(M, (i0[ix] + q, ca[ix]), s)
    X, M = np.cumsum(X, 0)[:T], np.cumsum(M, 0)[:T]; p = np.where(M > .5, X / np.maximum(M, 1), 0) * W; net = p.sum(1); h, hf = {"market": (mkt, fm), "btc": (r0[:, col["BTC"]], FU[:, col["BTC"]]), "none": (np.zeros(T - 1),) * 2}[hedge]
    gross = (p[:-1] * r0).sum(1) - net[:-1] * h; fund = -(p[:-1] * FU).sum(1) + net[:-1] * hf; dl = np.abs(p - np.vstack([np.zeros(nc), p[:-1] * (1 + r0)]))[:-1]; dn = np.abs(net - np.r_[0, net[:-1] * (1 + h)])[:-1]; cost = (dl * (4.5e-4 + hs[:-1])).sum(1) + (0 if hedge == "none" else 5e-4) * dn
    return day(gross), day(-cost), day(fund), np.abs(p).sum(1), net
def show(nm, ok, hedge="market"):
    g, c, fu, G, net = book(ok, hedge); v = g + c + fu; live = G[np.isin(gi // 1440 + D0, ds)]
    o = {"posts": int(np.sum(ok)), "sharpe": sh(v), "t": round(N.I4.nwt(v, 3), 2), "without funding": sh(g + c), "before costs": sh(g), "years": [sh(v[yr == y]) for y in (2024, 2025, 2026)], "since mid-2025": sh(v[ds * DAY >= MID]), "without best 5 days": sh(np.where(np.isin(np.arange(len(v)), np.argsort(v)[-5:]), 0, v)), "return a year %": round(float(v.mean() * 36500), 1), "volatility a year %": round(float(v.std() * 365 ** .5 * 100), 1), "costs a year %": round(float(c.mean() * 36500), 1), "funding a year %": round(float(fu.mean() * 36500), 1), "worst drawdown %": round(float((np.cumsum(v) - np.maximum.accumulate(np.cumsum(v))).min() * 100), 1), "size mean / p99 / max": [round(float(x), 2) for x in (live.mean(), np.quantile(live, .99), live.max())], "share of time in the market": round(float((live > 0).mean()), 2)}
    print(nm, json.dumps(o), flush=True); return o
res = {"with a $1M Hyperliquid volume floor": show("with a volume floor", big & vol_ok), "approved rule (no Hyperliquid volume floor)": show("APPROVED RULE", big), "Binance jump (as judged on 2021-22)": show("Binance jump", np.abs(R.p_react.to_numpy()) >= 2), "BTC hedge": show("BTC hedge", big, "btc"), "no hedge": show("no hedge", big, "none")}
rg = np.random.default_rng(0); ix = np.flatnonzero(big); sim = []
for _ in range(200): zz = z.copy(); zz[ix] = z[rg.permutation(ix)]; g, c, fu, *_ = book(big, z=zz); sim.append(sh(g + c + fu))
res["shuffled scores"] = {"mean": round(float(np.mean(sim)), 2), "max": max(sim), "share at or above the real one": float(np.mean(np.array(sim) >= res["approved rule (no Hyperliquid volume floor)"]["sharpe"]))}; print("shuffled", res["shuffled scores"]); json.dump(res, open(OUT, "w"), indent=1); print("REFERENCE DONE")
