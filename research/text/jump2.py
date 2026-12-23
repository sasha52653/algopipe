"""jump_protocol.json, amendment 1: jump and hedge against Hyperliquid's equal-weighted market; the 4-hour books at Hyperliquid quotes. Usage: jump2.py EMBED_DIR"""
import glob, json, os, sys
import lz4.frame, numpy as np, pandas as pd, pyarrow as pa, pyarrow.csv as pc, pyarrow.parquet as pq
import fusion as F, newsmodel as N
from bt.data.panel import asset_of
E = os.path.expanduser(sys.argv[1]); D = f"{E}/bge_target"; MIN, DAY, H4 = F.MIN, N.DAY, N.H4; W0, MID, END = F.W0, F.MID, F.END; A = os.path.expanduser("~/hl-archive/asset_ctxs"); D0 = pd.Timestamp("2023-11-15").value // DAY; ND = pd.Timestamp("2026-11-30").value // DAY - D0; O = f"{E}/hlmin"; os.makedirs(O, exist_ok=True)
uniq = lambda pat: {i for f in glob.glob(pat) for i in pq.read_table(f, columns=["instrument"]).column(0).unique().to_pylist()}
hlmain = uniq(f"{N.RAW}/hyperliquid_s3/bars/4h/*.parquet"); hip = {i.split(":")[-1] for i in uniq(f"{N.RAW}/hyperliquid_api/bars/4h/*.parquet") if i.startswith("hl:hip3:")}; c2a = {i.split(":")[-1]: asset_of(i, {}) for i in hlmain}; names = sorted(set(c2a.values())); col = {s: i for i, s in enumerate(names)}; nc = len(names); sh_ = (ND * 1440, nc)
if not os.path.exists(f"{O}/done"):
    MM = [np.lib.format.open_memmap(f"{O}/{v}.npy", "w+", "f4", sh_) for v in ("mid", "bid", "ask")]; VL = np.full((ND * 24, nc), np.nan, "f4"); cs = ["mid_px", "impact_bid_px", "impact_ask_px", "day_ntl_vlm"]
    for d in range(ND):
        f = f"{A}/{pd.Timestamp((D0 + d) * DAY):%Y%m%d}.csv.lz4"; M = np.full((3, 1440, nc), np.nan, "f4")
        if os.path.exists(f):
            q = pc.read_csv(pa.py_buffer(lz4.frame.decompress(open(f, "rb").read())), convert_options=pc.ConvertOptions(include_columns=["time", "coin"] + cs, column_types={"time": pa.timestamp("ns", tz="UTC")} | {c: pa.float64() for c in cs})); q = q.set_column(1, "coin", q.column("coin").dictionary_encode()).unify_dictionaries(); c = q.column("coin").combine_chunks(); c = c.chunk(0) if isinstance(c, pa.ChunkedArray) else c
            g = np.array([col.get(c2a.get(s, "?"), -1) for s in c.dictionary.to_pylist()])[c.indices.to_numpy()]; m = (q.column("time").cast(pa.int64()).to_numpy() - (D0 + d) * DAY + MIN // 2) // MIN; v = q.column("mid_px").to_numpy(); ok = (g >= 0) & (m >= 0) & (m < 1440) & np.isfinite(v)
            for k in range(3): M[k][m[ok], g[ok]] = q.column(cs[k]).to_numpy()[ok]
            h = ok & (m % 60 == 0); VL[d * 24 + m[h] // 60, g[h]] = q.column("day_ntl_vlm").to_numpy()[h]
        M[M <= 0] = np.nan
        for k in range(3): MM[k][d * 1440:(d + 1) * 1440] = M[k]
    [x.flush() for x in MM]; np.save(f"{O}/vol24.npy", VL); json.dump(names, open(f"{O}/names.json", "w")); open(f"{O}/done", "w").write("ok"); del MM
assert json.load(open(f"{O}/names.json")) == names; mid, bid, ask = (np.load(f"{O}/{v}.npy", mmap_mode="r") for v in ("mid", "bid", "ask")); VL = np.load(f"{O}/vol24.npy"); base = D0 * DAY; print("minute store ready", mid.shape, flush=True)
R = pd.read_parquet(f"{D}/rows.parquet"); R["s"] = np.load(f"{D}/rich_scores_24h.npz")["news"][:, 0]; R["mx"] = np.load(f"{E}/audit_scores.npz")["mx"]; pub = R["pub"].to_numpy(); stock = R.asset.isin(hip - set(names) - {"ANT", "BOT"}) & (pub >= pd.Timestamp("2025-06-01").value); R = R[(pub >= W0) & (pub < END) & np.isfinite(R.s) & R.asset.isin(names) & ~stock].reset_index(drop=True)
pub = R["pub"].to_numpy(); vol = R.vol.to_numpy(); z = np.clip(R.s.to_numpy(), -2, 2); n = len(R); ca = np.array([col[a] for a in R.asset]); pm = (-(-pub // MIN) * MIN - base) // MIN; t4 = (-(-(pub + 180 * 10**9) // H4) * H4 - base) // MIN; r_ = np.arange(n); hr = pub < MID; yr = pd.to_datetime(pub).year.to_numpy(); w = .01 / vol; w = np.minimum(w / np.nanmean(w), 3)
def mkt(i, j):
    o = np.full(len(i), np.nan)
    for s in range(0, len(i), 2000): a, b = i[s:s + 2000], j[s:s + 2000]; e = VL[a // 60] >= 1e6; x = np.clip(mid[b] / mid[a] - 1, -.9, 3); o[s:s + 2000] = np.nanmean(np.where(e, x, np.nan), axis=1)
    return o
btc = col["BTC"]; J = {"market": np.full((61, n), np.nan), "btc": np.full((61, n), np.nan)}
for k in range(61): c = mid[pm + k, ca] / mid[pm - 5, ca] - 1; J["market"][k] = c - mkt(pm - 5, pm + k); J["btc"][k] = c - (mid[pm + k, btc] / mid[pm - 5, btc] - 1)
print("jumps measured", flush=True); thr = 2 * vol * np.sqrt(np.where(np.arange(61) <= 3, 8, np.arange(61) + 5)[:, None] / 240)
def first(mv): hit = np.abs(mv) >= thr; e = hit[:4].any(0); l = ~e & hit.any(0); k = np.where(e, hit[:4].argmax(0), np.where(l, hit.argmax(0), -1)); return e, l, k, np.sign(mv[np.maximum(k, 0), r_])
def trade(pos, i, j, m):
    q = np.flatnonzero(m & (pos != 0) & np.isfinite(pos)); i, j, d, c = i[q], j[q], np.sign(pos[q]), ca[q]; h = mkt(i, j); g, x = np.full(n, np.nan), np.full(n, np.nan); a_, b_ = ask[i, c], bid[i, c]; gr = d * (mid[j, c] / mid[i, c] - 1 - h) * 1e4; nt = np.where(d > 0, bid[j, c] / a_ - 1, 1 - ask[j, c] / b_) * 1e4 - d * h * 1e4 - 19; ok = np.isfinite(gr) & np.isfinite(nt); g[q], x[q] = np.where(ok, gr, np.nan), np.where(ok, nt, np.nan); return g, x, np.abs(pos)
def rep(g, x, s, m=True):
    u = np.isfinite(x) & m; av = lambda y, q: round(float(np.average(y[q], weights=s[q])), 1) if q.sum() > 20 else None; return {"n": int(u.sum()), "gross": av(g, u), "gross_t": N.byday(np.where(u, s * g, np.nan), pub)[1], "net": av(x, u), "t": N.byday(np.where(u, s * x, np.nan), pub)[1], "h1": av(x, u & hr), "h2": av(x, u & ~hr), "years": [av(x, u & (yr == y)) for y in (2024, 2025, 2026)]}
def pair(x, y, s): u = np.isfinite(x) & np.isfinite(y); d = N.byday(np.where(u, s * x, np.nan), pub)[0] - N.byday(np.where(u, s * y, np.nan), pub)[0]; return {"n": int(u.sum()), "diff": round(float(np.average((x - y)[u], weights=s[u])), 1), "t": round(N.I4.nwt(d.dropna().to_numpy(), 3), 2)}
news = z * w; res = {}
for src in ("market", "btc"):
    e, l, k, sg = first(J[src]); en = pm + np.where(k >= 0, k + 1, 1); fo = sg * w; print(f"== jump against {src}: early {int(e.sum())}, late {int(l.sum())}"); g, x, s = trade(news, en, en + 1440, e); g4, x4, _ = trade(news, t4, t4 + 1440, e); r = {"judged": rep(g, x, s), "4h": rep(g4, x4, s), "pair": pair(x, x4, s)}; print("news, minute after the jump, 24h:", r["judged"]); print("same posts, 4h close:           ", r["4h"], "| paired", r["pair"], flush=True)
    for lag in (15, 60): g_, x_, _ = trade(news, en + lag, en + lag + 1440, e); print(f"   {lag} min later still:", rep(g_, x_, s))
    dy = pd.Series(np.where(np.isfinite(x), s * x, 0)).groupby(pub // DAY).sum(); top = dy.nlargest(5).index; r["ex5"] = rep(g, x, s, ~np.isin(pub // DAY, top)); print("   without the best 5 days:", r["ex5"]); print("   longs:", rep(g, x, s, z > 0)); print("   shorts:", rep(g, x, s, z < 0))
    for nm, pos, m in (("news", news, e), ("follow the jump", fo, e), ("news, agrees with jump", news, e & (np.sign(z) == sg)), ("news, against the jump", news, e & (np.sign(z) == -sg)), ("late jumps: news", news, l), ("late jumps: follow", fo, l)):
        L = {h: rep(*trade(pos, en, en + h, m)) for h in (5, 15, 60, 240, 1440)}; r[nm] = L; print(f"   {nm:24s}", " | ".join(f"{h}m {v['gross']:+.0f} net {v['net']:+.0f} (t {v['t']:+.1f})" for h, v in L.items()), "| n", L[1440]["n"], flush=True)
    res[src] = r
j = res["market"]["judged"]; p = res["market"]["pair"]; c = [j["net"] > 0 and j["t"] >= 2, min(j["h1"], j["h2"]) > 0, p["diff"] > 0 and p["t"] >= 2]; res["checks"] = [bool(v) for v in c]; res["verdict"] = "PASS" if all(c) else "FAIL"; print("JUDGED (amended):", res["checks"], res["verdict"])
# the 4-hour books at Hyperliquid quotes
gi = np.arange(0, ND * 1440, 240); C = np.array(mid[gi]); r = np.clip(C[1:] / C[:-1] - 1, -.9, 3); el = VL[gi // 60] >= 1e6; m_ = np.nanmean(np.where(el[:-1], r, np.nan), axis=1); rr = np.nan_to_num(r - m_[:, None]); sv = pd.DataFrame(np.vstack([np.full(nc, np.nan), r])).rolling(180, min_periods=36).std().to_numpy(); hs = (np.array(ask[gi]) / np.array(bid[gi]) - 1) / 2 * 1e4; hs = np.where(np.isfinite(hs), np.minimum(hs, 200), 25); dg = (gi[1:] - 1) // 1440 + D0; ds = np.arange(W0 // DAY, END // DAY); T_ = len(gi); react = R.p_react.to_numpy(); adv = VL[np.maximum(pm // 60, 0), ca]
def book(ok, hd, fee=4.5):
    ix = np.flatnonzero(ok); k = hd // 4; i0 = t4[ix] // 240; X_, M = np.zeros((T_ + 20, nc)), np.zeros((T_ + 20, nc))
    for sg_, q in ((1, 0), (-1, k)): np.add.at(X_, (i0 + q, ca[ix]), sg_ * z[ix]); np.add.at(M, (i0 + q, ca[ix]), sg_)
    X_, M = np.cumsum(X_, 0)[:T_], np.cumsum(M, 0)[:T_]; pos = np.where(M > .5, X_ / np.maximum(M, 1), 0) * np.nan_to_num(np.minimum(.01 / sv, 2)); gr = (pos[:-1] * rr).sum(1); dl = np.abs(np.diff(pos, axis=0, prepend=0))[:-1]; nt = pos.sum(1); cst = (dl * (fee + hs[:-1])).sum(1) / 1e4 + 5 * np.abs(np.diff(nt, prepend=0))[:-1] / 1e4; f = lambda v: pd.Series(v).groupby(dg).sum().reindex(ds).fillna(0).to_numpy(); G, X2 = f(gr), f(gr - cst); s = lambda v: round(float(v.mean() / (v.std() + 1e-12) * 365 ** .5), 2); y = pd.to_datetime(ds * DAY).year; b5 = np.sort(X2)[-5:].sum() / X2.sum()
    return {"posts": len(ix), "sharpe before costs": s(G), "sharpe": s(X2), "t": round(N.I4.nwt(X2, 3), 2), "years": [s(X2[y == q]) for q in (2024, 2025, 2026)], "since mid-2025": s(X2[ds * DAY >= MID]), "best 5 days share": round(float(b5), 2)}
e, _, _, _ = first(J["market"]); h3 = np.abs(J["market"][3]) >= thr[3]; adv = np.nan_to_num(adv); res["books"] = {}
for nm, m, hd in (("current: Binance jump >=2x at minute 3", np.abs(react) >= 2, 24), ("current: Hyperliquid jump >=2x at minute 3", h3, 24), ("current: Hyperliquid jump, minutes 0-3", e, 24), ("tuned: Binance jump >=3x, strong, no repeats, 48h, >=$5M", (np.abs(react) >= 3) & (np.abs(R.s) >= 1) & (R.mx < .8) & (adv >= 5e6), 48), ("tuned: Hyperliquid jump >=3x", (np.abs(J["market"][3]) >= 1.5 * thr[3]) & (np.abs(R.s) >= 1) & (R.mx < .8) & (adv >= 5e6), 48)): res["books"][nm] = book(np.asarray(m), hd); print(nm, res["books"][nm], flush=True)
json.dump(res, open(f"{E}/jump2.json", "w"), indent=1, default=float); print("JUMP2 DONE")
