"""Price + news model and pipeline audit (fusion_protocol.json, frozen before any run). Usage: fusion.py rows|run DIR"""
import glob, json, os, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, pyarrow.parquet as pq
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "events"))
import newsmodel as N
from bt.data.panel import asset_of
from study import fetch_day
MIN = 60 * 10**9; H = {"1h": 60, "4h": 240, "24h": 1440, "72h": 4320}; DEL = [0, 3, 15, 60, 240]; W0, MID, END = (pd.Timestamp(x).value for x in ("2024-01-01", "2025-06-15", "2026-11-25")); Y23 = pd.Timestamp("2023-01-01").value


def rows(D):
    d = pd.read_parquet(f"{D}/posts.parquet"); pub = d.published.astype("datetime64[ns]").astype("int64").to_numpy(); RAW, H4 = N.RAW, N.H4
    b = pd.concat([pq.read_table(f, columns=["time", "instrument", "close", "quote_volume", "volume", "taker_buy_volume"]).to_pandas() for f in sorted(glob.glob(f"{RAW}/binance_archive/bars/4h/*.parquet"))]); b = b[~b.instrument.str.contains("BUSD|USDC$|_")]
    if b.time.dtype != np.int64: b["time"] = pd.to_datetime(b.time, utc=True).astype("int64")
    am = {i: asset_of(i, {}) for i in b.instrument.unique()}; b["asset"] = b.instrument.map(am); b = b.drop_duplicates(["time", "asset"], keep="last"); sym = b.groupby("asset").instrument.last().str.split(":").str[2].to_dict()
    pv = lambda c: b.pivot(index="time", columns="asset", values=c).sort_index(); C = pv("close"); grid = np.arange(C.index[0], C.index[-1] + H4, H4); C = C.reindex(grid); V = pv("quote_volume").reindex(grid); TB = (pv("taker_buy_volume") / pv("volume").replace(0, np.nan)).reindex(grid) * 2 - 1
    sig = np.log(C).diff().rolling(180, min_periods=36).std(); adv = V.rolling(42, min_periods=42).mean() * 6; el = (adv >= 1e6) & C.notna(); rel = {}
    for k in (1, 6, 18, 42, 180): r = C / C.shift(k) - 1; rel[k] = r.sub(r.where(el).clip(-.9, 3).mean(axis=1), axis=0)
    f = pd.concat([pd.read_parquet(x, columns=["time", "instrument", "rate"]) for x in sorted(glob.glob(f"{RAW}/binance_archive/funding/-/*.parquet"))]); f["time"] = pd.to_datetime(f.time, utc=True).astype("int64") if f.time.dtype != np.int64 else f.time
    f["asset"] = f.instrument.map(lambda i: asset_of(i, {})); f = f[~f.instrument.str.contains("BUSD|USDC$|_")]; f["time"] = -(-f.time // H4) * H4; FU = f.pivot_table(index="time", columns="asset", values="rate", aggfunc="sum").reindex(index=grid, columns=C.columns).fillna(0).rolling(18).sum()
    h = N.panel("hyperliquid_s3/bars/4h/*.parquet", "volume"); HL = h[h.volume > 0].pivot(index="time", columns="asset", values="volume").reindex(index=grid, columns=C.columns).notna().rolling(6, min_periods=1).max() > 0
    x = d.coins.explode(); ri = x.index.to_numpy(); co = x.to_numpy(); ci = C.columns.get_indexer(co); ti = np.searchsorted(grid, pub[ri], side="right") - 1; ok = (ci >= 0) & (co != "BTC") & (ti > 200) & (ti < len(grid) - 1); ri, ci, ti = ri[ok], ci[ok], ti[ok]
    ok = el.to_numpy()[ti, ci] & (sig.to_numpy()[ti, ci] > 0); ri, ci, ti = ri[ok], ci[ok], ti[ok]; g = lambda M: M.to_numpy()[ti, ci]; R = pd.DataFrame({"post": ri, "asset": C.columns.to_numpy()[ci], "pub": pub[ri], "vol": g(sig), "on_hl": g(HL)})
    for k, r in rel.items(): R[f"p_rel{k}"] = np.clip(g(r) / (R.vol * k ** .5), -6, 6)
    R["p_vol"] = np.log(R.vol); R["p_surge"] = np.log(g(V.rolling(6).mean() / V.rolling(180, min_periods=42).mean()) + 1e-3); R["p_adv"] = np.log(g(adv)); R["p_tb6"] = g(TB.rolling(6).mean()); R["p_tb18"] = g(TB.rolling(18).mean()); R["p_fund"] = g(FU).clip(-.05, .05)
    bt = C["BTC"]; bs = sig["BTC"]; R["p_btc6"] = ((bt / bt.shift(6) - 1) / (bs * 6 ** .5)).to_numpy()[ti]; R["p_btc42"] = ((bt / bt.shift(42) - 1) / (bs * 42 ** .5)).to_numpy()[ti]
    # 2021-22: entry at the next 4h close
    e4 = np.searchsorted(grid, R["pub"].to_numpy() + 180 * 10**9); mk = lambda n: (C.shift(-n) / C - 1).where(el).clip(-.9, 3).mean(axis=1).to_numpy()
    old = R["pub"].to_numpy() < Y23; R["entry"] = np.where(old, grid[np.minimum(e4, len(grid) - 1)], -(-(R["pub"] + 180 * 10**9) // MIN) * MIN)
    for k, n in (("4h", 1), ("24h", 6), ("72h", 18)):
        v = (C.shift(-n) / C - 1).to_numpy()[np.minimum(e4, len(grid) - 1), ci] - mk(n)[np.minimum(e4, len(grid) - 1)]; R[f"r_3_{k}"] = np.where(old, v, np.nan)
    R["r_3_1h"] = np.nan
    # 2023+: 1m prices
    nw = np.flatnonzero(~old); pm = -(-R["pub"].to_numpy()[nw] // MIN) * MIN; need = {"m60": pm - 60 * MIN, "m5": pm - 5 * MIN}
    for q in DEL:
        e = pm + 3 * MIN if q == 3 else pm + q * MIN; need[f"e{q}"] = e
        for k, n in H.items():
            if q == 3 or k == "24h": need[f"x{q}_{k}"] = e + n * MIN
    allm = np.unique(np.concatenate(list(need.values()))); blocks = []
    for day in np.unique(allm // N.DAY):
        p = f"{RAW}/binance_archive/bars/1m/{pd.Timestamp(day * N.DAY):%Y-%m-%d}.parquet"
        if not os.path.exists(p): continue
        t = pq.read_table(p, columns=["time", "instrument", "close"]).to_pandas(); t["time"] = pd.to_datetime(t.time, utc=True).astype("datetime64[ns, UTC]").astype("int64") if t.time.dtype != np.int64 else t.time      # stamped at the bar's END: close at T is the price at T
        t = t[t.time.isin(allm[allm // N.DAY == day])]; t["asset"] = t.instrument.map(lambda i: asset_of(i, {})); blocks.append(t.pivot_table(index="time", columns="asset", values="close", aggfunc="last").astype(np.float32))
    PX = pd.concat(blocks).sort_index(); print("minute panel", PX.shape, flush=True); a = R.asset.to_numpy()[nw]; pi, pc = PX.index, PX.columns; val = PX.to_numpy(); P = {}
    for k, t in need.items():
        i, j = pi.get_indexer(t), pc.get_indexer(a); P[k] = np.where((i >= 0) & (j >= 0), val[i, j], np.nan).astype(float)
    miss = np.flatnonzero(~np.isin(a, pc)); cache = os.path.expanduser("~/algopipe-research/events/klines"); jobs = sorted({(sym[a[i]], f"{pd.Timestamp(t[i]):%Y-%m-%d}", cache) for i in miss for t in need.values()}); print("rows 2023+", len(nw), "outside panel", len(miss), "symbol-days", len(jobs), flush=True)
    with ThreadPoolExecutor(8) as ex: list(ex.map(fetch_day, jobs))
    for s, ix in pd.Series(miss).groupby([sym[a[i]] for i in miss]):
        ix = ix.to_numpy(); days = sorted({f"{pd.Timestamp(t[i]):%Y-%m-%d}" for i in ix for t in need.values()}); k = pd.concat([pd.read_parquet(f"{cache}/{s}-{q}.parquet") for q in days]).drop_duplicates("time"); se = pd.Series(k.open.to_numpy(float), index=k.time.astype("datetime64[ns]").astype("int64"))
        for q, t in need.items(): P[q][ix] = se.reindex(t[ix]).to_numpy()
    lp = np.log(val)
    def mkt(t0, t1):
        i, j = pi.get_indexer(t0), pi.get_indexer(t1); o = np.full(len(i), np.nan); g_ = (i >= 0) & (j >= 0)
        for s in range(0, len(i), 4000):
            q = np.arange(s, min(s + 4000, len(i))); q = q[g_[q]]; o[q] = np.nanmean(np.clip(np.exp(lp[j[q]] - lp[i[q]]) - 1, -.9, 3), axis=1)
        return o
    ret = lambda u, v: P[v] / P[u] - 1 - mkt(need[u], need[v]); col = lambda v: pd.Series(v, index=nw).reindex(range(len(R))).to_numpy(); vm = R.vol.to_numpy()[nw]
    R["p_pre"] = np.nan_to_num(col(np.clip(ret("m60", "m5") / (vm * (55 / 240) ** .5), -8, 8))); R["p_react"] = np.nan_to_num(col(np.clip(ret("m5", "e3") / (vm * (8 / 240) ** .5), -12, 12)))
    for q in DEL:
        for k in H:
            if q == 3: R["r_3_" + k] = np.where(old, R["r_3_" + k], col(ret("e3", f"x3_{k}")))
            elif k == "24h": R[f"r_{q}_24h"] = col(ret(f"e{q}", f"x{q}_24h"))
    R.to_parquet(f"{D}/rows.parquet"); print(R.filter(like="r_").describe().loc[["count", "mean", "std"]].round(4).to_string(), "\nROWS DONE", flush=True)


def net_fit(Xp, Xn, y, A, B, tr, te, seeds=5):
    """Each block through its own layer, joined; epochs chosen on B, then refitted on all of training."""
    import torch; torch.set_num_threads(4); T = lambda a: torch.tensor(np.asarray(a, np.float32)); blocks = [T(x) for x in (Xp, Xn) if x is not None]; Yt = T(y)
    class Net(torch.nn.Module):
        def __init__(s):
            super().__init__(); L = torch.nn; s.b = L.ModuleList([L.Sequential(L.Dropout(.1 if x.shape[1] < 100 else .3), L.Linear(x.shape[1], 24), L.GELU(), L.Dropout(.3)) for x in blocks]); s.h = L.Sequential(L.Linear(24 * len(blocks), 24), L.GELU(), L.Dropout(.3), L.Linear(24, 1))
        def forward(s, ix): return s.h(torch.cat([f(x[ix]) for f, x in zip(s.b, blocks)], 1))[:, 0]
    def go(ix, ep, sd, val=None):
        torch.manual_seed(sd); m = Net(); o = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=.05); g = torch.Generator().manual_seed(sd); ix = torch.tensor(ix); L = []
        for _ in range(ep):
            m.train(); q = ix[torch.randperm(len(ix), generator=g)]
            for k in range(0, len(q), 256): i = q[k:k + 256]; o.zero_grad(); ((m(i) - Yt[i]) ** 2).mean().backward(); o.step()
            if val is not None:
                m.eval()
                with torch.no_grad(): p = m(torch.tensor(val)); L.append((float(((p - Yt[val]) ** 2).mean()), p.numpy()))
        return m, L
    pv = []; pt = []
    for sd in range(seeds):
        _, L = go(A, 12, sd, B); e = int(np.argmin([l for l, _ in L])); pv.append(L[e][1]); m, _ = go(tr, e + 1, sd); m.eval()
        with torch.no_grad(): pt.append(m(torch.tensor(te)).numpy())
    return np.mean(pv, 0), np.mean(pt, 0)


def wf(kind, Xp, Xn, t, tend, y):
    s = np.full(len(y), np.nan); lo, hi = s.copy(), s.copy(); fin = np.isfinite(y); X = np.hstack([x for x in (Xp, Xn) if x is not None])
    for a in range(W0, END, N.Q):
        tr = np.flatnonzero((tend <= a) & fin); te = np.flatnonzero((t >= a) & (t < min(a + N.Q, END))); cut = np.quantile(t[tr], .8); A, B = tr[tend[tr] <= cut], tr[t[tr] > cut]
        if not len(te): continue
        if kind == "net": pv, p = net_fit(Xp, Xn, y, A, B, tr, te)
        elif kind == "lgb":
            fit = lambda ix: N.lgb.train({"objective": "l2", "learning_rate": .03, "num_leaves": 15, "min_child_samples": 200, "feature_fraction": .7, "bagging_fraction": .7, "bagging_freq": 1, "lambda_l2": 10, "verbose": -1, "num_threads": 4, "seed": 0}, N.lgb.Dataset(X[ix], y[ix]), 200); pv, p = fit(A).predict(X[B]), fit(tr).predict(X[te])
        else:
            mu, ym, W = N.ridge(X[A], y[A], N.LAM); l = min(N.LAM, key=lambda l: np.mean((y[B] - ym - (X[B] - mu) @ W[l]) ** 2)); pv = (X[B] - mu) @ W[l]; mu, ym, W = N.ridge(X[tr], y[tr], [l]); p = (X[te] - mu) @ W[l]
        m, sd = pv.mean(), pv.std() + 1e-9; s[te] = (p - m) / sd; q = (np.quantile(pv, [.2, .8]) - m) / sd; lo[te], hi[te] = q
    return s, lo, hi


def run(D):
    R = pd.read_parquet(f"{D}/rows.parquet"); d = pd.read_parquet(f"{D}/posts.parquet"); E = np.load(f"{D}/e.npy"); t = R.entry.to_numpy(); vol = R.vol.to_numpy(); tr0 = t < W0; res = {}
    Xp = R.filter(regex="^p_").to_numpy(float); mu, sd = np.nanmean(Xp[tr0], 0), np.nanstd(Xp[tr0], 0); Xp = np.nan_to_num(np.clip((Xp - mu) / sd, -5, 5)); Xn = E[R.post.to_numpy()].astype(float); Xn = (Xn - Xn[tr0].mean(0)) / Xn[tr0].std(); pc = np.linalg.eigh(np.cov(Xn[tr0].T))[1][:, ::-1][:, :32]; Xl = Xn @ pc
    tgt = lambda c, n: (lambda v: v - np.nanmean(v[tr0]))(np.clip(R[c].to_numpy(float) / (vol * (n / 240) ** .5), -4, 4)); print("rows", len(R), "test", int((t >= W0).sum()), flush=True)
    def judge(s, lo, hi, y, raw):
        g, tt = N.byday(np.clip(s, -4, 4) * y, t); ok = np.isfinite(s) & np.isfinite(y); o = {"n": int(ok.sum()), "ic": round(pd.Series(s[ok]).corr(pd.Series(y[ok]), method="spearman"), 4), "stat": round(float(g.mean()), 4), "t": tt, "halves": [round(float(v.mean()), 4) for v in (g[g.index < MID // N.DAY], g[g.index >= MID // N.DAY])]}
        p = np.where(s > hi, 1, np.where(s < lo, -1, 0)); w = .01 / vol; w = np.minimum(w / np.nanmean(w), 3); u = ok & (p != 0); gr = p * raw * 1e4
        for lab, m in (("all", u), ("h1", u & (t < MID)), ("h2", u & (t >= MID)), ("hl", u & R.on_hl.to_numpy())):
            z = lambda c: N.byday(np.where(m, w * (gr - c), np.nan), t)[1]; wm = lambda c: round(float(np.average(gr[m] - c, weights=w[m])), 1); o[f"trade_{lab}"] = {"n": int(m.sum()), "gross": wm(0), "net23": wm(23), "t23": z(23), "net40": wm(40)}
        return o, g
    # audit
    y = tgt("r_3_24h", 1440); rg = np.random.default_rng(0); ok = np.isfinite(y); v = Xn @ rg.standard_normal(Xn.shape[1]); v = (v - v.mean()) / v.std(); ys = np.full(len(y), np.nan); ys[ok] = rg.permutation(y[ok]); ys = ys / np.nanstd(ys) + .05 * v; s, *_ = wf("ridge", None, Xn, t, t + 1440 * MIN, ys); j = np.isfinite(s) & ok
    res["audit_planted_ic_0.05"] = {"recovered_ic": round(np.corrcoef(s[j], ys[j])[0, 1], 4), "corr_with_truth": round(np.corrcoef(s[j], v[j])[0, 1], 3), "t": N.byday(np.where(j, s * ys, np.nan), t)[1]}; print(res, flush=True)
    for q in DEL:
        yy = tgt(f"r_{q}_24h", 1440); s, lo, hi = wf("ridge", None, Xn, t, t + (1440 + 240) * MIN, yy); o, _ = judge(s, lo, hi, yy, R[f"r_{q}_24h"].to_numpy()); res[f"audit_delay_{q}m"] = o; print("delay", q, o["ic"], o["stat"], o["t"], o["trade_all"], flush=True)
        if q == 3: k = d.kind.reindex(R.post).to_numpy(); res["audit_score_by_kind"] = {c: [int(m.sum()), round(float(np.nanmean(s[m])), 2), round(float(np.nanmean(y[m])), 2)] for c in ("delist", "hack", "monitoring", "spot_listing", "perp_listing", "airdrop", "unlock") if (m := (k == c) & np.isfinite(s) & ok).sum() > 5}; print(res["audit_score_by_kind"], flush=True)
    for h, n in (("24h", 1440), ("4h", 240), ("1h", 60), ("72h", 4320)):
        y = tgt(f"r_3_{h}", n); raw = R[f"r_3_{h}"].to_numpy(); te = t + n * MIN
        for kind in ("net", "ridge", "lgb"):
            G = {}
            for nm, a, b in (("price", Xp, None), ("news", None, Xl if kind == "lgb" else Xn), ("price+news", Xp, Xl if kind == "lgb" else Xn)):
                s, lo, hi = wf(kind, a, b, t, te, y); o, G[nm] = judge(s, lo, hi, y, raw); res[f"{kind}_{h}_{nm}"] = o; print(kind, h, nm, json.dumps(o, default=float), flush=True)
                if kind == "net": np.save(f"{D}/s_{h}_{nm}.npy", s)
            z = (G["price+news"] - G["price"]).dropna(); res[f"{kind}_{h}_news_adds"] = {"diff": round(float(z.mean()), 4), "t": round(N.I4.nwt(z.to_numpy(), 3), 2)}; print("   news adds", res[f"{kind}_{h}_news_adds"], flush=True)
        json.dump(res, open(f"{D}/fusion.json", "w"), indent=1, default=float)
    a = res["net_24h_price+news"]; q = {k: a[f"trade_{k}"] for k in ("all", "h1", "h2", "hl")}; res["verdict"] = {"ic_edge": bool(a["t"] >= 2 and min(a["halves"]) > 0), "news_adds": bool(res["net_24h_news_adds"]["t"] >= 2), "tradable": bool(q["all"]["net23"] > 0 and q["all"]["t23"] >= 2 and min(q[k]["net23"] for k in ("h1", "h2", "hl")) > 0)}
    json.dump(res, open(f"{D}/fusion.json", "w"), indent=1, default=float); print(res["verdict"], "\nFUSION DONE", flush=True)


if __name__ == "__main__":
    {"rows": rows, "run": run}[sys.argv[1]](os.path.expanduser(sys.argv[2]))
