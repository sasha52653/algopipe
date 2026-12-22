"""Rich market data + news (rich_protocol.json, frozen before any run). Usage: richmarket.py rows|run DIR   (DIR holds fusion.py's rows.parquet, posts.parquet, e.npy)"""
import gc, glob, json, os, sys
import numpy as np, pandas as pd, pyarrow.parquet as pq
import fusion as F, newsmodel as N
from bt.data.panel import asset_of
RAW, H4, MIN = N.RAW, N.H4, F.MIN; HR = 60 * MIN
ns = lambda t: t.to_numpy() if t.dtype == np.int64 else pd.to_datetime(t, utc=True).astype("datetime64[ns, UTC]").astype("int64").to_numpy()
BAD = "BUSD|USDC$|_"


def rows(D):
    import improve2 as I2, improve5 as I5
    from bt import train as TR
    from bt.strategy import build as BU
    from bt.features import Context
    R = pd.read_parquet(f"{D}/rows.parquet"); pub = R["pub"].to_numpy(); a = R.asset.to_numpy(); X = {}
    # model C's inputs on the Binance panel
    P = I5.pilot("pilots/council_tf_11.json", "main"); P.refit = dict(P.refit, seeds=list(range(16))); s = I5.spec_for(P, "base"); cols = s["signal"]["model_spec"]["features"]["columns"]
    mc = P.ml_signal(s); _, mv, cx = I5.context(P, s); mt = np.asarray(mv.times, np.int64); ma = [asset_of(i, {}) for i in mv.instruments]; i = np.searchsorted(mt, pub, side="right") - 1; j = pd.Index(ma).get_indexer(a) if len(set(ma)) == len(ma) else np.array([ma.index(x) if x in ma else -1 for x in a])
    z = np.where(cx.universe, np.asarray(mc, float), np.nan); X["mc"] = np.where((i >= 0) & (j >= 0) & (pub - mt[np.maximum(i, 0)] < H4 + MIN), z[np.maximum(i, 0), j], np.nan); print("model C score on", int(np.isfinite(X["mc"]).sum()), "rows", flush=True)
    del P, mv, cx, mc, z; gc.collect(); P = I5.pilot("pilots/council_tf_11.json", "rich", history=True)      # Binance bars since December 2020
    pn = P.sess.panel("bn_dev"); mv = pn.main_view(); uni = {k: v for k, v in s["universe"].items() if k not in ("venue", "kind")}; cx = Context(mv, BU.universe_mask({"universe": uni}, mv), P.datas["bn_dev"].get("factor") or "binance:perp:BTCUSDT"); t = np.asarray(mv.times, np.int64)
    ins = pd.Series(list(mv.instruments)); ins = ins[~ins.str.contains(BAD)]; m = {}
    for k, v in ins.items(): m.setdefault(asset_of(v, {}), k)
    i = np.searchsorted(t, pub, side="right") - 1; j = np.array([m.get(x, -1) for x in a]); ok = (i >= 0) & (j >= 0) & (pub - t[np.maximum(i, 0)] < H4 + MIN); base = {"ret", "lret", "sigma", "alt_ret", "factor_ret"}
    for n, f, p in cols:
        p = {k: v for k, v in p.items()}; p = dict(p, flow="own") if p.get("flow") not in (None,) else p
        v = np.asarray(TR.values(cx, f, p)); X["c_" + n] = np.where(ok, v[i, j], np.nan).astype(np.float32)
        for k in [k for k in cx.cache if k[0] not in base]: del cx.cache[k]
    print("model C inputs", len(cols), "covered", round(float(ok.mean()), 3), "finite", round(float(np.mean([np.isfinite(X["c_" + c[0]]).mean() for c in cols])), 3), flush=True); P.sess.panels.clear(); del P, pn, mv, cx; gc.collect()
    vol = R.vol.to_numpy(); need = set(a) | {"BTC"}
    asof = lambda T, M, q, age: (lambda k: np.where((k >= 0) & (q - T[np.maximum(k, 0)] <= age), M[np.maximum(k, 0)], np.nan))(np.searchsorted(T, q, side="right") - 1)
    # positioning, hourly, 5 minutes late as in the engine
    fl = ["oi", "oi_usd", "top_ls_accounts", "top_ls_positions", "ls_accounts", "taker_ls_ratio"]; o = []
    for f in sorted(glob.glob(f"{RAW}/binance_vision/positioning/-/*.parquet")):
        q = pq.read_table(f, columns=["time", "instrument"] + fl).to_pandas(); am = {i: asset_of(i, {}) for i in q.instrument.unique() if not pd.Series([i]).str.contains(BAD)[0]}; q["asset"] = q.instrument.map(am); q = q[q.asset.isin(need)]
        q["time"] = ns(q.time); q[fl] = q[fl].astype(np.float32); o.append(q[["time", "asset"] + fl])
    q = pd.concat(o).drop_duplicates(["time", "asset"]).sort_values("time"); G = {k: v for k, v in q.groupby("asset")}; del q, o; adv = np.exp(R.p_adv.to_numpy()); now = pub - 5 * MIN
    for n in ("oi_adv", "oi_1h", "oi_4h", "oi_1d", "oi_3d", "oi_7d", "ls_topacc", "ls_toppos", "ls_all", "ls_topacc_1d", "ls_all_1d", "tls_1h", "tls_1d", "m_btc_oi_1d"): X["x_" + n] = np.full(len(R), np.nan)
    lg = lambda v: np.log(np.where(v > 0, v, np.nan))
    for c, ix in R.groupby("asset").indices.items():
        if c not in G: continue
        g = G[c]; T = g.time.to_numpy(); q = now[ix]; oi = lg(g.oi.to_numpy(float)); z = asof(T, oi, q, 3 * HR); X["x_oi_adv"][ix] = lg(asof(T, g.oi_usd.to_numpy(float), q, 3 * HR)) - np.log(adv[ix])
        for n, h in (("1h", 1), ("4h", 4), ("1d", 24), ("3d", 72), ("7d", 168)): X["x_oi_" + n][ix] = np.clip(z - asof(T, oi, q - h * HR, 3 * HR), -2, 2)
        for n, k in (("topacc", "top_ls_accounts"), ("toppos", "top_ls_positions"), ("all", "ls_accounts")):
            v = lg(g[k].to_numpy(float)); X["x_ls_" + n][ix] = asof(T, v, q, 3 * HR)
            if n != "toppos": X[f"x_ls_{n}_1d"][ix] = X["x_ls_" + n][ix] - asof(T, v, q - 24 * HR, 3 * HR)
        v = lg(g.taker_ls_ratio.to_numpy(float)); X["x_tls_1h"][ix] = asof(T, v, q, 3 * HR); per = max(int(24 * HR / np.median(np.diff(T[-500:]))), 1); X["x_tls_1d"][ix] = asof(T, pd.Series(v).rolling(per, min_periods=per // 3).mean().to_numpy(), q, 3 * HR)
    g = G["BTC"]; T = g.time.to_numpy(); v = lg(g.oi.to_numpy(float)); X["x_m_btc_oi_1d"] = asof(T, v, now, 3 * HR) - asof(T, v, now - 24 * HR, 3 * HR); del G; gc.collect()
    # 4h tables: funding, premium, spot, Coinbase
    def wide(fs, col, sel=None):
        o = []
        for f in fs:
            q = pq.read_table(f).to_pandas(); q = q[q.field == sel] if sel else q[~q.instrument.str.contains(BAD)]; q["asset"] = q.instrument if sel else q.instrument.map(lambda i: asset_of(i, {})); q = q[q.asset.isin(need)]; o.append(pd.DataFrame({"time": -(-ns(q.avail_time if "avail_time" in q else q.time) // H4) * H4, "asset": q.asset.to_numpy(), "v": q[col].to_numpy(float)}))
        q = pd.concat(o); g = np.arange(q.time.min(), q.time.max() + H4, H4); return q, g
    def put(W, names):                                                       # value at the last closed 4h bar
        T = W.index.to_numpy(); k = np.searchsorted(T, pub, side="right") - 1; good = (k >= 0) & (pub - T[np.maximum(k, 0)] < H4 + MIN); V = W.to_numpy(); c = W.columns.get_indexer(a); return np.where(good & (c >= 0), V[np.maximum(k, 0), c], np.nan), np.where(good, V[np.maximum(k, 0), W.columns.get_loc("BTC")], np.nan) if "BTC" in W.columns else None
    q, g = wide(sorted(glob.glob(f"{RAW}/binance_archive/funding/-/*.parquet")), "rate"); FU = q.pivot_table(index="time", columns="asset", values="v", aggfunc="sum").reindex(g).fillna(0)
    for n, b in (("1d", 6), ("3d", 18), ("7d", 42)):
        W = FU.rolling(b).sum(); X["x_fund_" + n], bt = put(W, n)
        if n == "3d":
            med = W.where(W != 0).median(axis=1); X["x_fund_rel"] = put(W.sub(med, axis=0), n)[0]; X["x_m_btc_fund"] = bt
    q, g = wide(sorted(glob.glob(f"{RAW}/binance_archive/premium/4h/*.parquet")), "close"); W = q.pivot_table(index="time", columns="asset", values="v", aggfunc="last").reindex(g); X["x_prem"], X["x_m_btc_prem"] = put(W, 0); X["x_prem_1d"] = put(W.rolling(6, min_periods=3).mean(), 0)[0]; X["x_prem_7d"] = put(W.rolling(42, min_periods=20).mean(), 0)[0]
    S = {}
    for tb, fs in (("spot", ("basis", "kr_prem")), ("spotflow", ("sp_qv", "sp_tb", "pf_qv", "pf_tb", "kr_qv")), ("cb", ("cb_prem", "cb_btc"))):
        for f in fs: q, g = wide(sorted(glob.glob(f"{RAW}/ext_{tb}/ext/-/*.parquet")), "value", f); S[f] = q.pivot_table(index="time", columns="asset", values="v", aggfunc="last").reindex(g)
    X["x_basis"] = put(S["basis"], 0)[0]; X["x_basis_7d"] = put(S["basis"].rolling(42, min_periods=20).mean(), 0)[0]; X["x_kr_prem"] = put(S["kr_prem"], 0)[0]; X["x_cb_prem"] = put(S["cb_prem"].ffill(limit=6), 0)[0]; X["x_m_cb_btc"] = put(S["cb_btc"].ffill(limit=6), 0)[1]
    su = lambda k, n: S[k].rolling(n, min_periods=n // 2).sum()
    X["x_sp_share"] = put(su("sp_qv", 18) / (su("sp_qv", 18) + su("pf_qv", 18)), 0)[0]; X["x_kr_share"] = put(su("kr_qv", 18) / (su("kr_qv", 18) + su("sp_qv", 18)), 0)[0]
    for n, b in (("1d", 6), ("3d", 18)): X["x_sp_imb_" + n] = put(2 * su("sp_tb", b) / su("sp_qv", b) - 1, 0)[0]; X["x_pf_imb_" + n] = put(2 * su("pf_tb", b) / su("pf_qv", b) - 1, 0)[0]
    del S; gc.collect()
    # 1m flow around the post (bars are stamped at their end); coins of the 1m panel only
    for n in ("vol60", "imb60", "vol8", "imb8"): X["x_" + n] = np.full(len(R), np.nan)
    pm = -(-pub // MIN) * MIN; days = {} if not (pub >= F.Y23).any() else pd.Series(np.arange(len(R))[pub >= F.Y23]).groupby((pm[pub >= F.Y23] - 60 * MIN) // N.DAY).apply(lambda v: v.to_numpy())
    for d0, ix in days.items():
        o = []
        for d in (d0, d0 + 1):
            f = f"{RAW}/binance_archive/bars/1m/{pd.Timestamp(d * N.DAY):%Y-%m-%d}.parquet"
            if os.path.exists(f): o.append(pq.read_table(f, columns=["time", "instrument", "quote_volume", "volume", "taker_buy_volume"]).to_pandas())
        if not o: continue
        q = pd.concat(o); q["asset"] = q.instrument.map({i: asset_of(i, {}) for i in q.instrument.unique()}); q = q[q.asset.isin(set(a[ix]))]; q["time"] = ns(q.time)
        for c, g in q.sort_values("time").groupby("asset"):
            w = ix[a[ix] == c]; T = g.time.to_numpy(); C = np.vstack([np.zeros(3), np.cumsum(g[["quote_volume", "volume", "taker_buy_volume"]].to_numpy(float), 0)]); at = lambda x: C[np.searchsorted(T, x, side="right")]
            for n, lo, hi, mins in (("60", pm[w] - 60 * MIN, pm[w] - 5 * MIN, 55), ("8", pm[w] - 5 * MIN, pm[w] + 3 * MIN, 8)):
                u = at(hi) - at(lo); X["x_vol" + n][w] = np.log((u[:, 0] + 1) / (adv[w] * mins / 1440 + 1)); X["x_imb" + n][w] = np.where(u[:, 1] > 0, 2 * u[:, 2] / np.maximum(u[:, 1], 1e-12) - 1, np.nan)
    Z = pd.DataFrame(X).replace([np.inf, -np.inf], np.nan).astype(np.float32); Z.to_parquet(f"{D}/rich.parquet"); te = R.entry.to_numpy() >= F.W0
    print("inputs", Z.shape[1] - 1, "| finite share, train then test:", {c[2:]: (round(float(Z[c][~te].notna().mean()), 2), round(float(Z[c][te].notna().mean()), 2)) for c in Z if c.startswith("x_")}, "\nRICH ROWS DONE", flush=True)


def run(D):
    from scipy.optimize import nnls
    R = pd.read_parquet(f"{D}/rows.parquet"); Z = pd.read_parquet(f"{D}/rich.parquet"); E = np.load(f"{D}/e.npy"); t = R.entry.to_numpy(); vol = R.vol.to_numpy(); tr0 = t < F.W0; res = {}; W0, MID, END = F.W0, F.MID, F.END; hl = R.on_hl.to_numpy()
    thin = R.filter(regex="^p_").to_numpy(float); rich = np.hstack([thin, Z.drop(columns="mc").to_numpy(float)])
    def norm(X): mu, sd = np.nanmean(X[tr0], 0), np.nanstd(X[tr0], 0); return np.nan_to_num(np.clip((X - mu) / np.where(sd > 0, sd, 1), -5, 5))
    Tn, Rn = norm(thin), norm(rich); Xn = E[R.post.to_numpy()].astype(float); Xn = (Xn - Xn[tr0].mean(0)) / Xn[tr0].std(); print("rows", len(R), "rich inputs", rich.shape[1], flush=True)
    gb = lambda X, y, ix: N.lgb.train({"objective": "l2", "learning_rate": .03, "num_leaves": 15, "min_child_samples": 200, "feature_fraction": .5, "bagging_fraction": .7, "bagging_freq": 1, "lambda_l2": 10, "verbose": -1, "num_threads": 4, "seed": 0}, N.lgb.Dataset(X[ix], y[ix]), 200)
    def judge(s, y, raw, lo, hi):
        ok = np.isfinite(s) & np.isfinite(y); g, tt = N.byday(np.where(ok, np.clip(s, -4, 4) * y, np.nan), t); o = {"n": int(ok.sum()), "ic": round(float(pd.Series(s[ok]).corr(pd.Series(y[ok]), method="spearman")), 4), "stat": round(float(g.mean()), 4), "t": tt, "halves": [round(float(v.mean()), 4) for v in (g[g.index < MID // N.DAY], g[g.index >= MID // N.DAY])]}
        p = np.where(s > hi, 1, np.where(s < lo, -1, 0)); w = .01 / vol; w = np.minimum(w / np.nanmean(w), 3); u = ok & (p != 0); gr = p * raw * 1e4
        for lab, m in (("all", u), ("h1", u & (t < MID)), ("h2", u & (t >= MID)), ("hl", u & hl)): o["trade_" + lab] = {"n": int(m.sum()), "gross": round(float(np.average(gr[m], weights=w[m])), 1), "net23": round(float(np.average(gr[m] - 23, weights=w[m])), 1), "t23": N.byday(np.where(m, w * (gr - 23), np.nan), t)[1]}
        return o, g
    for h, n in (("24h", 1440), ("72h", 4320), ("4h", 240)):
        raw = R[f"r_3_{h}"].to_numpy(float); y = np.clip(raw / (vol * (n / 240) ** .5), -4, 4); y = y - np.nanmean(y[tr0]); fin = np.isfinite(y); tend = t + n * MIN; names = ("thin", "rich", "news", "rich+news", "joint"); S = {k: np.full((len(y), 3), np.nan) for k in names}; WT = []; imp = 0
        for a in range(W0, END, N.Q):
            tr = np.flatnonzero((tend <= a) & fin); te = np.flatnonzero((t >= a) & (t < min(a + N.Q, END))); cut = np.quantile(t[tr], .8); A, B = tr[tend[tr] <= cut], tr[t[tr] > cut]
            if not len(te): continue
            st = lambda pv, p: ((pv - pv.mean()) / (pv.std() + 1e-9), (p - pv.mean()) / (pv.std() + 1e-9)); out = {}
            for k, X, Xs in (("thin", thin, Tn), ("rich", rich, Rn)):
                m = gb(X, y, tr); g1 = st(gb(X, y, A).predict(X[B]), m.predict(X[te])); g2 = st(*F.net_fit(Xs, None, y, A, B, tr, te)); out[k] = st(g1[0] + g2[0], g1[1] + g2[1])
                if k == "rich": imp = imp + m.feature_importance("gain") / m.feature_importance("gain").sum()
            out["news"] = st(*F.net_fit(None, Xn, y, A, B, tr, te)); w, _ = nnls(np.c_[out["rich"][0], out["news"][0]], y[B]); w = w if w.sum() > 0 else np.array([1., 0.]); WT.append([round(float(v), 3) for v in w / w.sum()]); out["rich+news"] = st(*(w[0] * out["rich"][q] + w[1] * out["news"][q] for q in (0, 1))); out["joint"] = st(*F.net_fit(Rn, Xn, y, A, B, tr, te))
            for k, (pv, p) in out.items(): S[k][te] = np.c_[p, np.full(len(te), np.quantile(pv, .2)), np.full(len(te), np.quantile(pv, .8))]
            print(h, pd.Timestamp(a).date(), "weights rich/news", WT[-1], flush=True)
        G = {}
        for k in names: o, G[k] = judge(S[k][:, 0], y, raw, S[k][:, 1], S[k][:, 2]); res[f"{h}_{k}"] = o; print(h, k, json.dumps(o), flush=True)
        cmp = lambda p, q: (lambda z: {"diff": round(float(z.mean()), 4), "t": round(N.I4.nwt(z.to_numpy(), 3), 2)})((G[p] - G[q]).dropna()); res[h + "_news_adds"], res[h + "_rich_vs_thin"], res[h + "_joint_vs_rich"] = cmp("rich+news", "rich"), cmp("rich", "thin"), cmp("joint", "rich"); res[h + "_weights"] = WT
        nm = list(R.filter(regex="^p_").columns) + [c for c in Z if c != "mc"]; res[h + "_top_inputs"] = {nm[k]: round(float(v), 3) for k, v in sorted(enumerate(imp / len(WT)), key=lambda x: -x[1])[:15]}; print({k: res[f"{h}_{k}"] for k in ("news_adds", "rich_vs_thin", "joint_vs_rich", "top_inputs")}, flush=True)
        mc = Z.mc.to_numpy(float); q = np.isfinite(mc) & np.isfinite(S["news"][:, 0]); z = np.where(q, mc / np.nanstd(mc[q]), np.nan); nw = np.where(q, S["news"][:, 0], np.nan); mix = (z + nw) / 2 ** .5; rr = np.where(q, S["rich"][:, 0], np.nan); M = {}
        for k, v in (("model_c", z), ("news", nw), ("model_c+news", mix), ("rich", rr)): lo, hi = np.nanquantile(v, [.2, .8]); o, G["mc_" + k] = judge(v, y, raw, lo, hi); M[k] = o
        M["news_adds_to_model_c"] = cmp("mc_model_c+news", "mc_model_c"); res[h + "_on_model_c_rows"] = M; print("model C rows", json.dumps(M), flush=True); np.savez(f"{D}/rich_scores_{h}.npz", **S); json.dump(res, open(f"{D}/rich.json", "w"), indent=1, default=float)
    a, b = res["24h_rich"], res["24h_rich+news"]; res["verdict"] = {"rich_edge": bool(a["t"] >= 2 and min(a["halves"]) > 0), "news_adds": bool(res["24h_news_adds"]["t"] >= 2), "tradable": bool(b["trade_all"]["net23"] > 0 and b["trade_all"]["t23"] >= 2 and min(b[f"trade_{k}"]["net23"] for k in ("h1", "h2", "hl")) > 0)}
    json.dump(res, open(f"{D}/rich.json", "w"), indent=1, default=float); print(res["verdict"], "\nRICH DONE", flush=True)


if __name__ == "__main__":
    {"rows": rows, "run": run}[sys.argv[1]](os.path.expanduser(sys.argv[2]))
