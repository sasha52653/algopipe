"""more_protocol.json. Usage: news_more.py posts|prep|fit|eval EMBED_DIR (and `embed` in the encoder's venv)"""
import glob, io, json, os, re, sys, time
here = os.path.dirname(os.path.abspath(__file__)); TX = f"{here}/../text"; NB = f"{here}/../newsbook"; sys.path[:0] = [TX, NB, here]; MODE, E = sys.argv[1], os.path.expanduser(sys.argv[2]); O = os.path.expanduser("~/algopipe-research/text_more"); OUT = f"{O}/test"; os.makedirs(OUT, exist_ok=True); T00 = time.time(); import numpy as np, pandas as pd
MACHINE = re.compile(r"rises? above|falls? below|(?:risen|fallen|up|down) [\d.,]+% in the past \d+|liquidat\w+ (?:in the past|breakdown)|futures liquidations|worth of futures liquidated|long[-/ ]?short ratio|transferred (?:from|to)|\bminted\]|Season Index|Live Feed|stocks? (?:indexes |markets? )?(?:open|close)|Key economic events|spot (?:BTC|ETH|SOL|XRP|Bitcoin|Ethereum) ETFs? (?:see|record|log|post)", re.I)


def posts():
    from textsrc import coins_in; from embed import mask, mask_for
    uni = set(json.load(open(os.path.expanduser("~/algopipe-research/text/universe.json")))); L = {}
    for f in glob.glob(f"{O}/raw/*.jsonl") + glob.glob(f"{O}/mf_*/raw/*.jsonl"):
        for l in open(f): x = json.loads(l); L[(x["source"], x["id"])] = x
    old = pd.read_parquet(f"{E}/bge/posts.parquet"); it = pd.read_parquet(os.path.expanduser("~/algopipe-research/text/items.parquet"), columns=["source", "published", "title", "text", "coins", "time_ok", "edited"]); it = it[it.time_ok & it.coins.str.len().between(1, 5)]; seen = {}
    for t, c, a, b in zip(it.published.astype("datetime64[ns]").astype("int64"), it.coins, it.title.fillna(""), it.text.fillna("")): seen.setdefault(mask((a + "\n" + b).strip().split("\n")[0][:240], list(c)).lower() + "|" + ",".join(sorted(c)), []).append(t)
    END = pd.Timestamp("2026-11-25").value; o, why = [], {}
    def no(k, s): why[(s, k)] = why.get((s, k), 0) + 1
    last = {}
    for x in sorted(L.values(), key=lambda q: q["published_ms"]):
        s, t, full = x["source"], x["published_ms"] * 10**6, (x["text"] or "").strip()
        if t >= END: continue
        no("all", s); c = coins_in(full, "tg", uni)
        if x.get("edited"): no("edited", s); continue
        if not 1 <= len(c) <= 5 or c == ["BTC"]: no("no coin, BTC only or more than 5", s); continue
        if MACHINE.search(full[:200]) or (s == "tg:CoinnessGL" and MACHINE.search(full.split("\n")[0])): no("machine-made", s); continue
        if re.search("[\uac00-\ud7a3]", full) or len(mask(full[:1200], c, False)) < 20: no("Korean or too short", s); continue
        h = mask(full.split("\n")[0][:240], c).lower() + "|" + ",".join(sorted(c)); prev = max([u for u in seen.get(h, []) if u <= t] + [last.get(h, -10**19)])
        if t - prev < 86400 * 10**9: no("repeated headline", s); last[h] = t; continue
        last[h] = t; no("used", s); o += [(s, t, k, mask_for(full[:1200], c, k), len(c) > 1, full[:160]) for k in c if k != "BTC"]
    D = pd.DataFrame(o, columns=["source", "pub", "asset", "text", "multi", "raw"]); D.to_parquet(f"{OUT}/posts.parquet"); print(pd.Series(why).unstack(0).fillna(0).astype(int).to_string()); print("rows", len(D), D.groupby("source").size().to_dict()); [print("  ", r.source[3:], r.asset, "|", r.text[:130]) for r in D.sample(14, random_state=2).itertuples()]; print("POSTS DONE")


def embed():
    from embed import encode
    R = pd.read_parquet(f"{OUT}/rows.parquet"); u, inv = np.unique(R.text.to_numpy().astype(str), return_inverse=True); print("rows", len(R), "texts", len(u), flush=True); np.save(f"{OUT}/e.npy", encode(list(u), f"{E}/bge", 768, True)[inv]); print("EMBED DONE", round(time.time() - T00), "s")


def prep():
    import pyarrow.parquet as pq, urllib.request, urllib.error, zipfile; from concurrent.futures import ThreadPoolExecutor
    import newsmodel as N, feat as X_; from bt.data.panel import asset_of
    H4, DAY, MIN = N.H4, N.DAY, 60 * 10**9; KF = os.path.expanduser("~/algopipe-research/events/klines_full"); os.makedirs(KF, exist_ok=True); cs = ["high", "low", "close", "volume", "quote_volume", "taker_buy_volume", "trades"]
    q = pd.concat([pq.read_table(f, columns=["time", "instrument"] + cs).to_pandas() for f in sorted(glob.glob(f"{N.RAW}/binance_archive/bars/4h/*.parquet"))]); q = q[~q.instrument.str.contains("BUSD|USDC$|_")]; q["asset"] = q.instrument.map({i: asset_of(i, {}) for i in q.instrument.unique()}); q = q.drop_duplicates(["time", "asset"], keep="last"); sym = q.groupby("asset").instrument.last().str.split(":").str[2].to_dict(); gr = np.arange(q.time.min(), q.time.max() + H4, H4); PF = {c: q.pivot(index="time", columns="asset", values=c).reindex(gr) for c in cs}; cols = PF["close"].columns; Fb, sig, adv, el = X_.bars(PF); C, sg, av, el = PF["close"].to_numpy(), sig.to_numpy(), adv.to_numpy(), el.to_numpy(); btc = cols.get_loc("BTC")
    fw = pd.DataFrame(C).shift(-6).to_numpy() / C - 1; fw = np.clip(fw, -.9, 3); mk = np.nanmean(np.where(el, fw, np.nan), axis=1)
    def base(R):
        """Eligible rows and what is known from 4-hour bars."""
        j = cols.get_indexer(R.asset); p = R["pub"].to_numpy(); i = np.searchsorted(gr, p, side="right") - 1; ok = (j >= 0) & (i > 200) & (i < len(gr) - 8); ok[ok] &= el[i[ok], j[ok]] & (sg[i[ok], j[ok]] > 0); R, j, i, p = R[ok].reset_index(drop=True), j[ok], i[ok], p[ok]; R["vol"] = sg[i, j]; T = -(-(p + 180 * 10**9) // H4) * H4; ti = np.searchsorted(gr, T); R["y4"] = np.clip((fw[ti, j] - mk[ti]) / (R.vol * 6 ** .5), -4, 4); R["adv0"] = av[i, j]; R["T"] = T; return R, j, ti
    New, _, _ = base(pd.read_parquet(f"{OUT}/posts.parquet")); Old = pd.read_parquet(f"{E}/bge_target/rows.parquet", columns=["asset", "pub"]); Old["i_old"] = np.arange(len(Old)); pick = Old[(Old["pub"] >= pd.Timestamp("2023-06-01").value) & (Old["pub"] < pd.Timestamp("2026-11-25").value)].sample(2000, random_state=0); Chk, _, _ = base(pick); R = pd.concat([New.assign(i_old=-1), Chk], ignore_index=True); R, j, ti = base(R.drop(columns=["vol", "y4", "adv0", "T"])); print("new rows", int((R.i_old < 0).sum()), "check rows", int((R.i_old >= 0).sum()), "| by source", R.source.value_counts().to_dict(), round(time.time() - T00), "s", flush=True)
    # one-minute prices and volumes from 5 minutes before to 3 minutes after the post
    pm = -(-R["pub"].to_numpy() // MIN) * MIN; n = len(R); P0, P3, B0, B3 = (np.full(n, np.nan) for _ in range(4)); V8 = np.full((n, 3), np.nan); a = R.asset.to_numpy(); d0 = (pm - 5 * MIN) // DAY; ds = lambda d: f"{pd.Timestamp(int(d) * DAY):%Y-%m-%d}"
    def one(day):
        ix = np.flatnonzero(d0 == day); o = []
        for d in {day} | set(((pm[ix] + 3 * MIN) // DAY).tolist()):
            f = f"{N.RAW}/binance_archive/bars/1m/{ds(d)}.parquet"
            if os.path.exists(f): z = pq.read_table(f, columns=["time", "instrument", "close", "quote_volume", "volume", "taker_buy_volume"]).to_pandas(); z["asset"] = z.instrument.map({i: asset_of(i, {}) for i in z.instrument.unique()}); o.append(z[z.asset.isin(set(a[ix]) | {"BTC"})])
        if not o: return
        z = pd.concat(o).drop_duplicates(["time", "asset"]).set_index(["asset", "time"]).sort_index(); have = set(z.index.get_level_values(0)); bt = z.loc["BTC"].close
        for i in ix:
            B0[i], B3[i] = bt.get(pm[i] - 5 * MIN, np.nan), bt.get(pm[i] + 3 * MIN, np.nan)
            if a[i] in have:
                w = z.loc[a[i]]; P0[i], P3[i] = w.close.get(pm[i] - 5 * MIN, np.nan), w.close.get(pm[i] + 3 * MIN, np.nan); u = w.loc[pm[i] - 5 * MIN + 1:pm[i] + 3 * MIN]
                if len(u) == 8: V8[i] = u.quote_volume.sum(), u.volume.sum(), u.taker_buy_volume.sum()
    with ThreadPoolExecutor(4) as ex: list(ex.map(one, np.unique(d0)))
    print("from the minute store:", round(float(np.isfinite(P0 + P3)[R.i_old < 0].mean()), 3), round(time.time() - T00), "s", flush=True); ms = np.flatnonzero(~np.isfinite(P0 + P3 + V8[:, 0])); want = sorted({(sym[a[i]], ds(d)) for i in ms for d in {d0[i], (pm[i] + 3 * MIN) // DAY}})
    def get(w):
        f = f"{KF}/{w[0]}-{w[1]}.parquet"
        if os.path.exists(f): return 1
        for _ in range(3):
            try: z = zipfile.ZipFile(io.BytesIO(urllib.request.urlopen(f"https://data.binance.vision/data/futures/um/daily/klines/{w[0]}/1m/{w[0]}-1m-{w[1]}.zip", timeout=30).read())); x = pd.read_csv(z.open(z.namelist()[0]), header=None, usecols=[0, 1, 5, 7, 9], low_memory=False); x.columns = ["t", "open", "v", "qv", "tb"]; x = x[pd.to_numeric(x.t, errors="coerce").notna()].astype(float); x["t"] = x.t.astype("int64"); x.astype({"open": "float64", "v": "float32", "qv": "float32", "tb": "float32"}).to_parquet(f); return 1
            except urllib.error.HTTPError as e:
                if e.code == 404: return 0
            except Exception: pass
        return -1
    print("coin-days outside the store", len(want), flush=True)
    with ThreadPoolExecutor(12) as ex: r = list(ex.map(get, want)); print("fetched", r.count(1), "not there", r.count(0), "failed", r.count(-1), round(time.time() - T00), "s", flush=True)
    for (s_, _), g in pd.DataFrame({"s": [sym[a[i]] for i in ms], "d": d0[ms], "i": ms}).groupby(["s", "d"]):
        fs = [f"{KF}/{s_}-{z}.parquet" for z in sorted({ds(d) for i in g.i for d in (d0[i], (pm[i] + 3 * MIN) // DAY)})]; fs = [f for f in fs if os.path.exists(f)]
        if not fs: continue
        k = pd.concat([pd.read_parquet(f) for f in fs]).drop_duplicates("t").set_index("t").sort_index()
        for i in g.i:                                                          # a kline is stamped at its start: its open is the price at that minute
            lo, hi = (pm[i] - 5 * MIN) // 10**6, (pm[i] + 3 * MIN) // 10**6; P0[i], P3[i] = k.open.get(lo, np.nan), k.open.get(hi, np.nan); u = k.loc[lo:hi - 1]
            if len(u) == 8: V8[i] = u.qv.sum(), u.v.sum(), u.tb.sum()
    v8 = np.log((V8[:, 0] + 1) / (R.adv0.to_numpy() * 8 / 1440 + 1)); im = np.where(V8[:, 1] > 0, 2 * V8[:, 2] / np.maximum(V8[:, 1], 1e-12) - 1, np.nan); T = R["T"].to_numpy(); W = X_.post(R["pub"].to_numpy(), T, R.vol.to_numpy(), np.stack([P0, P3, C[ti, j]]), np.stack([B0, B3, C[ti, btc]]), v8, im)
    ns = lambda t_: t_.to_numpy() if t_.dtype == np.int64 else pd.to_datetime(t_, utc=True).astype("datetime64[ns, UTC]").astype("int64").to_numpy(); need = set(a)
    def load(pat, c_):
        o = []
        for f in sorted(glob.glob(f"{N.RAW}/{pat}/*.parquet")): z = pq.read_table(f, columns=["time", "instrument"] + c_).to_pandas(); z["asset"] = z.instrument.map({i: asset_of(i, {}) for i in z.instrument.unique() if not any(w in i for w in ("BUSD", "_")) and not i.endswith("USDC")}); z = z[z.asset.isin(need)]; z["time"] = ns(z.time); z[c_] = z[c_].astype(np.float32); o.append(z[["time", "asset"] + c_])
        return {k: v for k, v in pd.concat(o).drop_duplicates(["time", "asset"]).sort_values("time").groupby("asset")}
    FU, PR, PO = load("binance_archive/funding/-", ["rate"]), load("binance_archive/premium/4h", ["close"]), load("binance_vision/positioning/-", ["oi", "oi_usd", "ls_accounts"]); em = (np.array([], np.int64),) + (np.array([]),) * 3; b0 = (R["pub"].to_numpy() // H4) * H4; D_ = np.full((n, len(X_.DERIV)), np.nan); src = lambda c: ((FU[c].time.to_numpy(), FU[c].rate.to_numpy(float)) if c in FU else em[:2], (PR[c].time.to_numpy(), PR[c].close.to_numpy(float)) if c in PR else em[:2], (PO[c].time.to_numpy(), *(PO[c][x].to_numpy(float) for x in ("oi", "oi_usd", "ls_accounts"))) if c in PO else em)
    for c, k in R.groupby("asset").indices.items(): D_[k] = X_.deriv(T[k], b0[k], av[ti[k], j[k]], *src(c)).to_numpy()
    rg = np.random.default_rng(0); worst = 0.0
    for i in rg.choice(n, 300, replace=False): g_ = lambda s0, lim: tuple(np.where(s0[0] > lim, 1e3 * rg.standard_normal(len(s0[0])), v) if q_ else v for q_, v in enumerate(s0)); fu, pr, po = src(a[i]); u = X_.deriv(T[i:i + 1], b0[i:i + 1], av[ti[i:i + 1], j[i:i + 1]], g_(fu, T[i] + MIN), g_(pr, T[i]), g_(po, T[i] - 5 * MIN)).to_numpy(float)[0]; assert (np.isnan(u) == np.isnan(D_[i])).all(); worst = max(worst, float(np.nanmax(np.abs(u - D_[i]) / (1 + np.abs(D_[i])), initial=0)))
    FF = pd.concat([X_.pick(Fb, ti, j), pd.DataFrame(D_, columns=X_.DERIV), W], axis=1); ref = pd.read_parquet(f"{E}/entry/compact.parquet"); assert list(ref.columns) == list(FF.columns), set(ref.columns) ^ set(FF.columns); k = R.i_old.to_numpy() >= 0; A, B = FF[k].to_numpy(float), ref.iloc[R.i_old[k]].to_numpy(float); cc = {c: np.corrcoef(*(A[:, m][q_], B[:, m][q_]))[0, 1] for m, c in enumerate(FF.columns) for q_ in [np.isfinite(A[:, m]) & np.isfinite(B[:, m])] if A[:, m][q_].std() > 0}; bad = {c: round(v, 4) for c, v in cc.items() if v < .999}; print("garbage after T changes the inputs by at most", worst, "| rebuilt rows of the present data, inputs with correlation under 0.999:", bad, "| smallest", round(min(cc.values()), 4), flush=True); assert worst < 1e-5
    s = open(f"{TX}/combo_prep.py").read(); y_old = np.load(f"{E}/combo_scores.npz")["y4"][R.i_old[k]]; yy = R.y4.to_numpy()[k]; q_ = np.isfinite(y_old) & np.isfinite(yy); print("outcome rebuilt, largest gap", float(np.abs(y_old[q_] - yy[q_]).max())); m = ~k & np.isfinite(R.y4.to_numpy()) & np.isfinite(P0 + P3 + B0 + B3); R[m].reset_index(drop=True).to_parquet(f"{OUT}/rows.parquet"); FF[m].reset_index(drop=True).to_parquet(f"{OUT}/feat.parquet"); print("rows kept", int(m.sum()), "of", int((~k).sum()), R[m].source.value_counts().to_dict(), "| jumps of 2x", R[m].source[np.abs(FF.jump[m]) >= 2].value_counts().to_dict(), round(time.time() - T00), "s\nPREP DONE")


def fit_():
    s = open(f"{TX}/combo_prep.py").read().replace("return ((p - m) / s, [np.mean", "globals().__setitem__('PV', (pv - m) / s); return ((p - m) / s, [np.mean"); sys.argv = ["x", E, os.path.expanduser("~/algopipe-research/text/pair")]; exec(s.split("S = {k: np.full(")[0], globals()); torch.set_num_threads(5); R1 = pd.read_parquet(f"{OUT}/rows.parquet"); e1 = np.load(f"{OUT}/e.npy").astype(float); n0 = len(R); T0_ = -(-(pub + 180 * 10**9) // H4) * H4; use0 = use & np.isfinite(y4); XA = np.vstack([X, e1]); FA = np.vstack([pd.read_parquet(f"{E}/entry/compact.parquet").to_numpy(float), pd.read_parquet(f"{OUT}/feat.parquet").to_numpy(float)]); yA = np.r_[np.nan_to_num(y4), R1.y4.to_numpy()]; TA = np.r_[T0_, R1["T"].to_numpy()]; uA = np.r_[use0, np.ones(len(R1), bool)]; isn = np.arange(len(yA)) >= n0; one = np.ones(len(yA)); res = {}
    src_ = np.r_[np.full(n0, "present"), R1.source.to_numpy().astype(str)]; ref = np.load(f"{E}/entry/compact_wf.npz")
    for nm, trn_ in (("old", ~isn), ("all", np.ones(len(yA), bool))):
        sc, cut = np.full(len(yA), np.nan), np.full(len(yA), np.nan)
        for a0 in range(F.W0, F.END, N.Q):
            tr = np.flatnonzero(uA & trn_ & (TA + DAY <= a0)); te = np.flatnonzero((TA >= a0) & (TA < min(a0 + N.Q, F.END))); q = np.quantile(TA[tr], .8); A, V_ = tr[TA[tr] + DAY <= q], tr[TA[tr] > q]; Xs = ((XA - XA[tr].mean(0)) / XA[tr].std()).astype(np.float32); sc[te], _ = fit(Joint, Xs, scale(FA, tr).astype(np.float32), yA - yA[tr].mean(), one, A, V_, tr, te, seeds=5); cut[te] = np.quantile(np.abs(PV), .8); print(nm, pd.Timestamp(a0).date(), "training rows", len(tr), round(time.time() - T00), "s", flush=True)
        res[nm], res[nm + "_cut"] = sc, cut; np.savez(f"{OUT}/scores.npz", **res)
        if nm == "old": m = np.isfinite(ref["score"]) & np.isfinite(sc[:n0]); print("present posts scored again: largest gap to the running rule's backtest", float(np.abs(sc[:n0][m] - ref["score"][m]).max()), flush=True)
    # the news net of news_jump, applied to the new posts
    yn = y0 - 0; t24 = t + DAY; nw, ref_n = np.full(len(yA), np.nan), np.load(f"{D}/rich_scores_24h.npz")["news"][:, 0]; XN = (XA - XA[:n0][t < F.W0].mean(0)) / XA[:n0][t < F.W0].std(); pA = np.r_[t, R1["pub"].to_numpy() + 180 * 10**9]; yn_ = np.r_[np.nan_to_num(yn), np.zeros(len(R1))]; fin = np.isfinite(yn)
    for a0 in range(F.W0, F.END, N.Q):
        tr = np.flatnonzero(fin & (t24 <= a0)); te = np.flatnonzero((pA >= a0) & (pA < min(a0 + N.Q, F.END))); q = np.quantile(t[tr], .8); A, V_ = tr[t24[tr] <= q], tr[t[tr] > q]; pv, p = F.net_fit(None, XN, yn_ - yn_[tr].mean(), A, V_, tr, te); nw[te] = (p - pv.mean()) / (pv.std() + 1e-12)
    m = np.isfinite(ref_n) & np.isfinite(nw[:n0]); print("news net against the running book's scores: corr", round(float(np.corrcoef(nw[:n0][m], ref_n[m])[0, 1]), 5), round(time.time() - T00), "s"); res["news"] = nw; np.savez(f"{OUT}/scores.npz", **res); np.save(f"{OUT}/src.npy", src_); print("FIT DONE")


def evaluate():
    src = open(f"{NB}/early.py").read(); ev = src[src.index("def evaluate():"):src.index("    cw = np.load(")] + "    globals()['KEEP'] = dict(book=book, ix=ix, B0m=B0m, R0=R0, VT=VT); return\n"; g = {"__name__": "early", "__file__": f"{NB}/early.py", "here": NB, "TX": TX, "E": E, "OUT": OUT, "os": os, "sys": sys, "json": json, "time": time}; exec("import numpy as np, pandas as pd\n" + ev, g); g["evaluate"](); k = g["KEEP"]; book, ix, B0m, R0 = k["book"], k["ix"], k["B0m"], k["R0"]; col, sh, yr, N, z, big, T = (g[x] for x in ("col", "sh", "yr", "N", "z", "big", "T")); MIN, DAY = 60 * 10**9, 1440 * 60 * 10**9
    S = np.load(f"{OUT}/scores.npz"); R1 = pd.read_parquet(f"{OUT}/rows.parquet"); jn = pd.read_parquet(f"{OUT}/feat.parquet", columns=["jump"]).jump.to_numpy(); n0 = len(R0); W0, END = g["W0"], g["END"]; T1 = R1["T"].to_numpy(); in1 = (T1 >= W0) & (T1 < END) & R1.asset.isin(list(col)).to_numpy(); i1 = np.flatnonzero(in1); T0 = -(-(R0["pub"].to_numpy() + 180 * 10**9) // (240 * MIN)) * (240 * MIN); sr = R1.source.to_numpy(); out = {}; y0_ = np.load(f"{E}/combo_scores.npz")["y4"]
    def ic(s, y, T_, a, m):
        m = m & np.isfinite(s) & np.isfinite(y); q = pd.DataFrame({"s": s[m], "y": y[m], "d": T_[m] // DAY, "k": pd.factorize(pd.Series(a[m].astype(str)) + T_[m].astype(str))[0]}).groupby("k").agg(s=("s", "mean"), y=("y", "mean"), d=("d", "first"))
        if len(q) < 60: return None
        r = lambda x: (x.rank() - (len(x) + 1) / 2) / x.rank().std(); p = r(q.s) * r(q.y); c = p.mean(); e = (p - c).groupby(q.d).sum(); return round(float(c), 3), round(float(c / (np.sqrt((e ** 2).sum()) / len(q))), 1), int(m.sum())
    late0 = (T0 >= W0) & (T0 < END); a0, a1 = R0.asset.to_numpy(), R1.asset.to_numpy(); late1 = (T1 >= W0) & (T1 < END); y1 = R1.y4.to_numpy(); print("\\n== score against outcome, 2024-26: rank correlation (t, posts)"); row = lambda nm: {"present posts": ic(S[nm][:n0], y0_, T0, a0, late0), "all new": ic(S[nm][n0:], y1, T1, a1, late1), **{s[3:]: ic(S[nm][n0:], y1, T1, a1, late1 & (sr == s)) for s in sorted(set(sr))}, "new, 2026": ic(S[nm][n0:], y1, T1, a1, late1 & (T1 >= pd.Timestamp("2026-01-01").value)), "present, 2026": ic(S[nm][:n0], y0_, T0, a0, late0 & (T0 >= pd.Timestamp("2026-01-01").value))}
    for nm, lab in (("old", "models as they are"), ("all", "trained on both")): out["ic " + nm] = r = row(nm); print(" ", lab, r, flush=True)
    top = lambda nm: np.where(np.abs(np.nan_to_num(S[nm])) >= np.nan_to_num(S[nm + "_cut"], nan=9e9), np.clip(np.nan_to_num(S[nm]), -3, 3), 0); c0, c1 = np.array([col[x] for x in a0[ix]]), np.array([col[x] for x in a1[i1]]); t0, t1 = T0[ix] // MIN - B0m, T1[i1] // MIN - B0m; na = lambda n: np.full(n, np.nan)
    def bk(z0, z1): return book([(c0, z0, t0 + 1, t0 + 1441, na(len(ix))), (c1, z1, t1 + 1, t1 + 1441, na(len(i1)))])[0]
    tt = lambda v, b: round(N.I4.nwt(v / v.std() - b / b.std(), 3), 2); days = len(yr)
    def show(lab, v, b, n): o = {"Sharpe": sh(v), "t": round(N.I4.nwt(v, 3), 2), "years": [sh(v[yr == Y]) for Y in (2024, 2025, 2026)], "against A, t": None if v is b else tt(v, b), "years better": None if v is b else sum(sh(v[yr == Y]) > sh(b[yr == Y]) for Y in (2024, 2025, 2026)), "posts traded a day": round(n / days, 1), "corr with A": round(float(np.corrcoef(v, b)[0, 1]), 2), "without best 5 days": sh(np.where(np.isin(np.arange(days), np.argsort(v)[-5:]), 0, v))}; out[lab] = o; print(f"  {lab:44s}", o, flush=True); return o
    zo, za = top("old"), top("all"); none = np.zeros(len(i1)); print("\\n== combined model's book, 24 hours, Hyperliquid quotes"); A = bk(zo[:n0][ix], none); show("A present posts, present models", A, A, (zo[:n0][ix] != 0).sum()); res = {}
    for lab, u0, u1 in (("B plus new posts, present models", zo[:n0][ix], zo[n0:][i1]), ("C plus new posts, trained on both", za[:n0][ix], za[n0:][i1]), ("D present posts, trained on both", za[:n0][ix], none)): res[lab[0]] = show(lab, bk(u0, u1), A, (u0 != 0).sum() + (u1 != 0).sum())
    show("new posts alone, present models", bk(np.zeros(len(ix)), zo[n0:][i1]), A, (zo[n0:][i1] != 0).sum()); show("new posts alone, trained on both", bk(np.zeros(len(ix)), za[n0:][i1]), A, (za[n0:][i1] != 0).sum())
    for s in sorted(set(sr)): m = sr[i1] == s; show(f"B with {s[3:]} only", bk(zo[:n0][ix], np.where(m, zo[n0:][i1], 0)), A, (zo[:n0][ix] != 0).sum() + ((zo[n0:][i1] != 0) & m).sum()); show(f"C with {s[3:]} only", bk(za[:n0][ix], np.where(m, za[n0:][i1], 0)), A, (za[:n0][ix] != 0).sum() + ((za[n0:][i1] != 0) & m).sum())
    ok = lambda r, t_: r["against A, t"] >= t_ and r["years better"] >= 2; out["verdict"] = "BETTER with training on both" if ok(res["C"], 1.65) else "BETTER with the present models" if ok(res["B"], 1.96) else "NOT BETTER"; print("  verdict, combined model:", out["verdict"])
    print("\\n== news-only book: posts with a jump of 2x"); zj0 = np.where(big, z, 0); zn = np.clip(np.nan_to_num(S["news"][n0:][i1]), -2, 2); hot = np.abs(np.nan_to_num(jn[i1])) >= 2; J = bk(zj0, none); show("A present posts (jump)", J, J, (zj0 != 0).sum()); b = show("B plus new posts (jump)", bk(zj0, np.where(hot, zn, 0)), J, (zj0 != 0).sum() + hot.sum()); show("new posts alone (jump)", bk(np.zeros(len(ix)), np.where(hot, zn, 0)), J, hot.sum())
    for s in sorted(set(sr)): m = hot & (sr[i1] == s); show(f"B with {s[3:]} only (jump)", bk(zj0, np.where(m, zn, 0)), J, (zj0 != 0).sum() + m.sum()) if m.sum() > 20 else None
    out["verdict jump"] = "BETTER" if ok(b, 1.65) else "NOT BETTER"; print("  verdict, news-only:", out["verdict jump"]); json.dump(out, open(f"{OUT}/more.json", "w"), indent=1, default=str); print("EVAL DONE")


{"posts": posts, "embed": embed, "prep": prep, "fit": fit_, "eval": evaluate}[MODE]()
