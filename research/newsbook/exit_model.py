"""exit_model_protocol.json. Usage: exit_model.py prep|fit|eval EMBED_DIR"""
import os, sys, json, time
here = os.path.dirname(os.path.abspath(__file__)); TX = f"{here}/../text"; sys.path[:0] = [TX, here]; MODE, E = sys.argv[1], os.path.expanduser(sys.argv[2]); OUT = f"{E}/exitm"; os.makedirs(OUT, exist_ok=True); T00 = time.time(); import feat as X_; AG = (1, 2, 4, 6, 9, 12); KM = 18


def rows_():
    s = open(f"{TX}/combo_prep.py").read(); sys.argv = ["x", E, os.path.expanduser("~/algopipe-research/text/pair")]; exec(s.split("S = {k: np.full(")[0], globals())


def prep():
    rows_(); n = len(R); T_ = -(-(pub + 180 * 10**9) // H4) * H4; cs = ["high", "low", "close", "volume", "quote_volume", "taker_buy_volume", "trades"]; q = pd.concat([pq.read_table(f, columns=["time", "instrument"] + cs).to_pandas() for f in sorted(glob.glob(f"{N.RAW}/binance_archive/bars/4h/*.parquet"))]); q = q[~q.instrument.str.contains("BUSD|USDC$|_")]; q["asset"] = q.instrument.map({i: asset_of(i, {}) for i in q.instrument.unique()}); q = q.drop_duplicates(["time", "asset"], keep="last"); gr = np.arange(q.time.min(), q.time.max() + H4, H4); PF = {c: q.pivot(index="time", columns="asset", values=c).reindex(gr) for c in cs}; Fb, sig, adv_, _ = X_.bars(PF); cj = PF["close"].columns.get_indexer(a); CB = PF["close"].to_numpy(); bj = PF["close"].columns.get_loc("BTC"); aM = adv_.to_numpy(); ti = np.searchsorted(gr, T_)
    fwd = np.full(CB.shape, np.nan); fwd[:-6] = np.clip(CB[6:] / CB[:-6] - 1, -.9, 3); fwd = fwd - np.nanmean(np.where((aM >= 1e6) & np.isfinite(CB), fwd, np.nan), axis=1)[:, None]; w = np.load(f"{E}/entry/compact_wf.npz"); g = np.load(f"{E}/entry_scores.npz")["joint_T"]; use0 = use; cutq = {Y: np.nanquantile(np.abs(g[use0 & (year != Y)]), .8) for Y in (2021, 2022, 2023)}; mk = np.abs(np.nan_to_num(w["score"])) >= np.nan_to_num(w["cut"], nan=9e9)
    for Y, c in cutq.items(): mk |= (year == Y) & (np.abs(np.nan_to_num(g)) >= c)
    traded = use0 & (mk | (np.abs(jump) >= 1.9)) & (year >= 2021); I = np.concatenate([np.repeat(np.flatnonzero(use0), len(AG)), np.repeat(np.flatnonzero(traded), KM - 1)]); K_ = np.concatenate([np.tile(AG, int(use0.sum())), np.tile(np.arange(1, KM), int(traded.sum()))]); key = I * 100 + K_; _, j = np.unique(key, return_index=True); I, K_ = I[j], K_[j]; ok = ti[I] + K_ < len(gr); I, K_ = I[ok], K_[ok]; tk = ti[I] + K_; print("post-age rows", len(I), "traded posts", int(traded.sum()), round(time.time() - T00), "s", flush=True)
    ns = lambda t_: t_.to_numpy() if t_.dtype == np.int64 else pd.to_datetime(t_, utc=True).astype("datetime64[ns, UTC]").astype("int64").to_numpy(); need = set(a)
    def load(pat, cols):
        o = []
        for f in sorted(glob.glob(f"{N.RAW}/{pat}/*.parquet")): z = pq.read_table(f, columns=["time", "instrument"] + cols).to_pandas(); am = {i: asset_of(i, {}) for i in z.instrument.unique() if not any(x in i for x in ("BUSD", "_")) and not i.endswith("USDC")}; z["asset"] = z.instrument.map(am); z = z[z.asset.isin(need)]; z["time"] = ns(z.time); z[cols] = z[cols].astype(np.float32); o.append(z[["time", "asset"] + cols])
        z = pd.concat(o).drop_duplicates(["time", "asset"]).sort_values("time"); return {k: v for k, v in z.groupby("asset")}
    FU, PR, PO = load("binance_archive/funding/-", ["rate"]), load("binance_archive/premium/4h", ["close"]), load("binance_vision/positioning/-", ["oi", "oi_usd", "ls_accounts"]); em = (np.array([], np.int64),) + (np.array([]),) * 3; b0 = (pub // H4) * H4; aa = a[I]; D_ = np.full((len(I), len(X_.DERIV)), np.nan, np.float32); src = lambda c: ((FU[c].time.to_numpy(), FU[c].rate.to_numpy(float)) if c in FU else em[:2], (PR[c].time.to_numpy(), PR[c].close.to_numpy(float)) if c in PR else em[:2], (PO[c].time.to_numpy(), *(PO[c][x].to_numpy(float) for x in ("oi", "oi_usd", "ls_accounts"))) if c in PO else em)
    for c, k in pd.Series(np.arange(len(I))).groupby(aa): k = k.to_numpy(); D_[k] = X_.deriv(gr[tk[k]], b0[I[k]], aM[tk[k], cj[I[k]]], *src(c)).to_numpy()
    rg = np.random.default_rng(0); worst = 0.0
    for i in rg.choice(len(I), 300, replace=False):                         # poisoned future on the per-coin inputs (feat.bars was checked in early.py)
        t = gr[tk[i]]; fu, pr, po = src(aa[i]); g_ = lambda s0, lim: tuple(np.where(s0[0] > lim, 1e3 * rg.standard_normal(len(s0[0])), v) if j else v for j, v in enumerate(s0)); u = X_.deriv(np.array([t]), b0[I[i]:I[i] + 1], np.array([aM[tk[i], cj[I[i]]]]), g_(fu, t + MIN), g_(pr, t), g_(po, t - 5 * MIN)).to_numpy(float)[0]; v = D_[i].astype(float); assert (np.isnan(u) == np.isnan(v)).all(); worst = max(worst, float(np.nanmax(np.abs(u - v) / (1 + np.abs(v)))))
    print("poisoned future, largest change", worst); assert worst < 1e-5; FA = X_.pick(Fb, tk, cj[I]).astype(np.float32); c0, bt0 = CB[ti[I], cj[I]], CB[ti[I], bj]; un = vol[I] * 6 ** .5; path = np.full((len(I), KM), np.nan, np.float32)
    for k in range(1, KM): m = K_ >= k; path[m, k] = ((CB[ti[I[m]] + k, cj[I[m]]] / c0[m] - 1) - (CB[ti[I[m]] + k, bj] / bt0[m] - 1)) / un[m]
    now = path[np.arange(len(I)), K_]; W0_ = pd.read_parquet(f"{E}/entry_state.parquet"); wh = (W0_.whole.to_numpy() * np.sqrt(np.maximum(W0_.wait.to_numpy() + 8 / 240, 1 / 30) / 6))[I]; S_ = pd.DataFrame({"age": K_ / 6, "logage": np.log(K_), "since_entry": np.clip(now, -8, 8), "since_entry_t": np.clip(now * (6 / K_) ** .5, -8, 8), "best": np.clip(np.nanmax(np.c_[path[:, 1:], np.zeros(len(I))], 1), 0, 8), "worst": np.clip(np.nanmin(np.c_[path[:, 1:], np.zeros(len(I))], 1), -8, 0), "since_before": np.clip(now + wh, -8, 8), "jump": jump[I], "abs_jump": np.abs(jump[I]), "vol8": W0_.vol8.to_numpy()[I], "imb8": W0_.imb8.to_numpy()[I], "logvol0": np.log(vol[I])}); FF = pd.concat([FA, pd.DataFrame(D_, columns=X_.DERIV), S_], axis=1).astype(np.float32); yk = np.clip(fwd[tk, cj[I]] / un, -4, 4); FF.to_parquet(f"{OUT}/f.parquet"); np.savez(f"{OUT}/i.npz", I=I, K=K_, t=gr[tk], y=yk, traded=traded, T=T_); print("inputs", FF.shape, "finite", round(float(np.isfinite(FF.to_numpy()).mean()), 3), round(time.time() - T00), "s\nEXITM PREP DONE")


def fit():
    rows_(); Q = np.load(f"{OUT}/i.npz"); FF = pd.read_parquet(f"{OUT}/f.parquet"); M = FF.to_numpy(np.float32); I, K_, t, y = Q["I"], Q["K"], Q["t"], Q["y"]; tr_age = np.isin(K_, AG); ok = np.isfinite(y) & tr_age; ev = Q["traded"][I]; yr_ = year[I]; Xe = torch.tensor(X.astype(np.float32)); out = np.full(len(I), np.nan); torch.set_num_threads(5)
    def go(trn, val, te, seeds=3):
        mu, sd = np.nanmean(M[trn], 0), np.nanstd(M[trn], 0); sd = np.where(sd > 0, sd, 1); Zt = torch.tensor(np.nan_to_num(np.clip((M - mu) / sd, -5, 5))); u = np.unique(I[trn]); xm = torch.tensor(X[u].mean(0).astype(np.float32)); xs = float(X[u].std()); yb = float(y[trn].mean()); yt = torch.tensor(np.nan_to_num(y - yb).astype(np.float32)); It = torch.tensor(I); f = lambda m, ix: m((Xe[It[ix]] - xm) / xs, Zt[ix]); pv, pt = [], []; fitr = np.setdiff1d(trn, val)
        def run(ix, ep, s, v=None):
            torch.manual_seed(s); m = Joint(768, M.shape[1]); o = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=.05); G = torch.Generator().manual_seed(s); ix = torch.tensor(ix); L = []
            for _ in range(ep):
                m.train(); q = ix[torch.randperm(len(ix), generator=G)]
                for k in range(0, len(q), 512): i = q[k:k + 512]; o.zero_grad(); ((f(m, i) - yt[i]) ** 2).mean().backward(); o.step()
                if v is not None:
                    m.eval()
                    with torch.no_grad(): p = f(m, torch.tensor(v)); L.append((float(((p - yt[v]) ** 2).mean()), p.numpy()))
            m.eval(); return m, L
        for s in range(seeds):
            _, L = run(fitr, 8, s, val); e = int(np.argmin([l for l, _ in L])); pv.append(L[e][1]); m, _ = run(trn, e + 1, s)
            with torch.no_grad(): pt.append(f(m, torch.tensor(te)).numpy())
        pv, p = np.mean(pv, 0), np.mean(pt, 0); return (p - pv.mean()) / (pv.std() + 1e-9)
    for a0 in range(F.W0, F.END, N.Q):
        trn = np.flatnonzero(ok & (t + DAY <= a0)); te = np.flatnonzero(ev & (t >= a0) & (t < min(a0 + N.Q, F.END + 4 * DAY))); q = np.quantile(t[trn], .8); val = trn[t[trn] > q]; trn2 = trn[(t[trn] + DAY <= q) | (t[trn] > q)]; out[te] = go(trn2, val, te); print(pd.Timestamp(a0).date(), "rows", len(trn), round(time.time() - T00), "s", flush=True)
    for Y in (2021, 2022, 2023): lo, hi = pd.Timestamp(f"{Y}-01-01").value, pd.Timestamp(f"{Y + 1}-01-01").value; trn = np.flatnonzero(ok & ((t < lo - 4 * DAY) | (t >= hi + 4 * DAY))); wk_ = t[trn] // (7 * DAY); u = np.unique(wk_); val = trn[np.isin(wk_, np.random.default_rng(Y).choice(u, len(u) // 5, replace=False))]; te = np.flatnonzero(ev & (yr_ == Y)); out[te] = go(trn, val, te); print("left out", Y, round(time.time() - T00), "s", flush=True)
    np.save(f"{OUT}/s.npy", out); print("EXITM FIT DONE")


def evaluate():
    src = open(f"{here}/early.py").read(); ev = src[src.index("def evaluate():"):src.index("    cw = np.load(")] + "    globals()['KEEP'] = dict(book=book, HP=HP, ix=ix, B0m=B0m, R0=R0); return\n"; g = {"__name__": "early", "__file__": f"{here}/early.py", "here": here, "TX": TX, "E": E, "OUT": OUT, "os": os, "sys": sys, "json": json, "time": time}; exec("import numpy as np, pandas as pd\n" + ev, g); g["evaluate"](); k = g["KEEP"]; np, pd, book, HP, ix, B0m, R0 = g["np"], g["pd"], k["book"], k["HP"], k["ix"], k["B0m"], k["R0"]; C, col, sh, yr, N, z, big, T = g["C"], g["col"], g["sh"], g["yr"], g["N"], g["z"], g["big"], g["T"]
    Q = np.load(f"{OUT}/i.npz"); s = np.load(f"{OUT}/s.npy"); I, K_, y = Q["I"], Q["K"], Q["y"]; n = len(R0); S = np.full((n, KM), np.nan); S[I, K_] = s; Ym = np.full((n, KM), np.nan); Ym[I, K_] = y; Tm = (Q["T"][ix] // (60 * 10**9)) - B0m; ca_ = np.array([col[x] for x in R0.asset.to_numpy()[ix]]); cw = np.load(f"{E}/entry/compact_wf.npz"); zM = np.where(np.abs(np.nan_to_num(cw["score"][ix])) >= np.nan_to_num(cw["cut"][ix], nan=9e9), np.clip(np.nan_to_num(cw["score"][ix]), -3, 3), 0); zJ = np.where(big, z, 0); hr = HP[:, 240]; nn = np.full(len(ix), np.nan); vol = R0.vol.to_numpy(); out = {}; tt = lambda v, b: round(N.I4.nwt(v / v.std() - b / b.std(), 3), 2); sp = lambda u, v: round(float(pd.Series(u).corr(pd.Series(v), method="spearman")), 3)
    # check sample: Binance 2021-23, market hedge, variable holding time
    ns = {"__name__": "chk", "__file__": f"{TX}/combo_test.py"}; sys.argv = ["x", E]; cs = open(f"{TX}/combo_test.py").read(); exec(cs.split('print("== PART 1')[0], ns); exec(cs[cs.index("b_ = N.panel("):cs.index("sh = lambda v")].rstrip("; "), ns); rr, svb, ci, i0b, dg, yq, useq, jq, Cb, volq = (ns[x] for x in ("rr", "sv", "ci", "i0", "dg", "yr", "use", "jump", "C", "vol")); gj = np.load(f"{E}/entry_scores.npz")["joint_T"]; cq = {Y: np.nanquantile(np.abs(gj[useq & (yq != Y)]), .8) for Y in (2021, 2022, 2023)}; c_ = np.array([cq.get(int(Y), 9e9) for Y in yq]); zMc = np.where(np.abs(np.nan_to_num(gj)) >= c_, np.clip(np.nan_to_num(gj), -3, 3), 0); zJc = np.where(np.abs(jq) >= 2, np.clip(ns["S"]["news"], -2, 2), 0); in3 = useq & (yq <= 2023); d0, d1 = pd.Timestamp("2021-01-01").value // (24 * 3600 * 10**9), pd.Timestamp("2024-01-01").value // (24 * 3600 * 10**9); yb = pd.to_datetime(np.arange(d0, d1) * 24 * 3600 * 10**9).year
    def chk(zz, hold):
        i = np.flatnonzero(in3 & (zz != 0)); A, M = np.zeros((len(rr) + 30, rr.shape[1])), np.zeros((len(rr) + 30, rr.shape[1]))
        for sg, q in ((1, np.zeros(len(i), int)), (-1, hold[i])): np.add.at(A, (i0b[i] + q, ci[i]), sg * zz[i]); np.add.at(M, (i0b[i] + q, ci[i]), sg)
        A, M = np.cumsum(A, 0)[:len(rr)], np.cumsum(M, 0)[:len(rr)]; p = np.where(M > .5, A / np.maximum(M, 1), 0) * svb; gr_ = (p[:-1] * rr[1:]).sum(1); dl = np.abs(np.diff(p, axis=0, prepend=0))[:-1].sum(1); nt = p.sum(1); v = gr_ - (10 * dl + 5 * np.abs(np.diff(nt, prepend=0))[:-1]) / 1e4; w = (dg >= d0) & (dg < d1); return np.bincount(dg[w] - d0, v[w], d1 - d0)
    def model_hold(Sx, d, th, lo=1, hi=KM):
        """Bars held: the first age from lo on whose prediction in the trade's direction is below th, at most hi."""
        q = d[:, None] * Sx[:, 1:hi]; b = np.where(np.isfinite(q), q < th, False); b[:, :lo - 1] = False; return np.where(b.any(1), b.argmax(1) + 1, hi)
    def rules(pr):
        """pr: profit in units at each age (against the hedge), in the trade's direction."""
        u = lambda k: np.nan_to_num(pr[:, k]); six = np.full(len(pr), 6); return {"W48": np.where(u(6) > 0, 12, 6), "W72": np.where(u(6) > 0, 18, 6), "W72+": np.where(u(6) >= .5, 18, 6), "L12": np.where(u(3) < 0, 3, 6), "L12W48": np.where(u(3) < 0, 3, np.where(u(6) > 0, 12, 6)), "D72": np.where(u(6) <= 0, 6, np.where(u(12) <= 0, 12, 18)), "fixed 48h": six * 2, "fixed 72h": six * 3}
    cumh = np.cumprod(1 + np.r_[0, hr[:-1]]); t0 = Tm // 240
    for nm, zz, zc in (("news_market", zM, zMc), ("news_jump", zJ, zJc)):
        m = np.flatnonzero((zz != 0) & (t0 + KM + 1 < T)); d = np.sign(zz[m]); Sx = S[ix[m]]; pr = np.stack([d * ((C[t0[m] + k, ca_[m]] / C[t0[m], ca_[m]] - 1) - (cumh[t0[m] + k] / cumh[t0[m]] - 1)) for k in range(KM)], 1) / (vol[ix[m]] * 6 ** .5)[:, None]; bk = lambda h: book([(ca_[m], zz[m], Tm[m] + 1, Tm[m] + 240 * h + 1, nn[m])])[0]; dc = np.sign(np.nan_to_num(zc)); Sc = S; bt = np.nan_to_num(ns["mr"]); cb_ = Cb.to_numpy(); mh = np.cumprod(1 + bt); prc = np.full((n, KM), np.nan); mc = np.flatnonzero(in3 & (zc != 0))
        for k in range(KM): prc[mc, k] = dc[mc] * ((cb_[i0b[mc] + k, ci[mc]] / cb_[i0b[mc], ci[mc]] - 1) - (mh[i0b[mc] + k] / mh[i0b[mc]] - 1)) / (volq[mc] * 6 ** .5)
        ch = lambda h_: (lambda f: (f.__setitem__(mc, h_), f)[1])(np.full(n, 6)); H = {"24h (now)": (np.full(len(m), 6), np.full(len(mc), 6)), "learned exit": (model_hold(Sx, d, 0), model_hold(Sc[mc], dc[mc], 0)), "learned, threshold -0.25": (model_hold(Sx, d, -.25), model_hold(Sc[mc], dc[mc], -.25)), "learned, threshold 0.25": (model_hold(Sx, d, .25), model_hold(Sc[mc], dc[mc], .25)), "learned, only closing early": (model_hold(Sx, d, 0, 1, 6), model_hold(Sc[mc], dc[mc], 0, 1, 6)), "learned, only extending": (model_hold(Sx, d, 0, 6), model_hold(Sc[mc], dc[mc], 0, 6))}; r1, r2 = rules(pr), rules(prc[mc]); H |= {k: (r1[k], r2[k]) for k in r1}; V = {}; o = {}; print(f"\n== {nm}: {len(m)} trades 2024-26, {len(mc)} in the check sample")
        Y_ = Ym[ix[m]]; print("  exit model on open trades, IC of prediction and next 24h by hours held:", {4 * k: sp(Sx[:, k], Y_[:, k]) for k in (1, 2, 4, 6, 9, 12, 17)}, "| next 24h in the trade's direction when it says stay / close, units:", {4 * k: [round(float(np.nanmean((d * Y_[:, k])[d * Sx[:, k] > 0])), 3), round(float(np.nanmean((d * Y_[:, k])[d * Sx[:, k] < 0])), 3)] for k in (1, 3, 6, 12)}, flush=True)
        for k, (h1, h2) in H.items():
            v = bk(h1); w = chk(zc, ch(h2)); V[k] = (v, w); b, bc = V["24h (now)"]; o[k] = {"hours held": round(float(h1.mean() * 4), 1), "sharpe": sh(v), "years": [sh(v[yr == Y]) for Y in (2024, 2025, 2026)], "vs 24h t": None if v is b else tt(v, b), "2021-23": sh(w), "its years": [sh(w[yb == Y]) for Y in (2021, 2022, 2023)], "its t": None if w is bc else tt(w, bc)}; print(f"  {k:28s}", o[k], flush=True)
        rg = np.random.default_rng(0); sim = []
        for _ in range(100): Sp = Sx.copy(); p_ = rg.permutation(len(m)); Sp = (d[p_] * d)[:, None] * Sx[p_]; sim.append(sh(bk(model_hold(Sp, d, 0))))
        le = o["learned exit"]; print("  learned exit", le["sharpe"], "| with predictions swapped between trades: mean", round(float(np.mean(sim)), 2), "95th percentile", round(float(np.quantile(sim, .95)), 2)); base_ = o["24h (now)"]; good = le["vs 24h t"] >= 1.65 and le["2021-23"] > base_["2021-23"]; tr = [k for k in r1 if k[:5] != "fixed" and o[k]["vs 24h t"] >= 2.4 and o[k]["2021-23"] > base_["2021-23"]]; out[nm] = {"table": o, "swapped": [float(np.mean(sim)), float(np.quantile(sim, .95))], "verdict": "ADOPT the learned exit" if good else f"ADOPT {tr}" if tr else "KEEP 24h"}; print("  verdict:", out[nm]["verdict"])
    json.dump(out, open(f"{OUT}/exit_model.json", "w"), indent=1, default=str); print("EXITM EVAL DONE")


{"prep": prep, "fit": fit, "eval": evaluate}[MODE]()
