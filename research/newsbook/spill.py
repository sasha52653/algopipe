"""spill_protocol.json. Usage: spill.py prep|events|fit|eval EMBED_DIR"""
import os, sys, json, time
here = os.path.dirname(os.path.abspath(__file__)); TX = f"{here}/../text"; sys.path[:0] = [TX, here]; MODE, E = sys.argv[1], os.path.expanduser(sys.argv[2]); OUT = f"{E}/spill"; os.makedirs(OUT, exist_ok=True); T00 = time.time(); import feat as X_; NP = 5
ASTATE = ["jump", "abs_jump", "vol8", "imb8", "since", "whole", "wait", "res_1", "res_6", "res_42", "vs_1", "tbi_1", "logadv", "logsig"]


def rows_():
    s = open(f"{TX}/combo_prep.py").read(); sys.argv = ["x", E, os.path.expanduser("~/algopipe-research/text/pair")]; exec(s.split("S = {k: np.full(")[0], globals())


def prep():
    rows_(); names = json.load(open(f"{E}/hlmin/names.json")); T_ = -(-(pub + 180 * 10**9) // H4) * H4; post = R.post.to_numpy(); cs = ["high", "low", "close", "volume", "quote_volume", "taker_buy_volume", "trades"]; q = pd.concat([pq.read_table(f, columns=["time", "instrument"] + cs).to_pandas() for f in sorted(glob.glob(f"{N.RAW}/binance_archive/bars/4h/*.parquet"))]); q = q[~q.instrument.str.contains("BUSD|USDC$|_")]; q["asset"] = q.instrument.map({i: asset_of(i, {}) for i in q.instrument.unique()}); q = q.drop_duplicates(["time", "asset"], keep="last"); gr = np.arange(q.time.min(), q.time.max() + H4, H4); PF = {c: q.pivot(index="time", columns="asset", values=c).reindex(gr) for c in cs}; cols = PF["close"].columns; na = len(cols); hl = np.isin(cols, names) & (cols != "BTC")
    Fb, sig, adv_, el_ = X_.bars(PF); CB, aM = PF["close"].to_numpy(), adv_.to_numpy(); ti = np.searchsorted(gr, T_); cj = cols.get_indexer(a); fwd = np.full(CB.shape, np.nan); fwd[:-6] = np.clip(CB[6:] / CB[:-6] - 1, -.9, 3); fwd = fwd - np.nanmean(np.where((aM >= 1e6) & np.isfinite(CB), fwd, np.nan), axis=1)[:, None]; sg = sig.to_numpy()
    lr = np.log(PF["close"]).diff(); bt_ = cols.get_loc("BTC"); mm_ = lr.where(el_).clip(-.5, .5).mean(axis=1).to_numpy(); EX = (lr.to_numpy(), np.c_[mm_, lr.to_numpy()[:, bt_]]); WK = 7 * DAY; M0 = 4 * DAY                      # weeks start on Monday 00:00 UTC
    def corr(EX_, w):
        """Correlation of returns not explained by the market and BTC (amendment 1), over the 540 bars ending at the bar stamped w (the start of the week); needs 270 common bars."""
        k = int(np.searchsorted(gr, w, side="right")); Z, Fc = EX_[0][max(k - 540, 0):k], EX_[1][max(k - 540, 0):k]; Fc = np.nan_to_num(Fc - np.nanmean(Fc, axis=0)); m = np.isfinite(Z); mf0 = m.astype(float); Z0 = np.nan_to_num(np.clip(Z, -.5, .5)); Z0 = np.where(m, Z0 - Z0.sum(0) / np.maximum(mf0.sum(0), 1), 0); f1, f2 = Fc[:, 0], Fc[:, 1]
        s11, s22, s12 = (f1 ** 2) @ mf0, (f2 ** 2) @ mf0, (f1 * f2) @ mf0; c1_, c2_ = f1 @ Z0, f2 @ Z0; dt = s11 * s22 - s12 ** 2; dt = np.where(dt > 1e-12, dt, np.nan); b1_, b2_ = (c1_ * s22 - c2_ * s12) / dt, (c2_ * s11 - c1_ * s12) / dt; Z = np.where(m, Z0 - np.outer(f1, b1_) - np.outer(f2, b2_), np.nan); m = np.isfinite(Z); s = np.nanstd(Z, axis=0); Z = np.nan_to_num(np.clip((Z - np.nanmean(Z, axis=0)) / np.where(s > 0, s, 1), -5, 5)); mf = m.astype(np.float32); Z = Z.astype(np.float32); n = mf.T @ mf; c = (Z.T @ Z) / np.sqrt(np.maximum((Z ** 2).T @ mf, 1e-9) * np.maximum(mf.T @ (Z ** 2), 1e-9)); return np.where(n >= 270, c, np.nan)
    wkA = (T_ - M0) // WK * WK + M0; tagged = {k: set(v) for k, v in pd.Series(cj).groupby(post)}
    def choose(ix, EX_, aM_):
        """Related and placebo coins of post rows ix -> arrays (row, rank, coin, correlation, is placebo)."""
        o = []
        for w in np.unique(wkA[ix]):
            c = corr(EX_, w)
            for i in ix[wkA[ix] == w]:
                if ti[i] >= len(gr): continue
                r = c[cj[i]].copy(); adv = aM_[ti[i]]; bad = ~(hl & (adv >= 1e6) & np.isfinite(CB[ti[i]])); bad[list(tagged[post[i]])] = True; r[bad] = np.nan; od = np.argsort(-np.nan_to_num(r, nan=-9))[:NP]; od = od[np.nan_to_num(r[od], nan=-9) >= .15]; un = np.flatnonzero(np.nan_to_num(r, nan=9) < .05); rg = np.random.default_rng(i); seen = set()
                for k, j in enumerate(od):
                    o.append((i, k, j, r[j], 0)); u = np.array([x for x in un if x not in seen]); 
                    if len(u): x = rg.choice(u[np.argsort(np.abs(np.log(adv[u]) - np.log(adv[j])))[:8]]); seen.add(x); o.append((i, k, x, r[x], 1))
        return np.array(o)
    Q = choose(np.flatnonzero(use), EX, aM); I, rk, J, rho, pl = Q[:, 0].astype(int), Q[:, 1].astype(int), Q[:, 2].astype(int), Q[:, 3], Q[:, 4].astype(int); tk = ti[I]; print("pairs", len(I), "| posts with related coins", len(np.unique(I[pl == 0])), "of", int(use.sum()), "| mean correlation", rho[pl == 0].mean().round(2), "placebo", rho[pl == 1].mean().round(2), round(time.time() - T00), "s", flush=True)
    late = (pub[I] >= pd.Timestamp("2026-01-01").value) & (pl == 0); [print("  2026,", s, "->", pd.Series(cols[J[late & (a[I] == s)]]).value_counts().head(8).to_dict()) for s in ("ETH", "SOL", "DOGE", "UNI", "XRP", "AAVE", "SUI")]
    need = set(cols[np.unique(J)]); ns = lambda t_: t_.to_numpy() if t_.dtype == np.int64 else pd.to_datetime(t_, utc=True).astype("datetime64[ns, UTC]").astype("int64").to_numpy()
    def load(pat, cs_):
        o = []
        for f in sorted(glob.glob(f"{N.RAW}/{pat}/*.parquet")): z = pq.read_table(f, columns=["time", "instrument"] + cs_).to_pandas(); am = {i: asset_of(i, {}) for i in z.instrument.unique() if not any(x in i for x in ("BUSD", "_")) and not i.endswith("USDC")}; z["asset"] = z.instrument.map(am); z = z[z.asset.isin(need)]; z["time"] = ns(z.time); z[cs_] = z[cs_].astype(np.float32); o.append(z[["time", "asset"] + cs_])
        z = pd.concat(o).drop_duplicates(["time", "asset"]).sort_values("time"); return {k: v for k, v in z.groupby("asset")}
    FU, PR, PO = load("binance_archive/funding/-", ["rate"]), load("binance_archive/premium/4h", ["close"]), load("binance_vision/positioning/-", ["oi", "oi_usd", "ls_accounts"]); em = (np.array([], np.int64),) + (np.array([]),) * 3; b0 = (pub // H4) * H4; sb = cols.to_numpy()[J]; src = lambda c: ((FU[c].time.to_numpy(), FU[c].rate.to_numpy(float)) if c in FU else em[:2], (PR[c].time.to_numpy(), PR[c].close.to_numpy(float)) if c in PR else em[:2], (PO[c].time.to_numpy(), *(PO[c][x].to_numpy(float) for x in ("oi", "oi_usd", "ls_accounts"))) if c in PO else em); D_ = np.full((len(I), len(X_.DERIV)), np.nan, np.float32)
    for c, k in pd.Series(np.arange(len(I))).groupby(sb): k = k.to_numpy(); D_[k] = X_.deriv(gr[tk[k]], b0[I[k]], aM[tk[k], J[k]], *src(c)).to_numpy()
    A_ = pd.read_parquet(f"{E}/entry/compact.parquet")[ASTATE].iloc[I].reset_index(drop=True).add_prefix("A_"); rel = lambda B_, A1, r1, r6, lA, lB: pd.DataFrame({"rho": r1, "gap1": r1 * A1[0] - B_[0], "gap6": r1 * A1[1] - B_[1], "size": lA - lB, "rank": r6}); FB = X_.pick(Fb, tk, J); r1_, r6_ = Fb["res_1"].to_numpy(float), Fb["res_6"].to_numpy(float); RL = rel((r1_[tk, J], r6_[tk, J]), (r1_[tk, cj[I]], r6_[tk, cj[I]]), rho, rk, np.log(aM[tk, cj[I]]), np.log(aM[tk, J])); FF = pd.concat([FB, pd.DataFrame(D_, columns=X_.DERIV), RL, A_], axis=1).astype(np.float32); y = np.clip(fwd[tk, J] / (sg[tk, J] * 6 ** .5), -4, 4)
    # timing: garbage after T
    rg = np.random.default_rng(1); sm = rg.choice(np.flatnonzero(use & (ti < len(gr) - 8) & (ti > 600)), 12, replace=False); worst = 0.0; same = True
    for i in sm:
        lo, hi = max(ti[i] - 1000, 0), ti[i]; Z = {k: v.copy() for k, v in PF.items()}
        for k in Z: Z[k].iloc[hi + 1:] = np.abs(rg.standard_normal(Z[k].iloc[hi + 1:].shape)) * 1e3 + 1
        l2 = np.log(Z["close"]).diff(); w_ = slice(lo, hi + 8); f2, _, ad2, e2 = X_.bars({k: v.iloc[w_] for k, v in Z.items()}); f1, _, _, _ = X_.bars({k: v.iloc[w_] for k, v in PF.items()}); a2 = aM.copy(); a2[w_] = ad2.to_numpy(); a2[:lo + 60] = aM[:lo + 60]; el2 = el_.to_numpy().copy(); el2[hi + 1:] = True; ex2 = (l2.to_numpy(), np.c_[l2.where(el2).clip(-.5, .5).mean(axis=1).to_numpy(), l2.to_numpy()[:, bt_]]); q1, q2 = choose(np.array([i]), EX, aM), choose(np.array([i]), ex2, a2); same &= q1.shape == q2.shape and np.allclose(q1, q2, atol=1e-5)
        for j in np.unique(J[I == i])[:4]: u, v = (X_.pick(x, np.array([hi - lo]), np.array([j])).to_numpy(float) for x in (f1, f2)); worst = max(worst, float(np.nanmax(np.abs(u - v))))
    bad = 0.0
    for i in rg.choice(len(I), 300, replace=False):
        t_ = gr[tk[i]]; g_ = lambda s0, lim: tuple(np.where(s0[0] > lim, 1e3 * rg.standard_normal(len(s0[0])), v) if j else v for j, v in enumerate(s0)); fu, pr, po = src(sb[i]); u = X_.deriv(np.array([t_]), b0[I[i]:I[i] + 1], np.array([aM[tk[i], J[i]]]), g_(fu, t_ + MIN), g_(pr, t_), g_(po, t_ - 5 * MIN)).to_numpy(float)[0]; v = D_[i].astype(float); assert (np.isnan(u) == np.isnan(v)).all(); bad = max(bad, float(np.nanmax(np.abs(u - v) / (1 + np.abs(v)), initial=0)))
    print("timing: same coins chosen", same, "| largest input change, bars", worst, "funding/premium/open interest", bad); assert same and worst < 1e-6 and bad < 1e-5
    pt = pd.Series(pub).groupby(a).apply(lambda s: np.sort(s.to_numpy())); had = np.zeros(len(I), bool)
    for c, k in pd.Series(np.arange(len(I))).groupby(sb):
        if c in pt.index: k = k.to_numpy(); p_ = pt[c]; had[k] = np.searchsorted(p_, gr[tk[k]], "right") > np.searchsorted(p_, gr[tk[k]] - DAY, "right")
    FF.to_parquet(f"{OUT}/f.parquet"); np.savez(f"{OUT}/i.npz", I=I, rank=rk, B=sb.astype(str), rho=rho, placebo=pl, t=gr[tk], y=y, had=had, nB=FB.shape[1] + len(X_.DERIV)); print("inputs", FF.shape, "finite", round(float(np.isfinite(FF.to_numpy()).mean()), 3), "| own news in the last 24h", had[pl == 0].mean().round(2), round(time.time() - T00), "s\nSPILL PREP DONE")


def events():
    rows_(); names = json.load(open(f"{E}/hlmin/names.json")); col = {s: i for i, s in enumerate(names)}; mid, bid, ask = (np.load(f"{E}/hlmin/{v}.npy", mmap_mode="r") for v in ("mid", "bid", "ask")); VL = np.load(f"{E}/hlmin/vol24.npy"); base = pd.Timestamp("2023-11-15").value; Q = np.load(f"{OUT}/i.npz"); I, pl, rho = Q["I"], Q["placebo"], Q["rho"]; pmn = (pm - base) // MIN; hlA = np.array([col.get(x, -1) for x in a]); k = np.flatnonzero((np.abs(jump[I]) >= 2) & (pub[I] >= F.W0) & (pub[I] < F.END) & (hlA[I] >= 0)); I, pl, rho = I[k], pl[k], rho[k]; cb = np.array([col[x] for x in Q["B"][k]]); s = np.sign(jump[I]); day = pub[I] // DAY; HS = {"before": -5, "3 min": 3, "entry": 4, "15 min": 19, "1 h": 64, "4 h": 244, "24 h": 1444}
    def mv(c, i, j): m = np.nanmean(np.where(VL[i // 60] >= 1e6, np.clip(mid[j] / mid[i] - 1, -.9, 3), np.nan), axis=1); return (mid[j, c] / mid[i, c] - 1 - m) * 1e4
    u, inv = np.unique(I, return_inverse=True); g = {}
    for lab, h0, h1 in (("during (-5 to +3 min)", -5, 3), ("next 15 min", 4, 19), ("next 1 h", 4, 64), ("next 4 h", 4, 244), ("next 24 h", 4, 1444)):
        MK = np.concatenate([np.nanmean(np.where(VL[(pmn[z] + h0) // 60] >= 1e6, np.clip(mid[pmn[z] + h1] / mid[pmn[z] + h0] - 1, -.9, 3), np.nan), axis=1) for z in np.array_split(u, max(len(u) // 500, 1))]); f = lambda c, i, mk: np.clip((mid[pmn[i] + h1, c] / mid[pmn[i] + h0, c] - 1 - mk) * 1e4, -3000, 3000); g[lab] = s * f(cb, I, MK[inv]); g["A " + lab] = np.sign(jump[u]) * f(hlA[u], u, MK)
    def cl(v, d): m = np.isfinite(v); v, d = v[m], d[m]; mu = v.mean(); e = pd.Series(v - mu).groupby(d).sum(); return f"{mu:+.1f} (t {mu / (np.sqrt((e ** 2).sum()) / len(v)):.1f})"
    sp = lambda q: round(float(np.nanmedian((ask[pmn[I[q]] + 4, cb[q]] - bid[pmn[I[q]] + 4, cb[q]]) / mid[pmn[I[q]] + 4, cb[q]] * 1e4)), 1); print(f"jumps {len(u)}, pairs {int((pl == 0).sum())} related, {int((pl == 1).sum())} placebo | bps in the jump's direction above the market"); out = {}
    for lab in [x for x in g if x[0] != "A"]:
        r = {"A itself": cl(g["A " + lab], pub[u] // DAY), "related": cl(g[lab][pl == 0], day[pl == 0]), "placebo": cl(g[lab][pl == 1], day[pl == 1]), "corr over 0.4": cl(g[lab][(pl == 0) & (rho >= .4)], day[(pl == 0) & (rho >= .4)]), "A = ETH": cl(g[lab][(pl == 0) & (a[I] == "ETH")], day[(pl == 0) & (a[I] == "ETH")]), "A = other": cl(g[lab][(pl == 0) & (a[I] != "ETH")], day[(pl == 0) & (a[I] != "ETH")]), "jump over 5x": cl(g[lab][(pl == 0) & (np.abs(jump[I]) >= 5)], day[(pl == 0) & (np.abs(jump[I]) >= 5)])}; out[lab] = r; print(f"  {lab:24s}", r, flush=True)
    eth = u[a[u] == "ETH"]
    for x in ("ARB", "OP"):
        r = {}
        for lab, h0, h1 in (("during (-5 to +3 min)", -5, 3), ("next 15 min", 4, 19), ("next 1 h", 4, 64), ("next 4 h", 4, 244), ("next 24 h", 4, 1444)): MK = np.concatenate([np.nanmean(np.where(VL[(pmn[z] + h0) // 60] >= 1e6, np.clip(mid[pmn[z] + h1] / mid[pmn[z] + h0] - 1, -.9, 3), np.nan), axis=1) for z in np.array_split(eth, max(len(eth) // 500, 1))]); r[lab] = cl(np.sign(jump[eth]) * np.clip((mid[pmn[eth] + h1, col[x]] / mid[pmn[eth] + h0, col[x]] - 1 - MK) * 1e4, -3000, 3000), pub[eth] // DAY)
        print(f"  ETH jump ({len(eth)}) -> {x}:", r, flush=True); out["ETH -> " + x] = r
    print("median spread of the related coins at minute 4, bps", sp(pl == 0), "| fees for a round trip with hedge about 18"); json.dump(out, open(f"{OUT}/events.json", "w"), indent=1); print("SPILL EVENTS DONE")


def fit():
    rows_(); Q = np.load(f"{OUT}/i.npz"); FF = pd.read_parquet(f"{OUT}/f.parquet"); M = FF.to_numpy(np.float32); I, t, y, pl, nB = Q["I"], Q["t"], Q["y"], Q["placebo"], int(Q["nB"]); ok = np.isfinite(y); yr_ = year[I]; Xe = torch.tensor(X.astype(np.float32)); torch.set_num_threads(5); res = {}
    def go(trn, val, te, text, nc, seeds=3):
        mu, sd = np.nanmean(M[trn][:, :nc], 0), np.nanstd(M[trn][:, :nc], 0); sd = np.where(sd > 0, sd, 1); use_ = np.unique(np.r_[trn, val, te]); pos = np.full(len(M), -1); pos[use_] = np.arange(len(use_)); Zt = torch.tensor(np.nan_to_num(np.clip((M[use_][:, :nc] - mu) / sd, -5, 5))); u = np.unique(I[trn]); xm = torch.tensor(X[u].mean(0).astype(np.float32)); xs = float(X[u].std()); yt = torch.tensor(np.nan_to_num(y[use_] - y[trn].mean()).astype(np.float32)); It = torch.tensor(I[use_]); W = 768 if text else 1; one = torch.zeros((1, 1)); fx = (lambda ix: (Xe[It[ix]] - xm) / xs) if text else (lambda ix: one.expand(len(ix), 1)); f = lambda m, ix: m(fx(ix), Zt[ix]); trn, val, te = pos[trn], pos[val], pos[te]; fitr = np.setdiff1d(trn, val); pv, pt = [], []
        def run(ix, ep, s, v=None):
            torch.manual_seed(s); m = Joint(W, nc); o = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=.05); G = torch.Generator().manual_seed(s); ix = torch.tensor(ix); L = []
            for _ in range(ep):
                m.train(); q = ix[torch.randperm(len(ix), generator=G)]
                for k in range(0, len(q), 1024): i = q[k:k + 1024]; o.zero_grad(); ((f(m, i) - yt[i]) ** 2).mean().backward(); o.step()
                if v is not None:
                    m.eval()
                    with torch.no_grad(): p = f(m, torch.tensor(v)); L.append((float(((p - yt[v]) ** 2).mean()), p.numpy()))
            m.eval(); return m, L
        for s in range(seeds):
            _, L = run(fitr, 8, s, val); e = int(np.argmin([l for l, _ in L])); pv.append(L[e][1]); m, _ = run(trn, e + 1, s)
            with torch.no_grad(): pt.append(f(m, torch.tensor(te)).numpy())
        pv, p = np.mean(pv, 0), np.mean(pt, 0); s0 = pv.std() + 1e-9; return (p - pv.mean()) / s0, float(np.quantile(np.abs((pv - pv.mean()) / s0), .8))
    for nm, g, text, nc in (("full", 0, True, M.shape[1]), ("own", 0, False, nB), ("notext", 0, False, M.shape[1]), ("placebo", 1, True, M.shape[1])):
        sc, cut = np.full(len(I), np.nan), np.full(len(I), np.nan); G_ = ok & (pl == g)
        for a0 in range(F.W0, F.END, N.Q): trn = np.flatnonzero(G_ & (t + DAY <= a0)); te = np.flatnonzero((pl == g) & (t >= a0) & (t < min(a0 + N.Q, F.END + DAY))); q = np.quantile(t[trn], .8); val = trn[t[trn] > q]; trn2 = trn[(t[trn] + DAY <= q) | (t[trn] > q)]; sc[te], cut[te] = go(trn2, val, te, text, nc)
        print(nm, "past-only fits done, last training rows", len(trn), round(time.time() - T00), "s", flush=True)
        for Y in (2021, 2022, 2023): lo, hi = pd.Timestamp(f"{Y}-01-01").value, pd.Timestamp(f"{Y + 1}-01-01").value; trn = np.flatnonzero(G_ & ((t < lo - 4 * DAY) | (t >= hi + 4 * DAY))); w = t[trn] // (7 * DAY); u = np.unique(w); val = trn[np.isin(w, np.random.default_rng(Y).choice(u, len(u) // 5, replace=False))]; te = np.flatnonzero((pl == g) & (yr_ == Y) & ~np.isfinite(sc)); sc[te], cut[te] = go(trn, val, te, text, nc)
        res[nm], res[nm + "_cut"] = sc, cut; np.savez(f"{OUT}/s.npz", **res); print(nm, "left-out years done", round(time.time() - T00), "s", flush=True)
    print("SPILL FIT DONE")


def evaluate():
    src = open(f"{here}/early.py").read(); ev = src[src.index("def evaluate():"):src.index("    cw = np.load(")] + "    globals()['KEEP'] = dict(book=book, ix=ix, B0m=B0m, R0=R0, VT=VT); return\n"; g = {"__name__": "early", "__file__": f"{here}/early.py", "here": here, "TX": TX, "E": E, "OUT": OUT, "os": os, "sys": sys, "json": json, "time": time}; exec("import numpy as np, pandas as pd\n" + ev, g); g["evaluate"](); k_ = g["KEEP"]; np, pd, book, ix, B0m, R0, VT = g["np"], g["pd"], k_["book"], k_["ix"], k_["B0m"], k_["R0"], k_["VT"]; col, sh, yr, N, T = g["col"], g["sh"], g["yr"], g["N"], g["T"]; MIN, DAY = 60 * 10**9, 24 * 3600 * 10**9
    Q = np.load(f"{OUT}/i.npz"); S = np.load(f"{OUT}/s.npz"); I, B, rho, pl, t, y, had = (Q[x] for x in ("I", "B", "rho", "placebo", "t", "y", "had")); aA = R0.asset.to_numpy()[I]; W0, END = g["W0"], g["END"]; late = (t >= W0) & (t < END); early_ = t < pd.Timestamp("2024-01-01").value; early_ &= t >= pd.Timestamp("2021-01-01").value; cw = np.load(f"{E}/entry/compact_wf.npz"); gj = np.load(f"{E}/entry_scores.npz")["joint_T"]; yq = pd.to_datetime(R0["pub"].to_numpy()).year.to_numpy(); us = np.isfinite(gj); c21 = {Y: np.nanquantile(np.abs(gj[us & (yq != Y)]), .8) for Y in (2021, 2022, 2023)}; zA = np.where(np.abs(np.nan_to_num(cw["score"])) >= np.nan_to_num(cw["cut"], nan=9e9), np.clip(np.nan_to_num(cw["score"]), -3, 3), 0); lo_ = yq < 2024; cc = np.array([c21.get(int(Y), 9e9) for Y in yq]); zA = np.where(lo_, np.where(np.abs(np.nan_to_num(gj)) >= cc, np.clip(np.nan_to_num(gj), -3, 3), 0), zA); out = {}
    key = pd.factorize(pd.Series(B) + "|" + pd.Series(t).astype(str))[0]; col_ = lambda v, m: pd.DataFrame({"v": v[m], "k": key[m], "d": t[m] // DAY}).dropna().groupby("k").agg(v=("v", "mean"), d=("d", "first"))
    def cl(v, m): q = col_(v, m); mu = q.v.mean(); e = (q.v - mu).groupby(q.d).sum(); return (round(float(mu), 3), round(float(mu / (np.sqrt((e ** 2).sum()) / len(q))), 1), len(q)) if len(q) > 30 else None
    print("\n== PART B: related coins of posts the combined model trades, 24h in the predicted direction (units, t, n)"); d = np.sign(zA[I]); v = np.where(d != 0, d * y, np.nan); r0 = pl == 0
    for lab, w in (("2024-26", late), ("2021-23", early_)):
        r = {"related": cl(v, w & r0), "placebo": cl(v, w & ~r0), "no own news": cl(v, w & r0 & ~had), "own news": cl(v, w & r0 & had), "corr over 0.4": cl(v, w & r0 & (rho >= .4)), "corr under 0.25": cl(v, w & r0 & (rho < .25)), "A = ETH": cl(v, w & r0 & (aA == "ETH")), "A = other": cl(v, w & r0 & (aA != "ETH"))}
        p = pd.DataFrame({"v": np.where(r0, v, -v)[w], "g": r0[w], "d": t[w] // DAY}).dropna(); n1, n2 = p.g.sum(), (~p.g).sum(); m1, m2 = p.v[p.g].mean(), p.v[~p.g].mean(); e = np.where(p.g, (p.v - m1) / n1, (p.v - m2) / n2); r["related minus placebo"] = (round(float(m1 + m2), 3), round(float((m1 + m2) / np.sqrt((pd.Series(e).groupby(p.d.to_numpy()).sum() ** 2).sum())), 1)); out["rule " + lab] = r; print(" ", lab, r, flush=True)
    ie = np.flatnonzero((R0.asset.to_numpy() == "ETH") & (zA != 0)); Te = -(-(R0["pub"].to_numpy()[ie] + 180 * 10**9) // (240 * MIN)) * (240 * MIN); tb = (Te // MIN - B0m) // 240; f_ = (tb >= 0) & (tb + 6 < T); ie, tb, Te = ie[f_], tb[f_], Te[f_]; Cg = g["C"]; mkt_ = np.array([np.nanmean(np.where(VT[z] >= 1e6, np.clip(Cg[z + 6] / Cg[z] - 1, -.9, 3), np.nan)) for z in tb])
    for x in ("ETH", "ARB", "OP"): q = pd.DataFrame({"v": np.sign(zA[ie]) * (Cg[tb + 6, col[x]] / Cg[tb, col[x]] - 1 - mkt_) * 1e4, "t": tb, "d": Te // DAY}).dropna().groupby("t").agg(v=("v", "mean"), d=("d", "first")); mu = q.v.mean(); e = (q.v - mu).groupby(q.d).sum(); out["ETH traded -> " + x] = r = (round(float(mu), 1), round(float(mu / (np.sqrt((e ** 2).sum()) / len(q))), 1), len(q)); print(f"  ETH posts the model trades -> {x}, next 24h, bps above the market (mean, t, closes):", r)
    b1, b2 = out["rule 2024-26"], out["rule 2021-23"]; out["rule verdict"] = "HOLDS" if b1["related"][1] >= 1.96 and b1["related minus placebo"][1] >= 1.96 and b2["related"][0] > 0 else "FAILS"; print("  verdict, simple rule:", out["rule verdict"])
    print("\n== PART C: the models"); 
    def ics(nm, w, extra=None):
        m = w & (pl == (1 if nm == "placebo" else 0)) & np.isfinite(S[nm]) & np.isfinite(y) & (True if extra is None else extra); q = pd.DataFrame({"s": S[nm][m], "y": y[m], "k": key[m], "d": t[m] // DAY}).groupby("k").agg(s=("s", "mean"), y=("y", "mean"), d=("d", "first")); z = lambda x: (x.rank() - (len(x) + 1) / 2) / x.rank().std(); p = z(q.s) * z(q.y); ic = p.mean(); e = (p - ic).groupby(q.d).sum(); return round(float(ic), 3), round(float(ic / (np.sqrt((e ** 2).sum()) / len(q))), 1), len(q)
    for nm in ("full", "own", "notext", "placebo"): out["IC " + nm] = {"2024-26": ics(nm, late), "2021-23": ics(nm, early_), "no own news, 2024-26": ics(nm, late, ~had), "A = ETH": ics(nm, late, aA == "ETH"), "A = other": ics(nm, late, aA != "ETH")}; print(f"  IC (t, n) {nm:8s}", out["IC " + nm], flush=True)
    def reg(w, other):
        m = w & r0 & np.isfinite(S["full"]) & np.isfinite(S[other]) & np.isfinite(y); q = pd.DataFrame({"f": S["full"][m], "o": S[other][m], "y": y[m], "k": key[m], "d": t[m] // DAY}).groupby("k").agg(f=("f", "mean"), o=("o", "mean"), y=("y", "mean"), d=("d", "first")); X1 = np.c_[np.ones(len(q)), np.clip(q.o, -3, 3), np.clip(q.f, -3, 3)]; Bi = np.linalg.inv(X1.T @ X1); be = Bi @ X1.T @ q.y.to_numpy(); u = pd.DataFrame(X1 * (q.y.to_numpy() - X1 @ be)[:, None]).groupby(q.d.to_numpy()).sum().to_numpy(); se = np.sqrt(np.diag(Bi @ (u.T @ u) @ Bi)); return {"full": (round(float(be[2]), 3), round(float(be[2] / se[2]), 1)), other: (round(float(be[1]), 3), round(float(be[1] / se[1]), 1))}
    for o in ("own", "notext"): out["regression with " + o] = {"2024-26": reg(late, o), "2021-23": reg(early_, o)}; print("  outcome on both scores, coefficient and t, against", o, out["regression with " + o], flush=True)
    cb = np.array([col[x] for x in B]); tm = t // MIN - B0m; t4 = np.clip(tm // 240, 0, T - 2); liq = late & (VT[t4, cb] >= 1e6); caA = np.array([col[x] for x in R0.asset.to_numpy()[ix]]); TA = ((-(-(R0["pub"].to_numpy()[ix] + 180 * 10**9) // (240 * MIN)) * (240 * MIN)) // MIN) - B0m; zM = zA[ix]; base, _ = book([(caA, zM, TA + 1, TA + 1441, np.full(len(ix), np.nan))]); tt = lambda v, b: round(N.I4.nwt(v / v.std() - b / b.std(), 3), 2); V = {}; o0 = {"sharpe": sh(base), "years": [sh(base[yr == Y]) for Y in (2024, 2025, 2026)]}; print("  news_market itself", o0)
    def bk(z, m): m = m & (z != 0) & np.isfinite(z); return book([(cb[m], z[m], tm[m] + 1, tm[m] + 1441, np.full(int(m.sum()), np.nan))])[0], int(m.sum())
    top = lambda nm: np.where(np.abs(np.nan_to_num(S[nm])) >= np.nan_to_num(S[nm + "_cut"], nan=9e9), np.clip(np.nan_to_num(S[nm]), -3, 3), 0); L = {"simple rule: A's score": (np.where(r0, zA[I], 0), liq & r0), "simple rule on placebo coins": (np.where(~r0, zA[I], 0), liq & ~r0)} | {nm: (top(nm), liq & (pl == (1 if nm == "placebo" else 0))) for nm in ("full", "own", "notext", "placebo")}; L["full, no own news"] = (top("full"), liq & r0 & ~had)
    for k, (z, m) in L.items(): v, n = bk(z, m); mx = v / v.std() + base / base.std(); V[k] = v; out["book " + k] = o = {"pair-trades": n, "sharpe": sh(v), "t": round(N.I4.nwt(v, 3), 2), "years": [sh(v[yr == Y]) for Y in (2024, 2025, 2026)], "corr with news_market": round(float(np.corrcoef(v, base)[0, 1]), 2), "half-half with news_market": sh(mx), "its t against news_market": tt(mx, base)}; print(f"  {k:30s}", o, flush=True)
    j = out["book full"]; c1 = out["regression with own"]["2024-26"]["full"][1] >= 1.96 and out["regression with own"]["2021-23"]["full"][0] > 0; c2 = j["t"] >= 2 and j["sharpe"] > out["book own"]["sharpe"]; c3 = j["its t against news_market"] >= 1.65; out["verdict"] = "PASS" if c1 and c2 and c3 else "FAIL"; print("  adds to own inputs", c1, "| book good and better than own", c2, "| helps news_market", c3, "| verdict:", out["verdict"]); json.dump(out, open(f"{OUT}/spill.json", "w"), indent=1, default=str); print("SPILL EVAL DONE")


{"prep": prep, "events": events, "fit": fit, "eval": evaluate}[MODE]()
