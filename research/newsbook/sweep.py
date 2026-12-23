"""sweep_protocol.json. Usage: sweep.py EMBED_DIR"""
import os, sys, json, itertools, time
from multiprocessing import Pool
here = os.path.dirname(os.path.abspath(__file__)); TX = f"{here}/../text"; sys.path[:0] = [TX, here]; E = os.path.expanduser(sys.argv[1]); rsrc = open(f"{here}/reference.py").read().split("def show(")[0]; sys.argv = ["x", E, "/dev/null"]; exec(rsrc); t0_ = time.time()
P_ = json.load(open(f"{here}/sweep_protocol.json")); GM, GJ = P_["grid_news_market"], P_["grid_news_jump"]; CUR = {k: tuple(v) for k, v in P_["current"].items()}
W_ = np.load(f"{E}/entry/compact_wf.npz"); R0 = pd.read_parquet(f"{D}/rows.parquet"); s0 = np.load(f"{D}/rich_scores_24h.npz")["news"][:, 0]; p0 = R0["pub"].to_numpy(); ixr = np.flatnonzero((p0 >= W0) & (p0 < END) & np.isfinite(s0) & R0.asset.isin(names).to_numpy())
a0 = int(np.searchsorted(gi // 1440 + D0, W0 // DAY)) - 1; a1 = int(np.searchsorted(gi // 1440 + D0, END // DAY)) + 1; VT = np.where(el, np.nan_to_num(np.array(VL[gi // 60], float)), 0); od = np.argsort(-VT, axis=1)
def basket(n): M = np.zeros((T, nc), bool); np.put_along_axis(M, od[:, :n], True, axis=1); M &= VT > 0; k = M[:-1] & np.isfinite(r); w = k / np.maximum(k.sum(1, keepdims=True), 1); return (w * r0).sum(1), (w * FU).sum(1)
class Set: pass
A = Set(); A.r, A.W, A.hs, A.FU, A.nT = r0[a0:a1], W[a0:a1 + 1], hs[a0:a1], FU[a0:a1], a1 - a0; A.h = {n: tuple(x[a0:a1] for x in basket(n)) for n in (10, 20, 50)}; A.i, A.c = i0 - a0, ca; A.s = {"news_market": np.nan_to_num(W_["score"][ixr]), "news_jump": np.nan_to_num(s0[ixr])}; A.j = np.abs(np.nan_to_num(jump)); A.v = VT[np.minimum(i0, T - 1), ca] / 1e6; A.fee, A.hfee = 4.5e-4, 5e-4; A.day = dg[a0:a1]; A.ds = ds; A.yr = yr; A.years = (2024, 2025, 2026); A.ok = np.ones(len(ca), bool)
ns = {"__name__": "chk", "__file__": f"{TX}/combo_test.py"}; sys.argv = ["x", E]; src = open(f"{TX}/combo_test.py").read(); exec(src.split('print("== PART 1')[0], ns); G_ = np.load(f"{E}/entry_scores.npz"); yq, useq, pubq, Rq = ns["yr"], ns["use"], ns["pub"], ns["R"]
q = pd.concat([pq.read_table(x, columns=["time", "instrument", "close", "quote_volume"]).to_pandas() for x in sorted(glob.glob(f"{N.RAW}/binance_archive/bars/4h/*.parquet")) if os.path.basename(x) < "2024-02"]); q = q[~q.instrument.str.contains("BUSD|USDC$|_")]; q["asset"] = q.instrument.map({i: asset_of(i, {}) for i in q.instrument.unique()}); q = q.drop_duplicates(["time", "asset"], keep="last"); gr = np.arange(q.time.min(), q.time.max() + H4, H4); CB, QV = (q.pivot(index="time", columns="asset", values=c_).reindex(gr) for c_ in ("close", "quote_volume")); adv7 = QV.rolling(42, min_periods=42).mean() * 6; elb = (adv7 >= 1e6) & CB.notna(); rb = CB.pct_change(fill_method=None).clip(-.9, 3); mb = np.nan_to_num(rb.where(elb.shift(1, fill_value=False)).mean(axis=1).to_numpy()); svb = rb.rolling(180, min_periods=36).std().to_numpy(); d0b, d1b = pd.Timestamp("2021-01-01").value // DAY, pd.Timestamp("2024-01-01").value // DAY; b0_ = int(np.searchsorted(gr, d0b * DAY)); b1_ = len(gr) - 1
Bn = Set(); Bn.r = np.nan_to_num(rb.to_numpy()[b0_ + 1:b1_ + 1]); Bn.W = np.nan_to_num(np.minimum(.01 / svb, 2))[b0_:b1_ + 1]; Bn.nT = b1_ - b0_; Bn.hs = 5.5e-4; Bn.FU = None; Bn.h = {n: (mb[b0_ + 1:b1_ + 1], None) for n in (10, 20, 50)}; Bn.i = np.searchsorted(gr, pubq + 180 * 10**9) - b0_; Bn.c = CB.columns.get_indexer(Rq.asset); Bn.s = {"news_market": np.nan_to_num(G_["joint_T"]), "news_jump": np.nan_to_num(ns["S"]["news"])}; Bn.j = np.abs(ns["jump"]); Bn.ok = useq & (yq <= 2023) & (Bn.c >= 0) & (Bn.i < Bn.nT); k_ = np.clip(Bn.i + b0_, 0, len(gr) - 1); Bn.v = np.nan_to_num(adv7.to_numpy()[k_, Bn.c]) / 1e6; Bn.fee, Bn.hfee = 4.5e-4, 5e-4; Bn.day = (gr[b0_ + 1:b1_ + 1] - 1) // DAY; Bn.ds = np.arange(d0b, d1b); Bn.yr = pd.to_datetime(Bn.ds * DAY).year.to_numpy(); Bn.years = (2021, 2022, 2023)
SETS = {"HL": A, "check": Bn}; ALLH = (10, 20, 50)
def book(X, name, cfg):
    """Daily net for each hedge basket."""
    if name == "news_market": sm, hd, sz, rp, jm, vm = cfg
    else: jm, sm, hd, sz, rp, vm = cfg
    s = np.clip(X.s[name], -3, 3) if name == "news_market" else np.clip(X.s[name], -2, 2); m = X.ok & (np.abs(X.s[name]) >= sm) & (s != 0) & (X.j >= jm) & (X.v >= vm) & (X.i >= 0) & (X.i < X.nT); ix = np.flatnonzero(m); z = s[ix]; z = np.sign(z) if sz == "equal" else z if sz == "linear" else np.sign(z) * z ** 2 / 2; K = hd // 4; nc_ = X.r.shape[1]; cell = ((X.i[ix][:, None] + np.arange(K)) * nc_ + X.c[ix][:, None]); val = np.repeat(z[:, None], K, 1); ok = cell < (X.nT) * nc_; cell, val = cell[ok], val[ok]; n = X.nT * nc_
    if rp == "latest": p = np.zeros(n); p[cell] = val
    else:
        p = np.bincount(cell, val, n)
        if rp == "average": p /= np.maximum(np.bincount(cell, minlength=n), 1)
        else: p = np.clip(p, -3, 3)
    p = p.reshape(X.nT, nc_) * X.W[:X.nT]; net = p.sum(1); g = (p * X.r).sum(1) - ((p * X.FU).sum(1) if X.FU is not None else 0); prev = np.zeros_like(p); prev[1:] = p[:-1] * (1 + X.r[:-1]); g = g - (np.abs(p - prev) * (X.fee + X.hs)).sum(1); out = []
    for b in ALLH: h, hf = X.h[b]; pn = np.r_[0, net[:-1] * (1 + h[:-1])]; v = g - net * h + (net * hf if hf is not None else 0) - X.hfee * np.abs(net - pn); k = X.day - X.ds[0]; w = (k >= 0) & (k < len(X.ds)); out.append(np.bincount(k[w], v[w], len(X.ds)))
    return np.stack(out).astype(np.float32)
def job(a): return book(SETS[a[0]], a[1], a[2])
shp = lambda M: M.mean(-1) / (M.std(-1) + 1e-12) * 365 ** .5; f2 = lambda x: round(float(x), 2); eqt = lambda v, b: round(N.I4.nwt(v / v.std() - b / b.std(), 3), 2); out = {}
if __name__ == "__main__":
    print("data ready", round(time.time() - t0_), "s", flush=True)
    for name, G in (("news_market", GM), ("news_jump", GJ)):
        keys = list(G); inner = list(itertools.product(*[G[k] for k in keys[:-1]])); cfgs = [c + (h,) for c in inner for h in G[keys[-1]]]; RES = {}
        with Pool(5) as pool:
            for st in ("HL", "check"): RES[st] = np.concatenate(pool.map(job, [(st, name, c) for c in inner], chunksize=20)).astype(float)
        cur = CUR[name]; ic = cfgs.index(cur); M, K_ = RES["HL"], RES["check"]; lv = [np.array([G[k].index(c[i]) for c in cfgs]) for i, k in enumerate(keys)]; sr = shp(M); srk = shp(K_); ok = np.isfinite(sr) & (M.std(1) > 0); print(f"\n== {name}: {len(cfgs)} combinations, {round(time.time() - t0_)} s | current {cur}: Sharpe {f2(sr[ic])}, check sample {f2(srk[ic])}")
        print(f"   above zero {f2((sr > 0).mean())}, above current {f2((sr > sr[ic]).mean())} | median {f2(np.median(sr))} | check sample: above zero {f2((srk > 0).mean())}, above current {f2((srk > srk[ic]).mean())} | rank agreement of the two samples {f2(pd.Series(sr).corr(pd.Series(srk), method='spearman'))}"); ME = {}
        def main_eff(v): return tuple(G[k][int(np.argmax([v[lv[i] == l].mean() for l in range(len(G[k]))]))] for i, k in enumerate(keys))
        for i, k in enumerate(keys): ME[k] = {str(x): [f2(sr[lv[i] == l].mean()), f2(srk[lv[i] == l].mean())] for l, x in enumerate(G[k])}; print(f"   {k:28s}", "  ".join(f"{x}: {a:+.2f}/{b:+.2f}" for x, (a, b) in ME[k].items()))
        left, best1, ch = np.zeros(M.shape[1]), np.zeros(M.shape[1]), {}
        for y in A.years: tr = A.yr != y; v = shp(M[:, tr]); c = main_eff(v); b = int(np.argmax(v)); left[~tr] = M[cfgs.index(c)][~tr] / M[cfgs.index(c)][tr].std(); best1[~tr] = M[b][~tr] / M[b][tr].std(); ch[y] = [c, f2(shp(M[cfgs.index(c)][~tr])), f2(shp(M[ic][~tr])), cfgs[b], f2(shp(M[b][~tr]))]; print(f"   {y}: chosen on the others {c} -> {ch[y][1]} (current {ch[y][2]}) | single best elsewhere {cfgs[b]} had {f2(v[b])} -> {ch[y][4]}")
        c_all = main_eff(sr); ia = cfgs.index(c_all); ib = int(np.argmax(sr)); by = lambda S_, X_, i: [f2(shp(S_[i][X_.yr == y])) for y in X_.years]; Zm = M / (M.std(1, keepdims=True) + 1e-12); Df = Zm - Zm[ic]; mu = Df.mean(1); rg = np.random.default_rng(0); nD = M.shape[1]; L = 10; stat = mu.max() * nD ** .5; cnt = 0
        for b in range(1000): st_ = rg.integers(0, nD, nD // L + 1); jx = ((st_[:, None] + np.arange(L)) % nD).ravel()[:nD]; w = np.bincount(jx, minlength=nD) / nD; cnt += ((Df @ w - mu).max() * nD ** .5) >= stat
        p_rc = cnt / 1000; tl = eqt(left, M[ic]); c1, c2, c3 = tl >= 1.65, srk[ia] > srk[ic], p_rc <= .05
        res = {"n": len(cfgs), "current": [cur, f2(sr[ic]), by(M, A, ic), f2(srk[ic])], "chosen on all years": [c_all, f2(sr[ia]), by(M, A, ia), "check", f2(srk[ia]), by(K_, Bn, ia)], "single best": [cfgs[ib], f2(sr[ib]), by(M, A, ib), "check", f2(srk[ib]), by(K_, Bn, ib)], "left-out years": [f2(shp(left)), "current", f2(shp(M[ic])), "paired t", tl], "single best, left-out years": [f2(shp(best1)), "paired t", eqt(best1, M[ic])], "reality check p": p_rc, "best in both samples": [cfgs[int(np.argmax(np.minimum(sr, srk)))], f2(sr[int(np.argmax(np.minimum(sr, srk)))]), f2(srk[int(np.argmax(np.minimum(sr, srk)))])], "main effects (HL / check)": ME, "checks": [bool(c1), bool(c2), bool(c3)], "verdict": "ADOPT" if c1 and c2 and c3 else "KEEP CURRENT"}; out[name] = res | {"by year": {str(k): v for k, v in ch.items()}}
        for k in ("chosen on all years", "single best", "left-out years", "single best, left-out years", "reality check p", "best in both samples", "checks", "verdict"): print(f"   {k}: {res[k]}", flush=True)
        out[name + "_cur"] = M[ic]
    a, b = out.pop("news_market_cur"), out.pop("news_jump_cur"); a, b = a / a.std(), b / b.std(); print("\n== mix of the two current books, share of risk in news_market: Sharpe and years"); mix = {}
    for w in (0, .25, .5, .75, 1): v = w * a + (1 - w) * b; mix[w] = [f2(shp(v)), [f2(shp(v[A.yr == y])) for y in A.years]]; print("  ", w, mix[w])
    out["mix"] = mix; json.dump(out, open(f"{E}/entry/sweep.json", "w"), indent=1, default=str); print("SWEEP DONE", round(time.time() - t0_), "s")
