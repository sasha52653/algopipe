"""The general net once more with the coins ending in B (bfix.py): walk-forward scores and the book. Usage: bfit.py fit|book EMBED_DIR"""
import os, sys
here = os.path.dirname(os.path.abspath(__file__)); MODE_, E_ = sys.argv[1:3]; src = open(f"{here}/why.py").read(); sys.argv = ["x", "none", E_]; h_ = repr(f"{here}/why.py"); exec(src[:src.index("def look():")].replace("os.path.abspath(__file__)", h_)); OB = f"{OUT}_b"; _data = data


def data():
    D, n0 = _data(); B = pd.read_parquet(f"{OB}/rows.parquet"); return pd.concat([D, pd.DataFrame({"pub": B["pub"].to_numpy(), "T": B["T"].to_numpy(), "asset": B.asset.astype(str), "src": B.source.astype(str), "y": B.y4.to_numpy(), "vol": B.vol.to_numpy(), "new": True})], ignore_index=True), n0


def fits():
    s0 = open(f"{TX}/combo_prep.py").read().replace("for sd in range(seeds):", "for sd in range(100, 100 + seeds):"); sys.argv = ["x", E, os.path.expanduser("~/algopipe-research/text/pair")]; exec(s0.split("S = {k: np.full(")[0], globals()); torch.set_num_threads(5); D_, n0 = data(); nb = len(pd.read_parquet(f"{OB}/rows.parquet", columns=["pub"])); bad = np.r_[np.load(f"{OUT}/strong.npz")["bad"], np.zeros(nb, bool)]; X_ = np.vstack([X, np.load(f"{OUT}/e.npy").astype(float), np.load(f"{OB}/e.npy").astype(float)]).astype(np.float32); c = pd.read_parquet(f"{E}/entry/compact.parquet"); FA = np.vstack([c.to_numpy(float), pd.read_parquet(f"{OUT}/feat.parquet")[list(c.columns)].to_numpy(float), pd.read_parquet(f"{OB}/feat.parquet")[list(c.columns)].to_numpy(float)]); y = np.nan_to_num(D_.y.to_numpy()); ok = np.isfinite(D_.y.to_numpy()) & ~bad; TA = D_["T"].to_numpy(); assert len(X_) == len(FA) == len(y) == len(bad); res = {"bad": bad}; late = (TA >= W0) & (TA < END) & ~bad; isb = np.arange(len(y)) >= len(y) - nb
    for nm in ("both", "market"):
        sc = np.full(len(y), np.nan)
        for a0 in range(F.W0, F.END, N.Q):
            while (lambda g: (g.tm_hour % 4 == 3 and g.tm_min >= 48) or (g.tm_hour % 4 == 0 and g.tm_min < 20))(time.gmtime()): time.sleep(20)
            tr = np.flatnonzero(ok & (TA + DAY <= a0)); te = np.flatnonzero((TA >= a0) & (TA < min(a0 + N.Q, F.END))); q = np.quantile(TA[tr], .8); A, V_ = tr[TA[tr] + DAY <= q], tr[TA[tr] > q]; Xs = np.zeros((len(y), 2), np.float32) if nm == "market" else ((X_ - X_[tr].mean(0)) / X_[tr].std()).astype(np.float32); sc[te], _ = fit(Joint, Xs, scale(FA, tr).astype(np.float32), y - y[tr].mean(), np.ones(len(y)), A, V_, tr, te, seeds=5)
        sc[bad] = np.nan; res[nm] = sc; np.savez(f"{OB}/strong_b.npz", **res); print(f"{nm:8s} rows {len(tr)} | earlier rows {stat(rankprod(sc, D_, late & ~isb))} coins ending in B {stat(rankprod(sc, D_, late & isb))} | {time.time() - T00:.0f} s", flush=True)
    print("FIT DONE")


body = src[src.index("def books():"):src.index("    rg = np.random.default_rng(0); bl = 10")].replace("os.path.abspath(__file__)", h_).replace("S = np.load(f\"{OUT}/scores.npz\")", "S = {k: np.r_[v, np.full(len(data()[0]) - len(v), np.nan)] for k, v in np.load(f\"{OUT}/scores.npz\").items()}").replace('Wy = np.load(f"{OUT}/why_scores.npz")', 'Wy = dict(np.load(f"{OB}/strong_b.npz")); st_ = np.load(f"{OUT}/strong.npz"); nb = len(Wy["both"]) - len(st_["both"]); Wy["before the fix"] = np.r_[st_["both"], np.full(nb, np.nan)]')
extra = '''
    T_ = D["T"].to_numpy(); late = (T_ >= W0) & (T_ < END); isb = np.arange(len(D)) >= len(D) - nb; ds = g["ds"]; days = pd.to_datetime(np.asarray(ds) * DAY); c2 = days >= "2025-07-01"; V = {}
    def cuts(s, q):
        c = np.full(len(s), np.inf)
        for a0 in range(int(pd.Timestamp("2024-04-01").value), END, 30 * DAY):
            p = (T_ < a0) & (T_ >= a0 - 360 * DAY) & np.isfinite(s) & late; te = (T_ >= a0) & (T_ < a0 + 30 * DAY)
            if p.sum() > 500: c[te] = np.quantile(np.abs(s[p]), q)
        return c
    print("rows of coins ending in B on Hyperliquid:", int(isb[I].sum()))
    for q in (.9, .8, .95):
        for nm in ("before the fix", "both", "market"): s = Wy[nm]; c = cuts(s, q); z = np.where(np.abs(np.nan_to_num(s[I])) >= c[I], np.clip(np.nan_to_num(s[I]), -3, 3), 0); V[q, nm] = v = bk(z); print(f"  strongest {100 - q * 100:.0f}% {nm:15s} {(z != 0).sum()} trades ({int((z[isb[I]] != 0).sum())} in coins ending in B), Sharpe {sh(v)} {[sh(v[yr == y]) for y in Y3]}, since July 2025 {sh(v[c2])}, t {round(N.I4.nwt(v, 3), 2)}", flush=True)
    b, m = V[.9, "both"], V[.9, "market"]; o = {"sharpe": sh(b), "t": round(N.I4.nwt(b, 3), 2), "years": [sh(b[yr == y]) for y in Y3], "since July 2025": sh(b[c2]), "without best 5 days": sh(np.where(np.isin(np.arange(len(b)), np.argsort(b)[-5:]), 0, b)), "return a year %": round(float(b.mean() * 36500 * .12), 1), "volatility a year %": round(float(b.std() * 1910.5 * .12), 1), "worst fall %": round(float((np.cumsum(b) - np.maximum.accumulate(np.cumsum(b))).min() * 12), 1), "market data alone": sh(m), "text against market alone, t": tt(b, m)}; print(json.dumps(o)); json.dump(o, open(f"{OB}/benchmark.json", "w"), indent=1); print("BOOK DONE")
'''
if MODE_ == "book": exec(body + extra); books()
else: fits()
