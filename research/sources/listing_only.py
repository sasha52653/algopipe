"""strong_protocol.json, a look afterwards: listing news alone, by exchange. Usage: listing_only.py book EMBED_DIR"""
import os, sys
here = os.path.dirname(os.path.abspath(__file__)); MODE_, E_ = sys.argv[1:3]; src = open(f"{here}/why.py").read(); sys.argv = ["x", "none", E_]; h_ = repr(f"{here}/why.py"); exec(src[:src.index("def look():")].replace("os.path.abspath(__file__)", h_))


def fits():
    s0 = open(f"{TX}/combo_prep.py").read().replace("return ((p - m) / s, [np.mean", "globals().__setitem__('PV', (pv - m) / s); return ((p - m) / s, [np.mean").replace("for sd in range(seeds):", "for sd in range(100, 100 + seeds):"); assert "range(100, 100" in s0; sys.argv = ["x", E, os.path.expanduser("~/algopipe-research/text/pair")]; exec(s0.split("S = {k: np.full(")[0], globals()); torch.set_num_threads(5); D_, n0 = data(); bad = D_.asset.isin(list(hip - main - {"ANT", "BOT"})).to_numpy() & (D_["pub"] >= pd.Timestamp("2025-06-01").value).to_numpy(); new = D_.new.to_numpy(); print("stock rows", int(bad.sum()), "of the new", int((bad & new).sum()), D_.src[bad & new].value_counts().to_dict(), "| largest", D_.asset[bad & new].value_counts().head(8).to_dict(), flush=True); X_ = np.vstack([X, np.load(f"{OUT}/e.npy").astype(float)]).astype(np.float32); FA = np.vstack([pd.read_parquet(f"{E}/entry/compact.parquet").to_numpy(float), pd.read_parquet(f"{OUT}/feat.parquet").to_numpy(float)]); y = np.nan_to_num(D_.y.to_numpy()); ok = np.isfinite(D_.y.to_numpy()) & ~bad; TA = D_["T"].to_numpy(); res = {"bad": bad}
    for nm in ("both", "market", "shuffle 1", "shuffle 2", "shuffle 3"):
        x = X_
        if nm.startswith("sh"):
            perm = np.arange(len(y)); rg = np.random.default_rng(100 + int(nm[-1]))
            for g in (0, 1): k = np.flatnonzero((new == g) & ~bad); perm[k] = rg.permutation(k)
            x = X_[perm]
        sc = np.full(len(y), np.nan); cut = sc.copy()
        for a0 in range(F.W0, F.END, N.Q):
            tr = np.flatnonzero(ok & (TA + DAY <= a0)); te = np.flatnonzero((TA >= a0) & (TA < min(a0 + N.Q, F.END))); q = np.quantile(TA[tr], .8); A, V_ = tr[TA[tr] + DAY <= q], tr[TA[tr] > q]; Xs = np.zeros((len(y), 768), np.float32) if nm == "market" else ((x - x[tr].mean(0)) / x[tr].std()).astype(np.float32); sc[te], _ = fit(Joint, Xs, scale(FA, tr).astype(np.float32), y - y[tr].mean(), np.ones(len(y)), A, V_, tr, te, seeds=5); cut[te] = np.quantile(np.abs(PV), .8)
        sc[bad] = np.nan; res[nm], res[nm + "_cut"] = sc, cut; np.savez(f"{OUT}/strong.npz", **res); late = (TA >= W0) & (TA < END) & ~bad; print(f"{nm:10s} present posts {stat(rankprod(sc, D_, late & ~new))} new posts {stat(rankprod(sc, D_, late & new))} | {time.time() - T00:.0f} s", flush=True)
    print("FIT DONE")


body = src[src.index("def books():"):src.index("    rg = np.random.default_rng(0); bl = 10")].replace("os.path.abspath(__file__)", h_).replace('Wy = np.load(f"{OUT}/why_scores.npz")', 'Wy = dict(np.load(f"{OUT}/strong.npz"))')
extra = '''
    R1 = pd.read_parquet(f"{OUT}/rows.parquet"); P0_ = pd.read_parquet(os.path.expanduser("~/algopipe-research/text/pair/pairs.parquet"), columns=["text"]).text.to_numpy(); low = pd.Series(np.r_[P0_, R1.raw.to_numpy()].astype(str)).str.lower(); has = lambda w: low.str.contains(w).to_numpy(); lst = has(r"\\blist(?:s|ed|ing)?\\b|delist|new trading pair|launchpool|will add"); end = lst & has(r"delist|remov|cease|terminat|end of trading|monitoring"); ret = (D.y * D.vol * 6 ** .5 * 1e4).to_numpy(); T_ = D["T"].to_numpy(); late = (T_ >= W0) & (T_ < END)
    def cuts(s, q):
        c = np.full(len(s), np.inf)
        for a0 in range(int(pd.Timestamp("2024-04-01").value), END, 30 * DAY):
            p = (T_ < a0) & (T_ >= a0 - 360 * DAY) & np.isfinite(s) & late; te = (T_ >= a0) & (T_ < a0 + 30 * DAY)
            if p.sum() > 500: c[te] = np.quantile(np.abs(s[p]), q)
        return c
    G = {"all listing news": lst, "Upbit": lst & has("upbit"), "Bithumb": lst & has("bithumb") & ~has("upbit"), "Coinbase or Robinhood": lst & has("coinbase|robinhood"), "Binance": lst & has("binance") & ~has("upbit|bithumb|coinbase|robinhood"), "Bybit, OKX and others": lst & ~has("upbit|bithumb|coinbase|robinhood|binance"), "end of trading": end, "listing news without Upbit": lst & ~has("upbit"), "listing news without Upbit and Bithumb": lst & ~has("upbit|bithumb")}
    for q in (.8, .9):
        for nm in ("both", "market"):
            print(f"\\nstrongest {100 - q * 100:.0f}%, {nm}"); c = cuts(Wy[nm], q)
            for g_, m in G.items():
                s = np.where(m, Wy[nm], np.nan); h = (np.abs(np.nan_to_num(s)) >= c) & np.isfinite(ret); p = np.sign(s[h]) * ret[h]; g = pd.Series(p).groupby(T_[h] // DAY).mean(); z = np.where(np.abs(np.nan_to_num(s[I])) >= c[I], np.clip(np.nan_to_num(s[I]), -3, 3), 0); v = bk(z) if (z != 0).sum() > 20 else None; print(f"  {g_:40s} {h.sum():5d} trades, short {np.mean(s[h] < 0):.2f}, {p.mean():+5.0f} bps (t {g.mean() / g.std() * len(g) ** .5:4.1f}), wins {np.mean(p > 0):.2f} | book {(z != 0).sum()} trades" + (f", Sharpe {sh(v)} {[sh(v[yr == y]) for y in Y3]}" if v is not None else ""), flush=True)
    print("LISTING DONE")
'''
if MODE_ == "book": exec(body + extra); books()
else: fits()
