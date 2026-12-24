"""The strongest scores only: what are they, and does the text matter there? A look (cuts from the scores of the year before). Usage: tail.py EMBED_DIR"""
import os, sys
here = os.path.dirname(os.path.abspath(__file__)); src = open(f"{here}/why.py").read(); E_ = sys.argv[1]; sys.argv = ["x", "none", E_]; h_ = repr(f"{here}/why.py"); exec(src[:src.index("def look():")].replace("os.path.abspath(__file__)", h_)); body = src[src.index("def books():"):src.index("    rg = np.random.default_rng(0); bl = 10")].replace("os.path.abspath(__file__)", h_)
extra = '''
    R1 = pd.read_parquet(f"{OUT}/rows.parquet"); raw = np.r_[np.full(n0, "", object), R1.raw.to_numpy()]; P0_ = pd.read_parquet(os.path.expanduser("~/algopipe-research/text/pair/pairs.parquet"), columns=["text"]).text.to_numpy(); txt = np.r_[P0_, R1.raw.to_numpy()].astype(str); low = pd.Series(txt).str.lower(); lst = low.str.contains(r"\\blist(?:s|ed|ing)?\\b|delist|new trading pair|launchpool|will add").to_numpy(); kr = low.str.contains("upbit|bithumb").to_numpy(); ret = (D.y * D.vol * 6 ** .5 * 1e4).to_numpy(); T_ = D["T"].to_numpy(); late = (T_ >= W0) & (T_ < END); hl = D.asset.isin(list(col)).to_numpy()
    def cuts(s, q):
        c = np.full(len(s), np.inf)
        for a0 in range(int(pd.Timestamp("2024-04-01").value), END, 30 * DAY):
            p = (T_ < a0) & (T_ >= a0 - 360 * DAY) & np.isfinite(s) & late; te = (T_ >= a0) & (T_ < a0 + 30 * DAY)
            if p.sum() > 500: c[te] = np.quantile(np.abs(s[p]), q)
        return c
    print("\\ntrades by how strong the score must be: number, bps each before costs (t), share that is listing news | book at Hyperliquid quotes: Sharpe, by year")
    for nm in ("all", "market all", "shuffled all", "old", "market old", "text all"):
        s = Wy[nm]
        for q in (.8, .9, .95, .98, .99):
            c = cuts(s, q); h = (np.abs(np.nan_to_num(s)) >= c) & np.isfinite(ret); p = np.sign(s[h]) * ret[h]; g = pd.Series(p).groupby(T_[h] // DAY).mean(); o = h & ~lst; po = np.sign(s[o]) * ret[o]; go = pd.Series(po).groupby(T_[o] // DAY).mean(); z = np.where(np.abs(np.nan_to_num(s[I])) >= c[I], np.clip(np.nan_to_num(s[I]), -3, 3), 0); v = bk(z); print(f"  {nm:13s} top {100 - q * 100:4.0f}%: {h.sum():5d} trades {p.mean():+5.0f} (t {g.mean() / g.std() * len(g) ** .5:4.1f}), listing {lst[h].mean():.2f}, Korean {(kr & lst)[h].mean():.2f} | other news {o.sum()} {po.mean():+.0f} (t {go.mean() / go.std() * len(go) ** .5:.1f}) | book {(z != 0).sum()} trades, Sharpe {sh(v)} {[sh(v[yr == y]) for y in Y3]}", flush=True)
    s = Wy["all"]; c = cuts(s, .99); h = np.flatnonzero((np.abs(np.nan_to_num(s)) >= c) & ~lst & np.isfinite(ret)); print("examples of the strongest scores that are not listings:"); rg = np.random.default_rng(4)
    for i in rg.choice(h, min(12, len(h)), replace=False): print("  ", pd.Timestamp(T_[i]).date(), D.asset[i], D.src[i][:12], "|", txt[i][:110].replace("\\n", " "), "| score", round(float(s[i]), 1), "then", round(float(ret[i])), "bps")
    print("TAIL DONE")
'''
exec(body + extra); books()
