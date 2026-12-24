"""tune24_protocol.json: the trained text model against the present general net. Usage: tune24_eval.py SCORES_DIR EMBED_DIR"""
import glob, os, sys
here = os.path.dirname(os.path.abspath(__file__)); SD, E_ = os.path.expanduser(sys.argv[1]), sys.argv[2]; src = open(f"{here}/why.py").read(); sys.argv = ["x", "none", E_]; h_ = repr(f"{here}/why.py"); exec(src[:src.index("def look():")].replace("os.path.abspath(__file__)", h_))
load = lambda k: np.stack([np.load(f) for f in sorted(glob.glob(f"{SD}/{k}_1*.npy"))]); SC = {k: load(k) for k in ("control", "tuned")}; print({k: v.shape for k, v in SC.items()}); st_ = np.load(f"{OUT}/strong.npz"); BAD = st_["bad"]
body = src[src.index("def books():"):src.index("    rg = np.random.default_rng(0); bl = 10")].replace("os.path.abspath(__file__)", h_).replace('Wy = np.load(f"{OUT}/why_scores.npz")', 'Wy = {k: np.where(BAD, np.nan, v.mean(0)) for k, v in SC.items()} | {"present": st_["both"], "price only": st_["market"]}')
extra = '''
    R1 = pd.read_parquet(f"{OUT}/rows.parquet", columns=["raw"]); P0_ = pd.read_parquet(os.path.expanduser("~/algopipe-research/text/pair/pairs.parquet"), columns=["text"]).text.to_numpy(); kr = pd.Series(np.r_[P0_, R1.raw.to_numpy()].astype(str)).str.lower().str.contains("upbit|bithumb").to_numpy(); T_ = D["T"].to_numpy(); late = (T_ >= W0) & (T_ < END); nw = D.new.to_numpy(); zz = lambda v: (v - np.nanmean(v[late])) / np.nanstd(v[late]); Wy["tuned + present"] = zz(Wy["tuned"]) + zz(Wy["present"]); V = {}; M = ("present", "control", "tuned", "tuned + present", "price only"); print("seeds agree (correlation of two seeds):", {k: round(float(np.corrcoef(v[0][late & np.isfinite(v[0])], v[1][late & np.isfinite(v[0])])[0, 1]), 2) for k, v in SC.items() if len(v) > 1})
    for nm in M: print(f"  {nm:16s} rank corr: present posts {stat(rankprod(Wy[nm], D, late & ~nw & ~BAD))} new posts {stat(rankprod(Wy[nm], D, late & nw & ~BAD))} | paired against present, all {stat(rankprod(Wy[nm], D, late & ~BAD) - rankprod(Wy['present'], D, late & ~BAD))[:2] if nm != 'present' else '-'}", flush=True)
    def cuts(s, q):
        c = np.full(len(s), np.inf)
        for a0 in range(int(pd.Timestamp("2024-04-01").value), END, 30 * DAY):
            p = (T_ < a0) & (T_ >= a0 - 360 * DAY) & np.isfinite(s) & late; te = (T_ >= a0) & (T_ < a0 + 30 * DAY)
            if p.sum() > 500: c[te] = np.quantile(np.abs(s[p]), q)
        return c
    for q in (.9, .8, .95):
        print(f"\\nstrongest {100 - q * 100:.0f}%")
        for nm in M:
            s = Wy[nm]; c = cuts(s, q); z = np.where(np.abs(np.nan_to_num(s[I])) >= c[I], np.clip(np.nan_to_num(s[I]), -3, 3), 0); V[q, nm] = v = bk(z); w = bk(np.where(kr[I], 0, z)); b = V[q, "present"]; print(f"  {nm:16s} {(z != 0).sum()} trades, Sharpe {sh(v)} {[sh(v[yr == y]) for y in Y3]} | without Korean listings {sh(w)} | against present: t {tt(v, b) if nm != 'present' else '-'}, years better {sum(sh(v[yr == y]) > sh(b[yr == y]) for y in Y3)}, corr {np.corrcoef(v, b)[0, 1]:.2f}", flush=True)
    v, b = V[.9, "tuned"], V[.9, "present"]; print("\\n" + ("BETTER" if tt(v, b) >= 1.65 and sum(sh(v[yr == y]) > sh(b[yr == y]) for y in Y3) >= 2 else "NOT BETTER")); print("EVAL DONE")
'''
exec(body + extra); books()
