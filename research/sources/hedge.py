"""hedge_protocol.json: the same news trades with other hedges. Usage: hedge.py EMBED_DIR"""
import ast, os, sys
here = os.path.dirname(os.path.abspath(__file__)); E_ = sys.argv[1]; src = open(f"{here}/why.py").read(); gsrc = open(f"{here}/general.py").read(); sys.argv = ["x", "none", E_]; h_ = repr(f"{here}/why.py"); exec(src[:src.index("def look():")].replace("os.path.abspath(__file__)", h_)); BET = [np.ones((7000, 1500))]
a_ = 'Wy = np.load(f"{OUT}/why_scores.npz")'; b_ = 'NEW = ("confidence", "product", "experts", "trees")'; raw = ast.literal_eval("'''" + gsrc[gsrc.index("extra = '''") + 11:gsrc.index("'''\nif MODE_")] + "'''"); cutl = '    print("the rule running in paper: choosing", sh(A[c1]), "checking", sh(A[c2]))\n'; e_ = 'src.index("    cw = np.load(")]'; g_ = '"time": time}'; nbs = open(f"{NB}/early.py").read(); w_ = "ev_d.append(np.diff(np.r_[0, p]))"; k_ = "dict(book=book, ix=ix"; assert src.count(a_) == 1 and raw.count(b_) == 1 and raw.count(cutl) == 1 and nbs.count(w_) == 1
body = src[src.index("def books():"):src.index("    rg = np.random.default_rng(0); bl = 10")].replace("os.path.abspath(__file__)", h_).replace(a_, 'Wy = {"base": np.load(f"{OUT}/strong.npz")["both"]}'); assert body.count(e_) == 1 and body.count(g_) == 1
body = body.replace(e_, e_ + '.replace("ev_d.append(np.diff(np.r_[0, p]))", "ev_d.append(np.diff(np.r_[0, p * BET[0][bar, c]]))").replace("Nn = np.cumsum(dn);", "Nn = np.cumsum(dn); BET[1:] = [G_, Nn];")').replace(g_, '"time": time, "BET": BET}').replace(k_, "dict(HP=HP, HM=HM, hf=hf, hsg=hsg, C=C, book=book, ix=ix")
extra = raw[:raw.index(cutl) + len(cutl)].replace(b_, "NEW = ()") + '''
    s = Wy["base"]; C, HP = np.asarray(k["C"], float), k["HP"]; NB_, nc = C.shape; mk = np.r_[0, HP[:-1, 240]]; r = np.full((NB_, nc), np.nan); r[1:] = np.clip(C[1:] / C[:-1] - 1, -.5, .5); w = lambda q: pd.DataFrame(q).rolling(180, min_periods=90)
    M = np.where(np.isfinite(r), mk[:, None], np.nan); mr, mm = w(r).mean().to_numpy(), w(M).mean().to_numpy(); be = (w(r * M).mean().to_numpy() - mr * mm) / (w(M * M).mean().to_numpy() - mm * mm); be = np.clip(np.where(np.isfinite(be), be, 1), 0, 2); one = np.ones((NB_, nc)); gold = [col[x] for x in ("PAXG", "XAUT") if x in col]; og = one.copy(); og[:, gold] = 0
    assert np.allclose(np.nan_to_num(be[2000]), np.nan_to_num(np.clip([(lambda a, b: np.cov(a, b)[0, 1] / np.var(b, ddof=1) if len(a) >= 90 else 1)(r[1821:2001, c][np.isfinite(r[1821:2001, c])], mk[1821:2001][np.isfinite(r[1821:2001, c])]) for c in range(nc)], 0, 2)), atol=1e-6)
    fall = lambda v: round(float((np.maximum.accumulate(np.cumsum(v)) - np.cumsum(v)).max()) * 100, 1); c = cuts(s, .9); z0 = np.where(np.abs(np.nan_to_num(s[I])) >= c[I], np.clip(np.nan_to_num(s[I]), -3, 3), 0); bar = np.clip(tm // 240, 0, NB_ - 2); b_ = be[bar, c_]; t_ = z0 != 0; print("trades", int(t_.sum()), "short", round(float((z0[t_] < 0).mean()), 2), "| beta 10/50/90%", np.quantile(b_[t_], [.1, .5, .9]).round(2), "| beta of", {x: round(float(np.median(be[-2000:, col[x]])), 2) for x in ("BTC", "ETH", "SOL", "DOGE", "PAXG") if x in col}, "| gold trades", int(np.isin(c_[t_], gold).sum()))
    BET[0] = one; mday = None; res = {}
    dm = pd.Series(HP[:, 240]).groupby(np.arange(NB_) // 6).sum()
    for nm, B_ in (("base", one), ("none", 0 * one), ("half", .5 * one), ("beta", be), ("gold none", og)):
        BET[0] = B_; v = res[nm] = .12 * bk(z0); g_ = .12 * bk(np.where(np.isin(c_, gold), z0, 0)); print(f"  {nm:10s} Sharpe {sh(v[c1]):5.2f} | {sh(v[c2]):5.2f} | {sh(v):5.2f} {[sh(v[yr == y]) for y in Y3]} | {v.mean() * 36500:5.1f} % a year, vol {v.std() * 365 ** .5 * 100:4.1f} | worst fall {fall(v):5.1f} worst day {v.min() * 100:5.1f} | t against base, checking {tt(v[c2], res['base'][c2]) if nm != 'base' else '-'} | gold trades alone: {g_.sum() * 100:+.1f} % in all, worst day {g_.min() * 100:.1f}", flush=True)
    lg = res["none"] - res["base"]; print("what the hedge leg itself cost or earned, % a year:", round(-lg.mean() * 36500, 1), "by year", [round(-lg[yr == y].mean() * 36500, 1) for y in Y3], "| correlation of base and none", round(float(np.corrcoef(res["none"], res["base"])[0, 1]), 2)); print("HEDGE DONE")
    # look, not judged: where the hedge leg's money comes from
    BET[0] = one; bk(z0); G0, N0 = BET[1], BET[2]; Nb = .12 * N0[np.maximum(np.searchsorted(G0, np.arange(NB_) * 240, side="right") - 1, 0)] * (np.arange(NB_) * 240 >= G0[0]); HP, hf, HM, hsg = k["HP"], k["hf"], k["HM"], k["hsg"]; mid, gi, FU, el = (g[x] for x in ("mid", "gi", "FU", "el")); HP0, hf0 = HP.copy(), hf.copy(); on = np.arange(NB_) * 240 >= G0[0]; yrs = on.sum() / 2190; R = HP0[:, 240]
    print(f"net news position on average {Nb[on].mean():+.3f}, absolute {np.abs(Nb[on]).mean():.3f} | basket {R[on].sum() / yrs * 100:+.0f} % a year, funding it pays {hf0[on].sum() / yrs * 100:+.0f} | hedge = drift {-Nb[on].mean() * R[on].sum() / yrs * 100:+.1f} + timing {-((Nb - Nb[on].mean()) * R)[on].sum() / yrs * 100:+.1f} % a year")
    turn, cst = np.zeros(NB_), np.zeros(NB_); prev = np.zeros(nc)
    for t in range(NB_ - 1):
        w1 = HM[t] / max(HM[t].sum(), 1); d_ = np.abs(w1 - prev); turn[t] = d_.sum(); cst[t] = (d_ * (4.5e-4 + np.nan_to_num(hsg[t], nan=.0025))).sum(); q = w1 * (1 + np.nan_to_num(C[t + 1] / C[t] - 1)); prev = q / max(q.sum(), 1e-9)
    ex = (np.abs(Nb) * cst)[on].sum() / yrs * 100; print(f"keeping the basket equal and up to date: turnover {turn[on].mean() * 100:.0f} % of it every 4 hours, cost left out of the backtest {ex:.1f} % a year")
    dd_ = (np.arange(NB_) * 240 // 1440) + 0; costd = pd.Series(np.abs(Nb) * cst).groupby(dd_).sum()
    ALT = {"BTC only": np.eye(nc, dtype=bool)[col["BTC"]][None].repeat(NB_, 0), "BTC and ETH": (np.eye(nc, dtype=bool)[col["BTC"]] | np.eye(nc, dtype=bool)[col["ETH"]])[None].repeat(NB_, 0), "all liquid coins": np.asarray(el, bool)}
    od5 = np.zeros_like(HM)
    for nm, K in ALT.items():
        for t in range(NB_ - 1):
            m = np.flatnonzero(K[t]); m = m[np.isfinite(C[t, m]) & np.isfinite(C[t + 1, m])]
            if len(m): q = np.array(mid[gi[t]:gi[t] + 241, m], float) / C[t, m]; q[0] = 1; q[240] = C[t + 1, m] / C[t, m]; HP[t] = np.nanmean(pd.DataFrame(q).ffill().to_numpy(), axis=1) - 1; hf[t] = FU[t, m].mean()
            else: HP[t] = 0; hf[t] = 0
        v = .12 * bk(z0); print(f"  hedge with {nm:17s} Sharpe {sh(v[c1]):5.2f} | {sh(v[c2]):5.2f} | {sh(v):5.2f} {[sh(v[yr == y]) for y in Y3]} | {v.mean() * 36500:5.1f} % a year, vol {v.std() * 365 ** .5 * 100:4.1f}, worst fall {fall(v)} | that basket {HP[on, 240].sum() / yrs * 100:+.0f} % a year", flush=True)
    HP[:] = HP0; hf[:] = hf0; lp = .12 * bk(np.where(z0 > 0, z0, 0)); sp_ = .12 * bk(np.where(z0 < 0, z0, 0)); print("longs alone", round(lp.mean() * 36500, 1), "shorts alone", round(sp_.mean() * 36500, 1), "% a year"); print("LOOK DONE")
'''
exec(body + extra); books()
