"""risk_rule_protocol.json. The book function holds a coin at score x volatility scale; the book itself is 0.12 of that (first run forgot it: caps and the stop were 8 times too tight). Usage: risk_rule.py EMBED_DIR"""
import ast, os, sys
here = os.path.dirname(os.path.abspath(__file__)); E_ = sys.argv[1]; src = open(f"{here}/why.py").read(); gsrc = open(f"{here}/general.py").read(); sys.argv = ["x", "none", E_]; h_ = repr(f"{here}/why.py"); exec(src[:src.index("def look():")].replace("os.path.abspath(__file__)", h_)); CAPC = [9.]
a_ = 'Wy = np.load(f"{OUT}/why_scores.npz")'; b_ = 'NEW = ("confidence", "product", "experts", "trees")'; raw = ast.literal_eval("'''" + gsrc[gsrc.index("extra = '''") + 11:gsrc.index("'''\nif MODE_")] + "'''"); cutl = '    print("the rule running in paper: choosing", sh(A[c1]), "checking", sh(A[c2]))\n'; e_ = 'src.index("    cw = np.load(")]'; g_ = '"time": time}'; nbs = open(f"{NB}/early.py").read(); w_ = "* W[bar, c];"; assert src.count(a_) == 1 and raw.count(b_) == 1 and raw.count(cutl) == 1 and nbs.count(w_) == 1
body = src[src.index("def books():"):src.index("    rg = np.random.default_rng(0); bl = 10")].replace("os.path.abspath(__file__)", h_).replace(a_, 'Wy = {"base": np.load(f"{OUT}/strong.npz")["both"]}'); assert body.count(e_) == 1 and body.count(g_) == 1
body = body.replace(e_, e_ + '.replace("* W[bar, c];", "* W[bar, c]; p = np.clip(p, -CAPC[0], CAPC[0]);")').replace(g_, '"time": time, "CAPC": CAPC}')
extra = raw[:raw.index(cutl) + len(cutl)].replace(b_, "NEW = ()") + '''
    s = Wy["base"]; eth = D.asset.to_numpy()[I] == "ETH"
    def stop(v, lim=.08, off=7):
        o = v.copy(); cum = peak = 0.; k = 0
        while k < len(o):
            cum += o[k]; peak = max(peak, cum)
            if peak - cum >= lim: o[k + 1:k + 1 + off] = 0; k += off; peak = cum
            k += 1
        return o
    fall = lambda v: round(float((np.maximum.accumulate(np.cumsum(v)) - np.cumsum(v)).max()) * 100, 1)
    RULES = (("base", 9., 1., 1., 0), ("cap 0.30", .30, 1., 1., 0), ("cap 0.15", .15, 1., 1., 0), ("stop 8%", 9., 1., 1., 1), ("longs half", 9., .5, 1., 0), ("shorts only", 9., 0., 1., 0), ("shorts half", 9., 1., .5, 0), ("cap 0.15, longs half", .15, .5, 1., 0))
    for q in (.9, .8, .95):
        c = cuts(s, q); z0 = np.where(np.abs(np.nan_to_num(s[I])) >= c[I], np.clip(np.nan_to_num(s[I]), -3, 3), 0); print(f"\\nstrongest {100 - q * 100:.0f}%: Sharpe choosing | checking | whole, by year | % a year | worst fall % | worst day % | without Korean listings: choosing | checking | without ETH, whole")
        for nm, cap, wl, ws, st in RULES:
            CAPC[0] = cap / .12; z = z0 * np.where(z0 > 0, wl, ws); f = stop if st else (lambda v: v); V[q, nm] = v = f(.12 * bk(z)); u_ = f(.12 * bk(np.where(kr[I], 0, z))); e2 = f(.12 * bk(np.where(eth, 0, z))); print(f"  {nm:21s} {sh(v[c1]):5.2f} | {sh(v[c2]):5.2f} | {sh(v):5.2f} {[sh(v[yr == y]) for y in Y3]} | {v.mean() * 36500:5.1f} | {fall(v):5.1f} | {v.min() * 100:5.1f} | {sh(u_[c1]):5.2f} | {sh(u_[c2]):5.2f} | {sh(e2):5.2f} | t against base, checking {tt(v[c2], V[q, 'base'][c2]) if nm != 'base' else '-'}", flush=True)
        CAPC[0] = 9.
    best = max(("longs half", "shorts only"), key=lambda k: sh(V[.9, k][c1])); t = tt(V[.9, best][c2], V[.9, "base"][c2]); print("\\n3. chosen on the first period:", best, "| in the second", sh(V[.9, best][c2]), "against base", sh(V[.9, "base"][c2]), "t", t, "->", "BETTER" if t >= 1.65 and sh(V[.9, best][c2]) > sh(V[.9, "base"][c2]) else "NOT BETTER")
    for k in ("cap 0.30", "cap 0.15", "stop 8%"): print("2.", k, "->", "KEEP" if sh(V[.9, k][c2]) >= sh(V[.9, "base"][c2]) - .1 and fall(V[.9, k]) < fall(V[.9, "base"]) else "NO")
    print("RISK DONE")
'''
exec(body + extra); books()
