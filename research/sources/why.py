"""why_protocol.json. Usage: why.py look|fit|book EMBED_DIR"""
import json, os, sys, time
here = os.path.dirname(os.path.abspath(__file__)); TX = f"{here}/../text"; NB = f"{here}/../newsbook"; sys.path[:0] = [TX, NB, here]; MODE, E = sys.argv[1], os.path.expanduser(sys.argv[2]); OUT = os.path.expanduser("~/algopipe-research/text_more/test"); T00 = time.time(); import numpy as np, pandas as pd
H4 = 4 * 3600 * 10**9; DAY = 6 * H4; W0, END = pd.Timestamp("2024-01-01").value, pd.Timestamp("2026-11-25").value


def data():
    R0 = pd.read_parquet(f"{E}/bge_target/rows.parquet"); R1 = pd.read_parquet(f"{OUT}/rows.parquet"); c = np.load(f"{E}/combo_scores.npz"); n0 = len(R0); T = np.r_[-(-(R0["pub"].to_numpy() + 180 * 10**9) // H4) * H4, R1["T"].to_numpy()]
    D = pd.DataFrame({"pub": np.r_[R0["pub"].to_numpy(), R1["pub"].to_numpy()], "T": T, "asset": np.r_[R0.asset.to_numpy().astype(str), R1.asset.to_numpy().astype(str)], "src": np.r_[np.full(n0, "present"), R1.source.to_numpy().astype(str)], "y": np.r_[np.where(c["use"], c["y4"], np.nan), R1.y4.to_numpy()], "vol": np.r_[R0.vol.to_numpy(), R1.vol.to_numpy()], "new": np.arange(n0 + len(R1)) >= n0}); return D, n0


def rankprod(s, D, m):
    """Per coin and close: product of ranks of score and outcome; its mean is the rank correlation."""
    m = m & np.isfinite(s) & np.isfinite(D.y.to_numpy()); q = pd.DataFrame({"s": s[m], "y": D.y[m], "a": D.asset[m], "T": D["T"][m]}).groupby(["a", "T"]).mean(); r = lambda x: (x.rank() - (len(x) + 1) / 2) / x.rank().std(); return r(q.s) * r(q.y)


def stat(p):
    c = p.mean(); e = (p - c).groupby(p.index.get_level_values("T") // DAY).sum(); return round(float(c), 3), round(float(c / (np.sqrt((e ** 2).sum()) / len(p))), 1), len(p)


def look():
    D, n0 = data(); S = np.load(f"{OUT}/scores.npz"); s, cut = S["old"], S["old_cut"]; late = ((D["T"] >= W0) & (D["T"] < END)).to_numpy(); new = D.new.to_numpy(); ret = (D.y * D.vol * 6 ** .5 * 1e4).to_numpy(); hit = np.abs(np.nan_to_num(s)) >= np.nan_to_num(cut, nan=9e9)
    X = np.vstack([np.load(f"{E}/bge_target/e.npy").astype(np.float32), np.load(f"{OUT}/e.npy").astype(np.float32)]); X /= np.linalg.norm(X, axis=1, keepdims=True); pub, a = D["pub"].to_numpy(), D.asset.to_numpy(); rg = np.random.default_rng(0); by = pd.Series(np.arange(len(D))).groupby(a).apply(lambda v: v.to_numpy()[np.argsort(pub[v.to_numpy()])])
    base = []
    for c, ix in by.items():
        if len(ix) > 50: i, j = rg.choice(ix, 40), rg.choice(ix, 40); k = np.abs(pub[i] - pub[j]) > 30 * DAY; base += list((X[i[k]] * X[j[k]]).sum(1))
    thr = float(np.quantile(base, .995)); print("two posts on one coin a month or more apart: median likeness", round(float(np.median(base)), 3), "| 99.5% are below", round(thr, 3))
    cls = np.full(len(D), "", object); near = np.zeros(len(D), int)
    for c, ix in by.items():
        o, w = ix[~new[ix]], ix[new[ix] & late[ix]]
        for i in w:
            k = o[(pub[o] > pub[i] - 2 * DAY) & (pub[o] < pub[i] + 2 * DAY)]; near[i] = ((pub[k] <= pub[i]) & (pub[k] > pub[i] - DAY)).sum(); sim = X[k] @ X[i] if len(k) else np.array([]); e = k[sim >= thr] if len(k) else k; cls[i] = "no present post on the coin in the day before" if near[i] == 0 and not len(e) else "present sources had the story first" if (pub[e] <= pub[i]).any() else "new channel had the story first" if len(e) else "coin in the present news, other story"
    m = new & late; print("\n1 and 2. new posts by what the present sources had")
    for k in pd.Series(cls[m]).value_counts().index: q = m & (cls == k); h = q & hit & np.isfinite(ret); p = np.sign(s[h]) * ret[h]; g = pd.Series(p).groupby(D["T"].to_numpy()[h] // DAY).mean(); print(f"  {k:48s} share {q.sum() / m.sum():.2f} | rank corr {stat(rankprod(s, D, q))} | trades {h.sum()}, {p.mean():+.0f} bps each (t {g.mean() / g.std() * len(g) ** .5:.1f})")
    h = late & ~new & hit & np.isfinite(ret); p = np.sign(s[h]) * ret[h]; g = pd.Series(p).groupby(D["T"].to_numpy()[h] // DAY).mean(); print(f"  {'present posts':48s} rank corr {stat(rankprod(s, D, late & ~new))} | trades {h.sum()}, {p.mean():+.0f} bps each (t {g.mean() / g.std() * len(g) ** .5:.1f})")
    # one post per coin and close: does the second post on a coin at the same close say anything?
    k0 = set(zip(D.asset[late & ~new], D["T"][late & ~new])); k1 = set(zip(D.asset[m], D["T"][m])); t0 = set(zip(D.asset[late & ~new & hit], D["T"][late & ~new & hit])); t1 = set(zip(D.asset[m & hit], D["T"][m & hit])); day = lambda k: {(c, t // DAY) for c, t in k}; print("coin-closes with a post: present", len(k0), "new", len(k1), "both", len(k0 & k1), "| traded: present", len(t0), "new", len(t1), "both", len(t0 & t1), "| traded coin-days: present", len(day(t0)), "new", len(day(t1)), "both", len(day(t0) & day(t1)))
    A = pd.Series(np.clip(s, -3, 3)).where(hit); dd = lambda q: (A * ret)[q].groupby(D["T"].to_numpy()[q] // DAY).mean(); u = pd.concat([dd(late & ~new & hit), dd(m & hit)], axis=1).dropna(); print("coins in the news per year (2024, 25, 26): present", [D.asset[late & ~new & (pd.to_datetime(D["T"]).dt.year == y).to_numpy()].nunique() for y in (2024, 2025, 2026)], "new", [D.asset[m & (pd.to_datetime(D["T"]).dt.year == y).to_numpy()].nunique() for y in (2024, 2025, 2026)]); top = D.asset[m].value_counts(normalize=True); print("share of the new posts on ETH, SOL, XRP, BNB:", round(float(top.reindex(["ETH", "SOL", "XRP", "BNB"]).sum()), 2), "| of the present:", round(float(D.asset[late & ~new].value_counts(normalize=True).reindex(["ETH", "SOL", "XRP", "BNB"]).sum()), 2))
    big = D.asset.isin(["ETH", "SOL", "XRP", "BNB"]).to_numpy(); print("rank corr, those four:", "present", stat(rankprod(s, D, late & ~new & big)), "new", stat(rankprod(s, D, m & big)), "| other coins: present", stat(rankprod(s, D, late & ~new & ~big)), "new", stat(rankprod(s, D, m & ~big))); np.save(f"{OUT}/cls.npy", cls.astype(str)); print("LOOK DONE")


def fits():
    src = open(f"{TX}/combo_prep.py").read().replace("return ((p - m) / s, [np.mean", "globals().__setitem__('PV', (pv - m) / s); return ((p - m) / s, [np.mean"); sys.argv = ["x", E, os.path.expanduser("~/algopipe-research/text/pair")]; exec(src.split("S = {k: np.full(")[0], globals()); torch.set_num_threads(5); H, W0_ = 60 * 60 * 10**9, W0
    Dd, n0 = data(); X_ = np.vstack([X, np.load(f"{OUT}/e.npy").astype(float)]); FA = np.vstack([pd.read_parquet(f"{E}/entry/compact.parquet").to_numpy(float), pd.read_parquet(f"{OUT}/feat.parquet").to_numpy(float)]); yA = Dd.y.to_numpy(); ok = np.isfinite(yA); yA = np.nan_to_num(yA); TA = Dd["T"].to_numpy(); new = Dd.new.to_numpy(); week = TA // (7 * DAY); one = np.ones(len(yA)); f = f"{OUT}/why_scores.npz"; res = dict(np.load(f)) if os.path.exists(f) else {}; late = (TA >= W0_) & (TA < F.END); rg = np.random.default_rng(3); v = scale(X_, np.flatnonzero(~new)) @ rg.standard_normal(768); v = (v - v[~new].mean()) / v[~new].std(); perm = np.arange(len(yA))
    for g in (0, 1): k = np.flatnonzero((new == g)); perm[k] = rg.permutation(k)
    noise = yA.copy(); k = np.flatnonzero(ok); noise[k] = rg.permutation(yA[k]); plant = noise / noise[k].std() + .05 * v
    def wf(nm, pool, y=yA, x=X_, frac=1., draw=0, mode="joint", window=None):
        if nm in res: return
        sc, cut = np.full(len(yA), np.nan), np.full(len(yA), np.nan); keep = np.isin(week, [w for w in np.unique(week) if np.random.default_rng((int(w), draw)).random() < frac]) if frac < 1 else np.ones(len(yA), bool)
        for a0 in range(F.W0, F.END, N.Q):
            tr = np.flatnonzero(ok & pool & keep & (TA + DAY <= a0) & ((TA >= a0 - window) if window else True)); te = np.flatnonzero((TA >= a0) & (TA < min(a0 + N.Q, F.END))); q = np.quantile(TA[tr], .8); A, V_ = tr[TA[tr] + DAY <= q], tr[TA[tr] > q]; Xs = ((x - x[tr].mean(0)) / x[tr].std()).astype(np.float32); Zs = scale(FA, tr).astype(np.float32)
            if mode == "market": Xs = np.zeros_like(Xs)
            if mode == "text": Zs = np.zeros_like(Zs)
            sc[te], _ = fit(Joint, Xs, Zs, y - y[tr].mean(), one, A, V_, tr, te, seeds=3); cut[te] = np.quantile(np.abs(PV), .8)
        res[nm], res[nm + "_cut"] = sc, cut; np.savez(f, **res); extra = f" | corr with the planted effect: present {np.corrcoef(sc[late & ~new], v[late & ~new])[0, 1]:.3f} new {np.corrcoef(sc[late & new], v[late & new])[0, 1]:.3f}" if nm.startswith("plant") else f" | present posts {stat(rankprod(sc, Dd, late & ~new))} new posts {stat(rankprod(sc, Dd, late & new))}"; print(f"{nm:24s} rows at the last refit {len(tr)}{extra} | {time.time() - T00:.0f} s", flush=True)
    old, al = ~new, np.ones(len(yA), bool)
    wf("old", old); wf("all", al); wf("plant old", old, y=plant); wf("plant all", al, y=plant)
    for nm, p in (("old", old), ("all", al)): wf(f"market {nm}", p, mode="market"); wf(f"text {nm}", p, mode="text"); wf(f"shuffled {nm}", p, x=X_[perm])
    for fr in (.25, .5):
        for d in (0, 1): wf(f"old {fr} {d}", old, frac=fr, draw=d); wf(f"all {fr} {d}", al, frac=fr, draw=d)
    wf("new only", new); wf("all 12 months", al, window=365 * DAY); wf("plant all 0.25", al, y=plant, frac=.25)
    # the encoder trained on the first hour's reaction (pair_protocol.json) against the frozen one, same label, same blocks, all posts
    B = [pd.Timestamp(x).value for x in ("2024-01-01", "2024-07-01", "2025-01-01", "2025-07-01", "2026-01-01", "2026-07-01", "2026-11-25")]; rr = np.clip(P.react_rel.to_numpy(float), -6, 6); okr = np.isfinite(rr) & np.isfinite(P.react.to_numpy(float)); fz = np.full(len(rr), np.nan)
    for b0, b1 in zip(B, B[1:]):
        tr = np.flatnonzero(okr & (pub + 2 * H < b0)); te = np.flatnonzero((pub >= b0) & (pub < b1)); q = np.quantile(pub[tr], .85); A, V_ = tr[pub[tr] + 2 * H < q], tr[pub[tr] >= q]; Xs = (X - X[tr].mean(0)) / X[tr].std(); fz[te], _ = fit(Joint, Xs, np.zeros((len(Xs), 2)), np.nan_to_num(rr) - rr[tr].mean(), np.ones(len(rr)), A, V_, tr, te, seeds=3)
    D0 = Dd.iloc[:n0]; tuned = np.nanmean(np.load(f"{O}/bge_react.npy"), axis=1) if False else np.load(f"{O}/bge_react.npy").mean(1); deb = np.load(f"{O}/deb_react.npy").mean(1); m0 = late[:n0] & np.isfinite(tuned) & np.isfinite(fz) & np.isfinite(D0.y.to_numpy()); print("\n6. trained against frozen encoder, all posts 2024-26, label: first hour", int(m0.sum())); R_ = D0.assign(y=np.where(okr, rr, np.nan))
    for lab, Q in (("first hour's reaction", R_), ("traded 24 hours", D0)):
        o = {nm: stat(rankprod(s_, Q, m0)) for nm, s_ in (("frozen", fz), ("bge trained", tuned), ("deberta trained", deb), ("both trained", tuned + deb))}; a_, b_ = rankprod(tuned + deb, Q, m0), rankprod(fz, Q, m0); print("  ", lab, o, "| trained minus frozen", stat(a_ - b_)[:2], flush=True)
    res["frozen_react"] = np.r_[fz, np.full(len(yA) - n0, np.nan)]; np.savez(f, **res)
    print("\npaired, rank corr difference (t):"); g = lambda a_, b_, m: stat((rankprod(res[a_], Dd, m) - rankprod(res[b_], Dd, m)))[:2]
    for a_, b_ in (("all", "old"), ("old", "old 0.25 0"), ("old", "old 0.5 0"), ("all", "all 0.25 0"), ("all", "all 0.5 0"), ("old", "market old"), ("all", "market all"), ("old", "shuffled old"), ("all", "shuffled all"), ("all", "text all"), ("all", "all 12 months")): print(f"  {a_:8s} minus {b_:14s} present posts {g(a_, b_, late & ~new)} new posts {g(a_, b_, late & new)}", flush=True)
    print("FITS DONE")


def books():
    src = open(f"{NB}/early.py").read(); ev = src[src.index("def evaluate():"):src.index("    cw = np.load(")] + "    globals()['KEEP'] = dict(book=book, ix=ix, B0m=B0m, R0=R0); return\n"; g = {"__name__": "early", "__file__": f"{NB}/early.py", "here": NB, "TX": TX, "E": E, "OUT": OUT, "os": os, "sys": sys, "json": json, "time": time}; exec("import numpy as np, pandas as pd\n" + ev, g); g["evaluate"](); k = g["KEEP"]; book, ix, B0m = k["book"], k["ix"], k["B0m"]; col, sh, yr, N = (g[x] for x in ("col", "sh", "yr", "N")); MIN = 60 * 10**9
    D, n0 = data(); S = np.load(f"{OUT}/scores.npz"); Wy = np.load(f"{OUT}/why_scores.npz"); T1 = D["T"].to_numpy(); i1 = np.flatnonzero(D.new.to_numpy() & (T1 >= W0) & (T1 < END) & D.asset.isin(list(col)).to_numpy()); I = np.r_[ix, i1]; c_ = np.array([col[x] for x in D.asset.to_numpy()[I]]); tm = T1[I] // MIN - B0m; new = D.new.to_numpy()[I]; nn = np.full(len(I), np.nan); top = lambda q, nm: np.where(np.abs(np.nan_to_num(q[nm][I])) >= np.nan_to_num(q[nm + "_cut"][I], nan=9e9), np.clip(np.nan_to_num(q[nm][I]), -3, 3), 0); bk = lambda z: book([(c_, z, tm + 1, tm + 1441, nn)])[0]; Y3 = (2024, 2025, 2026); tt = lambda v, b: round(N.I4.nwt(v / v.std() - b / b.std(), 3), 2)
    z = top(S, "old"); A = bk(np.where(new, 0, z)); Nw = bk(np.where(new, z, 0)); B = bk(z); r = float(np.corrcoef(A, Nw)[0, 1]); a, n = sh(A), sh(Nw); best = ((a * a + n * n - 2 * r * a * n) / (1 - r * r)) ** .5; print("1. book on present posts", a, "on new posts", n, "correlation", round(r, 2), "| best mix those three numbers allow", round(best, 2), "| found", sh(B), "| if the new posts were as good and unrelated", round(a * 2 ** .5, 2))
    rg = np.random.default_rng(0); bl = 10; L = len(A); dif = []
    for _ in range(4000): q = (rg.integers(0, L, L // bl + 1)[:, None] + np.arange(bl)).ravel()[:L] % L; dif.append(B[q].mean() / B[q].std() - A[q].mean() / A[q].std())
    se = float(np.std(dif)) * 365 ** .5; print("9. gain in Sharpe", round(sh(B) - a, 2), "+-", round(se, 2), "| smallest gain visible at t 1.65:", round(1.65 * se, 2))
    show = lambda l, v: print(f"  {l:66s} Sharpe {sh(v)} {[sh(v[yr == y]) for y in Y3]} t against present {tt(v, A) if v is not A else '-'}", flush=True); run = {}                 # 8: is a present trade open on the coin when the new one starts?
    for c, t_ in zip(c_[(~new) & (z != 0)], tm[(~new) & (z != 0)]): run.setdefault(c, []).append(t_)
    busy = np.array([any(t_ - 1440 < u <= t_ for u in run.get(c, [])) for c, t_ in zip(c_, tm)]); print("8. dilution"); show("present posts", A); show("both", B); show("new posts only on coins without a running present trade", bk(np.where(new & busy, 0, z))); show("new posts only on coins with one", bk(np.where(new & ~busy, 0, z))); print("  new trades on a coin with a running present trade:", round(float(busy[new & (z != 0)].mean()), 2))
    cl = np.load(f"{OUT}/cls.npy")[I]
    for q in ("no present post on the coin in the day before", "new channel had the story first", "present sources had the story first", "coin in the present news, other story"): show("plus new posts: " + q, bk(np.where(new & (cl != q), 0, z)))
    print("5. what the parts earn (3 seeds): present posts | both")
    for nm in ("old", "all", "market old", "market all", "text old", "text all", "shuffled old", "shuffled all", "new only", "all 12 months"): zz = top(Wy, nm); u, w = bk(np.where(new, 0, zz)), bk(zz); print(f"  {nm:16s} {sh(u):5.2f} {[sh(u[yr == y]) for y in Y3]} | {sh(w):5.2f} {[sh(w[yr == y]) for y in Y3]}", flush=True)
    print("BOOK DONE")


{"look": look, "fit": fits, "book": books}[MODE]()
