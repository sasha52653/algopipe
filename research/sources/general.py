"""general_protocol.json. Usage: general.py fit|book EMBED_DIR"""
import os, sys, time as _t
here = os.path.dirname(os.path.abspath(__file__)); MODE_, E_ = sys.argv[1:3]; src = open(f"{here}/why.py").read(); sys.argv = ["x", "none", E_]; h_ = repr(f"{here}/why.py"); exec(src[:src.index("def look():")].replace("os.path.abspath(__file__)", h_))


def quiet():
    """No load on the server around a 4-hour close: the paper and live books decide then."""
    while (lambda g: (g.tm_hour % 4 == 3 and g.tm_min >= 48) or (g.tm_hour % 4 == 0 and g.tm_min < 20))(_t.gmtime()): _t.sleep(20)


def fits():
    s0 = open(f"{TX}/combo_prep.py").read(); sys.argv = ["x", E, os.path.expanduser("~/algopipe-research/text/pair")]; exec(s0.split("S = {k: np.full(")[0], globals()); torch.set_num_threads(5); L, FN = torch.nn, torch.nn.functional; D_, n0 = data(); bad = np.load(f"{OUT}/strong.npz")["bad"]; X_ = np.vstack([X, np.load(f"{OUT}/e.npy").astype(float)]).astype(np.float32); FA = np.vstack([pd.read_parquet(f"{E}/entry/compact.parquet").to_numpy(float), pd.read_parquet(f"{OUT}/feat.parquet").to_numpy(float)]); y = np.nan_to_num(D_.y.to_numpy()); ok = np.isfinite(D_.y.to_numpy()) & ~bad; TA = D_["T"].to_numpy(); new = D_.new.to_numpy(); late = (TA >= W0) & (TA < END) & ~bad; f = f"{OUT}/general.npz"; res = dict(np.load(f)) if os.path.exists(f) else {}
    class Net(L.Module):
        def __init__(s, nx, nz, kind):
            super().__init__(); q = lambda k: L.Sequential(L.Dropout(.3), L.Linear(k, 24), L.GELU(), L.Dropout(.3)); s.k = kind; s.a, s.b = q(nz), q(nx); w = 72 if kind == "product" else 48; s.h = L.Sequential(L.Linear(w, 24), L.GELU(), L.Dropout(.3), L.Linear(24, 2 if kind == "confidence" else 1)) if kind != "experts" else None
            if kind == "experts": s.g = L.Linear(48, 8); s.e = L.Sequential(L.Linear(48, 24), L.GELU(), L.Dropout(.3), L.Linear(24, 8))
        def forward(s, x, z):
            a, b = s.a(z), s.b(x); c = torch.cat([a, b, a * b], 1) if s.k == "product" else torch.cat([a, b], 1)
            return (torch.softmax(s.g(c), 1) * s.e(c)).sum(1, keepdim=True) if s.k == "experts" else s.h(c)
    def loss(kind, o, t):
        if kind != "confidence": return (o[:, 0] - t) ** 2
        v = torch.clamp(o[:, 1], -3, 3); return .5 * (v + (o[:, 0] - t) ** 2 * torch.exp(-v))
    score = lambda kind, o: o[:, 0] * torch.exp(-.5 * torch.clamp(o[:, 1], -3, 3)) if kind == "confidence" else o[:, 0]
    def fit_net(kind, x, z, t, A, V_, tr, te):
        x, z, t = (torch.tensor(np.asarray(q, np.float32)) for q in (x, z, t)); pv, pt = [], []
        def go(ix, ep, sd, val=None):
            torch.manual_seed(sd); m = Net(x.shape[1], z.shape[1], kind); o = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=.05); G = torch.Generator().manual_seed(sd); ix = torch.tensor(ix); H = []
            for _ in range(ep):
                quiet(); m.train(); q = ix[torch.randperm(len(ix), generator=G)]
                for k in range(0, len(q), 256): i = q[k:k + 256]; o.zero_grad(); loss(kind, m(x[i], z[i]), t[i]).mean().backward(); o.step()
                if val is not None:
                    m.eval()
                    with torch.no_grad(): p = m(x[val], z[val]); H.append((float(loss(kind, p, t[val]).mean()), score(kind, p).numpy()))
            return m, H
        for sd in range(100, 105):
            _, H = go(A, 12, sd, V_); e = int(np.argmin([l for l, _ in H])); pv.append(H[e][1]); m, _ = go(tr, e + 1, sd); m.eval()
            with torch.no_grad(): pt.append(score(kind, m(x[te], z[te])).numpy())
        pv, p = np.mean(pv, 0), np.mean(pt, 0); return (p - pv.mean()) / (pv.std() + 1e-9)
    for nm in ("trees", "experts", "product", "confidence"):
        if nm in res: continue
        sc = np.full(len(y), np.nan)
        for a0 in range(F.W0, F.END, N.Q):
            quiet(); tr = np.flatnonzero(ok & (TA + DAY <= a0)); te = np.flatnonzero((TA >= a0) & (TA < min(a0 + N.Q, F.END))); q = np.quantile(TA[tr], .8); A, V_ = tr[TA[tr] + DAY <= q], tr[TA[tr] > q]; mu = y[tr].mean(); Zs = scale(FA, tr).astype(np.float32)
            if nm == "trees":
                m0 = X_[tr].mean(0); W = np.linalg.eigh(np.cov((X_[tr] - m0).T))[1][:, ::-1][:, :32]; M = np.c_[FA, (X_ - m0) @ W].astype(np.float32); pr = {"objective": "l2", "learning_rate": .02, "num_leaves": 31, "min_child_samples": 50, "feature_fraction": .4, "bagging_fraction": .7, "bagging_freq": 1, "lambda_l2": 20, "verbose": -1, "num_threads": 5}; pv, p = [], []
                for sd in range(3): g = N.lgb.train(pr | {"seed": sd}, N.lgb.Dataset(M[A], y[A]), 400, valid_sets=[N.lgb.Dataset(M[V_], y[V_])], callbacks=[N.lgb.early_stopping(50, verbose=False)]); pv.append(g.predict(M[V_])); p.append(N.lgb.train(pr | {"seed": sd}, N.lgb.Dataset(M[tr], y[tr]), max(g.best_iteration, 20)).predict(M[te]))
                pv, p = np.mean(pv, 0), np.mean(p, 0); sc[te] = (p - pv.mean()) / (pv.std() + 1e-9)
            else: sc[te] = fit_net(nm, ((X_ - X_[tr].mean(0)) / X_[tr].std()).astype(np.float32), Zs, y - mu, A, V_, tr, te)
        sc[bad] = np.nan; res[nm] = sc; np.savez(f, **res); print(f"{nm:10s} present posts {stat(rankprod(sc, D_, late & ~new))} new posts {stat(rankprod(sc, D_, late & new))} | {time.time() - T00:.0f} s", flush=True)
    print("FIT DONE")


body = src[src.index("def books():"):src.index("    rg = np.random.default_rng(0); bl = 10")].replace("os.path.abspath(__file__)", h_).replace('Wy = np.load(f"{OUT}/why_scores.npz")', 'Wy = dict(np.load(f"{OUT}/general.npz")); Wy["base"] = np.load(f"{OUT}/strong.npz")["both"]; Wy["price only"] = np.load(f"{OUT}/strong.npz")["market"]')
extra = '''
    R1 = pd.read_parquet(f"{OUT}/rows.parquet", columns=["raw"]); P0_ = pd.read_parquet(os.path.expanduser("~/algopipe-research/text/pair/pairs.parquet"), columns=["text"]).text.to_numpy(); kr = pd.Series(np.r_[P0_, R1.raw.to_numpy()].astype(str)).str.lower().str.contains("upbit|bithumb").to_numpy(); T_ = D["T"].to_numpy(); late = (T_ >= W0) & (T_ < END); NEW = ("confidence", "product", "experts", "trees"); u = {k: (Wy[k] - np.nanmean(Wy[k][late])) / np.nanstd(Wy[k][late]) for k in NEW + ("base",)}; Wy["average"] = np.mean([u[k] for k in u], 0); days = pd.to_datetime(np.asarray(g["ds"]) * DAY); c1 = (days >= "2024-04-01") & (days < "2025-07-01"); c2 = days >= "2025-07-01"; V = {}
    def cuts(s, q):
        c = np.full(len(s), np.inf)
        for a0 in range(int(pd.Timestamp("2024-04-01").value), END, 30 * DAY):
            p = (T_ < a0) & (T_ >= a0 - 360 * DAY) & np.isfinite(s) & late; te = (T_ >= a0) & (T_ < a0 + 30 * DAY)
            if p.sum() > 500: c[te] = np.quantile(np.abs(s[p]), q)
        return c
    print("the rule running in paper: choosing", sh(A[c1]), "checking", sh(A[c2]))
    for q in (.9, .8, .95):
        print(f"\\nstrongest {100 - q * 100:.0f}%: Sharpe choosing | checking | whole, by year | without Korean listings: choosing | checking")
        for nm in ("base", "price only") + NEW + ("average",):
            s = Wy[nm]; c = cuts(s, q); z = np.where(np.abs(np.nan_to_num(s[I])) >= c[I], np.clip(np.nan_to_num(s[I]), -3, 3), 0); V[q, nm] = v = bk(z); w = bk(np.where(kr[I], 0, z)); print(f"  {nm:11s} {sh(v[c1]):5.2f} | {sh(v[c2]):5.2f} | {sh(v):5.2f} {[sh(v[yr == y]) for y in Y3]} | {sh(w[c1]):5.2f} | {sh(w[c2]):5.2f} | {(z != 0).sum()} trades | t against base, checking {tt(v[c2], V[q, 'base'][c2]) if nm != 'base' else '-'}, against the paper rule {tt(v[c2], A[c2])}", flush=True)
    best = max(NEW + ("average",), key=lambda k: sh(V[.9, k][c1])); t = tt(V[.9, best][c2], V[.9, "base"][c2]); print("\\nchosen on the first period:", best, "| in the second", sh(V[.9, best][c2]), "against base", sh(V[.9, "base"][c2]), "t", t); print("BETTER" if t >= 1.65 and sh(V[.9, best][c2]) > sh(V[.9, "base"][c2]) else "NOT BETTER: base stays"); np.savez(f"{OUT}/general_books.npz", A=A, **{f"{q}|{k}": v for (q, k), v in V.items()}); print("BOOK DONE")
'''
if MODE_ == "book": quiet(); exec(body + extra); books()
else: fits()
