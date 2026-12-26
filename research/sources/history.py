"""history_protocol.json. Usage: history.py fit|book EMBED_DIR"""
import ast, os, sys, time as _t
here = os.path.dirname(os.path.abspath(__file__)); MODE_, E_ = sys.argv[1:3]; src = open(f"{here}/why.py").read(); gsrc = open(f"{here}/general.py").read(); sys.argv = ["x", "none", E_]; h_ = repr(f"{here}/why.py"); exec(src[:src.index("def look():")].replace("os.path.abspath(__file__)", h_)); NEW_ = ("novel", "mean3", "decay", "slots3")


def quiet():
    while (lambda g: (g.tm_hour % 4 == 3 and g.tm_min >= 48) or (g.tm_hour % 4 == 0 and g.tm_min < 20))(_t.gmtime()): _t.sleep(20)


def earlier(pub, asset, Xn):
    """For every row: the last 3 earlier posts of its coin within 7 days (row numbers, -1 if none), their ages, and four numbers about the coin's recent news."""
    n = len(pub); P = np.full((n, 3), -1); AG = np.zeros((n, 3), np.float32); S4 = np.zeros((n, 4), np.float32); S4[:, 1] = np.log1p(168.); Hd = np.zeros((n, Xn.shape[1]), np.float32); HR = 3600 * 10**9
    for _, ix in pd.Series(np.arange(n)).groupby(asset):
        ix = ix.to_numpy(); ix = ix[np.argsort(pub[ix], kind="stable")]; pp = pub[ix]; S = np.zeros(Xn.shape[1]); W = 0.; tS = None; k = 0
        while k < len(ix):
            j = k
            while j < len(ix) and pp[j] == pp[k]: j += 1
            m, p = ix[k:j], pp[k]
            if k:
                lo = np.searchsorted(pp[:k], p - 7 * DAY); last = ix[max(lo, k - 3):k][::-1]; P[m, :len(last)] = last; AG[m, :len(last)] = np.log1p((p - pub[last]) / HR); f = .5 ** ((p - tS) / DAY)
                S4[m, 0] = np.log1p(k - lo); S4[m, 1] = np.log1p(min((p - pp[k - 1]) / HR, 168.)); S4[m, 2] = Xn[m] @ Xn[ix[k - 1]]; S4[m, 3] = np.log1p(W * f); Hd[m] = S / W; S, W = S * f, W * f
            S = S + Xn[m].sum(0); W += len(m); tS = p; k = j
    return P, AG, S4, Hd


def fits():
    s0 = open(f"{TX}/combo_prep.py").read(); sys.argv = ["x", E, os.path.expanduser("~/algopipe-research/text/pair")]; exec(s0.split("S = {k: np.full(")[0], globals()); torch.set_num_threads(5); L = torch.nn; D_, n0 = data(); bad = np.load(f"{OUT}/strong.npz")["bad"]; X_ = np.vstack([X, np.load(f"{OUT}/e.npy").astype(float)]).astype(np.float32); FA = np.vstack([pd.read_parquet(f"{E}/entry/compact.parquet").to_numpy(float), pd.read_parquet(f"{OUT}/feat.parquet").to_numpy(float)]); y = np.nan_to_num(D_.y.to_numpy()); ok = np.isfinite(D_.y.to_numpy()) & ~bad; TA = D_["T"].to_numpy(); new = D_.new.to_numpy(); late = (TA >= W0) & (TA < END) & ~bad; f = f"{OUT}/history.npz"; res = dict(np.load(f)) if os.path.exists(f) else {}
    P, AG, S4, Hd = earlier(D_.pub.to_numpy(), D_.asset.to_numpy(), X_ / np.linalg.norm(X_, axis=1, keepdims=True)); has = P[:, 0] >= 0; FA2 = np.c_[FA, S4]; print("rows", len(y), "with an earlier post in 7 days", round(float(has[late].mean()), 3), "with three", round(float((P[late, 2] >= 0).mean()), 3), "| alike to the previous: median", round(float(np.median(S4[late & has, 2])), 3), "| hours since the previous: median", round(float(np.median(np.expm1(S4[late & has, 1]))), 1), flush=True)
    Pt, At, Mk = torch.tensor(P).clamp(min=0), torch.tensor(AG), torch.tensor((P >= 0).astype(np.float32))
    class Net(L.Module):
        def __init__(s, nx, nz, kind):
            super().__init__(); q = lambda k: L.Sequential(L.Dropout(.3), L.Linear(k, 24), L.GELU(), L.Dropout(.3)); s.k = kind; s.a, s.b = q(nz), q(nx); s.c = q(nz) if kind in ("mean3", "decay") else None; s.g = L.Linear(1, 1) if kind == "slots3" else None; s.h = L.Sequential(L.Linear(48 if kind == "novel" else 72, 24), L.GELU(), L.Dropout(.3), L.Linear(24, 1))
        def forward(s, i, x, z, hd):
            a, b = s.a(z[i]), s.b(x[i])
            if s.k == "novel": return s.h(torch.cat([a, b], 1))[:, 0]
            mk = Mk[i]; d = mk.sum(1, keepdim=True).clamp(min=1)
            if s.k == "decay": c = s.c(hd[i])
            elif s.k == "mean3": c = s.c((z[Pt[i]] * mk[..., None]).sum(1) / d)
            else: c = (s.a(z[Pt[i]].reshape(-1, z.shape[1])).reshape(len(i), 3, 24) * (torch.sigmoid(s.g(At[i][..., None]))[..., 0] * mk)[..., None]).sum(1) / d
            return s.h(torch.cat([a, b, c], 1))[:, 0]
    def fit_net(kind, x, z, hd, t, A, V_, tr, te):
        x, z, hd, t = (torch.tensor(np.asarray(q, np.float32)) for q in (x, z, hd, t)); pv, pt = [], []; V_, te = torch.tensor(V_), torch.tensor(te)
        def ev(m, ix):
            with torch.no_grad(): return torch.cat([m(ix[k:k + 4000], x, z, hd) for k in range(0, len(ix), 4000)])
        def go(ix, ep, sd, val=None):
            torch.manual_seed(sd); m = Net(x.shape[1], z.shape[1], kind); o = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=.05); G = torch.Generator().manual_seed(sd); ix = torch.tensor(ix); H = []
            for _ in range(ep):
                quiet(); m.train(); q = ix[torch.randperm(len(ix), generator=G)]
                for k in range(0, len(q), 256): i = q[k:k + 256]; o.zero_grad(); ((m(i, x, z, hd) - t[i]) ** 2).mean().backward(); o.step()
                if val is not None: m.eval(); p = ev(m, val); H.append((float(((p - t[val]) ** 2).mean()), p.numpy()))
            return m, H
        for sd in range(100, 105):
            _, H = go(A, 12, sd, V_); e = int(np.argmin([l for l, _ in H])); pv.append(H[e][1]); m, _ = go(tr, e + 1, sd); m.eval(); pt.append(ev(m, te).numpy())
        pv, p = np.mean(pv, 0), np.mean(pt, 0); return (p - pv.mean()) / (pv.std() + 1e-9)
    for nm in NEW_:
        if nm in res: continue
        sc = np.full(len(y), np.nan)
        for a0 in range(F.W0, F.END, N.Q):
            quiet(); tr = np.flatnonzero(ok & (TA + DAY <= a0)); te = np.flatnonzero((TA >= a0) & (TA < min(a0 + N.Q, F.END))); q = np.quantile(TA[tr], .8); A, V_ = tr[TA[tr] + DAY <= q], tr[TA[tr] > q]; mu, sd_ = X_[tr].mean(0), X_[tr].std()
            sc[te] = fit_net(nm, scale(FA2, tr).astype(np.float32), ((X_ - mu) / sd_).astype(np.float32), np.where(has[:, None], (Hd - mu) / sd_, 0).astype(np.float32) if nm == "decay" else np.zeros((1, 1), np.float32), y - y[tr].mean(), A, V_, tr, te)
        sc[bad] = np.nan; res[nm] = sc; np.savez(f, **res); print(f"{nm:8s} present posts {stat(rankprod(sc, D_, late & ~new))} new posts {stat(rankprod(sc, D_, late & new))} | with earlier posts {stat(rankprod(sc, D_, late & has))} without {stat(rankprod(sc, D_, late & ~has))} | {time.time() - T00:.0f} s", flush=True)
    b = np.load(f"{OUT}/strong.npz")["both"]; print(f"base     present posts {stat(rankprod(b, D_, late & ~new))} new posts {stat(rankprod(b, D_, late & new))} | with earlier posts {stat(rankprod(b, D_, late & has))} without {stat(rankprod(b, D_, late & ~has))}"); print("FIT DONE")


a_ = 'Wy = np.load(f"{OUT}/why_scores.npz")'; b_ = 'NEW = ("confidence", "product", "experts", "trees")'; raw = gsrc[gsrc.index("extra = \'\'\'") + 11:gsrc.index("\'\'\'\nif MODE_")]; assert src.count(a_) == 1 and raw.count(b_) == 1 and raw.count("general_books.npz") == 1
body = src[src.index("def books():"):src.index("    rg = np.random.default_rng(0); bl = 10")].replace("os.path.abspath(__file__)", h_).replace(a_, 'Wy = dict(np.load(f"{OUT}/history.npz")); Wy["base"] = np.load(f"{OUT}/strong.npz")["both"]; Wy["price only"] = np.load(f"{OUT}/strong.npz")["market"]')
extra = ast.literal_eval("'''" + raw + "'''").replace(b_, f"NEW = {NEW_!r}").replace("general_books.npz", "history_books.npz")
if MODE_ == "book": quiet(); exec(body + extra); books()
else: fits()
