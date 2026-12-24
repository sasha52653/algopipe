"""After the sweep of exit_combo.py: why the reality check says 0, how wide the plateau around the chosen rules is, and the chosen rules at Hyperliquid quotes with delays. Usage: exit_combo2.py check|final EMBED_DIR"""
import os, sys; here = os.path.dirname(os.path.abspath(__file__)); MODE2, E_ = sys.argv[1:3]; s = open(f"{here}/exit_combo.py").read().split('if __name__ == "__main__":')[0]; sys.argv = ["x", "none", E_]; exec(compile(s, "exit_combo.py", "exec"), globals()); hr = np.arange(HMAX + 1)[None, :]


def setup(nm):
    b = Book_(nm); base = b.book(np.ones((len(b.z), HMAX)), 24); sc = np.ones(b.ND)
    for Y in YR: sc[b.yd == Y] = base[b.yd == Y].std()
    return b, base, sc, np.isin(b.yd, YR)


def line(b, base, sc, m, w, H):
    v, B = b.book(w, H) / sc, base / sc; return {"Sharpe": round(sharpe(v[m]), 2), "21-23": round(sharpe(v[b.yd <= 2023][b.yd[b.yd <= 2023] >= 2021]), 2), "24-26": round(sharpe(v[b.yd >= 2024]), 2), "t": round(nwt((v / v[m].std() - B / B[m].std())[m]), 2), "years better": sum(sharpe(v[b.yd == Y]) > sharpe(B[b.yd == Y]) for Y in YR), "hours": round(float(w[:, :H].sum(1).mean()), 1)}


def check():
    for nm in ("market", "jump"):
        b, base, sc, m = setup(nm); B = base / sc; D = (B / B[m].std())[m]; print(f"\n== news_{nm}: base", line(b, base, sc, m, np.ones((len(b.z), HMAX)), 24)); lab, X = [], []
        for kind, g, name, H, w in rules(b): v = b.book(w, H) / sc; lab.append(name); X.append((v / v[m].std())[m] - D)
        X = np.array(X); ok_ = X.std(1) > 1e-9; print('  rules that never act differently from the base, left out:', int((~ok_).sum())); X, lab = X[ok_], [l for l, k in zip(lab, ok_) if k]; L = X.shape[1]; mu, st = X.mean(1), X.std(1) / L ** .5; ts_ = mu / st; nw = np.array([nwt(x) for x in X]); o = np.argsort(-ts_)[:5]; print("  largest plain t:", [(lab[i], round(float(ts_[i]), 2), "NW", round(float(nw[i]), 2)) for i in o]); bk_ = 20; nb = L // bk_; Xc = X - mu[:, None]; blk = Xc[:, :nb * bk_].reshape(len(X), nb, bk_).sum(2); rg = np.random.default_rng(0); sd = (blk ** 2).sum(1) ** .5; tb = X[:, :nb * bk_].reshape(len(X), nb, bk_).sum(2).sum(1) / sd; mx = []
        for _ in range(1000): e = rg.choice([-1., 1.], nb); q = blk * e; mx.append(((q.sum(1)) / sd).max())
        mx = np.array(mx); print("  signs of 20-day blocks flipped at random, 1000 times: best rule's t", round(float(tb.max()), 2), lab[int(tb.argmax())], "| typical best by luck", round(float(np.median(mx)), 2), "95%", round(float(np.quantile(mx, .95)), 2), "| p", round(float((mx >= tb.max()).mean()), 3), flush=True)
        n = b.num; u = b.u
        if nm == "market":
            print("  around the chosen rule: flow over k hours against by z, and (down a or up c), limit H")
            for H in (24, 36, 48, 60, 72): w = b.hold((n["flow12"] < -.5) & ((u <= -.5) | (u >= 1)), H); print(f"    limit {H}h (24/48/72 books)", line(b, base, sc, m, np.c_[w, np.zeros((len(w), HMAX - w.shape[1]))], 24 if H == 24 else 48 if H <= 48 else 72))
            for z in (0, -.25, -.5, -.75, -1, -1.5): print(f"    flow12 z < {z}", line(b, base, sc, m, b.hold((n["flow12"] < z) & ((u <= -.5) | (u >= 1)), 48), 48))
            for a in (.25, .5, .75, 1, 1.5): print(f"    down {a} or up 1", line(b, base, sc, m, b.hold((n["flow12"] < -.5) & ((u <= -a) | (u >= 1)), 48), 48))
            for c in (.5, .75, 1, 1.5, 2): print(f"    down 0.5 or up {c}", line(b, base, sc, m, b.hold((n["flow12"] < -.5) & ((u <= -.5) | (u >= c)), 48), 48))
            for lb, x in (("only when losing 0.5", u <= -.5), ("only when winning 1", u >= 1), ("without the flow condition", None)): print(f"    {lb}", line(b, base, sc, m, b.hold(((n["flow12"] < -.5) & x) if x is not None else ((u <= -.5) | (u >= 1)), 48), 48))
            for g in SG: print(f"    {g} in place of flow12", line(b, base, sc, m, b.hold(b.S[g] & ((u <= -.5) | (u >= 1)), 48), 48))
        else:
            print("  around the chosen rule: past 24h until the share g of the news move is given back, limit H"); sb = n["since_before"]
            for H in (48, 72): print(f"    plain hold {H}h", line(b, base, sc, m, np.ones((len(b.z), HMAX)), H))
            for H in (36, 48, 60, 72): w = b.hold((hr >= 24) & (sb < 0), H); print(f"    giveback, limit {H}h", line(b, base, sc, m, np.c_[w, np.zeros((len(w), HMAX - w.shape[1]))], 48 if H <= 48 else 72))
            for a in (12, 18, 24, 30, 36): print(f"    giveback counted from {a}h, 72h", line(b, base, sc, m, b.hold((hr >= a) & (sb < 0), 72), 72))
            for q in (-1, -.5, -.25, 0, .25, .5, 1): print(f"    price since before the post under {q} units, 72h", line(b, base, sc, m, b.hold((hr >= 24) & (sb < q), 72), 72))
            for g in SG: print(f"    past 24h until {g}, 72h", line(b, base, sc, m, b.hold((hr >= 24) & b.S[g], 72), 72))
    print("CHECK DONE")


def final():
    RU = {"market": [("24h", 24, lambda b: np.zeros_like(b.u, bool)), ("flow12 and (down 0.5 or up 1), 48h", 48, lambda b: b.S["flow12"] & ((b.u <= -.5) | (b.u >= 1))), ("flow12 and (down 1 or up 1), 48h", 48, lambda b: b.S["flow12"] & ((b.u <= -1) | (b.u >= 1))), ("hold 48h", 48, lambda b: np.zeros_like(b.u, bool))], "jump": [("24h", 24, lambda b: np.zeros_like(b.u, bool)), ("past 24h until giveback, 72h", 72, lambda b: (hr >= 24) & b.S["giveback"]), ("giveback and break12 from 4h, 72h", 72, lambda b: b.S["giveback"] & b.S["break12"] & (hr >= 4)), ("hold 72h", 72, lambda b: np.zeros_like(b.u, bool))]}
    s = open(f"{here}/exit_model.py").read(); k = "    # check sample: Binance 2021-23"; assert s.count(k) == 1; s = s.split(k)[0] + "    globals()['CTX'] = dict(book=book, ix=ix, Tm=Tm, ca=ca_, zM=zM, zJ=zJ, sh=sh, yr=yr, nwt=N.I4.nwt, T=T); return\n\n\n{'eval': evaluate}['eval']()\n"; sys.argv = ["exit_model.py", "eval", E]; g = {"__name__": "__main__", "__file__": f"{here}/exit_model.py"}; exec(compile(s, "exit_model.py", "exec"), g); X = g["CTX"]; at = {r: i for i, r in enumerate(X["ix"])}; T_ = X["T"]
    for nm, zk in (("market", "zM"), ("jump", "zJ")):
        b = Book_(nm); z, Tm, ca = X[zk], X["Tm"], X["ca"]; pos = np.array([at.get(r, -1) for r in b.row]); print(f"\n== news_{nm} at Hyperliquid quotes, 2024-26, funding and all costs"); base = None
        for lab, H, f in RU[nm]:
            w = b.hold(f(b), H); xh = np.where((w < 1).any(1), (w < 1).argmax(1), H); ex = np.full(len(z), 24); li = np.full(len(z), 24); q = pos >= 0; ex[pos[q]], li[pos[q]] = xh[q], H; t = np.flatnonzero((z != 0) & (Tm // 240 + 19 < T_)); known = np.isin(t, pos[q]).mean()
            for dl in (1, 5, 30) if lab != "24h" else (1,):
                e = Tm[t] + 60 * ex[t] + np.where(ex[t] < li[t], dl, 1); end = Tm[t] + 60 * li[t] + 1; nn = np.full(len(t), np.nan); v = X["book"]([(ca[t], z[t], Tm[t] + 1, e, nn), (ca[t], np.full(len(t), 1e-9), e, end, nn)])[0]
                if base is None: base = v
                print(f"  {lab:38s} filled {dl:2d} min after the hour: Sharpe {X['sh'](v)} years {[X['sh'](v[X['yr'] == Y]) for Y in (2024, 2025, 2026)]} paired t {X['nwt'](v / v.std() - base / base.std(), 3) if v is not base else 0:.2f} | return a year at its size {v.mean() * 365 * 100:.0f}, vol {v.std() * 365 ** .5 * 100:.0f} | trades found {known:.2f}", flush=True)
    print("FINAL DONE")


def pool():
    """The left-out-year streams of exit_combo.py's sweep for both strategies, alone and mixed at equal risk (reported, not judged)."""
    st = {}
    for nm in ("market", "jump"):
        b, base, sc, m = setup(nm); V, lab = [], []
        for kind, g, name, H, w in rules(b): V.append(b.book(w, H) / sc); lab.append(name)
        V = np.array(V); left = np.zeros(b.ND)
        for Y in YR: tr = m & (b.yd != Y); left[b.yd == Y] = V[int(np.argmax(V[:, tr].mean(1) / V[:, tr].std(1)))][b.yd == Y]
        fam = np.zeros(b.ND)                                              # a choice that leans less on luck: the average of the 20 best rules of the other years
        for Y in YR: tr = m & (b.yd != Y); o = np.argsort(-(V[:, tr].mean(1) / V[:, tr].std(1)))[:20]; fam[b.yd == Y] = V[o].mean(0)[b.yd == Y]
        B = base / sc; st[nm] = [x[m] / x[m].std() for x in (B, left, fam)]; yd = b.yd[m]; e = lambda x, y: round(nwt(x / x.std() - y / y.std()), 2); print(f"news_{nm}: base {sharpe(st[nm][0]):.2f} | best rule of the other years {sharpe(st[nm][1]):.2f} (t {e(st[nm][1], st[nm][0])}) | average of the 20 best of the other years {sharpe(st[nm][2]):.2f} (t {e(st[nm][2], st[nm][0])}), by year", {Y: (round(sharpe(st[nm][2][yd == Y]), 2), round(sharpe(st[nm][0][yd == Y]), 2)) for Y in YR}, flush=True)
    M = [st["market"][i] + st["jump"][i] for i in range(3)]; print("both strategies at equal risk: base", round(sharpe(M[0]), 2), "| best rule", round(sharpe(M[1]), 2), "t", e(M[1], M[0]), "| 20 best", round(sharpe(M[2]), 2), "t", e(M[2], M[0]), "| by year", {Y: tuple(round(sharpe(x[yd == Y]), 2) for x in M) for Y in YR}); print("POOL DONE")


{"check": check, "final": final, "pool": pool}[MODE2]()
