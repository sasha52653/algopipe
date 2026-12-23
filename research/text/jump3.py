"""Follow-up to jump2.py (diagnostic, not a new judged test): why the per-trade and book views differ; rebalancing charged; shuffles; what is earned between the jump and the 4-hour close.
Usage: jump3.py EMBED_DIR"""
import os
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "jump2.py")).read().split("news = z * w; res = {}")[0].replace("for k in range(61): c =", "for k in range(4): c ="); exec(src)
react = R.p_react.to_numpy(); hit = np.abs(J["market"][:4]) >= thr[:4]; early = hit.any(0); en = pm + np.where(early, hit.argmax(0), 3) + 1
gi = np.arange(0, ND * 1440, 240); C = np.array(mid[gi]); r = np.clip(C[1:] / C[:-1] - 1, -.9, 3); el = VL[gi // 60] >= 1e6; m_ = np.nanmean(np.where(el[:-1], r, np.nan), axis=1); rr = np.nan_to_num(r - m_[:, None]); r0 = np.nan_to_num(r); sv = pd.DataFrame(np.vstack([np.full(nc, np.nan), r])).rolling(180, min_periods=36).std().to_numpy(); hs = (np.array(ask[gi]) / np.array(bid[gi]) - 1) / 2 * 1e4; hs = np.where(np.isfinite(hs), np.minimum(hs, 200), 25); dg = (gi[1:] - 1) // 1440 + D0; ds = np.arange(W0 // DAY, END // DAY); T_ = len(gi); W = np.nan_to_num(np.minimum(.01 / sv, 2)); i0 = t4 // 240; yd = pd.to_datetime(ds * DAY).year.to_numpy(); G0, DN = ds[0], len(ds); inw = (dg >= G0) & (dg < G0 + DN)
day = lambda v: np.bincount(dg[inw] - G0, v[inw], minlength=DN); s_ = lambda q: round(float(q.mean() / (q.std() + 1e-12) * 365 ** .5), 2)
def book(ok, zz, mode="avg", charge=True, k=6, freeze=False, W_=W):
    ix = np.flatnonzero(ok); q_ = zz * (W_[i0, ca] if freeze else 1); X, M = np.zeros((T_ + 20, nc)), np.zeros((T_ + 20, nc))
    for s, q in ((1, 0), (-1, k)): np.add.at(X, (i0[ix] + q, ca[ix]), s * q_[ix]); np.add.at(M, (i0[ix] + q, ca[ix]), s)
    X, M = np.cumsum(X, 0)[:T_], np.cumsum(M, 0)[:T_]; p = (np.where(M > .5, X / np.maximum(M, 1), 0) if mode == "avg" else np.where(M > .5, X, 0)) * (1 if freeze else W_); pr = np.vstack([np.zeros(nc), p[:-1] * (1 + r0)]) if charge else np.vstack([np.zeros(nc), p[:-1]]); dl = np.abs(p - pr)[:-1]; nt = p.sum(1); np_ = np.r_[0, nt[:-1] * (1 + np.nan_to_num(m_))] if charge else np.r_[0, nt[:-1]]; g = (p[:-1] * rr).sum(1); return day(g), day(g - (dl * (4.5 + hs[:-1])).sum(1) / 1e4 - 5e-4 * np.abs(nt - np_)[:-1])
def show(nm, v): t5 = np.sort(v)[-5:].sum(); print(f"{nm:66s} Sharpe {s_(v):+.2f} t {N.I4.nwt(v, 3):+.2f} years {[s_(v[yd == y]) for y in (2024, 2025, 2026)]} since mid-2025 {s_(v[ds * DAY >= MID])} | without best 5 days {s_(np.where(np.isin(np.arange(DN), np.argsort(v)[-5:]), 0, v))}", flush=True)
cur = np.abs(react) >= 2
for nm, ok in (("Binance jump at minute 3", cur), ("Hyperliquid jump at minutes 0-3", early)):
    show(nm + ", as in jump2", book(ok, z, charge=False)[1]); g, x = book(ok, z); show(nm + ", rebalancing charged", x); show(nm + ", size fixed at entry, charged", book(ok, z, freeze=True)[1]); show(nm + ", posts stacked, not averaged", book(ok, z, "sum")[1])
    WP = np.nan_to_num(np.minimum(.01 / np.vstack([sv[:1], sv[:-1]]), 2)); show(nm + ", volatility from one bar earlier", book(ok, z, W_=WP)[1])
rg = np.random.default_rng(0); ok = cur; ix = np.flatnonzero(ok); real = s_(book(ok, z)[1]); sim = []
for b in range(200): zz = z.copy(); zz[ix] = z[rg.permutation(ix)]; sim.append(s_(book(ok, zz)[1]))
print("real", real, "| scores shuffled among the jump posts: mean", round(np.mean(sim), 2), "sd", round(np.std(sim), 2), "max", max(sim), "| share at or above the real one", np.mean(np.array(sim) >= real)); 
# first post per coin per day, repeats
last, f = {}, np.zeros(n, bool)
for i in np.argsort(pub, kind="stable"):
    if ok[i] and pub[i] - last.get(ca[i], -4 * 10**18) > DAY: f[i] = True; last[ca[i]] = pub[i]
print("posts", int(ok.sum()), "| first per coin per day", int(f.sum())); show("first post per coin per day only", book(f, z)[1])
# between the jump and the 4h close
seg = (mid[t4, ca] / mid[en, ca] - 1 - mkt(en, t4)) * 1e4; wt = W[i0, ca]; sp = lambda i: (ask[i, ca] / bid[i, ca] - 1) / 2 * 1e4
for nm, ok in (("Hyperliquid jump at minutes 0-3", early), ("Binance jump at minute 3", cur)):
    e_ = np.where(ok & ~early, pm + 4, en); sg_ = (mid[t4, ca] / mid[e_, ca] - 1 - mkt(e_, t4)) * 1e4; u = ok & np.isfinite(sg_) & (wt > 0); st = np.abs(z) * wt; v = np.sign(z) * sg_; g = pd.DataFrame({"d": pub // DAY, "x": np.where(u, st * v, np.nan)}).dropna().groupby("d").x.mean(); yr_ = [round(float(np.average(v[u & (yr == y)], weights=st[u & (yr == y)])), 1) for y in (2024, 2025, 2026)]; dsp = sp(e_) - sp(t4); q = u & np.isfinite(dsp); print(nm, "| from the minute after the jump to the 4h close: hours", round(float((t4 - e_)[u].mean() / 60), 2), "earned bps", round(float(np.average(v[u], weights=st[u])), 1), "t", round(N.I4.nwt(g.to_numpy(), 3), 2), "years", yr_, "| extra half spread paid early, bps mean/median", round(float(np.average(dsp[q], weights=st[q])), 1), round(float(np.median(dsp[q])), 1))
    add = np.zeros(DN); d_ = pub // DAY - G0; cnt = pd.Series(np.where(u, 1, 0)).groupby([i0, ca]).transform("sum").to_numpy(); net_ = np.where(q, z * wt * sg_ - np.abs(z) * wt * dsp, 0) / 1e4 / np.maximum(cnt, 1); kk = q & (d_ >= 0) & (d_ < DN); np.add.at(add, d_[kk], net_[kk]); x = book(ok, z)[1]; show("   4h book", x); show("   same book, entered the minute after the jump", x + add); print("   added by entering early: t", round(N.I4.nwt(add, 3), 2), flush=True)
print("JUMP3 DONE")
