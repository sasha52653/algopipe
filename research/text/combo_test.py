"""combo_protocol.json, parts 1-3 on the scores of combo_prep.py. Usage: combo_test.py EMBED_DIR"""
import json, os, sys
import numpy as np, pandas as pd
import fusion as F, newsmodel as N
E = os.path.expanduser(sys.argv[1]); D = f"{E}/bge_target"; H4, DAY = N.H4, N.DAY; YRS = [2021, 2022, 2023, 2024, 2025, 2026]; ts = lambda x: pd.Timestamp(x).value
Q = np.load(f"{E}/combo_scores.npz"); Q = {k: Q[k] for k in Q.files}; ST = pd.read_parquet(f"{E}/combo_state.parquet"); R = pd.read_parquet(f"{D}/rows.parquet"); pub = R["pub"].to_numpy(); t = R.entry.to_numpy(); vol = R.vol.to_numpy(); y, yr, use, jump = Q["y4"], Q["year"], Q["use"] & (Q["year"] >= 2021), Q["jump"]; big = np.abs(jump) >= 2; dy = pub // DAY; res = {}
S = {k: Q[k] for k in ("news", "price", "joint", "joint_jw", "gated")}; S["blend"] = (S["news"] + S["price"]) / 2; P1, P2 = yr <= 2023, yr >= 2024
sp = lambda a, b: round(float(pd.Series(a).corr(pd.Series(b), method="spearman")), 3); tt = lambda s, m: N.byday(np.where(m, np.clip(s, -3, 3) * y, np.nan), pub)[1]

print("== PART 1: rank IC with the 24h return from the next 4h close | posts: all", int(use.sum()), "jump", int((use & big).sum()))
T = {}
for k, s in S.items(): T[k] = {"all": sp(s[use], y[use]), "no jump": sp(s[use & ~big], y[use & ~big]), "jump": sp(s[use & big], y[use & big]), "jump t": tt(s, use & big), "all t": tt(s, use), **{f"jump {Y}": sp(s[use & big & (yr == Y)], y[use & big & (yr == Y)]) for Y in YRS}}
print(pd.DataFrame(T).T.to_string()); a, b, j = Q["joint_newspart"], Q["joint_pricepart"], Q["joint"]; res["part1"] = T | {"joint net": {"correlation with its news part": sp(a[use], j[use]), "with its price part": sp(b[use], j[use]), "spread of news part / price part": round(float(np.std(a[use]) / np.std(b[use])), 2), "on jump posts": [sp(a[use & big], j[use & big]), sp(b[use & big], j[use & big])]}, "correlation of news and price scores, all / jump": [sp(S["news"][use], S["price"][use]), sp(S["news"][use & big], S["price"][use & big])]}; print(res["part1"]["joint net"], res["part1"]["correlation of news and price scores, all / jump"], flush=True)

rk = lambda v, m: pd.Series(np.where(m, v, np.nan)).groupby(yr).rank(pct=True).to_numpy() * 2 - 1        # rank within the year, -1..1
def ols(Xs, yy, cl):
    Xs = np.c_[np.ones(len(yy)), Xs]; G = np.linalg.pinv(Xs.T @ Xs); bt = G @ Xs.T @ yy; u = pd.DataFrame(Xs * (yy - Xs @ bt)[:, None]).groupby(cl).sum().to_numpy(); return bt, bt / np.sqrt(np.diag(G @ (u.T @ u) @ G))
s = np.clip(S["news"], -2, 2); DIR = {"jump": jump, "pre-move 1h": ST.pre, "return 1d": ST.r1d, "return 7d": ST.r7d, "funding 3d against the market": ST.fund, "premium 1d": ST.prem, "perp taker imbalance 1d": ST.tbi, "spot taker imbalance 1d": ST.sptbi, "open interest change 1d": ST.oi1d, "long/short accounts": ST.ls, "price model score": S["price"]}
STR = {"|jump|": np.abs(jump), "|pre-move|": ST.pre.abs(), "|return 1d|": ST.r1d.abs(), "|funding|": ST.fund.abs(), "|premium|": ST.prem.abs(), "|taker imbalance|": ST.tbi.abs(), "open interest over volume": ST.oiadv, "open interest change 1d": ST.oi1d, "volume surge": ST.surge, "volatility": ST.vol, "size (log volume)": ST["size"], "market volatility ratio": ST.mvolr, "one coin in the post": 1 - ST.multi, "new (no similar post in 72h)": (ST.mx < .8).astype(float), "|news score|": np.abs(S["news"])}
DIR = {k: np.asarray(v, float) for k, v in DIR.items()}; STR = {k: np.asarray(v, float) for k, v in STR.items()}; print("\n== PART 2: does the variable add to the news (y ~ s + d), does it scale it (y ~ s + g + s*g)?  t in 2021-23 and 2024-26"); O = []
for smp, m0 in (("jump", use & big), ("all", use)):
    for typ, L in (("adds", DIR), ("scales", STR)):
        for nm, v in L.items():
            m = m0 & np.isfinite(v) & np.isfinite(s); d = rk(v, m) if nm not in ("one coin in the post", "new (no similar post in 72h)") else v * 2 - 1; r = {"posts": smp, "type": typ, "variable": nm}
            for per, pm in (("21-23", P1), ("24-26", P2)):
                q = m & pm; bt, tv = ols(np.c_[s[q], d[q]] if typ == "adds" else np.c_[s[q], d[q], s[q] * d[q]], y[q], dy[q]); r[f"n {per}"] = int(q.sum()); r[f"t {per}"] = round(float(tv[-1]), 2)
                if typ == "scales": h = d > 0; r[f"IC low/high {per}"] = f"{sp(s[q & ~h], y[q & ~h]):+.2f}/{sp(s[q & h], y[q & h]):+.2f}"
                else: r[f"IC low/high {per}"] = f"{sp(d[q], y[q]):+.2f}"
            r["confirmed"] = bool(r["t 21-23"] * r["t 24-26"] > 0 and min(abs(r["t 21-23"]), abs(r["t 24-26"])) >= 1.65); O.append(r)
O = pd.DataFrame(O); print(O.to_string()); res["part2"] = O.to_dict("records"); print("confirmed:", O[O.confirmed][["posts", "type", "variable", "t 21-23", "t 24-26"]].values.tolist(), flush=True)

# ---- part 3
SG = pd.DataFrame(STR).drop(columns="|news score|"); DD = pd.DataFrame(DIR).drop(columns="price model score"); edges = [0, .5, 1, 1.5, 2, 3, 1e9]; jb = np.digitize(np.abs(jump), edges) - 1; LG = [1e1, 1e2, 1e3, 1e4, 1e5]
def feats(s, p, kind):
    s = np.clip(s, -2, 2); c = [s] + [s * (jb == k) for k in range(1, 6)] + [s * np.abs(s)]; g = np.nan_to_num(np.clip((SG - SG[use].mean()) / SG[use].std(), -3, 3).to_numpy(float)); c += [s * g[:, k] for k in range(g.shape[1])]
    if kind == "M3": d = np.nan_to_num(np.clip((DD - DD[use].mean()) / DD[use].std(), -3, 3).to_numpy(float)); d = np.c_[d, np.clip(p, -3, 3)]; c += [d[:, k] for k in range(d.shape[1])] + [d[:, k] * big for k in range(d.shape[1])]
    return np.stack(c, 1)
def ridge(X, yy, l): mu, sd = X.mean(0), X.std(0) + 1e-9; Z = (X - mu) / sd; return mu, sd, np.linalg.solve(Z.T @ Z + l * np.eye(Z.shape[1]), Z.T @ (yy - yy.mean()))
def iso(b, w):                                                              # pool adjacent violators, never below zero
    L = [[v, k, 1] for v, k in zip(b, w)]; i = 0
    while i < len(L) - 1:
        if L[i][0] > L[i + 1][0]: v, k, c = L.pop(i + 1); L[i] = [(L[i][0] * L[i][1] + v * k) / (L[i][1] + k), L[i][1] + k, L[i][2] + c]; i = max(i - 1, 0)
        else: i += 1
    return np.maximum(np.concatenate([[v] * c for v, _, c in L]), 0)
FC = {k: np.full(len(y), np.nan) for k in ("M1", "M2", "M3", "M4", "M5")}; steps = {}; coef = []
for Y in YRS:
    te = use & (yr == Y); tr = use & (yr != Y); sn, pr = np.where(te, S["news"], np.nan), np.where(te, S["price"], np.nan)
    for A_ in YRS:
        if A_ != Y: k = f"{min(A_, Y)}_{max(A_, Y)}"; q = yr == A_; sn[q], pr[q] = Q[f"news_{k}"][q], Q[f"price_{k}"][q]
    c = np.clip(sn, -2, 2); bb = np.array([(c * y)[tr & (jb == k)].sum() / (c ** 2)[tr & (jb == k)].sum() for k in range(6)]); ww = np.array([(c ** 2)[tr & (jb == k)].sum() for k in range(6)]); st = iso(bb, ww); steps[Y] = [np.round(bb, 3).tolist(), np.round(st, 3).tolist()]; FC["M1"][te] = c[te] * st[jb[te]]
    for kind in ("M2", "M3"):
        X = feats(sn, pr, kind); err = np.zeros(len(LG))
        for A_ in YRS:
            if A_ == Y: continue
            i, v = tr & (yr != A_), tr & (yr == A_)
            for n, l in enumerate(LG): mu, sd, w = ridge(X[i], y[i], l); err[n] += ((y[v] - y[i].mean() - (X[v] - mu) / sd @ w) ** 2).sum()
        l = LG[int(np.argmin(err))]; mu, sd, w = ridge(X[tr], y[tr], l); FC[kind][te] = (X[te] - mu) / sd @ w
        if kind == "M3": coef.append(w); print("  year", Y, "M3 ridge", l)
    G = np.c_[c, pr, ST.to_numpy(float), np.abs(jump), c * big, np.abs(c)]; m = N.lgb.train({"objective": "l2", "learning_rate": .03, "num_leaves": 7, "min_child_samples": 300, "feature_fraction": .7, "bagging_fraction": .7, "bagging_freq": 1, "lambda_l2": 10, "verbose": -1, "num_threads": 4, "seed": 0}, N.lgb.Dataset(G[tr], y[tr]), 150); FC["M4"][te] = m.predict(G[te]) - y[tr].mean()
    for m_ in (big, ~big): q = tr & m_; g_ = np.clip(Q["gated"], -3, 3); FC["M5"][te & m_] = g_[te & m_] * max((g_[q] * y[q]).sum() / (g_[q] ** 2).sum(), 0)
print("\n== PART 3: slope of the 24h return on the news score by jump size, bins", edges[:-1], "\n   raw, then rising steps:", steps, flush=True)
b_ = N.panel("binance_archive/bars/4h/*.parquet", "quote_volume"); C = b_.pivot(index="time", columns="asset", values="close").sort_index(); V = b_.pivot(index="time", columns="asset", values="quote_volume").reindex(C.index); g = np.arange(C.index[0], C.index[-1] + H4, H4); C, V = C.reindex(g), V.reindex(g); el = (V.rolling(42, min_periods=42).mean() * 6 >= 1e6) & C.notna(); r = C.pct_change(fill_method=None).clip(-.9, 3); mr = r.where(el.shift(1, fill_value=False)).mean(axis=1).to_numpy(); rr = np.nan_to_num(r.to_numpy() - mr[:, None]); sv = np.nan_to_num(np.minimum(.01 / r.rolling(180, min_periods=36).std().to_numpy(), 2)); ci = C.columns.get_indexer(R.asset); i0 = np.searchsorted(g, pub + 180 * 10**9); dg = (g[1:] - 1) // DAY; w0 = (g[1:] > ts("2021-01-01")) & (g[1:] <= ts("2026-11-25")); days = np.unique(dg[w0]); yd = pd.to_datetime(days * DAY).year.to_numpy(); nT = len(g)
def book(z, m=None, cost=10.):
    ix = np.flatnonzero(use & np.isfinite(z) & (z != 0) & (True if m is None else m)); A, M = np.zeros((nT + 8, C.shape[1]), np.float32), np.zeros((nT + 8, C.shape[1]), np.float32)
    for sg, q in ((1, 0), (-1, 6)): np.add.at(A, (i0[ix] + q, ci[ix]), sg * z[ix]); np.add.at(M, (i0[ix] + q, ci[ix]), sg)
    A, M = np.cumsum(A, 0)[:nT], np.cumsum(M, 0)[:nT]; p = np.where(M > .5, A / np.maximum(M, 1), 0) * sv; gr = (p[:-1] * rr[1:]).sum(1); dl = np.abs(np.diff(p, axis=0, prepend=0))[:-1].sum(1); nt = p.sum(1); n = gr - (cost * dl + 5 * np.abs(np.diff(nt, prepend=0))[:-1]) / 1e4; return np.bincount(dg[w0] - days[0], n[w0], minlength=len(days)), len(ix)
sh = lambda v: round(float(v.mean() / (v.std() + 1e-12) * 365 ** .5), 2); kap = 30e-4 / (vol * 6 ** .5); act = lambda f: np.sign(f) * np.maximum(np.abs(f) - kap, 0); hl = R.on_hl.to_numpy().astype(bool)
Zp = {"M0 current rule": np.where(big, np.clip(S["news"], -2, 2), 0), **{k: act(v) for k, v in FC.items()}}; fc = {"M0 current rule": Zp["M0 current rule"], **FC}; ref = book(Zp["M0 current rule"])[0]; T3 = {}
for k, z in Zp.items():
    v, n = book(z); q24 = yd >= 2024; d = v / v.std() - ref / ref.std(); by = [sh(v[yd == Y]) for Y in YRS]; f = fc[k]; T3[k] = {"trades": n, "IC all": sp(f[use], y[use]), "IC jump": sp(f[use & big], y[use & big]), "sharpe": sh(v), "t": round(N.I4.nwt(v, 3), 2), **{str(Y): x for Y, x in zip(YRS, by)}, "vs M0 t": round(N.I4.nwt(d, 3), 2) if k[1] != "0" else None, "years better": sum(x > z_ for x, z_ in zip(by, [sh(ref[yd == Y]) for Y in YRS])), "HL 24-26": sh(book(z, hl)[0][q24]), "corr M0": round(float(np.corrcoef(v, ref)[0, 1]), 2)}
print(pd.DataFrame(T3).T.to_string(), flush=True); print("\n== strength check: average 24h profit in bps before costs, by fifth of forecast strength (weak to strong); n per fifth"); T4 = {}
for k, f in fc.items():
    q = use & np.isfinite(f) & (f != 0); c = pd.qcut(pd.Series(np.abs(f[q])).rank(method="first"), 5, labels=False).to_numpy(); pr_ = (np.sign(f) * y * vol * 6 ** .5)[q] * 1e4; T4[k] = [round(float(pr_[c == i].mean()), 1) for i in range(5)] + [int((c == 0).sum())]; top = np.flatnonzero(q)[c == 4]; T4[k] += [f"top fifth t {tt(np.sign(f), np.isin(np.arange(len(f)), top))}, jump share {big[top].mean():.2f}"]; print(f"{k:16s}", T4[k])
nmF = ["s"] + [f"s, jump bin {k}" for k in range(1, 6)] + ["s|s|"] + [f"s x {k}" for k in SG] + list(DD) + ["price score"] + [f"{k} on jumps" for k in list(DD) + ["price score"]]; W_ = np.array(coef); sg = np.abs(np.sign(W_).sum(0)); o = np.argsort(-np.abs(W_.mean(0)))[:14]; print("\nlargest M3 weights (mean over years, times the same sign of 6):", [(nmF[k], round(float(W_[:, k].mean()), 4), f"{int((6 + sg[k]) / 2)}/6") for k in o])
j3 = T3["M3"]; res |= {"part3": T3, "strength": T4, "verdict": "ADOPT M3" if j3["vs M0 t"] >= 1.65 and j3["years better"] >= 4 else "KEEP M0"}; print(res["verdict"]); json.dump(res, open(f"{E}/combo.json", "w"), indent=1, default=str); np.savez(f"{E}/combo_forecasts.npz", **FC); print("COMBO DONE")
