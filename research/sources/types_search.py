"""types_protocol.json. Usage: types_search.py EMBED_DIR"""
import os, sys
here = os.path.dirname(os.path.abspath(__file__)); E_ = sys.argv[1]; src = open(f"{here}/why.py").read(); sys.argv = ["x", "none", E_]; exec(src[:src.index("def look():")].replace("os.path.abspath(__file__)", repr(f"{here}/why.py")))
import torch; torch.set_num_threads(4); D, n0 = data(); bad = np.load(f"{OUT}/strong.npz")["bad"]; X = np.vstack([np.load(f"{E}/bge_target/e.npy").astype(np.float32), np.load(f"{OUT}/e.npy").astype(np.float32)]); X /= np.linalg.norm(X, axis=1, keepdims=True); j = np.nan_to_num(np.r_[pd.read_parquet(f"{E}/entry/compact.parquet", columns=["jump"]).jump.to_numpy(), pd.read_parquet(f"{OUT}/feat.parquet", columns=["jump"]).jump.to_numpy()]); R1 = pd.read_parquet(f"{OUT}/rows.parquet", columns=["raw"]); P = pd.read_parquet(os.path.expanduser("~/algopipe-research/text/pair/pairs.parquet"), columns=["text"]); txt = np.r_[P.text.to_numpy(), R1.raw.to_numpy()].astype(str); T = D["T"].to_numpy(); y = D.y.to_numpy(); ret = np.clip(y * D.vol.to_numpy() * 6 ** .5, -.3, .3) * 1e4; ok = np.isfinite(y) & ~bad & (D.asset != "BTC").to_numpy(); a, b, c = (pd.Timestamp(q).value for q in ("2024-01-01", "2025-07-01", "2026-11-25")); ch, ck = ok & (T >= a) & (T < b), ok & (T >= b) & (T < c); print("rows: choosing", int(ch.sum()), "checking", int(ck.sum()))
XC = torch.tensor(X[ch]); rg = np.random.default_rng(0); best = None
for s in range(4):
    C = XC[rg.choice(len(XC), 60, replace=False)].clone()
    for _ in range(40): l = (XC @ C.T).argmax(1); C = torch.stack([XC[l == k].mean(0) if (l == k).any() else XC[rg.integers(len(XC))] for k in range(60)]); C = C / C.norm(dim=1, keepdim=True)
    v = float((XC @ C.T).max(1).values.mean()); best = (v, C) if best is None or v > best[0] else best
lab = (torch.tensor(X) @ best[1].T).argmax(1).numpy(); state = np.where(j >= 2, 1, np.where(j <= -2, 2, 0)); SN = {0: "no jump", 1: "jump up", 2: "jump down"}
def table(ty, m): q = pd.DataFrame({"ty": ty[m], "a": D.asset.to_numpy()[m], "T": T[m], "r": ret[m]}).drop_duplicates(["ty", "a", "T"], keep="last"); q["d"] = q["T"] // DAY; return q
def tday(r, d): g = pd.Series(np.asarray(r)).groupby(np.asarray(d)).mean(); return float(g.mean() / g.std() * len(g) ** .5) if len(g) > 2 else 0.0
def choose(ty):
    q = table(ty, ch); g = q.groupby("ty"); e = q.groupby(["ty", "d"]).r.mean().groupby("ty").agg(["mean", "std", "size"]); t = e["mean"] / e["std"] * e["size"] ** .5; n = g.size(); k = (n >= 25) & (e["size"] >= 15) & (t.abs() >= 2.5); return {i: (int(np.sign(t[i])), int(n[i]), round(float(g.r.mean()[i])), round(float(t[i]), 1)) for i in n.index[k]}, int(((n >= 25) & (e["size"] >= 15)).sum())
def later(sel, ty, m=None): q = table(ty, ck if m is None else ck & m); q = q[q.ty.isin(sel)]; q["p"] = q.r * q.ty.map({i: s[0] for i, s in sel.items()}) - 30; return q
ty = lab * 3 + state; sel, tested = choose(ty); print("types big enough", tested, "| chosen", len(sel)); kr = pd.Series(txt).str.lower().str.contains("upbit|bithumb").to_numpy(); Q = later(sel, ty)
for i, (s, n, r, t) in sorted(sel.items(), key=lambda z: -abs(z[1][3])):
    q = Q[Q.ty == i]; ex = np.flatnonzero(ch & (ty == i)); ce = X[ex] @ best[1][i // 3].numpy(); print(f"\n[{SN[i % 3]}] {'BUY' if s > 0 else 'SELL'} | chosen on {n} trades, {r:+d} bps (t {t}) | later {len(q)} trades, {q.p.mean() if len(q) else 0:+.0f} bps after costs (t {tday(q.p, q.d):.1f}), wins {np.mean(q.p > 0) if len(q) else 0:.2f} | Korean {kr[ex].mean():.2f}"); [print("     ", txt[u][:120].replace("\n", " ")) for u in ex[np.argsort(-ce)[[0, len(ce) // 6, len(ce) // 3]]]]
f = lambda q: f"{len(q)} trades, {q.p.mean():+.0f} bps after costs (t {tday(q.p, q.d):.1f}), wins {np.mean(q.p > 0):.2f}"; print("\nall chosen types together, July 2025 to November 2026:", f(Q)); K = later(sel, ty, ~kr); print("without Korean listings:", f(K)); print("by half-year:", {str(k): f(g) for k, g in Q.groupby(pd.to_datetime(Q["T"]).dt.to_period("2Q").astype(str))}); old = ok & (T < a); q0 = table(ty, old); q0 = q0[q0.ty.isin(sel)]; q0["p"] = q0.r * q0.ty.map({i: s[0] for i, s in sel.items()}) - 30; print("the same types in 2021-23 (not judged):", f(q0) if len(q0) else None)
nc, er = [], []
for d in range(200):
    l2 = lab.copy()
    for s in (0, 1, 2):
        for m in (ch, ck): k = np.flatnonzero(m & (state == s)); l2[k] = l2[rg.permutation(k)]
    t2 = l2 * 3 + state; s2, _ = choose(t2); nc.append(len(s2))
    if s2: er.append(later(s2, t2).p.mean())
print("\nby luck (labels mixed, 200 times): types chosen", round(np.mean(nc), 1), "(95% up to", int(np.quantile(nc, .95)), "); later they earn", round(float(np.mean(er))), "bps after costs, 95% up to", round(float(np.quantile(er, .95)))); print("PASSED" if len(Q) and Q.p.mean() > 0 and tday(Q.p, Q.d) >= 2 else "NOT PASSED"); print("TYPES DONE")
