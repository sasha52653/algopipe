"""combo_protocol.json, amendment 1: outliers, topic x market-state grid, the graded signal at Hyperliquid quotes. Usage: combo2.py EMBED_DIR"""
import os, sys, json
E = os.path.expanduser(sys.argv[1]); here = os.path.dirname(os.path.abspath(__file__)); src = open(f"{here}/combo_test.py").read()
exec(src.split('print("== PART 1')[0]); exec("rk = " + src.split("\nrk = ")[1].split("\ns = np.clip")[0]); s = np.clip(S["news"], -2, 2); exec("DIR = " + src.split("; DIR = ")[1].split("; print(")[0]); out = {}
exec(src[src.index("b_ = N.panel("):src.index("sh = lambda v")].rstrip("; ")); sh = lambda v: round(float(v.mean() / (v.std() + 1e-12) * 365 ** .5), 2); hl = R.on_hl.to_numpy().astype(bool); asset = R.asset.to_numpy()

print("== outliers of the current rule on all Binance coins"); z = np.where(big, s, 0); q = use & (z != 0); h = np.arange(6)
pn = np.array([(rr[i + 1:i + 7, c]).sum() for i, c in zip(i0, ci)]) * sv[np.minimum(i0, nT - 1), ci] * z * 1e4; o = np.flatnonzero(q)[np.argsort(-np.abs(pn[q]))[:14]]; print(pd.DataFrame({"coin": asset[o], "post": pd.to_datetime(pub[o]).strftime("%Y-%m-%d %H:%M"), "score": s[o].round(2), "24h %": (np.array([(rr[i + 1:i + 7, c]).sum() for i, c in zip(i0[o], ci[o])]) * 100).round(0), "pnl bps": pn[o].round(0), "on HL": hl[o]}).to_string())
v0 = book(z)[0]; k26 = yd == 2026; w = np.argsort(v0[k26])[:3]; print("2026 Sharpe", sh(v0[k26]), "| worst 3 days", [(str(pd.Timestamp(int(days[k26][i]) * DAY).date()), round(float(v0[k26][i] * 1e4))) for i in w], "| without them", sh(np.delete(v0[k26], w)), "| 2021-26 with daily results cut at 5 sigma:", sh(np.clip(v0, -5 * v0.std(), 5 * v0.std())))
bad = asset[o][np.argmin(pn[o])]; print("without the worst coin", bad, ":", sh(book(np.where(asset == bad, 0, z))[0]), "2026", sh(book(np.where(asset == bad, 0, z))[0][k26]), flush=True)
A1 = np.load(f"{E}/combo_forecasts.npz"); kap = 30e-4 / (vol * 6 ** .5); act = lambda f: np.sign(f) * np.maximum(np.abs(f) - kap, 0); tab = {}
for nm, zz in (("M0", z), ("M1", act(A1["M1"])), ("M2", act(A1["M2"])), ("M3", act(A1["M3"]))):
    v = book(np.where(asset == bad, 0, zz))[0]; b0 = book(np.where(asset == bad, 0, z))[0]; tab[nm] = {"sharpe": sh(v), "years": [sh(v[yd == Y]) for Y in YRS], "vs M0 t": round(N.I4.nwt(v / v.std() - b0 / b0.std(), 3), 2) if nm != "M0" else None}
print("all coins but", bad, tab, flush=True); out["without worst coin"] = [bad, tab]

print("\n== topics"); X = np.load(f"{D}/e.npy"); rg = np.random.default_rng(0); U = X[use]; c = U[rg.choice(len(U), 12, replace=False)]
for _ in range(60):
    l = np.argmax(U @ c.T, 1); n_ = np.stack([U[l == k].mean(0) if (l == k).any() else U[rg.integers(len(U))] for k in range(12)]); n_ /= np.linalg.norm(n_, axis=1, keepdims=True)
    if np.abs(n_ - c).max() < 1e-6: break
    c = n_
lab = np.full(len(X), -1); lab[use] = np.argmax(U @ c.T, 1); sys.path.insert(0, here); from embed import mask_for
po = pd.read_parquet(f"{E}/bge/rows.parquet").post.to_numpy(); ps = pd.read_parquet(f"{E}/bge/posts.parquet"); names = {}
for k in range(12):
    q = lab == k; near = np.flatnonzero(q)[np.argsort(-(X[q] @ c[k]))[:400:130]]; names[k] = ps.masked.iloc[po[near[0]]][:70]; print(f"{k:2d} n {int(q.sum()):5d} jump {int((q & big).sum()):4d} | mean 24h bps {float((y * vol * 6 ** .5)[q].mean() * 1e4):+.0f} t {N.byday(np.where(q, y, np.nan), pub)[1]} | news IC {sp(S['news'][q], y[q]):+.3f} | " + " || ".join(ps.masked.iloc[po[i]][:75] for i in near[:3]))
G = {**DIR, "|jump|": np.abs(jump), "|pre-move|": ST.pre.abs().to_numpy(), "|funding|": ST.fund.abs().to_numpy(), "open interest over volume": ST.oiadv.to_numpy(), "volume surge": ST.surge.to_numpy(), "volatility": ST.vol.to_numpy(), "size": ST["size"].to_numpy(), "market volatility ratio": ST.mvolr.to_numpy()}; cells = []
for k in range(12):
    for nm, v in G.items():
        m = use & (lab == k) & np.isfinite(v); d = rk(np.asarray(v, float), m)
        for pi, pm in enumerate((P1, P2)): cells.append((k, nm, pi, np.flatnonzero(m & pm), d))
def tstat(d, yy, cl): d = d - d.mean(); e = yy - yy.mean(); b = d @ e / (d @ d); u = np.bincount(cl, d * (e - b * d)); return b * (d @ d) / np.sqrt((u ** 2).sum() + 1e-12)
cl = {(k, nm, pi): np.unique(dy[ix], return_inverse=True)[1] for k, nm, pi, ix, _ in cells}
def grid(yy): return np.array([tstat(d[ix], yy[ix], cl[(k, nm, pi)]) if len(ix) > 80 else 0. for k, nm, pi, ix, d in cells]).reshape(-1, 2)
conf = lambda g: (g[:, 0] * g[:, 1] > 0) & (np.abs(g).min(1) >= 1.65); g0 = grid(y); hits = np.flatnonzero(conf(g0)); print("cells", len(g0), "| confirmed", len(hits)); sim = []; best = []
for b in range(50):
    yy = y.copy()
    for k in range(12):
        for Y in YRS: ix = np.flatnonzero(use & (lab == k) & (yr == Y)); yy[ix] = y[rg.permutation(ix)]
    g_ = grid(yy); sim.append(int(conf(g_).sum())); best.append(float(np.abs(g_).min(1)[g_[:, 0] * g_[:, 1] > 0].max()))
print("confirmed when returns are shuffled: mean", np.mean(sim), "95th percentile", np.quantile(sim, .95), "| strongest cell: real", round(float(np.abs(g0).min(1)[g0[:, 0] * g0[:, 1] > 0].max()), 2), "shuffled median / 95th", round(np.median(best), 2), round(np.quantile(best, .95), 2)); H = []
for i in hits[np.argsort(-np.abs(g0[hits]).min(1))]: k, nm, _, ix, d = cells[2 * i]; ix2 = cells[2 * i + 1][3]; H.append([k, nm, round(g0[i, 0], 2), round(g0[i, 1], 2), sp(d[ix], y[ix]), sp(d[ix2], y[ix2]), len(ix), len(ix2)]); print("  topic", H[-1], names[k][:50])
out |= {"cells": len(g0), "confirmed": H, "shuffled": [float(np.mean(sim)), float(np.quantile(sim, .95))]}

print("\n== the graded signal at Hyperliquid quotes, 2024-26", flush=True); LS = S["news"]; edges = [0, .5, 1, 1.5, 2, 3, 1e9]; exec("def iso" + src.split("def iso")[1].split("\nFC = ")[0]); jb = np.digitize(np.abs(jump), edges) - 1; ST_ = {}
for Y in (2024, 2025, 2026):
    sn = np.full(len(y), np.nan)
    for A_ in YRS:
        if A_ != Y: q = yr == A_; sn[q] = Q[f"news_{min(A_, Y)}_{max(A_, Y)}"][q]
    c_ = np.clip(sn, -2, 2); tr = use & (yr != Y); ST_[Y] = iso(np.array([(c_ * y)[tr & (jb == k)].sum() / (c_ ** 2)[tr & (jb == k)].sum() for k in range(6)]), np.array([(c_ ** 2)[tr & (jb == k)].sum() for k in range(6)]))
Rall = R.copy(); rsrc = open(f"{here}/../newsbook/reference.py").read().split("def show(")[0]; argv = sys.argv; sys.argv = ["x", E, "/dev/null"]; g_env = {"__name__": "ref"}; exec(rsrc, g_env); r_ = g_env; key = pd.Series(np.arange(len(Rall)), index=pd.MultiIndex.from_arrays([np.arange(len(Rall))])); R0 = pd.read_parquet(f"{D}/rows.parquet"); s0 = np.load(f"{D}/rich_scores_24h.npz")["news"][:, 0]; p0 = R0["pub"].to_numpy(); ixr = np.flatnonzero((p0 >= F.W0) & (p0 < F.END) & np.isfinite(s0) & R0.asset.isin(r_["names"]).to_numpy()); assert (R0.asset.to_numpy()[ixr] == r_["R"].asset.to_numpy()).all()
lz, jh = np.clip(LS[ixr], -2, 2), r_["jump"]; yh = pd.to_datetime(p0[ixr]).year.to_numpy(); live = np.isfinite(lz) & np.isfinite(jh); k6 = np.digitize(np.abs(np.nan_to_num(jh)), edges) - 1; f1 = np.where(live, lz * np.array([ST_[max(2024, Y)][k] for Y, k in zip(yh, k6)]), 0); kp = 30e-4 / (vol[ixr] * 6 ** .5); act1 = np.sign(f1) * np.maximum(np.abs(f1) - kp, 0); m0 = np.where(live & (np.abs(np.nan_to_num(jh)) >= 2), lz, 0); m3 = np.where(live & (np.abs(np.nan_to_num(jh)) >= 3), lz, 0); tier = np.where(np.abs(np.nan_to_num(jh)) >= 3, 1., .3) * m0; yy_ = r_["yr"]; V_ = {}
for nm, zz in (("M0 current rule", m0), ("M1 graded by jump size", act1), ("two sizes: full above 3x, 0.3 between 2x and 3x", tier), ("only above 3x", m3), ("only 2x to 3x", m0 - m3)):
    zz = np.nan_to_num(zz); g1, c1, f_, *_ = r_["book"](zz != 0, z=zz); v = g1 + c1 + f_; V_[nm] = v; b = V_["M0 current rule"]; top5 = np.isin(np.arange(len(v)), np.argsort(v)[-5:]); out[nm] = {"posts": int((zz != 0).sum()), "sharpe": r_["sh"](v), "t": round(N.I4.nwt(v, 3), 2), "years": [r_["sh"](v[yy_ == Y]) for Y in (2024, 2025, 2026)], "without best 5 days": r_["sh"](np.where(top5, 0, v)), "vs M0 t": round(N.I4.nwt(v / v.std() - b / b.std(), 3), 2) if nm[1] != "0" else None}; print(nm, out[nm], flush=True)
print("steps", {k: np.round(v, 3).tolist() for k, v in ST_.items()}); json.dump(out, open(f"{E}/combo2.json", "w"), indent=1, default=str); print("COMBO2 DONE")
