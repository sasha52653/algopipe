"""combined_protocol.json: check 2 (model C) and where the money comes from under different hedges (diagnosis, added because the BTC hedge loses). Usage: combined_check2.py EMBED_DIR"""
import os, sys, json
import numpy as np, pandas as pd
here = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [f"{here}/../text", here]; E = os.path.expanduser(sys.argv[1]); rsrc = open(f"{here}/reference.py").read().split("def show(")[0]; sys.argv = ["x", E, "/dev/null"]; exec(rsrc)
D_ = np.load(f"{E}/entry/compact_daily.npz"); mc = json.load(open(os.path.expanduser("~/algopipe-research/modelc/improve4/hl_k1_combined.json")))["daily_net"]; print("model C daily_net sample", list(mc.items())[:2] if isinstance(mc, dict) else mc[:2])
m = pd.Series(mc) if isinstance(mc, dict) else pd.Series([x[1] for x in mc], index=[x[0] for x in mc]); m.index = pd.to_datetime(m.index); m = m.astype(float); idx = pd.to_datetime(D_["days"] * DAY); out = {}
nwt2 = lambda y, x: (lambda b, u, X: b[0] / np.sqrt(np.linalg.inv(X.T @ X)[0, 0] * (u @ u) / (len(y) - 2)))(*(lambda X: (lambda b: (b, y - X @ b, X))(np.linalg.lstsq(X, y, rcond=None)[0]))(np.c_[np.ones(len(x)), x]))
for k in ("compact", "news_jump"):
    v = pd.Series(D_[k], index=idx); j = pd.concat([v, m], axis=1).dropna(); a, b = j.iloc[:, 0].to_numpy(), j.iloc[:, 1].to_numpy(); out[k] = {"days": len(j), "corr with model C": round(float(np.corrcoef(a, b)[0, 1]), 2), "one day off": [round(float(np.corrcoef(a[1:], b[:-1])[0, 1]), 2), round(float(np.corrcoef(a[:-1], b[1:])[0, 1]), 2)], "alpha t over model C": round(float(nwt2(a, b)), 2), "sharpe alone / C / both": [sh(a), sh(b), sh(a / a.std() + b / b.std())]}; print(k, out[k], flush=True)
W_ = np.load(f"{E}/entry/compact_wf.npz"); R0 = pd.read_parquet(f"{D}/rows.parquet"); s0 = np.load(f"{D}/rich_scores_24h.npz")["news"][:, 0]; p0 = R0["pub"].to_numpy(); ixr = np.flatnonzero((p0 >= W0) & (p0 < END) & np.isfinite(s0) & R0.asset.isin(names).to_numpy()); sc, cu = W_["score"][ixr], W_["cut"][ixr]; zc = np.where(np.abs(np.nan_to_num(sc)) >= np.nan_to_num(cu, nan=9e9), np.clip(np.nan_to_num(sc), -3, 3), 0); zn = np.where(big, z, 0)
# hedge baskets: equal weight over the coins with the most 24h volume at each close, re-set every close; each with its own funding
VT = np.nan_to_num(np.array(VL[gi // 60], float)); VT = np.where(el, VT, 0); order = np.argsort(-VT, axis=1)
def basket(n):
    M = np.zeros((T, nc), bool); np.put_along_axis(M, order[:, :n], True, axis=1); M &= VT > 0; ok = M[:-1] & np.isfinite(r); w = ok / np.maximum(ok.sum(1, keepdims=True), 1); return (w * np.nan_to_num(r)).sum(1), (w * FU).sum(1), M
B = {"whole market": (mkt, fm), "BTC": (r0[:, col["BTC"]], FU[:, col["BTC"]]), "top 10": basket(10)[:2], "top 20": basket(20)[:2], "top 30": basket(30)[:2], "top 50": basket(50)[:2], "none": (np.zeros(T - 1),) * 2}
def pos(z_):
    ix = np.flatnonzero(z_ != 0); X, M = np.zeros((T + 8, nc)), np.zeros((T + 8, nc))
    for s, q in ((1, 0), (-1, 6)): np.add.at(X, (i0[ix] + q, ca[ix]), s * z_[ix]); np.add.at(M, (i0[ix] + q, ca[ix]), s)
    X, M = np.cumsum(X, 0)[:T], np.cumsum(M, 0)[:T]; return np.where(M > .5, X / np.maximum(M, 1), 0) * W
def pnl(p, hedge, fee_h=5e-4):
    h, hf = B[hedge]; net = p.sum(1); gross = (p[:-1] * r0).sum(1) - net[:-1] * h; fund = -(p[:-1] * FU).sum(1) + net[:-1] * hf; dl = np.abs(p - np.vstack([np.zeros(nc), p[:-1] * (1 + r0)]))[:-1]; dn = np.abs(net - np.r_[0, net[:-1] * (1 + h)])[:-1]; return day(gross + fund - (dl * (4.5e-4 + hs[:-1])).sum(1) - (0 if hedge == "none" else fee_h) * dn)
yrs = lambda v: [sh(v[yr == y]) for y in (2024, 2025, 2026)]; live = np.isin(gi // 1440 + D0, ds); cum = lambda x: round(float(((1 + x[inw]).prod() - 1) * 100)); print("\nwhat the baskets did, 2024-26 (%):", {k: cum(v[0]) for k, v in B.items() if k != "none"})
for nm, z_ in (("news_jump", zn), ("combined", zc)):
    p = pos(z_); net = p.sum(1)[live]; g = np.abs(p).sum(1)[live]; print(f"\n== {nm}: average size {g.mean():.2f}, average net {net.mean():+.2f} (long share of posts {float((z_[z_ != 0] > 0).mean()):.2f}); net long {float((net > .01).mean()):.2f} of the time, net short {float((net < -.01).mean()):.2f}")
    for h in B: v = pnl(p, h); out[f"{nm}, {h}"] = [sh(v), yrs(v)]; print(f"   hedge {h:13s} Sharpe {sh(v):+.2f} years {yrs(v)}", flush=True)
    for lab, q in (("longs", np.maximum(p, 0)), ("shorts", np.minimum(p, 0))): print(f"   {lab:7s}", {h: [sh(pnl(q, h)), yrs(pnl(q, h))] for h in ("whole market", "top 20", "BTC")})
    neut = p.copy(); a_ = np.abs(p).sum(1, keepdims=True); L_, S_ = np.maximum(p, 0).sum(1, keepdims=True), -np.minimum(p, 0).sum(1, keepdims=True); f_ = np.minimum(L_, S_); neut = np.where(p > 0, p * f_ / np.maximum(L_, 1e-9), p * f_ / np.maximum(S_, 1e-9)); v = pnl(neut, "none"); print(f"   only as much long as short (no hedge needed): Sharpe {sh(v):+.2f} years {yrs(v)}, average size {np.abs(neut).sum(1)[live].mean():.2f}"); out[f"{nm}, self-hedged"] = [sh(v), yrs(v)]
c = [out["compact"]["corr with model C"] < .5, out["compact"]["alpha t over model C"] >= 1.65]; print("\nCHECK 2", [bool(x) for x in c], "PASS" if all(c) else "FAIL"); out["check2"] = [bool(x) for x in c]; json.dump(out, open(f"{E}/entry/combined_check2.json", "w"), indent=1, default=str); print("CHECK2 DONE")
