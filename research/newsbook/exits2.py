"""exits_protocol.json, amendment 1. Usage: exits.py EMBED_DIR"""
import os, sys, json
here = os.path.dirname(os.path.abspath(__file__)); TX = f"{here}/../text"; sys.path[:0] = [TX, here]; E = os.path.expanduser(sys.argv[1]); rsrc = open(f"{here}/reference.py").read().split("def show(")[0]; sys.argv = ["x", E, "/dev/null"]; exec(rsrc)
W_ = np.load(f"{E}/entry/compact_wf.npz"); R0 = pd.read_parquet(f"{D}/rows.parquet"); s0 = np.load(f"{D}/rich_scores_24h.npz")["news"][:, 0]; p0 = R0["pub"].to_numpy(); ixr = np.flatnonzero((p0 >= W0) & (p0 < END) & np.isfinite(s0) & R0.asset.isin(names).to_numpy()); sc, cu = W_["score"][ixr], W_["cut"][ixr]
STRAT = {"news_market": np.where(np.abs(np.nan_to_num(sc)) >= np.nan_to_num(cu, nan=9e9), np.clip(np.nan_to_num(sc), -3, 3), 0), "news_jump": np.where(big, z, 0)}
VT = np.where(el, np.nan_to_num(np.array(VL[gi // 60], float)), 0); od = np.argsort(-VT, axis=1)[:, :20]; HM = np.zeros((T, nc), bool); np.put_along_axis(HM, od, True, axis=1); HM &= VT > 0
hr = np.zeros(T - 1); hf = np.zeros(T - 1); HP = np.zeros((T - 1, 241), np.float32)                     # basket return per bar and its minute path inside the bar
for t in range(T - 1):
    m = np.flatnonzero(HM[t]); m = m[np.isfinite(C[t, m]) & np.isfinite(C[t + 1, m])]
    if len(m): hr[t] = (C[t + 1, m] / C[t, m] - 1).mean(); hf[t] = FU[t, m].mean(); q = np.array(mid[gi[t]:gi[t] + 241, m], float) / C[t, m]; q[0] = 1; q[240] = C[t + 1, m] / C[t, m]; HP[t] = np.nanmean(pd.DataFrame(q).ffill().to_numpy(), axis=1) - 1
print("basket ready", flush=True); BAR = 240
def slices(z_, K=6):
    ix = np.flatnonzero((z_ != 0) & (i0 + K < T - 1)); n = np.zeros((T + 20, nc)); [np.add.at(n, (i0[ix] + j, ca[ix]), 1) for j in range(K)]; t = i0[ix][:, None] + np.arange(K); c = ca[ix]; S_ = z_[ix][:, None] / n[t, c[:, None]] * W[t, c[:, None]]; return ix, t, c, S_
def paths(t, c, K=6):
    n = len(c); P = np.full((n, K * BAR + 1), np.nan, np.float32); g0 = gi[t[:, 0]]
    for i in range(n): P[i] = mid[g0[i]:g0[i] + K * BAR + 1, c[i]]
    P[:, ::BAR][:, :K + 1] = C[np.c_[t, t[:, -1] + 1], c[:, None]]; seen = np.isfinite(P).mean(); return pd.DataFrame(P).ffill(axis=1).to_numpy(), seen
def exit_at(kind, a, b, mv):
    """First minute whose close breaks the level; -1 if none."""
    if kind == "stop": h = mv <= -a
    elif kind == "target": h = mv >= a
    elif kind == "trailing": h = np.maximum.accumulate(np.maximum(mv, 0), 1) - mv >= a
    elif kind == "stop+target": h = (mv <= -a) | (mv >= b)
    elif kind == "break-even": h = (np.maximum.accumulate(mv, 1) >= a) & (mv <= 0)
    h = h[:, :-2]; return np.where(h.any(1), h.argmax(1), -1)
def run(t, c, S_, P, ex, K=6):
    """Daily net of the book when slice i is closed at minute ex[i] + 1 (never for -1)."""
    n = len(c); x = np.where(ex >= 0, ex + 1, 10**9); bar_x = np.where(ex >= 0, x // BAR, 99); g = np.zeros(T - 1); cost = np.zeros(T - 1); pos_ = np.zeros((T + 1, nc)); held = np.zeros((T + 1, nc)); netx = np.zeros(T - 1)
    for j in range(K):
        on = bar_x >= j; full = bar_x > j; part = bar_x == j; tj = t[:, j]; s = S_[:, j]; r_c = P[:, (j + 1) * BAR] / P[:, j * BAR] - 1; np.add.at(pos_, (tj[on], c[on]), s[on]); np.add.at(held, (tj[full], c[full]), s[full]); np.add.at(g, tj[full], (s * (np.nan_to_num(r_c) - hr[tj]) - s * (FU[tj, c] - hf[tj]))[full])
        if part.any():
            i = np.flatnonzero(part); mi = x[i] - j * BAR; q = P[i, x[i]] / P[i, j * BAR] - 1; f = mi / BAR; np.add.at(g, tj[i], s[i] * (np.nan_to_num(q) - HP[tj[i], mi]) - s[i] * f * (FU[tj[i], c[i]] - hf[tj[i]])); m_ = gi[tj[i]] + mi; hsx = (np.array(ask[m_, c[i]], float) / np.array(bid[m_, c[i]], float) - 1) / 2; hsx = np.where(np.isfinite(hsx), np.minimum(hsx, .02), 25e-4); np.add.at(cost, tj[i], np.abs(s[i]) * (4.5e-4 + hsx + 5e-4)); np.add.at(netx, tj[i], s[i])
    pos_, held = pos_[:T], held[:T]; dl = np.abs(pos_ - np.vstack([np.zeros(nc), held[:-1] * (1 + r0)]))[:-1]; net = pos_.sum(1); nh = held.sum(1); dn = np.abs(net - np.r_[0, nh[:-1] * (1 + hr)])[:-1]; return day(g - cost - (dl * (4.5e-4 + hs[:-1])).sum(1) - 5e-4 * dn)
V = [("stop", a, None) for a in (.5, 1, 1.5, 2, 3)] + [("target", a, None) for a in (.5, 1, 1.5, 2, 3)] + [("trailing", a, None) for a in (.5, 1, 1.5, 2, 3)] + [("stop+target", a, b) for a, b in ((1, 2), (1, 3), (1.5, 3), (2, 2))] + [("break-even", 1, None)]; lab = lambda v: f"{v[0]} {v[1]}" + (f"/{v[2]}" if v[2] else ""); dd = lambda v: round(float((np.cumsum(v / v.std() * .01) - np.maximum.accumulate(np.cumsum(v / v.std() * .01))).min() * 100 / 1.0), 1); tt = lambda v, b: round(N.I4.nwt(v / v.std() - b / b.std(), 3), 2); out = {}
for nm, z_ in STRAT.items():
    ix, t, c, S_ = slices(z_); P, _ = paths(t, c); sg = np.sign(z_[ix]); s24 = sv[t[:, 0], c] * 6 ** .5; ok = np.isfinite(s24) & (s24 > 0) & np.isfinite(P).all(1); t, c, S_, P, sg, s24 = t[ok], c[ok], S_[ok], P[ok], sg[ok], s24[ok]; mv = sg[:, None] * (P / P[:, :1] - 1) / s24[:, None]; none = np.full(len(c), -1); b0 = run(t, c, S_, P, none); print(f"== {nm}")
    def show(k, v): u = v / v.std(); print(f"  {k:34s} Sharpe {sh(v):+.2f} years {[sh(v[yr == y]) for y in (2024, 2025, 2026)]} vs base t {tt(v, b0) if k != 'base' else 0:+.2f} | worst fall {dd(v)} | worst day {u.min():.1f} and worst 5 {np.sort(u)[:5].mean():.1f} daily sd | kurtosis {float(pd.Series(v).kurt()):.0f}", flush=True)
    show("base", b0)
    for a in (2, 3): show(f"stop {a}", run(t, c, S_, P, exit_at("stop", a, None, mv)))
    vv = pd.Series(b0).rolling(30, min_periods=20).std().shift(1).to_numpy(); tg = np.nanmean(vv)
    for cap in (1.5, 2.0): show(f"sized by 30-day volatility, cap {cap}", b0 * np.nan_to_num(np.minimum(cap, tg / vv), nan=1.0))
    size = np.zeros(T + 20); [np.add.at(size, t[:, j], np.abs(S_[:, j])) for j in range(6)]; av = size[size > 0].mean()
    for k in (1, 2, 3): f = np.minimum(1, k * av / np.maximum(size, 1e-12)); show(f"total size at most {k}x average", run(t, c, S_ * f[t], P, none))
print("EXITS2 DONE")
