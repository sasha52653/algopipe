"""combine_protocol.json, part B. Usage: filter.py EMBED_DIR WEIGHTS_DIR"""
import os, sys
here = os.path.dirname(os.path.abspath(__file__)); E_, WD = sys.argv[1], os.path.expanduser(sys.argv[2]); src = open(f"{here}/why.py").read(); sys.argv = ["x", "none", E_]; exec(src[:src.index("def look():")].replace("os.path.abspath(__file__)", repr(f"{here}/why.py")))
from bt.data.panel import asset_of
W = pd.read_parquet(f"{WD}/weights.parquet"); Cl = pd.read_parquet(f"{WD}/close.parquet")[W.columns]; W = W[(W.index >= "2024-10-01") & (W.index < "2026-11-25")]; Cl = Cl.reindex(W.index.union(Cl.index)).sort_index(); R = (Cl.shift(-1) / Cl - 1).reindex(W.index).clip(-.5, 1); a_of = [asset_of(i, {}) for i in W.columns]; w = W.to_numpy(float); r = np.nan_to_num(R.to_numpy(float)); t_ns = W.index.astype("int64").to_numpy(); yrs = (t_ns[-1] - t_ns[0]) / (365 * DAY); day = t_ns // DAY
D, n0 = data(); s = np.load(f"{OUT}/strong.npz")["both"]; T_ = D["T"].to_numpy(); late = (T_ >= W0) & (T_ < END); col = {a: k for k, a in enumerate(a_of)}; print("bars", len(W), "coins", w.shape[1], "positions", int((w != 0).sum()), "| model C before the volatility target and costs: % a year", round(float((w * r).sum() / yrs * 100), 1), flush=True)
def cuts(q):
    c = np.full(len(s), np.inf)
    for a0 in range(int(pd.Timestamp("2024-04-01").value), END, 30 * DAY):
        p = (T_ < a0) & (T_ >= a0 - 360 * DAY) & np.isfinite(s) & late; te = (T_ >= a0) & (T_ < a0 + 30 * DAY)
        if p.sum() > 500: c[te] = np.quantile(np.abs(s[p]), q)
    return c
def table(q):
    c = cuts(q); k = np.flatnonzero(np.isfinite(s) & (np.abs(np.nan_to_num(s)) >= c) & D.asset.isin(list(col)).to_numpy()); A = np.zeros_like(w); M = np.zeros_like(w); i0 = np.searchsorted(t_ns, T_[k])
    for i, j, z in zip(i0, [col[x] for x in D.asset.to_numpy()[k]], np.clip(s[k], -3, 3)): A[i:i + 6, j] += z; M[i:i + 6, j] += 1
    N = np.where(M > 0, A / np.maximum(M, 1), 0); pos = w != 0; ag = pos & (N != 0) & (np.sign(N) == np.sign(w)); ags = pos & (N != 0) & (np.sign(N) != np.sign(w)); none = pos & (N == 0); sr = np.sign(w) * r * 1e4; dd = np.broadcast_to(day[:, None], w.shape); tot = (w * r).sum() / yrs * 100
    def line(lab, m):
        g = pd.Series(sr[m]).groupby(dd[m]).mean(); return f"  {lab:34s} {int(m.sum()):6d} coin-bars | {sr[m].mean():+6.1f} bps a bar in model C's direction (day t {g.mean() / g.std() * len(g) ** .5:+.1f}) | adds {(w * r)[m].sum() / yrs * 100:+6.1f} % a year"
    print(f"\nnews posts in the strongest {100 - q * 100:.0f}% of scores, running 24 hours: on {int((pos & (N != 0)).sum())} of {int(pos.sum())} coin-bars of model C ({(pos & (N != 0)).sum() / pos.sum():.1%})")
    for lab, m in (("no news on the coin", none), ("news agrees with the position", ag), ("news against the position", ags), ("  against, model C long", ags & (w > 0)), ("  against, model C short", ags & (w < 0)), ("  agrees, model C long", ag & (w > 0)), ("  agrees, model C short", ag & (w < 0))): print(line(lab, m))
    x = pd.Series(sr[ags]).groupby(dd[ags]).mean(); y = pd.Series(sr[pos & ~ags]).groupby(dd[pos & ~ags]).mean(); d = x.mean() - y.mean(); t = d / (x.var() / len(x) + y.var() / len(y)) ** .5; drop = (w * r)[~ags].sum() / yrs * 100; print(f"  against the position, against all other positions: {sr[ags].mean():+.1f} against {sr[pos & ~ags].mean():+.1f} bps a bar, t {t:+.1f} | model C with those closed: {drop:.1f} % a year against {tot:.1f} | with half more on those the news agrees with: {(w * r * np.where(ag, 1.5, 1)).sum() / yrs * 100:.1f}"); return t, drop - tot
t, gain = table(.9); table(.8); table(.5); print("\nverdict:", "HELPS" if t <= -2 and gain > 0 else "DOES NOT HELP", "| t", round(float(t), 1), "| change in % a year", round(float(gain), 1)); print("FILTER DONE")
