"""Fast spillover, exploration on 2024-26 at Hyperliquid quotes (nothing judged). Usage: spill_fast.py EMBED_DIR"""
import os, sys; here = os.path.dirname(os.path.abspath(__file__)); E_ = sys.argv[1]; s = open(f"{here}/spill.py").read().split('{"prep": prep, "events"')[0]; sys.argv = ["spill.py", "none", E_]; exec(compile(s, "spill.py", "exec"), globals()); rows_()
names = json.load(open(f"{E}/hlmin/names.json")); col = {s: i for i, s in enumerate(names)}; mid, bid, ask = (np.load(f"{E}/hlmin/{v}.npy", mmap_mode="r") for v in ("mid", "bid", "ask")); VL = np.load(f"{E}/hlmin/vol24.npy"); base = pd.Timestamp("2023-11-15").value; Q = np.load(f"{OUT}/i.npz"); FB = pd.read_parquet(f"{OUT}/f.parquet", columns=["logsig"]).logsig.to_numpy(float); pmn = (pm - base) // MIN; hlA = np.array([col.get(x, -1) for x in a]); I = Q["I"]
k = np.flatnonzero((np.abs(jump[I]) >= 2) & (pub[I] >= F.W0) & (pub[I] < F.END) & (hlA[I] >= 0)); I = I[k]; pl, rho, cb, sB = Q["placebo"][k], Q["rho"][k], np.array([col[x] for x in Q["B"][k]]), np.exp(FB[k]); sg = np.sign(jump[I]); day = pub[I] // DAY; m0 = pmn[I]; u, inv = np.unique(I, return_inverse=True); yr = year[I]; HZ = (30, 60, 120, 240, 480, 720, 1440)
def hedge(i, j):
    """Equal-weighted 20 most traded coins."""
    o = np.empty(len(i))
    for q in range(len(i)): v = np.nan_to_num(np.array(VL[i[q] // 60], float)); t_ = np.argsort(-v)[:20]; o[q] = np.nanmean(np.clip(mid[j[q], t_] / mid[i[q], t_] - 1, -.9, 3))
    return o
pu = pmn[u]; H0 = hedge(pu - 5, pu + 3)[inv]; mvA = np.abs((mid[m0 + 3, hlA[I]] / mid[m0 - 5, hlA[I]] - 1 - H0) * 1e4); mvB = sg * (mid[m0 + 3, cb] / mid[m0 - 5, cb] - 1 - H0) * 1e4; imp = rho * sB / vol[I] * mvA; gap = imp - mvB; HH = {h: hedge(pu + 4, pu + 4 + h)[inv] for h in HZ}
g_ = {h: np.clip(sg * (mid[m0 + 4 + h, cb] / mid[m0 + 4, cb] - 1 - HH[h]) * 1e4, -3000, 3000) for h in HZ}; ent = np.where(sg > 0, ask[m0 + 4, cb], bid[m0 + 4, cb]); n_ = {h: np.clip((sg * (np.where(sg > 0, bid[m0 + 4 + h, cb], ask[m0 + 4 + h, cb]) / ent - 1) - sg * HH[h]) * 1e4 - 19, -3000, 3000) for h in HZ}
def cl(v, m):
    m = m & np.isfinite(v); v, d = v[m], day[m]
    if len(v) < 40: return None
    mu = v.mean(); e = pd.Series(v - mu).groupby(d).sum(); return f"{mu:+.0f} ({mu / (np.sqrt((e ** 2).sum()) / len(v)):.1f})"
r0 = pl == 0; print("related pairs", int(r0.sum()), "| implied move bps, quartiles", np.nanquantile(imp[r0], [.25, .5, .75, .9]).round(), "| moved so far", np.nanquantile(mvB[r0], [.25, .5, .75]).round()); print("gross bps by horizon in minutes, t in brackets; then net at quotes with 19 bps fees")
G = {"all related": r0, "placebo": ~r0, "corr 0.15-0.25": r0 & (rho < .25), "corr 0.25-0.4": r0 & (rho >= .25) & (rho < .4), "corr 0.4+": r0 & (rho >= .4), "implied under 10": r0 & (imp < 10), "implied 10-25": r0 & (imp >= 10) & (imp < 25), "implied 25-50": r0 & (imp >= 25) & (imp < 50), "implied 50+": r0 & (imp >= 50), "implied 50+, behind": r0 & (imp >= 50) & (gap > 0), "implied 50+, ahead": r0 & (imp >= 50) & (gap <= 0), "implied 25+, 2024": r0 & (imp >= 25) & (yr == 2024), "implied 25+, 2025": r0 & (imp >= 25) & (yr == 2025), "implied 25+, 2026": r0 & (imp >= 25) & (yr == 2026), "implied 25+, up": r0 & (imp >= 25) & (sg > 0), "implied 25+, down": r0 & (imp >= 25) & (sg < 0)}
for lab, m in G.items(): print(f"  {lab:22s} n {int(m.sum()):5d} days {len(np.unique(day[m])):4d} | gross", {h: cl(g_[h], m) for h in HZ}, "| net", {h: cl(n_[h], m) for h in (120, 240, 480)}, flush=True)
np.savez(f"{OUT}/fast.npz", I=I, imp=imp, gap=gap, rho=rho, pl=pl, g240=g_[240], n240=n_[240], day=day); print("FAST DONE")
