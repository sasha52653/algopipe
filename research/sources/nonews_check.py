"""Moves continue after news and not without: found on 2024-26 (nonews_look.py), checked on 2021-23, which that comparison never read.
Fixed before the run: one score = average of six standardised inputs, all with a plus sign: mom_6, mom_18, res_3 (own moves over 1 day, 3 days, 12 hours against the market), tbi_6, rk_tbi (share of buyers over a day), cloc_42 (place in the 7-day range).
CONFIRMED if on 2021-23 (a) its rank correlation with the next 24 hours at news closes is positive with t >= 2, and (b) it is higher than at closes of the same coins without news (five a news close, at most 45 days away) with t >= 2. Usage: nonews_check.py EMBED_DIR"""
import os, sys
here = os.path.dirname(os.path.abspath(__file__)); src = open(f"{here}/nonews.py").read(); E_ = sys.argv[1]; sys.argv = ["x", "none", E_]; exec(src[:src.index("def rows():")].replace("os.path.abspath(__file__)", repr(f"{here}/nonews.py")))
old, new = newsrows(); Z = pd.read_parquet(f"{OUT}/all_rows.parquet"); FZ = pd.read_parquet(f"{OUT}/all_feat.parquet"); FN = pd.read_parquet(f"{E}/entry/compact.parquet"); six = ["mom_6", "mom_18", "res_3", "tbi_6", "rk_tbi", "cloc_42"]; mu, sd = FZ[six].mean(), FZ[six].std(); sc = lambda D: ((D[six] - mu) / sd).mean(axis=1, skipna=False).to_numpy(float); N_ = old.assign(s=sc(FN)).dropna(subset=["s", "y"]); N_ = N_[N_.asset != "BTC"].drop_duplicates(["asset", "T"], keep="last"); Q = Z.assign(s=sc(FZ))[["asset", "T", "y", "s", "any"]].dropna(); Q = Q[~Q["any"]].sort_values("T"); byc = {c: (g["T"].to_numpy(), g.s.to_numpy(), g.y.to_numpy()) for c, g in Q.groupby("asset")}; rg = np.random.default_rng(0)
def prod(s, y): r = lambda x: (lambda q: (q - q.mean()) / q.std())(pd.Series(x).rank().to_numpy()); return r(s) * r(y)
def cl(p, T): d = pd.DataFrame({"e": p - p.mean(), "d": T // DAY}).groupby("d").e.sum(); return p.mean(), np.sqrt((d ** 2).sum()) / len(p)
def run(lab, a, b):
    n = N_[(N_["T"] >= ts(a)) & (N_["T"] < ts(b))]; keep, S, Y, T = [], [], [], []
    for k, (c, t) in enumerate(zip(n.asset, n["T"])):
        if c not in byc: continue
        q = byc[c]; i, j = np.searchsorted(q[0], [t - 45 * DAY, t + 45 * DAY])
        if j - i < 5: continue
        u = rg.integers(i, j, 5); keep.append(k); S.append(q[1][u]); Y.append(q[2][u]); T.append(q[0][u])
    n = n.iloc[keep]; S, Y, T = map(np.concatenate, (S, Y, T)); m1, e1 = cl(prod(n.s.to_numpy(), n.y.to_numpy()), n["T"].to_numpy()); m2, e2 = cl(prod(S, Y), T); d = m1 - m2; o = dict(news=[round(m1, 3), round(m1 / e1, 1)], without=[round(m2, 3), round(m2 / e2, 1)], difference=[round(d, 3), round(d / (e1 ** 2 + e2 ** 2) ** .5, 1)], closes=len(n), coins=n.asset.nunique()); print(f"{lab:28s}", o, flush=True); return o
for y in range(2021, 2027): run(str(y), f"{y}-01-15" if y == 2021 else f"{y}-01-01", f"{y + 1}-01-01" if y < 2026 else "2026-11-25")
f = run("2024-26 (where it was found)", "2024-01-01", "2026-11-25"); c = run("2021-23 (the check)", "2021-01-15", "2024-01-01"); print("CONFIRMED" if c["news"][1] >= 2 and c["difference"][1] >= 2 else "NOT CONFIRMED")
